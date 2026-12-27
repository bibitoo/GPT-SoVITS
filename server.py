#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GPT-SoVITS 本地 TTS 服务（API + 网页试音台）

参考 CosyVoice 的 runtime/python/fastapi/server.py 与 web/tts-console.html：

  GET  /                 网页试音台（选音色 / 试听 / 新增 / 删除 / 文本转语音 / 下载 WAV）
  GET  /ui               同上
  GET  /health           自检：模型、采样率
  GET  /voices           音色列表（GPT-SoVITS 的音色 = 参考音频 + 参考文本）
  POST /tts              (form) tts_text, voice, stream=1|0, speed, lang → 裸 PCM(s16le 单声道)
  POST /synthesize       (json) OpenTalking 契约 → 裸 PCM(s16le 单声道)
  POST /voice/add        (form) name, prompt_text, prompt_wav      → 注册音色
  POST /voice/delete     (form) name                               → 删除音色
  GET  /api/health  GET /api/voices  POST /api/tts（JSON，返回 base64 WAV，供 MCP/agent）

用法：
    python server.py --port 9880 --model v2ProPlus
    GSV_MODEL=v2 python server.py
"""
import argparse
import base64
import io
import json
import os
import re
import sys
import threading
import time
import wave
from copy import deepcopy

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
import uvicorn

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(REPO_ROOT)
# GPT-SoVITS 的推理代码用 `from AR...` / `from feature_extractor...` 这种以 GPT_SoVITS/ 为根的导入，
# 宿主环境里靠 users.pth 加进 sys.path，干净环境（如容器）里必须自己加，否则 import TTS 就报 No module named 'AR'
GPT_DIR = os.path.join(REPO_ROOT, "GPT_SoVITS")
for _p in (REPO_ROOT, GPT_DIR, os.path.join(GPT_DIR, "BigVGAN")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ---------------- 全局配置 ----------------
VOICE_DIR = os.environ.get("GSV_VOICE_DIR", os.path.join(REPO_ROOT, "voice_samples"))
WEB_DIR = os.path.join(REPO_ROOT, "web")
# 内置音色（不可删除），其余在 voice_samples/ 下的都算用户音色
BUILTIN_VOICES = tuple(
    v.strip() for v in os.environ.get("GSV_BUILTIN_VOICES", "徐1").split(",") if v.strip()
)
# 整句合成出近静音（模型采样抽风）时，同一句最多重试几次
MAX_ATTEMPTS = 3
MIN_RMS = 100.0
DEFAULT_MODEL = os.environ.get("GSV_MODEL", "v2ProPlus")
# 目标文本语言：留空 = 按字符集判定（见 resolve_text_lang）；可设 GSV_TEXT_LANG=zh 全局强制
DEFAULT_TEXT_LANG = os.environ.get("GSV_TEXT_LANG", "").strip()

ENGINE = None          # TTSEngine
MODEL = ""             # 当前已加载的版本名，如 v2ProPlus
GEN_LOCK = threading.Lock()   # GPT-SoVITS 推理不是并发安全的：锁只包住模型调用本身


# ---------------- 引擎 ----------------
def _rms(a) -> float:
    x = np.asarray(a).astype(np.float32)
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0


class TTSEngine:
    """封装 GPT-SoVITS 的 TTS pipeline：启动时加载一次，之后按请求合成。"""

    def __init__(self, model: str, config_path: str = "GPT_SoVITS/configs/tts_infer.yaml",
                 device: str = "", is_half=None):
        import torch
        from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config

        base = TTS_Config(config_path)
        defaults = base.default_configs
        if model not in defaults or model == "custom":
            raise SystemExit("未知模型版本 %r（可用：%s）"
                             % (model, [k for k in defaults if k != "custom"]))
        cfg = deepcopy(defaults[model])
        if not device:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        cfg["device"] = device
        cfg["is_half"] = bool(is_half) if is_half is not None else str(device).startswith("cuda")

        # 服务专用配置（TTS_Config 初始化/加载权重时会 save_configs 回写，别污染仓库的 tts_infer.yaml）
        self.config_path = os.path.join("GPT_SoVITS", "configs", "tts_infer_server.yaml")
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump({"custom": cfg}, f, ensure_ascii=False, indent=2)

        t0 = time.time()
        self.tts_config = TTS_Config(self.config_path)
        self.tts = TTS(self.tts_config)
        self.version = model
        self.sample_rate = int(self._resolve_sr())
        print("模型 %s 加载完成 %.1fs (sr=%d device=%s half=%s)"
              % (model, time.time() - t0, self.sample_rate, device, cfg["is_half"]), flush=True)

    def _resolve_sr(self) -> int:
        c = self.tts.configs
        if getattr(c, "use_vocoder", False) and self.tts.vocoder_configs.get("sr"):
            return int(self.tts.vocoder_configs["sr"])
        return int(c.sampling_rate)

    def synth_chunks(self, text: str, voice_id: str, speed: float = 1.0, lang: str = ""):
        """逐句合成，yield (sr, int16 ndarray)。锁只在模型推理期间持有，不跨 yield。

        模型偶尔会采样出一整句近静音（参考音频偏弱时更常见），检测到就重试同一句，
        最多 MAX_ATTEMPTS 次；全部失败时取最响的一次返回。
        """
        for sent in split_sentences(text):
            req = build_request(sent, voice_id, speed, lang)
            print("合成 lang=%s: %r" % (req["text_lang"], sent[:40]), flush=True)
            best, best_rms = None, -1.0
            for attempt in range(1, MAX_ATTEMPTS + 1):
                got = []
                with GEN_LOCK:
                    for sr, audio in self.tts.run(req):
                        a = np.asarray(audio)
                        if a.size:
                            got.append((int(sr), a))
                if not got:
                    continue
                rms = max(_rms(a) for _, a in got)
                if rms > best_rms:
                    best, best_rms = got, rms
                if rms >= MIN_RMS:
                    break
                print("片段 %r 第%d次近静音(rms=%.1f)，重试" % (sent[:20], attempt, rms), flush=True)
            for sr, a in (best or []):
                yield sr, a


def guess_text_lang(text: str) -> str:
    """按字符集判定目标文本语言，不走模型的自动语言检测，且中文一律用 all_zh。

    坑 1：text_lang="auto" 会用 fast_langdetect 做语言分段，中文短句/古诗经常被判成日语
    （实测「阁中帝子今何在，」→ ja、「珠帘暮卷西山雨。」→ ja），随后走 pyopenjtalk
    前端（日志 WARNING: JPCommonLabel_insert_pause()），合成出来就是中文里夹日语。
    中文里不会出现假名，所以按字符集判最稳：假名→ja、谚文→ko、汉字→zh。

    坑 2：中文必须传 all_zh 而不是 zh。传 "zh" 会走 TextPreprocessor 的 else 分支，
    仍拿 LangSegmenter.getTexts(text) 的自动检测结果决定哪些片段按英文念：
    「对，13600KF九百多，」里的 13600KF 被整段判成 en → 数字念成英文
    （thirteen thousand six hundred K F）。用 all_zh 才会把数字并回中文段
    （13600 → 幺三六零零），单独的字母仍按 en 念（KF → K F）。

    坑 3：App 按句切块后可能传来不带汉字的片段（"13600"、"9800X3D"），
    若按字符集落到 en 又会念成英文；中文对话里的数字/型号片段默认按中文念，
    只有「有字母且没数字」的纯英文片段（Hello world / AMD）才按 en。
    """
    t = text or ""
    if re.search(r"[\u3040-\u30ff]", t):
        return "all_ja"
    if re.search(r"[\uac00-\ud7af]", t):
        return "all_ko"
    if re.search(r"[\u4e00-\u9fff]", t):
        return "all_zh"
    if re.search(r"[A-Za-z]", t) and not re.search(r"\d", t):
        return "en"
    return "all_zh"


# 显式传 zh/ja/ko 时也升级成 all_*，避免落进 else 分支再被自动检测把数字判成英文
_LANG_ALIAS = {"zh": "all_zh", "ja": "all_ja", "ko": "all_ko"}


def resolve_text_lang(text: str, override: str = "") -> str:
    """优先级：请求参数 lang > 环境变量 GSV_TEXT_LANG > 按字符集判定。"""
    forced = (override or DEFAULT_TEXT_LANG or "").strip()
    if forced:
        return _LANG_ALIAS.get(forced, forced)
    return guess_text_lang(text)


def build_request(text: str, voice_id: str, speed: float = 1.0, lang: str = "") -> dict:
    vm = voice_meta(voice_id)
    if vm is None:
        raise ValueError("音色不存在: %r" % voice_id)
    return {
        "text": text,
        "text_lang": resolve_text_lang(text, lang),
        "ref_audio_path": vm["wav"],
        "aux_ref_audio_paths": [],
        "prompt_text": vm["prompt_text"],
        "prompt_lang": vm["prompt_lang"],
        "top_k": 15,
        "top_p": 1,
        "temperature": 1,
        "text_split_method": "cut5",
        "batch_size": 1,
        "batch_threshold": 0.75,
        "split_bucket": True,
        "speed_factor": float(speed),
        "fragment_interval": 0.3,
        "seed": -1,
        "parallel_infer": True,
        "repetition_penalty": 1.35,
        "streaming_mode": False,
        "return_fragment": False,
    }


# ---------------- 音色（参考音频 + 参考文本） ----------------
def _safe_name(name: str) -> str:
    """只保留字母数字中文和 -_（与 CosyVoice 的规则一致）。"""
    safe = "".join(c for c in (name or "") if c.isalnum() or c in "-_")
    return safe or "voice"


def _voice_paths(name: str):
    safe = _safe_name(name)
    base = os.path.join(VOICE_DIR, safe)
    return base + ".wav", base + ".txt", base + ".json"


def _detect_lang(text: str) -> str:
    if re.search(r"[\u3040-\u30ff]", text or ""):
        return "ja"
    if re.search(r"[\uac00-\ud7af]", text or ""):
        return "ko"
    if re.search(r"[\u4e00-\u9fff]", text or ""):
        return "zh"
    return "en"


def list_voice_ids():
    if not os.path.isdir(VOICE_DIR):
        return []
    ids = sorted(fn[:-4] for fn in os.listdir(VOICE_DIR) if fn.endswith(".wav"))
    # 内置音色排前面
    return [i for i in ids if i in BUILTIN_VOICES] + [i for i in ids if i not in BUILTIN_VOICES]


def voice_meta(voice_id: str):
    wav, txt, meta = _voice_paths(voice_id)
    if not os.path.exists(wav):
        return None
    prompt_text = ""
    if os.path.exists(txt):
        with open(txt, encoding="utf-8") as f:
            prompt_text = f.read().strip()
    lang = ""
    if os.path.exists(meta):
        try:
            lang = str(json.load(open(meta, encoding="utf-8")).get("prompt_lang") or "")
        except Exception:
            lang = ""
    if not lang:
        lang = _detect_lang(prompt_text) if prompt_text else "zh"
    return {"id": voice_id, "wav": wav, "prompt_text": prompt_text, "prompt_lang": lang}


_SENT_RE = re.compile(r"[^。！？!?；;\n]+[。！？!?；;]?|\n")


def split_sentences(text: str, max_len: int = 80):
    """按句末标点切句（流式合成：逐句完整合成、边算边发）。"""
    text = (text or "").strip()
    if not text:
        return []
    parts = [p.strip() for p in _SENT_RE.findall(text)]
    parts = [p for p in parts if p.strip()]
    out, buf = [], ""
    for p in parts:
        if len(buf) + len(p) <= max_len:
            buf += p
            continue
        if buf:
            out.append(buf)
            buf = ""
        while len(p) > max_len:
            cut = max(p.rfind("，", 0, max_len), p.rfind(",", 0, max_len))
            if cut <= 0:
                cut = max_len - 1
            out.append(p[: cut + 1])
            p = p[cut + 1:]
        buf = p
    if buf:
        out.append(buf)
    return out or [text]


# ---------------- HTTP ----------------
app = FastAPI(title="GPT-SoVITS TTS", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Sample-Rate", "X-Model", "X-Audio-Sample-Rate"],
)


@app.get("/health")
async def health():
    return {
        "ok": bool(ENGINE),
        "model": MODEL,
        "models": [MODEL] if MODEL else [],
        "sampleRate": ENGINE.sample_rate if ENGINE else 0,
    }


@app.get("/voices")
async def voices():
    ids = list_voice_ids()
    return {
        "model": MODEL,
        "models": [MODEL] if MODEL else [],
        "defaultModel": MODEL,
        "sampleRate": ENGINE.sample_rate if ENGINE else 0,
        "voices": [
            {"id": i, "type": "builtin" if i in BUILTIN_VOICES else "user",
             "deletable": i not in BUILTIN_VOICES}
            for i in ids
        ],
    }


def _resolve_voice(voice: str, ids=None):
    ids = ids if ids is not None else list_voice_ids()
    if not ids:
        raise HTTPException(status_code=503, detail="没有任何音色（voice_samples 为空）")
    if voice and voice in ids:
        return voice
    if voice:
        print("voice %r not found, fallback to %r" % (voice, ids[0]), flush=True)
    return ids[0]


def _pcm_stream(text: str, voice: str, speed: float = 1.0, lang: str = ""):
    """逐句合成，yield s16le 单声道 PCM bytes。"""
    for sr, a in ENGINE.synth_chunks(text, voice, speed, lang):
        pcm = a.astype(np.int16, copy=False).tobytes()
        if pcm:
            yield pcm


def _prefetch_first(gen):
    try:
        return True, next(gen)
    except StopIteration:
        return False, b""


def _collect_all(gen):
    return b"".join(gen)


@app.post("/tts")
async def tts(tts_text: str = Form(), voice: str = Form(""), stream: int = Form(1),
              speed: float = Form(1.0), model: str = Form(""), lang: str = Form("")):
    """统一播报：voice 为空/不存在时用第一个音色；返回裸 PCM(s16le, 单声道)。

    stream=1（默认）逐句合成、边算边发；stream=0 整篇算完一次性返回。
    lang 留空按字符集判定（中文→all_zh、日语→all_ja、韩语→all_ko、纯英文→en），
    显式传 zh/ja/ko 会转成 all_*，传 auto 才用模型自动检测。
    """
    text = (tts_text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="tts_text 不能为空")
    if not ENGINE:
        raise HTTPException(status_code=503, detail="模型未加载")
    voice = _resolve_voice(voice)
    try:
        speed = float(speed)
    except Exception:
        speed = 1.0
    if speed <= 0:
        speed = 1.0
    sr = ENGINE.sample_rate

    if stream:
        gen = _pcm_stream(text, voice, speed, lang)
        try:
            ok, first = await run_in_threadpool(_prefetch_first, gen)
            if not ok:
                raise HTTPException(status_code=503, detail="模型 %s 没有产出音频" % MODEL)
        except HTTPException:
            raise
        except Exception as e:
            print("合成失败(流式): %s: %s" % (type(e).__name__, e), flush=True)
            raise HTTPException(status_code=503, detail="合成失败: %s: %s" % (type(e).__name__, e)) from e

        def stream_body():
            yield first
            yield from gen

        return StreamingResponse(stream_body(),
                                 media_type="application/octet-stream",
                                 headers={"X-Sample-Rate": str(sr), "X-Model": MODEL})

    try:
        data = await run_in_threadpool(_collect_all, _pcm_stream(text, voice, speed, lang))
    except Exception as e:
        print("合成失败: %s: %s" % (type(e).__name__, e), flush=True)
        raise HTTPException(status_code=503, detail="合成失败: %s: %s" % (type(e).__name__, e)) from e
    if not data:
        raise HTTPException(status_code=503, detail="模型 %s 没有产出音频" % MODEL)
    from fastapi import Response
    return Response(content=data, media_type="application/octet-stream",
                    headers={"X-Sample-Rate": str(sr), "X-Model": MODEL})


class OpenTalkSynthesizeRequest(BaseModel):
    """OpenTalking POST /synthesize 的 JSON 入参（与 CosyVoice 侧字段一致）。"""
    text: str = ""
    voice: str | None = None
    zero_shot_spk_id: str | None = None
    model: str | None = None
    sample_rate: int | None = None
    prompt_audio: str | None = None
    prompt_text: str | None = None
    mode: str | None = None
    instruction: str | None = None


@app.post("/synthesize")
async def opentalk_synthesize(req: OpenTalkSynthesizeRequest):
    """OpenTalking local TTS 契约：JSON 入参 → 流式裸 PCM（s16le，单声道）。"""
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="text is required")
    ids = list_voice_ids()
    raw = (req.zero_shot_spk_id or req.voice or "").strip()
    if raw.startswith("cosy13-"):
        raw = raw[len("cosy13-"):]
    voice = raw if raw in ids else (ids[0] if ids else "")
    if not voice:
        raise HTTPException(status_code=400, detail="no voice available")
    sr = ENGINE.sample_rate

    gen = _pcm_stream(text, voice, 1.0)
    try:
        ok, first = await run_in_threadpool(_prefetch_first, gen)
    except Exception as e:
        print("synthesize 失败: %s: %s" % (type(e).__name__, e), flush=True)
        raise HTTPException(status_code=503, detail="synth failed: %s: %s" % (type(e).__name__, e)) from e
    if not ok:
        raise HTTPException(status_code=503, detail="TTS returned no audio")

    def body():
        yield first
        yield from gen

    return StreamingResponse(
        body(),
        media_type="audio/L16; rate=%d; channels=1" % sr,
        headers={"X-Audio-Sample-Rate": str(sr), "X-Sample-Rate": str(sr), "X-Model": MODEL},
    )


# ---------------- /api 接口（JSON，供 MCP / agent 使用） ----------------
@app.get("/api/health")
async def api_health():
    return {"ok": bool(ENGINE), "service": "gpt-sovits", "models": [MODEL] if MODEL else [],
            "defaultModel": MODEL}


@app.get("/api/voices")
async def api_voices():
    return await voices()


@app.post("/api/tts")
async def api_tts(request: Request):
    """合成一段语音，返回 base64 WAV + 采样率/时长。参数兼容 JSON body / form / query。"""
    data = {}
    ctype = (request.headers.get("content-type") or "").lower()
    try:
        if "application/json" in ctype:
            data = await request.json() or {}
        elif "form" in ctype:
            data = dict(await request.form())
        else:
            data = dict(request.query_params)
    except Exception:
        data = dict(request.query_params)

    text = (data.get("text") or data.get("tts_text") or "").strip()
    voice = (data.get("voice") or "").strip()
    try:
        speed = float(data.get("speed") or 1.0)
    except Exception:
        speed = 1.0
    if not text:
        raise HTTPException(status_code=400, detail="text 不能为空")
    if len(text) > 300:
        raise HTTPException(status_code=400, detail="单次最多 300 字，请分段合成")

    voice = _resolve_voice(voice)
    lang = (data.get("lang") or data.get("text_lang") or "").strip()
    sr = ENGINE.sample_rate
    try:
        pcm = await run_in_threadpool(_collect_all, _pcm_stream(text, voice, speed, lang))
    except Exception as e:
        raise HTTPException(status_code=503, detail="合成失败: %s: %s" % (type(e).__name__, e)) from e
    if not pcm:
        raise HTTPException(status_code=503, detail="模型没有产出音频")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)

    return {
        "model": MODEL,
        "sampleRate": sr,
        "voice": voice,
        "text": text,
        "pcmBytes": len(pcm),
        "durationSeconds": round(len(pcm) / 2 / sr, 2) if sr else 0,
        "wavBase64": base64.b64encode(buf.getvalue()).decode("ascii"),
    }


# ---------------- 音色管理 ----------------
@app.post("/voice/add")
async def voice_add(name: str = Form(), prompt_text: str = Form(""), prompt_wav: UploadFile = File(...),
                    prompt_lang: str = Form(""), model: str = Form("")):
    safe = _safe_name(name)
    data = await prompt_wav.read()
    if not data:
        raise HTTPException(status_code=400, detail="prompt_wav 为空")
    os.makedirs(VOICE_DIR, exist_ok=True)
    wav_path, txt_path, meta_path = _voice_paths(safe)
    with open(wav_path, "wb") as f:
        f.write(data)
    prompt_text = (prompt_text or "").strip()
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(prompt_text)
    lang = (prompt_lang or "").strip() or (_detect_lang(prompt_text) if prompt_text else "zh")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"prompt_lang": lang}, f, ensure_ascii=False)
    print("voice %r saved (%d bytes, lang=%s)" % (safe, len(data), lang), flush=True)
    return {"ok": True, "id": safe, "model": MODEL, "prompt_lang": lang}


@app.post("/voice/delete")
async def voice_delete(name: str = Form(), model: str = Form("")):
    safe = _safe_name(name)
    if safe in BUILTIN_VOICES:
        raise HTTPException(status_code=400, detail="内置音色不能删除: %s" % safe)
    for p in _voice_paths(safe):
        if os.path.exists(p):
            os.remove(p)
    return {"ok": True, "model": MODEL}


# ---------------- 网页入口 ----------------
@app.get("/")
@app.get("/ui")
async def web_index():
    """音色试音台：选音色 / 试听 / 新增 / 删除 + 文本转语音 + 下载 WAV。"""
    html = os.path.join(WEB_DIR, "tts-console.html")
    if not os.path.exists(html):
        return JSONResponse(status_code=404,
                            content={"error": "web/tts-console.html 不存在", "dir": os.path.abspath(WEB_DIR)})
    return FileResponse(html, media_type="text/html; charset=utf-8")


# ---------------- 启动 ----------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GPT-SoVITS TTS 服务（API + 网页试音台）")
    parser.add_argument("--host", default=os.environ.get("GSV_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("GSV_PORT", "9880")))
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="模型版本：v2 / v2Pro / v2ProPlus / v3 / v4 / v5dev / v5turbo")
    parser.add_argument("--config", default="GPT_SoVITS/configs/tts_infer.yaml")
    parser.add_argument("--device", default=os.environ.get("GSV_DEVICE", ""))
    parser.add_argument("--half", type=int, default=None, help="1=半精度 0=全精度（默认 GPU 用半精度）")
    args = parser.parse_args()

    MODEL = args.model
    print("准备加载模型: %s" % MODEL, flush=True)
    ENGINE = TTSEngine(MODEL, args.config, device=args.device,
                       is_half=None if args.half is None else bool(args.half))
    print("GPT-SoVITS 服务启动: http://%s:%d  (试音台 / ，接口文档 /docs)" % (args.host, args.port), flush=True)
    uvicorn.run(app, host=args.host, port=args.port)
