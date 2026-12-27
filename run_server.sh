#!/usr/bin/env bash
# GPT-SoVITS TTS 服务（API + 网页试音台）的启停脚本
#   ./run_server.sh start [模型版本]   后台启动（默认 v2ProPlus，端口 9880）
#   ./run_server.sh stop               停止
#   ./run_server.sh status             查看状态
set -euo pipefail
cd "$(dirname "$0")"

# Python 解释器：优先 $GSV_PYTHON，其次本机 conda 的 GPTSoVits 环境，最后 PATH 里的 python
if [ -n "${GSV_PYTHON:-}" ]; then
  PY="$GSV_PYTHON"
elif [ -x "$HOME/anaconda3/envs/GPTSoVits/bin/python" ]; then
  PY="$HOME/anaconda3/envs/GPTSoVits/bin/python"
else
  PY="python"
fi
MODEL="${2:-${GSV_MODEL:-v2ProPlus}}"
PORT="${GSV_PORT:-9880}"
PIDFILE="server.pid"
LOG="server.log"

cmd="${1:-status}"
case "$cmd" in
  start)
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "已在运行 pid=$(cat "$PIDFILE")"
      exit 0
    fi
    nohup "$PY" server.py --host 0.0.0.0 --port "$PORT" --model "$MODEL" >> "$LOG" 2>&1 &
    echo $! > "$PIDFILE"
    echo "已启动 pid=$(cat "$PIDFILE") 模型=$MODEL 端口=$PORT 日志=$LOG"
    ;;
  stop)
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      kill "$(cat "$PIDFILE")" && echo "已停止 pid=$(cat "$PIDFILE")"
      rm -f "$PIDFILE"
    else
      echo "没有在运行"
    fi
    ;;
  status)
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "运行中 pid=$(cat "$PIDFILE")"
      curl -s --max-time 5 "http://127.0.0.1:${PORT}/health" || true
      echo
    else
      echo "未运行"
    fi
    ;;
  *)
    echo "用法: $0 {start [模型]|stop|status}"
    exit 1
    ;;
esac
