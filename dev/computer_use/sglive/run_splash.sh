#!/bin/sh
# SGLive's gateway on this Mac's desktop, with Splash in place of its model services:
#   speech to text   Splash Omni (Qwen3-ASR)          port 8178
#   router           this branch's Splash server      port 8101
#   screen executor  the same local model, or with INCO=1 a hosted one on Inco
# Then open http://127.0.0.1:8900 in a browser, allow the microphone, and speak.
# It operates the real desktop and sends whole-screen screenshots to the executor:
# with INCO=1 they leave this Mac. Close private windows first.
cd "$(dirname "$0")" || exit 1
MODEL="${MODEL:-unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M}"
export DESKTOP=1
export EXECUTOR_BASE_URL="${EXECUTOR_BASE_URL:-http://127.0.0.1:8101/v1}" EXECUTOR_MODEL="$MODEL"
export ASR_BASE_URL="${ASR_BASE_URL:-http://127.0.0.1:8178/v1}"
export ASR_MODEL="${ASR_MODEL:-mlx-community/Qwen3-ASR-0.6B-4bit}"
if [ "${INCO:-0}" = 1 ]; then
    [ -n "$INCO_API_KEY" ] || . "${INCO_ENV:-$HOME/.config/inco.env}"
    export VISION_BASE_URL="https://api.inco.ai/v1" VISION_API_KEY="$INCO_API_KEY"
    export VISION_MODEL="${VISION_MODEL:-deepseek-v4.1-flash:xfast}"
    export VISION_EXTRA_BODY='{"thinking": {"type": "disabled"}}'
fi
exec ../.venv/bin/python -m uvicorn gateway.server:app --host 127.0.0.1 --port "${PORT:-8900}"
