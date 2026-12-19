#!/bin/sh
# MiniSkydive's macOS app on this branch's models: starts the brain (miniskydive.brain serve)
# on 8790 if it is not up, then opens the app, which connects to it.
#   ./miniskydive/run.sh [--fast MODEL] [--slow MODEL] [--asr omni|sensevoice]   (see brain.py)
#   ./miniskydive/run.sh stop
# Needs: the MiniSkydive checkout built (MINISKYDIVE_DIR, default ~/project/MiniSkydive:
# ./app/scripts/bundle.sh), this branch's Splash on 8101 for `local`, Splash Omni on 8178
# for speech, and INCO_API_KEY (or ~/.config/inco.env) for an Inco model. On first launch
# macOS asks for Microphone, Accessibility and Screen Recording for MiniSkydive.
cd "$(dirname "$0")/.." || exit 1
DIR="${MINISKYDIVE_DIR:-$HOME/project/MiniSkydive}"
LOG="${TMPDIR:-/tmp}/miniskydive-brain.log"
if [ "$1" = stop ]; then
    pkill -x MiniSkydive; pkill -f "miniskydive.brain serve"; exit 0
fi
if ! curl -s -m 2 http://127.0.0.1:8790/health >/dev/null; then
    nohup .venv/bin/python -m miniskydive.brain serve "$@" >"$LOG" 2>&1 &
    for _ in $(seq 40); do
        curl -s -m 1 http://127.0.0.1:8790/health >/dev/null && break
        sleep 0.5
    done
    curl -s -m 2 http://127.0.0.1:8790/health >/dev/null || { tail -20 "$LOG"; exit 1; }
fi
echo "brain: http://127.0.0.1:8790 (log: $LOG)"
open "$DIR/app/build/MiniSkydive.app"
