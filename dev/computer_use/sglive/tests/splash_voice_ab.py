"""The Splash spoken scenario (cu/voicetest.py), played into the SGLive gateway.

Same clips, same room noise, same gaps as `python -m cu voicetest`, sent over the gateway's
websocket as its web client would send the microphone. Prints every event with the seconds
since the start, and for each utterance the time from the end of the speech to the first
action. Run from dev/computer_use/sglive with the gateway up and the Mac free:

    ../.venv/bin/python tests/splash_voice_ab.py ws://127.0.0.1:8900/ws [--quiet]
"""

import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np
import websockets

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cu.voicetest import SCRIPT, speech  # noqa: E402

CHUNK = 2048  # samples, the size the web client sends
QUIET = "--quiet" in sys.argv  # a room with a hum only, no clicks


async def main(url: str) -> None:
    rng = np.random.default_rng(0)

    def room(seconds: float) -> np.ndarray:
        x = rng.normal(0, 60, int(seconds * 16000))
        if not QUIET:  # a click (one loud 30 ms block) twice a second, as in cu voicetest
            for at in range(2400, len(x) - 480, 8000):
                x[at:at + 480] += rng.normal(0, 1500, 480)
        return x.astype(np.int16)

    clips = [(gap, text, speech(text) if text else None) for gap, text in SCRIPT]
    start = time.perf_counter()
    ended: dict[str, float] = {}
    last_text = [""]

    def mark(what: str) -> None:
        print(f"[{time.perf_counter() - start:7.2f}] {what}", flush=True)

    async with websockets.connect(url, max_size=None) as ws:
        async def play(x: np.ndarray) -> None:
            data = x.tobytes()
            for i in range(0, len(data), CHUNK * 2):
                began = time.perf_counter()
                await ws.send(data[i:i + CHUNK * 2].ljust(CHUNK * 2, b"\0"))
                await asyncio.sleep(max(0.0, CHUNK / 16000 - (time.perf_counter() - began)))

        async def mic() -> None:
            for gap, text, x in clips:
                await play(room(gap))
                if x is not None:
                    mark(f"SPEAK start: {text}")
                    # cut the clip's own trailing silence, so the end of speech is known
                    frames = x[:len(x) // 480 * 480].reshape(-1, 480).astype(np.float32)
                    rms = np.sqrt((frames ** 2).mean(1))
                    last = int(np.flatnonzero(rms > max(rms.max() * 0.08, 200))[-1]) + 1
                    await play(x[:last * 480])
                    ended[text] = time.perf_counter()
                    last_text[0] = text
                    mark(f"SPEAK end:   {text}")
            mark("script over")

        sender = asyncio.create_task(mic())
        first_action: dict[str, float] = {}
        while not sender.done():
            try:
                event = json.loads(await asyncio.wait_for(ws.recv(), 0.5))
            except (asyncio.TimeoutError, json.JSONDecodeError, TypeError):
                continue
            kind = event.get("type")
            if kind in ("frame", "metrics", "speech_started"):
                continue
            if kind == "action":
                text = last_text[0]
                if text and text not in first_action and text in ended:
                    first_action[text] = time.perf_counter() - ended[text]
                    mark(f"  first action {first_action[text]:.2f} s after the speech ended")
            shown = {k: v for k, v in event.items() if k not in ("summary", "jpeg")}
            mark(json.dumps(shown, ensure_ascii=False)[:230])


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
