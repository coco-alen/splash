"""End-to-end voice test, no microphone needed.

Spoken commands are made with Qwen3-TTS (each clip is checked by transcribing it, and made
again with another seed if the speech went wrong) and fed into the microphone code in real
time; `cu live` runs them on the real desktop, so run this only when the Mac is free. The
agent's own voice goes nowhere. The script covers a command, a sentence with a pause in it,
a filler while a task runs, a correction that interrupts it, and a stop.

    .venv/bin/python -m cu voicetest [cu live options]

The talk key is held (in software) for each sentence, as push-to-talk has it. With
--open-mic the script is another: the sentence that calibrates the voice, a voice from
across the room (quiet), two people talking near the microphone, then requests.

Each printed line has the seconds since the start; "line:" rows say whether the hold (no
action while the user speaks) was on when the line came up.
"""

import json
import os
import re
import signal
import threading
import time
import urllib.request

TTS_PORT, ASR_PORT = 8179, 8178
# (seconds of room noise before, words; None ends the script)
SCRIPT = [(6, "Open Calculator and work out thirty seven times forty nine."),
          (9, "Open TextEdit and type a shopping list: milk, eggs and bread, one per line."),
          (0.5, "Uh huh."),
          (0.3, "No, put apples instead of milk."),
          (14, "Stop."),
          (4, None)]
# (room noise before, words, loudness against the calibrated voice)
OPEN_MIC = [(1.5, "Hello computer, this is my voice.", 1.0),
            (3, "Did you see the game last night? It went to overtime.", 0.15),
            (3, "Yeah, I told him the meeting moved to Friday.", 1.0),
            (4, "Open my Edge.", 1.0),
            (6, "Open Calculator and work out thirty seven times forty nine.", 1.0),
            (3, "I think she is flying back on Tuesday.", 0.9),
            (8, None, 1.0)]


def _speech(text: str, seed: int):
    import numpy as np
    body = {"model": "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit", "input": text,
            "voice": "aiden", "response_format": "pcm", "temperature": 0.3, "seed": seed}
    request = urllib.request.Request(f"http://127.0.0.1:{TTS_PORT}/v1/audio/speech",
                                     json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    pcm = urllib.request.urlopen(request, timeout=60).read()
    x = np.frombuffer(pcm[:len(pcm) // 2 * 2], np.int16).astype(np.float32)
    t = np.arange(0, len(x) / 24000, 1 / 16000)  # 24 kHz -> the microphone's 16 kHz
    return np.interp(t, np.arange(len(x)) / 24000, x).astype(np.int16)


def speech(text: str):
    """A clip of `text` whose own transcript has most of its words, and of sane length."""
    from .voice import transcribe
    want = set(re.findall(r"[a-z]+", text.lower()))
    x = None
    for seed in range(3, 20):
        x = _speech(text, seed)
        got = set(re.findall(r"[a-z]+", transcribe(ASR_PORT, x.tobytes()).lower()))
        if len(x) / 16000 < 1.0 + 0.6 * len(text.split()) and len(want & got) >= 0.8 * len(want):
            break
    return x


def run(argv=None) -> int:
    import numpy as np
    import sounddevice as sd

    from . import lines
    from .live import main

    argv = list(argv or [])
    script = OPEN_MIC if "--open-mic" in argv else [(*row, 1.0) for row in SCRIPT]
    clips = [(gap, text, (speech(text) * loud).astype(np.int16) if text else None)
             for gap, text, loud in script]
    key = {"down": False}  # the talk key, held around each sentence
    start = time.monotonic()

    def mark(what):
        print(f"[{time.monotonic() - start:7.2f}] {what}", flush=True)

    class FakeMicrophone:
        def __init__(self, samplerate, channels, dtype, blocksize, callback):
            self.callback, self.n = callback, blocksize

        def start(self):
            threading.Thread(target=self.feed, daemon=True).start()

        def stop(self):
            pass

        def play(self, x):
            for i in range(0, len(x) - self.n + 1, self.n):
                began = time.monotonic()
                self.callback(x[i:i + self.n].tobytes(), self.n, None, None)
                time.sleep(max(0.0, self.n / 16000 - (time.monotonic() - began)))

        def feed(self):
            noise = np.random.default_rng(0)

            def room(seconds):
                """A room, not a studio: a hum, and a click (one loud 30 ms block) about
                twice a second, which once kept an utterance open for seconds."""
                x = noise.normal(0, 60, int(seconds * 16000))
                for at in range(2400, len(x) - 480, 8000):
                    x[at:at + 480] += noise.normal(0, 1500, 480)
                return x.astype(np.int16)

            for gap, text, x in clips:
                self.play(room(gap))
                if x is not None:
                    mark(f"SPEAK start: {text}")
                    self.play(x[:1600])  # the key goes down a moment after the voice
                    key["down"] = True
                    self.play(x[1600:-1600])
                    key["down"] = False  # and is let go before the last sound ends
                    self.play(x[-1600:])
                    mark(f"SPEAK end:   {text}")
            mark("script over")
            os.kill(os.getpid(), signal.SIGINT)

    class Silent:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def write(self, data):
            pass

    sd.RawInputStream, sd.RawOutputStream = FakeMicrophone, Silent
    sd.query_devices = lambda kind=None: {"name": "Headphones (test)"}  # ears stay open
    run_line = lines.LineAgent._do

    def logged(self, line, *args, **kwargs):
        mark(f"  line: {line.strip()[:70]}  (hold={'on' if self.hold.is_set() else 'off'})")
        return run_line(self, line, *args, **kwargs)

    lines.LineAgent._do = logged
    from . import voice
    voice.Ears._key_down = lambda self: key["down"]
    return main(argv)
