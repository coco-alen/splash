"""The user's voice at this microphone, measured once: quieter voices are then not requests.

Ported from cu.voice (LIVE.md, "open microphone"): the loudness of one sentence the user says
on purpose is kept; an utterance under `FAR` of it is somebody across the room, a video or a
call, and is dropped before it is transcribed. The level then follows the user's own voice
slowly. The app must capture without automatic gain for this to mean anything (it turns AGC
off while a calibration is in force).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

FAR = 0.3  # of the calibrated level


def loudness(pcm16: bytes, rate: int = 16000) -> float:
    """An utterance's loudness: the RMS of its loudest 200 ms (a peak that one click cannot make)."""
    x = np.frombuffer(pcm16[: len(pcm16) // 2 * 2], dtype=np.int16).astype(np.float32)
    n = int(rate * 0.2)
    if len(x) < n:
        return float(np.sqrt(np.mean(x * x))) if len(x) else 0.0
    power = np.convolve(x * x, np.ones(n, dtype=np.float32) / n, mode="valid")
    return float(np.sqrt(power.max()))


class VoiceCalibration:
    def __init__(self, path: Path | None = None):
        self.path = path
        self.near: float | None = None   # the user's level, None until calibrated
        self.until = 0.0                 # a calibration is waiting for a sentence until then
        self.dropped = 0
        if path is not None and path.is_file():
            try:
                self.near = float(json.loads(path.read_text()).get("near") or 0) or None
            except (ValueError, OSError):
                self.near = None

    @property
    def calibrating(self) -> bool:
        return time.monotonic() < self.until

    def start(self, seconds: float = 15.0) -> None:
        self.until = time.monotonic() + seconds

    def reset(self) -> None:
        self.near, self.until = None, 0.0
        self._save()

    def status(self) -> dict:
        return {"calibrated": self.near is not None, "calibrating": self.calibrating,
                "level": round(self.near, 1) if self.near else None, "dropped": self.dropped}

    def _save(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"near": self.near}))
        except OSError:
            pass

    def hear(self, pcm16: bytes, rate: int = 16000) -> str:
        """What to do with a finished utterance: "calibrated" (it was the calibration
        sentence), "far" (too quiet to be the user: drop it) or "ok"."""
        seconds = len(pcm16) / 2 / rate
        level = loudness(pcm16, rate)
        if self.calibrating:
            if seconds < 0.6:  # a click or a syllable, not a sentence
                return "far"
            self.near, self.until = level, 0.0
            self._save()
            return "calibrated"
        if self.near and level < FAR * self.near:
            self.dropped += 1
            return "far"
        if self.near:  # follow the user's own level, never down to a far voice's
            self.near = 0.9 * self.near + 0.1 * max(level, 0.5 * self.near)
        return "ok"

    def far_so_far(self, pcm16: bytes, rate: int = 16000) -> bool:
        """During an utterance: nothing in it yet is loud enough to be the user."""
        return bool(self.near) and not self.calibrating and loudness(pcm16, rate) < FAR * self.near
