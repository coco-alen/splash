"""Find a window and capture it.

Window bounds are in screen points; a capture is in the display's pixels
(twice the points on Retina). `screencapture -l` takes one window's own
pixels, so other windows covering it never reach the model.
"""

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import Quartz
from PIL import Image


@dataclass
class Window:
    id: int
    pid: int
    owner: str
    title: str
    x: float
    y: float
    w: float
    h: float

    def contains(self, px: float, py: float) -> bool:
        return self.x <= px <= self.x + self.w and self.y <= py <= self.y + self.h


def windows(owner: str) -> list[Window]:
    infos = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
        Quartz.kCGNullWindowID,
    )
    out = []
    for info in infos or []:
        if info.get("kCGWindowOwnerName") != owner or info.get("kCGWindowLayer", 0) != 0:
            continue
        b = info["kCGWindowBounds"]
        if b["Width"] < 120 or b["Height"] < 120:
            continue
        out.append(Window(int(info["kCGWindowNumber"]), int(info["kCGWindowOwnerPID"]), owner,
                          info.get("kCGWindowName") or "", b["X"], b["Y"], b["Width"], b["Height"]))
    return out


def find(owner: str, title: str | None = None, pid: int | None = None) -> Window | None:
    """The app's largest window: popups and bubbles are windows of their own."""
    found = [w for w in windows(owner)
             if (pid is None or w.pid == pid) and (title is None or title in w.title)]
    return max(found, key=lambda w: w.w * w.h, default=None)


def frontmost_pid() -> int | None:
    """The owner of the frontmost normal window, as the window server orders them."""
    infos = Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
        Quartz.kCGNullWindowID)
    for info in infos or []:
        b = info["kCGWindowBounds"]
        if info.get("kCGWindowLayer", 0) == 0 and b["Width"] > 120 and b["Height"] > 120:
            return int(info["kCGWindowOwnerPID"])
    return None


def capture(window: Window) -> Image.Image:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "w.png"
        subprocess.run(["screencapture", "-x", "-o", "-l", str(window.id), str(path)],
                       check=True, timeout=15)
        image = Image.open(path)
        image.load()
    return image.convert("RGB")
