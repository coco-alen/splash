"""A continuous stream of the screen into a Splash computer-use session.

A thread grabs the screen every `every` seconds (ScreenCaptureKit, ~50 ms a
grab) and compares small gray thumbnails. When the screen has changed and then
held still for `hold` seconds, the frame goes to the session at once, read in
at background priority, whatever the agent is doing: an action may still be
running. By the time the agent needs a decision the frames are already in the
model's cache; flush() only sends the screen as it is now if it differs from
the last frame sent. Some frames are read for nothing (an animation's middle,
a page half loaded); that is the price of never waiting for one.
"""

import threading
import time

from PIL import Image, ImageChops

from .capture import difference, thumbnail
from .desktop import capture_screen, screen_points
from .model import image_part

DETAIL = (384, 240)


def detail(image: Image.Image) -> Image.Image:
    return image.convert("L").resize(DETAIL, Image.BILINEAR)


def same_screen(a: Image.Image, b: Image.Image, level: int = 24, allowed: int = 3) -> bool:
    """At most `allowed` pixels of two `detail` images differ by more than `level` grey
    levels, the menu bar aside (its clock ticks)."""
    w, h = a.size
    top = round(h * 0.03)
    diff = ImageChops.difference(a.crop((0, top, w, h)), b.crop((0, top, w, h)))
    return sum(diff.point(lambda v: 255 if v > level else 0).histogram()[255:]) <= allowed


class Streamer:
    def __init__(self, session, describe, every: float = 0.15, hold: float = 0.25,
                 threshold: float = 0.8, max_rate: float = 2.0, scale: float = 1.0):
        """`session.append(messages, prefill)` takes the frames; `describe()` gives the
        text that goes with one (the frontmost app and windows)."""
        self.session, self.describe = session, describe
        self.every, self.hold, self.threshold = every, hold, threshold
        self.min_gap = 1.0 / max_rate
        # Frames go in at `scale` of the screen's size in points: fewer image tokens to read.
        w, h = screen_points()
        self.points = (w, h)
        self.size = (round(w * scale), round(h * scale))
        self.started = time.monotonic()
        self._lock = threading.Lock()
        self._send_lock = threading.Lock()  # the thread and flush() never send at once
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.latest: Image.Image | None = None  # the newest grab, at full resolution
        self.changed_at = self.started  # when the screen last changed
        self._latest_thumb = None
        self._sent_thumb = None
        self._sent_detail = None  # a finer copy of the last frame sent, for same_as_sent
        self._sent_at = 0.0
        self.frames_sent = 0
        self.filter = None  # filter(shot) -> the shot as `message` may send it
        self.prefill_seconds = 0.0
        self.paused = threading.Event()  # set while a decision streams: no frame may land
        # between its prompt and its reply

    def start(self):
        self.grab()
        self._thread.start()
        return self

    def pause(self):
        """No more frames on their own, once one being sent now has gone in."""
        self.paused.set()
        with self._send_lock:
            pass

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)

    # --- the screen ------------------------------------------------------------

    def grab(self) -> Image.Image:
        shot = capture_screen(points=True)  # nothing here needs more than the points
        thumb = thumbnail(shot)
        now = time.monotonic()
        with self._lock:
            if self._latest_thumb is None or \
                    difference(self._latest_thumb, thumb) >= self.threshold:
                self.changed_at = now
            self.latest, self._latest_thumb = shot, thumb
        return shot

    def still_for(self) -> float:
        with self._lock:
            return time.monotonic() - self.changed_at

    def settle_after(self, acted: float, at_least: float = 0.35, still: float = 0.3,
                     timeout: float = 6.0) -> Image.Image:
        """The screen once an action done at `acted` has had its effect: at least `at_least`
        seconds later, and unchanged for `still` seconds of fresh grabs since then."""
        time.sleep(max(0.0, acted + at_least - time.monotonic()))
        end = time.monotonic() + timeout
        while True:
            self.grab()  # a fresh grab stamps any change it sees (changed_at)
            with self._lock:
                changed = self.changed_at
            # Still since the last change after the action's response time: the stream's
            # own grabs count, so time spent since (building the frame) is not waited again.
            if time.monotonic() - max(changed, acted + at_least) >= still or \
                    time.monotonic() >= end:
                return self.latest
            time.sleep(0.04)  # a grab itself takes ~50 ms

    def wait_still(self, still: float = 0.3, timeout: float = 6.0) -> Image.Image:
        """The screen once it has not changed for `still` seconds (or at the timeout)."""
        end = time.monotonic() + timeout
        while True:
            self.grab()  # its own grabs: the background ones stop while the stream is paused
            if self.still_for() >= still or time.monotonic() >= end:
                return self.latest
            time.sleep(0.04)

    # --- frames into the session -----------------------------------------------

    def _unsent(self) -> bool:
        with self._lock:
            return self._sent_thumb is None or \
                difference(self._sent_thumb, self._latest_thumb) >= self.threshold

    def send(self) -> bool:
        """Send the newest frame if it differs from the last one sent."""
        with self._send_lock:
            return self._send()

    def _send(self) -> bool:
        if self.paused.is_set() or not self._unsent():
            return False
        with self._lock:
            shot, thumb = self.latest, self._latest_thumb
        w, h = self.size
        text = f"[screen at +{time.monotonic() - self.started:.1f} s] {self.describe()}"
        began = time.monotonic()
        self.session.append([{"role": "user", "content": [
            {"type": "text", "text": text}, image_part(shot.resize((w, h), Image.BILINEAR, reducing_gap=2.0))]}],
            prefill=True)
        with self._lock:
            self._sent_thumb, self._sent_at = thumb, time.monotonic()
            self._sent_detail = detail(shot)
            self.frames_sent += 1
            self.prefill_seconds += time.monotonic() - began
        return True

    def message(self, shot: Image.Image | None = None, full: bool = False,
                region: tuple | None = None, described: str | None = None) -> dict:
        """A frame as a session message (the newest grab by default), counted as sent;
        `full` sends it at the screen's points instead of the stream's scale. With `region`
        (x0, y0, x1, y1 as fractions of the screen) only that part goes in, at 0.75 of the
        points so its text stays legible: a field typed into is ~150 image tokens to read in
        (0.16 s), not ~530 (0.41 s)."""
        with self._lock:
            shot = shot if shot is not None else self.latest
            self._sent_thumb, self._sent_at = thumbnail(shot), time.monotonic()
            self._sent_detail = detail(shot)
            self.frames_sent += 1
        if self.filter is not None:  # what may leave the Mac (a hosted executor)
            shot = self.filter(shot)
        text = described if described is not None else self.describe()
        stamp = f"[screen at +{time.monotonic() - self.started:.1f} s] {text}"
        if region is not None:
            x0, y0, x1, y1 = region
            box = (round(x0 * shot.width), round(y0 * shot.height),
                   round(x1 * shot.width), round(y1 * shot.height))
            crop = shot.crop(box)
            pw, ph = self.points
            size = (max(1, round((x1 - x0) * pw * 0.75)), max(1, round((y1 - y0) * ph * 0.75)))
            grid = [round(v * 1000) for v in region]
            text = (f"{stamp} Only this part of the screen changed: x {grid[0]}-{grid[2]}, "
                    f"y {grid[1]}-{grid[3]} on the whole screen's 0-1000 grid; the rest is as "
                    "in the screenshot before.")
            return {"role": "user", "content": [
                {"type": "text", "text": text},
                image_part(crop.resize(size, Image.BILINEAR, reducing_gap=2.0))]}
        w, h = self.points if full else self.size
        return {"role": "user", "content": [
            {"type": "text", "text": stamp},
            image_part(shot.resize((w, h), Image.BILINEAR, reducing_gap=2.0))]}

    def changed_region(self, shot: Image.Image, margin: float = 0.03) -> tuple | None:
        """Where `shot` differs from the last frame sent, as fractions of the screen with a
        margin, or None when nothing was sent yet or nothing changed (the menu bar aside)."""
        with self._lock:
            sent = self._sent_detail
        if sent is None:
            return None
        w, h = sent.size
        top = round(h * 0.03)
        mask = ImageChops.difference(sent.crop((0, top, w, h)), detail(shot).crop((0, top, w, h)))
        box = mask.point(lambda v: 255 if v > 24 else 0).getbbox()
        if box is None:
            return None
        x0, y0, x1, y1 = box[0] / w, (box[1] + top) / h, box[2] / w, (box[3] + top) / h
        return (max(0.0, x0 - margin), max(0.0, y0 - margin),
                min(1.0, x1 + margin), min(1.0, y1 + margin))

    def same_as_sent(self, shot: Image.Image) -> bool:
        """Whether `shot` shows what the last frame sent showed. Stricter than the stillness
        test: a few typed characters count as a change."""
        with self._lock:
            sent = self._sent_detail
        return sent is not None and same_screen(sent, detail(shot))

    def unsent(self) -> bool:
        """Whether the screen now differs from the last frame sent."""
        return self._unsent()

    def flush(self) -> None:
        """Make sure the screen as it is now is in the session (after it settles a little)."""
        self.wait_still(0.25, timeout=3.0)
        self.grab()
        self.send()

    def _run(self):
        while not self._stop.is_set():
            time.sleep(self.every)
            if self.paused.is_set():  # frames go in at the agent's turns, which grab for
                continue  # themselves: a grab here would only delay theirs (one capture at a time)
            try:
                self.grab()
                if self.still_for() >= self.hold and \
                        time.monotonic() - self._sent_at >= self.min_gap:
                    self.send()
            except Exception as error:  # a failed grab or append: try again next tick
                print(f"  stream: {error}", flush=True)
