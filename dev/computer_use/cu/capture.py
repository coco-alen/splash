"""Fast screen capture and a change gate, for streaming the desktop.

Adapted from open-skydive (MIT, github.com/Anil-matcha/open-skydive,
src/openskydive/capture/backends.py and gate.py): ScreenCaptureKit's screenshot
manager grabs the display in tens of milliseconds and scales it on the GPU,
where the `screencapture` tool takes ~400 ms. Stillness is judged on the mean
difference of small gray thumbnails, which a blinking caret or a clock does not
trip, where the largest pixel difference did.
"""

import threading
import time

import Quartz
from PIL import Image, ImageChops, ImageStat

THUMB = (96, 60)


class CaptureError(RuntimeError):
    pass


def _wait(fn, timeout: float = 5.0):
    """Call an Objective-C API that takes a completion handler; block for its result."""
    done, box = threading.Event(), {}

    def handler(*args):
        box["args"] = args
        done.set()

    fn(handler)
    if not done.wait(timeout):
        raise CaptureError("ScreenCaptureKit timed out")
    return box["args"]


def _to_pil(cgimage) -> Image.Image:
    w, h = Quartz.CGImageGetWidth(cgimage), Quartz.CGImageGetHeight(cgimage)
    data = Quartz.CGDataProviderCopyData(Quartz.CGImageGetDataProvider(cgimage))
    image = Image.frombuffer("RGBA", (w, h), bytes(data), "raw", "BGRA",
                             Quartz.CGImageGetBytesPerRow(cgimage), 1)
    return image.convert("RGB")


# Bundle ids of apps whose windows are left out of every capture (the assistant's own bar and
# captions, which are not part of what the user is working on).
EXCLUDE: set[str] = set()


class Screen:
    """The main display through ScreenCaptureKit, at its full backing resolution."""

    def __init__(self, shows_cursor: bool = True):
        import ScreenCaptureKit  # noqa: F401  (fails early without the framework)
        self.shows_cursor = shows_cursor
        self._filter, self._filter_at = None, 0.0
        bounds = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID())
        self.display_id = int(Quartz.CGMainDisplayID())
        mode = Quartz.CGDisplayCopyDisplayMode(self.display_id)
        self.width = int(Quartz.CGDisplayModeGetPixelWidth(mode))
        self.height = int(Quartz.CGDisplayModeGetPixelHeight(mode))
        self.points = (int(bounds.size.width), int(bounds.size.height))

    def _get_filter(self):
        import ScreenCaptureKit as SCK
        if self._filter is not None and time.monotonic() - self._filter_at < 5:
            return self._filter
        content, error = _wait(lambda h: SCK.SCShareableContent.
                               getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler_(
                                   False, True, h))
        if content is None:
            raise CaptureError(f"no shareable content (Screen Recording permission?): {error}")
        display = next((d for d in content.displays() if int(d.displayID()) == self.display_id),
                       None)
        if display is None:
            raise CaptureError("the main display is not shareable")
        hidden = [a for a in content.applications() if str(a.bundleIdentifier()) in EXCLUDE]
        # ... except a window of theirs that covers the whole display: the canvas the user
        # draws on (a circle round something, a word written with the marker). Left out with
        # the rest, the model was asked "can you see what I circled?" about ink it was never shown.
        kept = []
        if hidden:
            area = float(display.width()) * float(display.height())
            for window in content.windows():
                app = window.owningApplication()
                if app is None or str(app.bundleIdentifier()) not in EXCLUDE:
                    continue
                frame = window.frame()
                if area and frame.size.width * frame.size.height >= 0.85 * area:
                    kept.append(window)
        self._filter = SCK.SCContentFilter.alloc().initWithDisplay_excludingApplications_exceptingWindows_(
            display, hidden, kept)
        self._filter_at = time.monotonic()
        return self._filter

    def grab(self, points: bool = False) -> Image.Image:
        """The display at its backing pixels, or at its points (a quarter of the pixels on a
        Retina screen: quicker to capture and to scale)."""
        import ScreenCaptureKit as SCK
        config = SCK.SCStreamConfiguration.alloc().init()
        width, height = self.points if points else (self.width, self.height)
        config.setWidth_(width)
        config.setHeight_(height)
        config.setShowsCursor_(self.shows_cursor)
        config.setScalesToFit_(True)
        image, error = _wait(lambda h: SCK.SCScreenshotManager.
                             captureImageWithFilter_configuration_completionHandler_(
                                 self._get_filter(), config, h))
        if image is None:
            raise CaptureError(f"capture failed: {error}")
        return _to_pil(image)


def thumbnail(image: Image.Image) -> Image.Image:
    return image.convert("L").resize(THUMB, Image.BILINEAR)


def difference(a: Image.Image, b: Image.Image) -> float:
    """Mean absolute difference of two gray thumbnails, 0..255."""
    return float(ImageStat.Stat(ImageChops.difference(a, b)).mean[0])


def settle(screen: Screen, timeout: float = 6.0, still: float = 0.4, every: float = 0.12,
           threshold: float = 0.8) -> Image.Image:
    """Grab until the screen has not changed for `still` seconds, or the timeout passes."""
    end = time.monotonic() + timeout
    last = screen.grab()
    last_thumb, quiet_since = thumbnail(last), time.monotonic()
    while time.monotonic() < end:
        time.sleep(every)
        shot = screen.grab()
        thumb = thumbnail(shot)
        if difference(last_thumb, thumb) >= threshold:
            quiet_since = time.monotonic()
        last, last_thumb = shot, thumb
        if time.monotonic() - quiet_since >= still:
            break
    return last
