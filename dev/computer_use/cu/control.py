"""Mouse and keyboard through Quartz events (needs Accessibility permission).

The guard refuses what a sandboxed task must never do: a point outside the
task's window, and any Command, Control or Option combination outside a short
list of editing keys. Pushing the mouse into the screen's top-left corner
aborts a run.
"""

import time

import Quartz

KEYCODES = {
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9, "b": 11,
    "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19, "3": 20, "4": 21,
    "6": 22, "5": 23, "=": 24, "9": 25, "7": 26, "-": 27, "8": 28, "0": 29, "o": 31, "u": 32,
    "i": 34, "p": 35, "l": 37, "j": 38, "k": 40, "n": 45, "m": 46, ".": 47, "/": 44, ",": 43,
    "[": 33, "]": 30, ";": 41, "'": 39, "\\": 42, "`": 50,
    "enter": 36, "return": 36, "tab": 48, "space": 49, "backspace": 51, "delete": 51,
    "escape": 53, "esc": 53, "forwarddelete": 117, "home": 115, "end": 119, "pageup": 116,
    "pagedown": 121, "left": 123, "right": 124, "down": 125, "up": 126,
}
MODIFIERS = {
    "cmd": Quartz.kCGEventFlagMaskCommand, "command": Quartz.kCGEventFlagMaskCommand,
    "ctrl": Quartz.kCGEventFlagMaskControl, "control": Quartz.kCGEventFlagMaskControl,
    "alt": Quartz.kCGEventFlagMaskAlternate, "option": Quartz.kCGEventFlagMaskAlternate,
    "shift": Quartz.kCGEventFlagMaskShift,
}
# The only combinations with Command, Control or Option a task may press.
ALLOWED_COMBOS = {"cmd+a", "cmd+c", "cmd+v", "cmd+x", "cmd+z", "cmd+shift+z", "cmd+b", "cmd+i",
                  "alt+backspace", "cmd+backspace", "cmd+left", "cmd+right"}


class Refused(Exception):
    pass


def normalize_combo(text: str, strict: bool = True) -> tuple[list[str], str]:
    """A combination's modifiers, in a fixed order, and its key. Strict refuses Command,
    Control and Option combinations outside ALLOWED_COMBOS (the window sandbox)."""
    parts = [p.strip().lower() for p in text.replace("-", "+").split("+") if p.strip()]
    if not parts:
        raise Refused("empty key")
    parts = ["cmd" if p in ("command", "meta", "super") else p for p in parts]
    parts = ["alt" if p == "option" else "ctrl" if p == "control" else p for p in parts]
    mods, key = parts[:-1], parts[-1]
    if key not in KEYCODES:
        raise Refused(f"unknown key {key!r}")
    if any(m not in MODIFIERS for m in mods):
        raise Refused(f"unknown modifier in {text!r}")
    mods = sorted(set(mods), key=["ctrl", "cmd", "alt", "shift"].index)
    combo = "+".join(mods + [key])
    if strict and {"cmd", "ctrl", "alt"} & set(mods) and combo not in ALLOWED_COMBOS:
        raise Refused(f"combination {combo} is not allowed in the sandbox")
    return mods, key


LAST_POST = 0.0  # when this process last sent an input event (time.time())


def _post(event):
    global LAST_POST
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)
    LAST_POST = time.time()


def idle_seconds() -> float:
    """Seconds since the last input event of any source, ours included."""
    return Quartz.CGEventSourceSecondsSinceLastEventType(
        Quartz.kCGEventSourceStateHIDSystemState, Quartz.kCGAnyInputEventType)


LAST_USER = 0.0  # when someone else last made input, as far as we have seen


def _note_user() -> float:
    """Update LAST_USER from the system's idle clock; returns the last input's time."""
    global LAST_USER
    last = time.time() - idle_seconds()
    if last > LAST_POST + 0.5:
        LAST_USER = max(LAST_USER, last)
    return last


def user_input_since(when: float) -> bool:
    """Whether someone else made input after `when`: the system's last input is later
    than both `when` and our own last event."""
    last = _note_user()
    return last > max(when, LAST_POST) + 0.5


def wait_until_idle(seconds: float, log=print) -> None:
    """Block until nobody but us has touched the mouse or keyboard for `seconds`."""
    told = False
    while True:
        _note_user()
        if time.time() - LAST_USER >= seconds:
            return
        if not told:
            log(f"  someone is using the Mac; waiting until they have been idle {seconds:.0f}s")
            told = True
        time.sleep(5)


def screen_locked() -> bool:
    """Whether the login window covers the desktop (the Mac locked itself, idle)."""
    info = Quartz.CGSessionCopyCurrentDictionary() or {}
    return bool(info.get("CGSSessionScreenIsLocked"))


def wait_until_unlocked(log=print) -> None:
    """Block while the screen is locked: the agent never touches the login window."""
    if screen_locked():
        log("  the screen is locked; waiting for the user to unlock it")
        while screen_locked():
            time.sleep(10)


def position() -> tuple[float, float]:
    loc = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
    return loc.x, loc.y


def aborted() -> bool:
    x, y = position()
    return x <= 3 and y <= 3


def move(x, y):
    _post(Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventMouseMoved, (x, y),
                                         Quartz.kCGMouseButtonLeft))
    time.sleep(0.05)


def flags_of(mods) -> int:
    flags = 0
    for m in mods or []:
        flags |= MODIFIERS[m]
    return flags


def click(x, y, button="left", count=1, mods=None):
    down, up, btn = {
        "left": (Quartz.kCGEventLeftMouseDown, Quartz.kCGEventLeftMouseUp, Quartz.kCGMouseButtonLeft),
        "right": (Quartz.kCGEventRightMouseDown, Quartz.kCGEventRightMouseUp,
                  Quartz.kCGMouseButtonRight),
    }[button]
    move(x, y)
    for n in range(1, count + 1):
        for kind in (down, up):
            event = Quartz.CGEventCreateMouseEvent(None, kind, (x, y), btn)
            Quartz.CGEventSetIntegerValueField(event, Quartz.kCGMouseEventClickState, n)
            Quartz.CGEventSetFlags(event, flags_of(mods))
            _post(event)
            time.sleep(0.03)
        time.sleep(0.06)


def drag(x1, y1, x2, y2, steps=20):
    move(x1, y1)
    _post(Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseDown, (x1, y1),
                                         Quartz.kCGMouseButtonLeft))
    for i in range(1, steps + 1):
        x, y = x1 + (x2 - x1) * i / steps, y1 + (y2 - y1) * i / steps
        _post(Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseDragged, (x, y),
                                             Quartz.kCGMouseButtonLeft))
        time.sleep(0.015)
    _post(Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseUp, (x2, y2),
                                         Quartz.kCGMouseButtonLeft))


def scroll(x, y, notches):
    """Scroll by notches of three lines: positive scrolls up, negative down."""
    move(x, y)
    step = 1 if notches > 0 else -1
    for _ in range(min(abs(int(notches)), 25)):
        _post(Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitLine, 1, 3 * step))
        time.sleep(0.03)


def key(text, strict=True):
    mods, name = normalize_combo(text, strict)
    flags = flags_of(mods)
    code = KEYCODES[name]
    for down in (True, False):
        event = Quartz.CGEventCreateKeyboardEvent(None, code, down)
        Quartz.CGEventSetFlags(event, flags)
        _post(event)
        time.sleep(0.03)


def type_text(text):
    for ch in text:
        if ch == "\n":
            key("enter")
            continue
        for down in (True, False):
            event = Quartz.CGEventCreateKeyboardEvent(None, 0, down)
            Quartz.CGEventKeyboardSetUnicodeString(event, len(ch), ch)
            Quartz.CGEventSetFlags(event, 0)
            _post(event)
        time.sleep(0.008)
