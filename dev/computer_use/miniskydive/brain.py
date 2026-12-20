"""MiniSkydive's brain (github.com/MiG-NJU/MiniSkydive, Apache-2.0) on this branch's models.

Its runtime is used as it is: one conversation that only grows, a fast mode (no thinking, one
action per screenshot, pixel coordinates) and a slow mode (thinking, a JSON verdict and plan).
By default nothing else is changed: its own screen capture, executor, prompt and shell tool
(the user's decision of 2026-12-19: reach MiniSkydive's level first). Only the endpoints differ:

  models   fast and slow may be different endpoints: the local Qwen4 on this branch's Splash
           server (`local`) or an Inco model (`kimi-k3.1-pro:fast`, `deepseek-v4.1-flash:fast`)
  speech   Splash Omni's Qwen3-ASR over HTTP (--asr sensevoice for its built-in one)

With --guarded, cu's protections are put around it: each action passes `cu.guard`, a hosted
model sees only the front app's windows, and the slow mode's `run_bash` is off.

    .venv/bin/python -m miniskydive.brain serve [--fast MODEL] [--slow MODEL]
    .venv/bin/python -m miniskydive.brain say "Open Calculator" ...   (typed, one after another)

`serve` listens on 8790 as MiniSkydive does: POST /v1/input/text {"text": ...}, and the
microphone through its own client, `skydive-agent mic --url ws://127.0.0.1:8790/v1/stream`.
"""

import argparse
import asyncio
import concurrent.futures
import dataclasses
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

from skydive_agent.actions.executor import MacOSExecutor, coords_to_logical
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.config import AppConfig
from skydive_agent.llm.client import UnifiedDualModeLLM
from skydive_agent.types import ActionCommand, ActionResult, ScreenFrame

from cu import guard, remote
from cu.control import Refused

HERE = Path(__file__).resolve().parent
SPLASH, INCO = "http://127.0.0.1:8101/v1", "https://api.inco.ai/v1"
HOSTED = ("kimi-k3.1-pro:fast", "deepseek-v4.1-flash:fast")
POINTER = {"click", "double_click", "right_click", "drag", "mouse_down", "mouse_up", "scroll",
           "stroke", "circle", "ellipse"}  # (circle and ellipse with color= are overlay ink)


# Added to MiniSkydive's system prompt (which is otherwise its own, unchanged).
NOTE = """
On this Mac:
- `run_bash` is NOT available in either mode: never put it in next_action_plan and never escalate for it. Do the task through the GUI commands; `recall_history` still works.
- An action may come back as `not allowed: ...`: that app, window or control is off limits here. Do not retry it; take another route or tell the user with `say`.
- In Microsoft Edge only the InPrivate window is used (`open_app "Microsoft Edge"` brings it up, `open_url` opens there). Use cmd+t for a new tab; never cmd+n, which opens a window that is off limits.
"""
MASKED = ("- Screenshots show only the windows of the app in front; everything else is flat "
          "gray. A gray screen means the app in front is private or has no window: use "
          "`open_app` rather than clicking on gray.\n")


OWN = "Splash Skydive"  # the assistant's own app: its bar and settings are never the target


_FRONT_MEMO: list = [None]


def front_app() -> tuple[str, int]:
    """The app the user is working in: the one in front, or, when the assistant's own window
    is in front (its bar was typed into, its settings are open), the app right behind it.
    With its Settings window in front, "search for ..." was once typed into that window."""
    if _FRONT_MEMO[0] is not None:  # (within one State line: asked once, not six times)
        return _FRONT_MEMO[0]
    name, pid = guard.frontmost()
    if name != OWN:
        return name, pid
    for info in guard.onscreen_windows():
        b = info["kCGWindowBounds"]
        if info.get("kCGWindowLayer", 0) == 0 and b["Width"] > 200 and b["Height"] > 150 and \
                str(info.get("kCGWindowOwnerName", "")) not in (OWN, ""):
            return str(info["kCGWindowOwnerName"]), int(info["kCGWindowOwnerPID"])
    return name, pid


def keys_go_to_own() -> bool:
    """The keyboard is in the assistant's own bar (its text field has it after a launch and
    after typing a request there), although another app is "in front": keys sent now would
    land in the bar. Finder's cmd+t did, on each first request after a start."""
    import ApplicationServices as AX
    from AppKit import NSRunningApplication
    err, focused = AX.AXUIElementCopyAttributeValue(AX.AXUIElementCreateSystemWide(),
                                                    "AXFocusedApplication", None)
    if err != 0 or focused is None:
        return False
    err, pid = AX.AXUIElementGetPid(focused, None)
    app = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid) if err == 0 else None
    return app is not None and str(app.localizedName()) == OWN


def to_front() -> None:
    """Before keys are sent: the user's app has the keyboard, not the assistant's own window."""
    from AppKit import NSApplicationActivateIgnoringOtherApps, NSRunningApplication
    if guard.frontmost()[0] != OWN:
        # (the bar may still hold the keyboard while the user's app is in front: keys are
        # posted to that app's process, so nothing is waited for. Waiting here for the
        # keyboard to move, which it never did, cost 0.6 s on every key and every text.)
        return
    name, pid = front_app()
    if name == OWN:
        return
    app = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
    if app is not None:
        app.activateWithOptions_(NSApplicationActivateIgnoringOtherApps)
        for _ in range(20):
            time.sleep(0.03)
            if guard.frontmost()[0] != OWN and not keys_go_to_own():
                break


def press_keys(combo: str) -> None:
    """A key or shortcut, posted to the process of the user's app. Not as from the keyboard:
    the assistant's own bar can hold the keyboard (its panel stays key after a launch, and
    after a request typed into it) while the user's app is "in front", and Finder's cmd+t,
    posted the usual way, was lost to it on every first request."""
    import Quartz

    from cu import control
    to_front()
    mods, key = control.normalize_combo(combo, False)
    pid = front_app()[1]
    for down in (True, False):
        event = Quartz.CGEventCreateKeyboardEvent(None, control.KEYCODES[key], down)
        Quartz.CGEventSetFlags(event, control.flags_of(mods))
        Quartz.CGEventPostToPid(pid, event)
        time.sleep(0.03)


def type_keys(text: str) -> None:
    """Text for the user's app, posted to its process (no modifier flags: text typed with cmd
    still down became shortcuts). Into a text field it goes as characters, whatever the
    input method. Where no text field has the keyboard (Calculator, a canvas), the app reads
    keys, not characters: "12*34=" typed as characters came out as something else there, so
    each character that has a key goes as that key."""
    import ApplicationServices as AX
    import Quartz

    from cu import control
    from cu.axtree import _attr
    to_front()
    pid = front_app()[1]
    focus = _attr(AX.AXUIElementCreateApplication(pid), "AXFocusedUIElement")
    role = str(_attr(focus, "AXRole") or "") if focus is not None else ""
    as_keys = role not in TEXT_ROLES and role not in ("AXWebArea",) and not any(ord(ch) > 126 for ch in text)
    shifted = dict(zip('!@#$%^&*()_+{}|:"<>?~', "1234567890-=[]\\;',./`"))
    for ch in text:
        if ch == "\n":
            press_keys("enter")
            continue
        code, flags = 0, 0
        if as_keys:
            base = shifted.get(ch) or (ch.lower() if ch.isalpha() else ch)
            if ch == " ":
                base = "space"
            if base in control.KEYCODES:
                code = control.KEYCODES[base]
                if ch in shifted or ch.isupper():
                    flags = Quartz.kCGEventFlagMaskShift
        for down in (True, False):
            event = Quartz.CGEventCreateKeyboardEvent(None, code, down)
            Quartz.CGEventKeyboardSetUnicodeString(event, len(ch), ch)
            Quartz.CGEventSetFlags(event, flags)
            Quartz.CGEventPostToPid(pid, event)
        time.sleep(0.02 if as_keys else 0.008)


def menu_bar() -> list[str]:
    """The front app's menus, as its menu bar names them."""
    import ApplicationServices as AX

    from cu.axtree import _attr
    bar = _attr(AX.AXUIElementCreateApplication(front_app()[1]), "AXMenuBar")
    names = [str(_attr(item, "AXTitle") or "") for item in (_attr(bar, "AXChildren") or [])] if bar is not None else []
    return [n for n in names if n and n != "Apple"]


def menu_items(menu: str) -> list[str]:
    """The items of one of the front app's menus, as it names them."""
    import ApplicationServices as AX

    from cu.axtree import _attr
    bar = _attr(AX.AXUIElementCreateApplication(front_app()[1]), "AXMenuBar")
    for item in (_attr(bar, "AXChildren") or []) if bar is not None else []:
        if str(_attr(item, "AXTitle") or "") == menu:
            names = [str(_attr(entry, "AXTitle") or "")
                     for sub in (_attr(item, "AXChildren") or [])
                     for entry in (_attr(sub, "AXChildren") or [])]
            return [n for n in names if n]
    return []


def window_state() -> tuple[int, str, int]:
    """(the front app's windows on screen, its front window's title, that window's tabs):
    what a menu command or a shortcut visibly changes."""
    import ApplicationServices as AX

    from cu.axtree import _attr
    pid = front_app()[1]
    count = sum(1 for i in guard.onscreen_windows()
                if int(i.get("kCGWindowOwnerPID", 0)) == pid and i.get("kCGWindowLayer", 0) == 0
                and i["kCGWindowBounds"]["Width"] > 200 and i["kCGWindowBounds"]["Height"] > 150)
    window = _attr(AX.AXUIElementCreateApplication(pid), "AXFocusedWindow")
    title = str(_attr(window, "AXTitle") or "") if window is not None else ""
    return count, title, len(front_tabs())


def changed(before: tuple[int, str, int], what: str) -> str:
    """The command took effect: the front app's windows, title or tabs are not as before."""
    for _ in range(10):
        now = window_state()
        if now != before:
            parts = []
            if now[0] != before[0]:
                parts.append(f"windows {before[0]} -> {now[0]}")
            if now[1] != before[1]:
                parts.append(f"front window {before[1][:30]!r} -> {now[1][:30]!r}")
            if now[2] != before[2]:
                parts.append(f"tabs {before[2]} -> {now[2]}")
            return f"verified: {what} took effect (" + ", ".join(parts) + ")"
        time.sleep(0.08)
    return ""


def effect(label: str, before: tuple[int, str, int]) -> str:
    """What a menu command did, in one watch of the front app: its front window is now titled
    with the item (a folder from the Go menu), or its windows, title or tabs changed (Back,
    New Finder Window). One watch: waiting out the first before starting the second cost
    most of a second on every command of the second kind."""
    want = re.sub(r"\s+", " ", label).strip().lower()
    seen_change = 0
    for _ in range(12):
        now = window_state()
        if len(want) >= 2 and now[1].strip().lower() == want:
            return f"verified: {front_app()[0]}'s front window now shows {label.strip()!r}"
        if now != before:
            seen_change += 1
            if seen_change >= 2:  # (and it has held for a moment)
                return changed(before, "the menu command")
        time.sleep(0.08)
    return ""


def calculator_display() -> list[str]:
    """What Calculator shows: the sum and its result."""
    import ApplicationServices as AX

    from cu.axtree import _attr
    window = _attr(AX.AXUIElementCreateApplication(front_app()[1]), "AXFocusedWindow")
    queue, texts, seen = [window] if window is not None else [], [], 0
    while queue and seen < 60 and len(texts) < 2:  # (the display comes first in the window)
        element = queue.pop(0)
        seen += 1
        if _attr(element, "AXRole") in ("AXStaticText", "AXTextField") and _attr(element, "AXValue"):
            texts.append(str(_attr(element, "AXValue")).replace("\u200e", "").strip())
        queue.extend(_attr(element, "AXChildren") or [])
    return [t for t in texts if t]


def screen_patch(at=None):
    """The screen round a point (or the middle of the front window), as numbers: to see
    whether an action moved anything there. Round the point, since the "front window" was
    once a small popup of Edge's, which a scrolling page behind it left unmoved."""
    import numpy as np
    import Quartz
    if at is not None:
        from cu.desktop import screen_points
        width, height = screen_points()
        w, h = min(700.0, width * 0.5), min(420.0, height * 0.45)
        x = min(max(at[0] - w / 2, 0.0), width - w)
        y = min(max(at[1] - h / 2, 30.0), height - h)
        rect = Quartz.CGRectMake(x, y, w, h)
    else:
        win = next((i["kCGWindowBounds"] for i in guard.onscreen_windows()
                    if i.get("kCGWindowLayer", 0) == 0 and i["kCGWindowBounds"]["Width"] > 200
                    and i["kCGWindowBounds"]["Height"] > 150
                    and str(i.get("kCGWindowOwnerName", "")) != OWN), None)
        if win is None:
            return None
        rect = Quartz.CGRectMake(win["X"] + win["Width"] * 0.03, win["Y"] + win["Height"] * 0.15,
                                 win["Width"] * 0.94, win["Height"] * 0.8)
    return rect, _gray(rect)


def _gray(rect):
    """That part of the screen as rows of brightness (None if it cannot be read)."""
    import numpy as np
    import Quartz
    image = Quartz.CGWindowListCreateImage(rect, Quartz.kCGWindowListOptionOnScreenOnly, 0,
                                           Quartz.kCGWindowImageNominalResolution)
    if image is None:
        return None
    height, stride = Quartz.CGImageGetHeight(image), Quartz.CGImageGetBytesPerRow(image)
    data = np.frombuffer(bytes(Quartz.CGDataProviderCopyData(Quartz.CGImageGetDataProvider(image))), dtype=np.uint8)
    if height <= 0 or data.size < height * stride:
        return None
    return data[:height * stride].reshape(height, stride)[:, 1::4].astype(np.float32)  # (one channel)


def patch_moved(before) -> bool:
    """Has what is there shifted up or down, once it has come to rest? A shift, not any
    change: something that lights up or pops open under the pointer (Wikipedia shows a
    preview of the link it lies on) changes the picture without the page having moved, and
    at a page's end Safari bounces and comes back."""
    import numpy as np
    rect, was = before
    if was is None:
        return False

    def same(a, b) -> bool:
        return a is not None and b is not None and a.shape == b.shape and float((np.abs(a - b) > 24).mean()) <= 0.01
    time.sleep(0.12)
    last = _gray(rect)
    for _ in range(9):  # until two looks in a row agree (about a second at most)
        time.sleep(0.11)
        now = _gray(rect)
        still = same(last, now)
        last = now
        if still:
            break
    if last is None or last.shape != was.shape:
        return last is not None
    if same(was, last):
        return False
    # In strips from left to right (a page scrolls between a sidebar and a panel that stay
    # put: over the full width the still parts hid the shift, in Edge), the rows of each
    # strip as one number each: at what shift do "before" and "after" agree best?
    rows, cols = was.shape
    strips = max(1, min(8, cols // 60))
    for k in range(strips):
        left, right = k * cols // strips, (k + 1) * cols // strips
        a, b = was[:, left:right].mean(axis=1), last[:, left:right].mean(axis=1)
        a, b = a - a.mean(), b - b.mean()
        flat = float(np.mean((a - b) ** 2))
        if flat < 4.0:  # (this strip did not change)
            continue
        for shift in range(-(rows // 2), rows // 2 + 1, 2):
            if abs(shift) < 6:
                continue
            err = float(np.mean((a[shift:] - b[:rows - shift]) ** 2)) if shift > 0 else float(
                np.mean((a[:rows + shift] - b[-shift:]) ** 2))
            if err < flat * 0.45:  # (far better than no shift at all)
                return True
    # no shift explains it: a whole new screenful (a long scroll), or only something lit up?
    return float((np.abs(was - last) > 24).mean()) > 0.35


def edge_icons(limit_s: float = 0.12) -> list[tuple[str, tuple[float, float]]]:
    """The small buttons down the left edge of the front window, top to bottom, as the app
    names them: [(name, (x, y))]. An icon rail (Slack's workspaces, an editor's activity bar)
    is counted here, not by eye: "the third one at the top left" was clicked as the fourth,
    and reported as the third."""
    import ApplicationServices as AX

    from cu.axtree import _attr, _frame
    name, pid = front_app()
    kept = _ICONS.get(pid)
    if kept and time.monotonic() - kept[0] < 4.0:
        return kept[1]  # (asked a moment ago: the walk is a tenth of a second on every turn otherwise)
    icons = _edge_icons(name, pid, limit_s)
    _ICONS[pid] = (time.monotonic(), icons)
    return icons


_ICONS: dict = {}


def _edge_icons(name: str, pid: int, limit_s: float) -> list[tuple[str, tuple[float, float]]]:
    import ApplicationServices as AX

    from cu.axtree import _attr, _frame
    app = AX.AXUIElementCreateApplication(pid)
    if pid not in _WEB_AX:
        _WEB_AX.add(pid)  # (Electron apps list their elements only once asked)
        AX.AXUIElementSetAttributeValue(app, "AXManualAccessibility", True)
    window = _attr(app, "AXFocusedWindow")
    frame = _frame(window) if window is not None else None
    if not frame:
        return []
    found, queue, seen, end = {}, [(window, 0)], 0, time.monotonic() + limit_s
    while queue and seen < 2500 and time.monotonic() < end:
        element, depth = queue.pop(0)
        seen += 1
        role = _attr(element, "AXRole")
        if role in ("AXButton", "AXRadioButton", "AXLink", "AXTab", "AXCheckBox", "AXMenuButton"):
            box = _frame(element)
            if box and 16 <= box[2] <= 72 and 16 <= box[3] <= 72 and box[0] - frame[0] < 72 and box[1] - frame[1] > 30:
                label = str(_attr(element, "AXTitle") or _attr(element, "AXDescription") or "").strip()
                label = re.sub(r"\s*\([^)]*\)\s*", " ", label).strip()[:28]  # (without its shortcut)
                found[(round(box[1]), round(box[0]))] = (label or "unnamed", (box[0] + box[2] / 2, box[1] + box[3] / 2))
        if depth < 30 and role != "AXWebArea" or (role == "AXWebArea" and name not in _browser_names()):
            queue.extend((child, depth + 1) for child in (_attr(element, "AXChildren") or []))
    icons = [found[key] for key in sorted(found)]
    # one column only: those that share the commonest x
    if len(icons) >= 3:
        xs = [round(place[0] / 6) for _, place in icons]
        common = max(set(xs), key=xs.count)
        icons = [icon for icon, x in zip(icons, xs) if abs(x - common) <= 1]
    return icons if len(icons) >= 3 else []


def _browser_names():
    from cu.desktop import browsers
    return browsers()


def press_element(ref, x: float, y: float, role: str = "") -> str:
    """Press an element the way the system does it for the app (AXPress), and only if it
    does not take that, with the mouse at its middle. A search result's link in Edge, clicked
    with the mouse at exactly its middle, did not open: three times in the user's session
    and twice when tried on purpose (with and without moving the pointer there first);
    pressed this way it opened at once."""
    import ApplicationServices as AX

    from cu import control
    if ref is not None and role not in ("AXTextField", "AXTextArea", "AXSearchField", "AXComboBox"):
        try:
            if AX.AXUIElementPerformAction(ref, "AXPress") == 0:
                return "pressed"
        except Exception:
            pass
    control.click(x, y)
    return "clicked"


def pressable_at(x: float, y: float):
    """The link or button at a point of the screen (the element there, or one that holds it)."""
    import ApplicationServices as AX

    from cu.axtree import _attr
    err, element = AX.AXUIElementCopyElementAtPosition(AX.AXUIElementCreateSystemWide(), float(x), float(y), None)
    for _ in range(5):
        if err != 0 or element is None:
            return None
        if _attr(element, "AXRole") in ("AXLink", "AXButton", "AXMenuButton", "AXPopUpButton", "AXCheckBox", "AXRadioButton", "AXTab"):
            return element
        element = _attr(element, "AXParent")
    return None


FOLDERS = {"Downloads": "下载|downloads", "Documents": "文稿|文档|documents", "Desktop": "桌面|desktop",
           "Applications": "应用程序|applications", "Recents": "最近|recents"}


def already_true(goal: str) -> bool:
    """Is what the request asks for already so, as far as the system can tell? An app named
    in it is in front and, if a Finder folder is named, the front Finder window shows it.
    Only these: anything else is still the verifier's to judge."""
    from skydive_agent.actions.executor import APP_ALIASES
    said = goal.lower()
    name = front_app()[0]
    names = {name.lower()} | {k.lower() for k, v in APP_ALIASES.items() if v.lower() == name.lower()}
    if not any(n and n in said for n in names):
        return False
    folders = [folder for folder, words in FOLDERS.items() if re.search(words, said)]
    if name == "Finder" and folders:
        return window_state()[1] == folders[0] and len(folders) == 1
    # an app alone ("打开 Safari"), and nothing else asked for
    rest = said
    for n in sorted(names, key=len, reverse=True):
        rest = rest.replace(n, "")
    return not re.search(r"[，,、]|然后|并|再|and|then", rest.strip("。.!！ "))


_PAGE_AT: list = [None, 0.0]
PAGE: list = []  # the page's elements as last listed for the model: (kind, label, where, ref, center)


def page_elements(limit: int = 44) -> list[tuple[str, str, str, object, tuple[float, float]]]:
    """What can be clicked or typed into on the web page in front, as the browser itself
    knows it (its Accessibility tree, built from the page's own code): each link with the
    address it leads to, each button and field by its name, top to bottom, in view. The model
    reads the page from this as well as from the picture, and names an element by its number:
    "the GitHub link" is the link whose address is github.com, not a guess at where its
    words are on the screenshot."""
    import ApplicationServices as AX

    from cu.axtree import _attr, _frame
    from cu.desktop import browsers, screen_points
    from cu.elements import Table
    name, pid = front_app()
    if name not in browsers():
        return []
    app = AX.AXUIElementCreateApplication(pid)
    if pid not in _WEB_AX:
        _WEB_AX.add(pid)
        AX.AXUIElementSetAttributeValue(app, "AXEnhancedUserInterface", True)
        AX.AXUIElementSetAttributeValue(app, "AXManualAccessibility", True)
    width, height = screen_points()
    # where the page itself begins (below the browser's own tabs and toolbar)
    window, top, end = _attr(app, "AXFocusedWindow"), 0.0, time.monotonic() + 0.1
    queue = [(window, 0)] if window is not None else []
    while queue and time.monotonic() < end:
        element, depth = queue.pop(0)
        if _attr(element, "AXRole") == "AXWebArea":
            box = _frame(element)
            if box:
                top = box[1]
            break
        if depth < 40:
            queue.extend((child, depth + 1) for child in (_attr(element, "AXChildren") or []))
    kinds = {"AXLink": "link", "AXButton": "button", "AXPopUpButton": "menu", "AXMenuButton": "menu",
             "AXCheckBox": "checkbox", "AXRadioButton": "option", "AXTab": "tab", "AXTextField": "field",
             "AXTextArea": "field", "AXSearchField": "field", "AXComboBox": "field"}
    out, seen, hosts = [], set(), []
    for e in Table(width, height, limit=600, budget=10 ** 7).read(pid):
        kind = kinds.get(e.role)
        if kind is None or e.in_menu or not e.enabled or e.frame[1] < top - 2 or e.frame[1] > height - 4:
            continue
        label = re.sub(r"\s+", " ", e.label or e.value or "").strip()
        where = ""
        if kind == "link":
            url = str(_attr(e.ref, "AXURL") or "")
            m = re.match(r"https?://(?:www\.)?([^/]+)(/[^?#]{0,18})?", url)
            where = (m.group(1) + (m.group(2) or "")).rstrip("/") if m else ""
        if not label and not where:
            continue
        hosts.append(where.split("/")[0] if where else "")
        key = (kind, label[:40], where)
        if key in seen:
            continue
        seen.add(key)
        if kind == "field":
            continue  # (fields are in the State line's own list, with `type_in`)
        out.append((kind, label[:40], where, e.ref, e.center))
        if len(out) >= limit:
            break
    # A link within the site the page is on (most of them, as a rule) is listed by its name
    # alone: its address says nothing the name does not, and a third more links fit in the same
    # room ("Talk", the 35th link of a Wikipedia article, had fallen off a list of 30, and
    # "Click Talk" was then answered "我在听，请说。").
    named = [h for h in hosts if h]
    home = max(set(named), key=named.count) if named else ""
    if home and named.count(home) >= 3:
        out = [(kind, label, "" if (where.split("/")[0] == home and label) else where, ref, center)
               for kind, label, where, ref, center in out]
    return out


def page_lines() -> str:
    """The list for the model, and kept as numbered for `click_el N`."""
    key = (front_app()[1], window_state()[1])
    if _PAGE_AT[0] == key and time.monotonic() - _PAGE_AT[1] < 1.2:
        elements = list(PAGE)  # (the same page a moment ago: 0.3 s is not spent twice on one request)
    else:
        try:
            elements = page_elements()
        except Exception:
            elements = []
        _PAGE_AT[:] = [key, time.monotonic()]
    PAGE[:] = elements
    if not elements:
        return ""
    lines = [f"{i} {kind} {label!r}" + (f" -> {where}" if where else "")
             for i, (kind, label, where, _, _) in enumerate(elements, 1)]
    # (kept short: every line is read again on every turn, about a millisecond a token)
    return "\nPage elements in view (`click_el N`; `->` is a link's address):\n" + "\n".join(lines)


AT_EDGE_DIFF = [0.0]


def at_edge(top: bool) -> str:
    """After a key for a page's top or bottom: is it there? Asked of the screen itself: one
    more press of the key changes nothing. (The verifier, shown a short page
    that looked the same, once sent the request round again: 11 s.)"""
    import numpy as np
    import Quartz

    from cu import control
    win = next((i["kCGWindowBounds"] for i in guard.onscreen_windows()
                if i.get("kCGWindowLayer", 0) == 0 and i["kCGWindowBounds"]["Width"] > 200
                and i["kCGWindowBounds"]["Height"] > 150
                and str(i.get("kCGWindowOwnerName", "")) != OWN), None)
    if win is None:
        return ""
    rect = Quartz.CGRectMake(win["X"] + win["Width"] * 0.2, win["Y"] + win["Height"] * 0.3,
                             win["Width"] * 0.6, win["Height"] * 0.5)

    def shot():
        image = Quartz.CGWindowListCreateImage(rect, Quartz.kCGWindowListOptionOnScreenOnly, 0, 0)
        data = Quartz.CGDataProviderCopyData(Quartz.CGImageGetDataProvider(image))
        return np.frombuffer(bytes(data), dtype=np.uint8).astype(np.int16)
    def settled():  # the jump is animated: wait until the screen has stopped moving
        time.sleep(0.25)
        last = shot()
        for _ in range(10):
            time.sleep(0.15)
            again = shot()
            still = last.shape == again.shape and float(np.abs(again - last).mean()) < 0.4
            last = again
            if still:
                break
        return last
    before = settled()
    for _ in range(2):
        # The key again, not the wheel (the wheel needs the pointer over the page, and a
        # pointer moved there set off the page's own hover effects). If the screen still
        # moved, the first press had not arrived there (seen once): asked once more.
        press_keys("cmd+up" if top else "cmd+down")
        after = settled()
        AT_EDGE_DIFF[0] = float(np.abs(after - before).mean()) if before.shape == after.shape else -1.0
        if before.shape == after.shape and AT_EDGE_DIFF[0] < 0.4:
            return f"verified: the page is at its {'top' if top else 'bottom'}"
        before = after
    return ""


def front_tabs():
    """The tab buttons of the front window, left to right: [(element, title, current)]."""
    import ApplicationServices as AX

    from cu.axtree import _attr
    _, pid = front_app()
    window = _attr(AX.AXUIElementCreateApplication(pid), "AXFocusedWindow")
    from cu.axtree import _frame
    tabs, queue, seen, places = [], [(window, 0)] if window is not None else [], 0, set()
    while queue and seen < 1500:
        element, depth = queue.pop(0)
        seen += 1
        role = _attr(element, "AXRole")
        if role == "AXRadioButton" and _attr(element, "AXSubrole") == "AXTabButton":
            place = tuple(round(v) for v in (_frame(element) or (len(tabs), 0, 0, 0)))
            if place not in places:  # Edge lists each tab three times
                places.add(place)
                title = re.sub(r" - (Sleeping|Memory usage).*$", "", str(
                    _attr(element, "AXTitle") or _attr(element, "AXDescription") or ""))
                tabs.append((element, title, bool(_attr(element, "AXValue")), place))
        elif role != "AXWebArea" and depth < 9:
            queue.extend((c, depth + 1) for c in _attr(element, "AXChildren") or [])
    return sorted(tabs, key=lambda t: (t[3][1] // 30, t[3][0]))  # left to right


def tab_command(verb: str, n: int) -> str | None:
    """select_tab N / close_tab N on the front window, through Accessibility: the tab is
    chosen by its place in the State line, not by a click on a small target (closing a tab
    by pixels took Kimi a dozen clicks in Finder, and sometimes the wrong tab). Closing a
    tab that is not the current one returns to the current one. Returns an error or None."""
    import ApplicationServices as AX

    from cu import control
    tabs = front_tabs()
    for _ in range(3):  # Accessibility now and then answers nothing for a moment: ask again
        if 1 <= n <= len(tabs):
            break
        time.sleep(0.2)
        to_front()
        tabs = front_tabs()
    if not 1 <= n <= len(tabs):
        return f"there is no tab {n}: the front window has {len(tabs)} tab(s)"
    current = next((i for i, t in enumerate(tabs, 1) if t[2]), n)
    if verb == "select_tab" or n != current:
        AX.AXUIElementPerformAction(tabs[n - 1][0], "AXPress")
        time.sleep(0.25)
    if verb == "close_tab":
        press_keys("cmd+w")
        time.sleep(0.3)
        back = current if current < n else current - 1
        tabs = front_tabs()
        if n != current and 1 <= back <= len(tabs):
            AX.AXUIElementPerformAction(tabs[back - 1][0], "AXPress")
            time.sleep(0.15)
    return None


LAST_CLICK = [""]  # the role of what click_text last clicked


def click_text(label: str) -> str | None:
    """Click what shows `label` in the app in front, found in its Accessibility tree: exact
    where a coordinate from the local model is not (15 of 24 on a web page, 22 of 24 in
    Finder, with normalized coordinates; far worse with pixels). Returns an error or None."""
    import difflib

    from cu import control
    from cu.desktop import screen_points
    from cu.elements import Table

    def norm(text):
        return re.sub(r"\s+", " ", text or "").strip().lower()
    want = norm(label)
    if not want:
        return "click_text needs the text shown on the target"
    width, height = screen_points()
    for attempt in range(4):  # a menu just opened by the line before takes a moment to list its items
        table = Table(width, height, limit=800, budget=10 ** 7)
        found = [e for e in table.read(front_app()[1]) if e.enabled and (e.label or e.value)
                 and e.frame[2] > 1 and e.frame[3] > 1
                 and -4 <= e.frame[0] < width and -4 <= e.frame[1] < height]
        names = [(e, norm(e.label)) for e in found]
        match = [e for e, n in names if n == want] or [e for e, n in names if n.startswith(want)] \
            or [e for e, n in names if want in n] or [e for e in found if norm(e.value) == want]
        if match:
            break
        time.sleep(0.2)
    if not match:
        near = difflib.get_close_matches(want, sorted({n for _, n in names if n}), n=6, cutoff=0.5)
        return f"nothing in front shows {label!r}" + (
            f"; closest labels: {', '.join(repr(n) for n in near)}" if near else
            "; click it by its position instead (the two numbers read off the screenshot)")
    # An open menu first; then what can be clicked before what merely shows the words (a
    # search result's title, clicked twice in the user's session, was matched first as plain
    # text higher up the page, in a summary box: nothing opened).
    pressable = ("AXLink", "AXButton", "AXMenuItem", "AXMenuBarItem", "AXRadioButton", "AXCheckBox", "AXTab",
                 "AXPopUpButton", "AXMenuButton", "AXCell", "AXRow", "AXHeading")
    match.sort(key=lambda e: (not e.in_menu, e.role not in pressable, e.frame[1], e.frame[0]))
    x, y = match[0].center
    LAST_CLICK[0] = match[0].role
    if match[0].in_menu or match[0].role in ("AXMenuBarItem", "AXMenuItem"):
        control.click(x, y)  # (menus track the mouse)
    else:
        press_element(match[0].ref, x, y, match[0].role)
    return None


TEXT_ROLES = ("AXTextField", "AXTextArea", "AXComboBox", "AXSearchField")


def type_target() -> str | None:
    """Before `type`: is the keyboard in a place that takes text? A click meant for a search
    box that landed beside it (on Google's logo, in the user's session) left the page itself
    focused, the text went nowhere, and the task was reported done. If the page has exactly
    one text field, it is focused here; otherwise the model is told where the fields are.
    Only web pages are checked: other apps (Calculator, canvases) take keys with no field.
    Returns an error, or None to go ahead."""
    import ApplicationServices as AX

    from cu import control
    from cu.axtree import _attr
    from cu.desktop import screen_points
    from cu.elements import Table
    name, pid = front_app()
    focus = _attr(AX.AXUIElementCreateApplication(pid), "AXFocusedUIElement")
    role = str(_attr(focus, "AXRole") or "") if focus is not None else ""
    if role in TEXT_ROLES or role not in ("AXWebArea", "AXLink", "AXButton", "AXImage",
                                           "AXStaticText", "AXGroup", "AXScrollArea"):
        return None
    inside, element = False, focus  # is the focus inside a web page at all?
    for _ in range(25):
        if element is None:
            break
        if _attr(element, "AXRole") == "AXWebArea":
            inside = True
            break
        element = _attr(element, "AXParent")
    if not inside:
        return None
    width, height = screen_points()
    fields = [e for e in Table(width, height, limit=800, budget=10 ** 7).read(pid)
              if e.role in TEXT_ROLES and e.enabled and e.frame[2] > 20 and e.frame[3] > 8
              and 0 <= e.frame[0] < width and 60 <= e.frame[1] < height
              and not re.search(r"address|地址|url|search bar", e.label or "", re.I)]  # (the page's own)
    if len(fields) == 1:
        control.click(*fields[0].center)
        time.sleep(0.15)
        return None
    where = "; ".join(f"{e.label or e.value or 'unnamed'!r} at {round(e.center[0] / width * 1000)} "
                      f"{round(e.center[1] / height * 1000)}" for e in fields[:6])
    return ("no text field has the keyboard (the last click did not land in one), so nothing "
            "was typed. " + (f"Text fields on this page: {where}. Click one (click_text with "
                             "its name, or click X Y), then type." if fields else
                             "Click the field first, then type."))


_WEB_AX: set[int] = set()
_TAB_TRAIL: dict[str, list[str]] = {}  # per app: the tabs that were current, in order


def front_fields(limit_s: float = 0.12):
    """The text fields of the front window, the page's own first (top to bottom), then the
    app's (an address bar): [(element, name, focused, (x, y))]. A bounded walk (0.12 s):
    fields sit near the top of the tree, and a long article is not read to its end."""
    import ApplicationServices as AX

    from cu.axtree import _attr, _frame
    from cu.desktop import screen_points
    from cu.desktop import browsers
    name, pid = front_app()
    app = AX.AXUIElementCreateApplication(pid)
    if pid not in _WEB_AX and name in browsers():
        # Browsers show a page's elements only once asked (Chromium). Only browsers are
        # asked: in Finder the same switch emptied the tab list for a second or so, the
        # first time after a start ("there is no tab 1: the front window has 0 tabs").
        _WEB_AX.add(pid)
        AX.AXUIElementSetAttributeValue(app, "AXEnhancedUserInterface", True)
        AX.AXUIElementSetAttributeValue(app, "AXManualAccessibility", True)
    window, focus = _attr(app, "AXFocusedWindow"), _attr(app, "AXFocusedUIElement")
    width, height = screen_points()
    found, queue, end = [], [(window, 0, False)] if window is not None else [], time.monotonic() + limit_s
    while queue and len(found) < 8 and time.monotonic() < end:
        element, depth, web = queue.pop(0)
        role = _attr(element, "AXRole")
        if role in TEXT_ROLES:
            box = _frame(element)
            if box and box[2] > 20 and box[3] > 8 and 0 <= box[0] < width and 0 <= box[1] < height:
                name = str(_attr(element, "AXTitle") or _attr(element, "AXDescription")
                           or _attr(element, "AXPlaceholderValue") or "")[:40]
                place = (round(box[0] + box[2] / 2), round(box[1] + box[3] / 2))
                if all(f[3] != place for f in found):  # (Edge lists its own fields twice)
                    found.append((element, name or "unnamed", element == focus, place, web))
            continue
        if depth < 45:
            inside = web or role == "AXWebArea"
            queue.extend((c, depth + 1, inside) for c in _attr(element, "AXChildren") or [])
    found.sort(key=lambda f: (not f[4], f[3][1], f[3][0]))
    return [f[:4] for f in found]


def type_in(n: int, text: str, enter: bool = False) -> str | None:
    """type_in N "text": click text field N of the State line, then type. The local model
    aims a click at a search box badly (Google's: it hit the logo, twice), and a missed
    click leaves the text nowhere; the field's own place is known exactly."""
    from cu import control
    fields = front_fields(0.3)
    if not 1 <= n <= len(fields):
        return f"there is no text field {n}: " + (
            "; ".join(f"{i} {f[1]!r}" for i, f in enumerate(fields, 1)) or "none is in view")
    control.click(*fields[n - 1][3])
    time.sleep(0.15)
    press_keys("cmd+a")  # what the field held is replaced
    type_keys(text)
    if enter:  # `type_in N "text" enter`: a search in one command
        time.sleep(0.1)
        press_keys("enter")
    return None


KINDS = {"AXButton": "button", "AXLink": "link", "AXStaticText": "text", "AXImage": "image",
         "AXTextField": "text field", "AXTextArea": "text field", "AXComboBox": "text field",
         "AXSearchField": "text field", "AXMenuItem": "menu item", "AXMenuBarItem": "menu",
         "AXCheckBox": "checkbox", "AXRadioButton": "tab or option", "AXPopUpButton": "pop-up",
         "AXRow": "row", "AXCell": "cell", "AXHeading": "heading"}


def landing(cmd, frame) -> str:
    """What a click at the command's point lands on, read before it is made: the model aimed
    at Google Translate's copy button three times, hit the translation's text each time,
    and nothing told it so."""
    x, y = coords_to_logical(cmd.args["x"], cmd.args["y"], frame=frame, coord_space=COORDS[0])
    hit = guard.element_at(x, y)
    if not hit:
        return ""
    name = (hit.get("title") or hit.get("description") or hit.get("value") or "").strip()
    kind = KINDS.get(hit.get("role", ""))
    if kind is None:
        return "landed on an empty part of the " + ("page" if hit.get("role") in ("AXWebArea", "AXGroup") else "window")
    return f"landed on {kind} {name[:50]!r}" if name else f"landed on an unnamed {kind}"


COORDS = ["normalized"]  # the coordinate space in use (set with the runtime)


BLANK = re.compile(r"^(new tab|new inprivate tab|新标签页|新选项卡|新分頁|about:blank|start page|起始页|untitled)$", re.I)


def navigate_blank(url: str) -> bool:
    """If a browser's blank tab is in front, load `url` in it (address bar, Return) and say so."""
    from cu import control
    from cu.desktop import browsers
    name, _ = front_app()
    if name not in browsers():
        return False
    current = next((t for t in front_tabs() if t[2]), None)
    if current is None or not BLANK.match(current[1].strip()):
        return False
    url = url.strip().strip("\"'")
    if "://" not in url:
        url = "https://" + url
    to_front()
    press_keys("cmd+l")
    time.sleep(0.12)
    type_keys(url)
    time.sleep(0.05)
    press_keys("enter")
    return True


def shown(label: str) -> str:
    """After a click on a name: the front window is now titled with it (a folder chosen from
    Finder's Go menu, a document, a section), which the system can say for itself."""
    import ApplicationServices as AX

    from cu.axtree import _attr
    want = re.sub(r"\s+", " ", label).strip().lower()
    if len(want) < 2:
        return ""
    for _ in range(8):
        for info in guard.onscreen_windows():
            b = info["kCGWindowBounds"]
            name = str(info.get("kCGWindowOwnerName", ""))
            if info.get("kCGWindowLayer", 0) == 0 and b["Width"] > 200 and b["Height"] > 150 and name != OWN:
                window = _attr(AX.AXUIElementCreateApplication(int(info["kCGWindowOwnerPID"])), "AXFocusedWindow")
                title = str(_attr(window, "AXTitle") or "").strip().lower() if window is not None else ""
                if title == want:
                    return f"verified: {name}'s front window now shows {label.strip()!r}"
                break
        time.sleep(0.1)
    return ""


def searched(text: str) -> str:
    """After `type_in ... enter`: the front window's title or address now carries the words
    (a search's results page does, within a second or two)."""
    import urllib.parse

    import ApplicationServices as AX

    from cu.axtree import _attr
    words = text.strip().lower()
    if len(words) < 2:
        return ""
    forms = {words, urllib.parse.quote(words).lower(), urllib.parse.quote_plus(words).lower()}
    for _ in range(25):
        for info in guard.onscreen_windows():
            b = info["kCGWindowBounds"]
            name = str(info.get("kCGWindowOwnerName", ""))
            if info.get("kCGWindowLayer", 0) == 0 and b["Width"] > 200 and b["Height"] > 150 and name != OWN:
                window = _attr(AX.AXUIElementCreateApplication(int(info["kCGWindowOwnerPID"])), "AXFocusedWindow")
                title = str(_attr(window, "AXTitle") or "").lower() if window is not None else ""
                if any(f in title for f in forms):
                    return f"verified: {name} now shows {text.strip()!r} in the page's title"
                break
        time.sleep(0.1)
    return ""


def proven(cmd) -> str:
    """Whether an open or a scroll took effect, asked of the system (not of a screenshot):
    the app named is in front; the browser's address shows the site."""
    import ApplicationServices as AX
    from AppKit import NSWorkspace

    from cu.axtree import _attr
    from skydive_agent.actions.executor import resolve_app_name

    def front():  # (off the main thread: asked of the window server, which is always current)
        for info in guard.onscreen_windows():
            b = info["kCGWindowBounds"]
            name = str(info.get("kCGWindowOwnerName", ""))
            if info.get("kCGWindowLayer", 0) == 0 and b["Width"] > 200 and b["Height"] > 150 and name != OWN:
                return name, int(info["kCGWindowOwnerPID"])
        return "", 0
    if cmd.verb == "scroll":
        return "verified: scrolled"
    if cmd.verb == "open_app":
        want = resolve_app_name(str(cmd.args.get("text", ""))).lower()
        for _ in range(12):
            name = front()[0]
            if name and (name.lower() == want or want in name.lower() or name.lower() in want):
                return f"verified: {name} is in front"
            time.sleep(0.1)
        return ""
    host = re.sub(r"^[a-z]+://", "", str(cmd.args.get("text", "")).strip().strip("\"'")).split("/")[0]
    host = host.removeprefix("www.").lower()
    if not host:
        return ""
    for _ in range(25):  # open_url: the front window's address field names the site
        name, pid = front()
        if pid:
            window = _attr(AX.AXUIElementCreateApplication(pid), "AXFocusedWindow")
            queue, seen = [(window, 0)] if window is not None else [], 0
            while queue and seen < 250:
                element, depth = queue.pop(0)
                seen += 1
                role = _attr(element, "AXRole")
                if role in TEXT_ROLES:
                    if host in str(_attr(element, "AXValue") or "").lower():
                        return f"verified: {name} shows {host}"
                    continue
                if role != "AXWebArea" and depth < 12:
                    queue.extend((c, depth + 1) for c in _attr(element, "AXChildren") or [])
        time.sleep(0.1)
    return ""


def state_line() -> str:
    try:
        return _state_line()
    finally:
        _FRONT_MEMO[0] = None


def _state_line() -> str:
    """The front app, its front window's tabs (numbered as select_tab and close_tab take
    them), its window count and the other open apps."""
    from cu.desktop import app_state
    try:
        # The line is written for every turn of the model, on its way to the model: it was
        # 0.33-0.41 s (the front app asked six times, and a 0.12 s second look for tabs that
        # was needed only before Finder stopped being asked for page elements).
        _FRONT_MEMO[0] = None
        _FRONT_MEMO[0] = front_app()
        name = _FRONT_MEMO[0][0]
        rest = re.sub(r"\. (Tabs of the front .*? window, left to right: .*?\)|The front .*? "
                      r"window has one tab)(?=\. |$)", "", app_state(), flags=re.S)
        tabs = front_tabs()
        listed = ""
        if len(tabs) > 1:
            shown = "; ".join(f"{i} {t[1][:40]!r}" + (" (current)" if t[2] else "")
                              for i, t in enumerate(tabs, 1))
            listed = (f" Its front window has {len(tabs)} tabs, left to right: {shown}. "
                      "To switch to or close a tab: `select_tab N` / `close_tab N`.")
            # Which tab the user was on before this one: "the previous tab" (上一个) was taken
            # for the current one by both models, so it is worked out here and said.
            current = next((t[1] for t in tabs if t[2]), "")
            trail = _TAB_TRAIL.setdefault(name, [])
            if current and (not trail or trail[-1] != current):
                trail.append(current)
                del trail[:-8]
            titles = [t[1] for t in tabs]
            before = next((t for t in reversed(trail[:-1]) if t != current and t in titles), None)
            if before is not None:
                listed += (f" Before the current tab the user was on tab {titles.index(before) + 1} "
                           f"{before[:40]!r}: that is \"the previous tab/page\" (上一个).")
        if len(tabs) <= 1:
            # One tab (no tab bar): the window's title is what was "current", so that a tab
            # opened next has a "previous" (Finder's Documents, before a new tab, was not
            # remembered, and closing it had to be checked by the verifier).
            import ApplicationServices as AX

            from cu.axtree import _attr
            window = _attr(AX.AXUIElementCreateApplication(front_app()[1]), "AXFocusedWindow")
            title = re.sub(r" - (Sleeping|Memory usage).*$", "", str(_attr(window, "AXTitle") or "")) \
                if window is not None else ""
            trail = _TAB_TRAIL.setdefault(name, [])
            if title and (not trail or trail[-1] != title):
                trail.append(title)
                del trail[:-8]
        fields = front_fields()
        typed = ""
        if fields:
            from cu.desktop import browsers as _browsers
            bar = name in _browsers()
            typed = (" Text fields: " + "; ".join(
                f"{i} {f[1]!r}" + (" (has the keyboard)" if f[2] else "")
                # ("search for ACE", meant for the site on screen, went into Safari's address bar)
                + (" (the browser's address bar, not the page's search box)" if bar and len(f) > 4 and not f[4] else "")
                for i, f in enumerate(fields, 1)) + ". To write into one: `type_in N \"text\"`.")
        menus = ""
        from cu.desktop import browsers
        if name not in browsers():
            # A native app's menus, as it names them: the model now and then wrote them in the
            # language of the request (`menu "前往" "下载"`, `click_text "后退"`), which cost a
            # failed step and a second try.
            names = menu_bar()
            if names:
                menus = (" Its menus (for `menu \"Menu\" \"Item\"`, names exactly as written): "
                         + ", ".join(names[1:] or names) + ".")
        rail = ""
        if name not in browsers():
            try:
                icons = edge_icons()
            except Exception:
                icons = []
            if icons:
                rail = (" Icons down the window's left edge, top to bottom: " + "; ".join(
                    f"{i} {label!r}" for i, (label, _) in enumerate(icons[:14], 1))
                    + ". To click one: `click_icon N` (count here, not on the screenshot).")
        line = f"State: {name} is in front.{listed}{typed}{menus}{rail}{rest.lstrip('.')}".rstrip() + \
            ("" if rest.endswith(".") or not rest else ".")
        return line + (page_lines() if name in browsers() else "")
    except Exception:
        return ""


def with_state():
    """Every runtime (the app makes one per session) gets RULES in its prompt and the State
    line on each turn. Patched on the classes, since the sessions build their own."""
    from skydive_agent.context.memory import SharedKVCacheMemory32K
    if getattr(SkyDiveRuntime, "_splash", False):
        return
    def suffix():  # (which app is in front is only current on the main thread)
        return state_line() if threading.current_thread() is threading.main_thread() else ""
    SharedKVCacheMemory32K.turn_suffix = staticmethod(suffix)

    # The local model sometimes writes `say "..." and done "..."` on one line, which the
    # parser takes as one long reply (shown, and spoken): split it back into two commands.
    from skydive_agent.actions.parser import LineActionParser
    from skydive_agent.types import ActionCommand

    def split(commands):
        out = []
        for cmd in commands:
            text = str(cmd.args.get("text", "")) if cmd.verb == "say" else ""
            both = re.match(r'(.*?)"\s*(?:and|then|,|;)?\s*done\b\s*"?(.*)$', text, re.S)
            if both:
                said = both.group(1).strip().strip('"“”').strip()
                out.append(ActionCommand(verb="say", args={"text": said}, raw=f'say "{said}"'))
                out.append(ActionCommand(verb="done", args={"text": both.group(2)},
                                         raw=f'done "{both.group(2)}"'))
            else:
                out.append(cmd)
        return out
    # select_tab N / close_tab N: parsed here, and done here whichever executor is in use
    # (MiniSkydive's own, or the app session's).
    consume = LineActionParser._consume_line

    def consume_line(self, line):
        # The local model now and then wraps its line as a tool call:
        #   <tool_call> / <function=open_url "https://www.google.com"> / </function> / </tool_call>
        # The command is inside the function tag; the other tags are dropped. ("Open Google"
        # once took eleven seconds because that turn was read as empty.)
        # ... and now and then answers in the planner's form (it sees the planner's JSON in the
        # history): {"task_completed": false, ..., "next_action_plan": "select_tab 1, then ..."}.
        # The plan's first command is the command ("switch to the first tab" took 6.6 s
        # because that turn was read as empty and the planner was asked).
        planned = re.match(r'\s*"next_action_plan"\s*:\s*"(.*?)"?\s*,?\s*}?\s*$', line)
        if planned:
            first = re.split(r",\s*then\b|;|\\n|，然后|。|\bthen\b", planned.group(1).replace('\\"', '"'))[0]
            line = re.sub(r"^\s*(?:\d+[.)]\s*)?(?:execute|run|emit)?\s*", "", first, flags=re.I)
        elif re.match(r'\s*[{}]\s*$|\s*"(task_completed|should_continue)"\s*:', line):
            return []
        wrapped = re.match(r"\s*<function=(.+?)>?\s*$", line)
        if wrapped:
            line = wrapped.group(1)
        line = re.sub(r"\s*</?(tool_call|tool_response|think|function|parameter)\b.*$", "", line)
        line = line.strip().strip("`").strip()  # the plan quotes commands in backticks
        spoken = re.match(r'((?:done|say)\s+"[^"]*")\s*[<`\[{(].*$', line)
        if spoken:  # (`done "…"<function_calls`: what trails the closing quote is not the sentence)
            line = spoken.group(1)
        label = re.match(r"(?:click_text|click)\s+[\"“'](.+?)[\"”']\s*$", line)
        if label:  # (`click "label"` with no coordinates is the same thing)
            return [ActionCommand(verb="click_text", args={"text": label.group(1)},
                                  raw=f'click_text "{label.group(1)}"')]
        el = re.match(r"click_el\s+#?\"?(\d+)\"?\s*$", line)
        if el:
            return [ActionCommand(verb="click_el", args={"n": int(el.group(1))}, raw=line.strip())]
        icon = re.match(r"click_icon\s+\"?(\d+)\"?\s*$", line)
        if icon:
            return [ActionCommand(verb="click_icon", args={"n": int(icon.group(1))}, raw=line.strip())]
        path = re.match(r"menu\s+(.+)$", line, re.S)
        if path:
            labels = re.findall(r"[\"“']([^\"”']+)[\"”']", path.group(1))
            if len(labels) >= 2:
                return [ActionCommand(verb="menu", args={"path": labels}, raw=line)]
        field = re.match(r"type_in\s+\"?(\d+)\"?\s+[\"“'](.*)[\"”']\s*(enter|return|submit)?\s*$",
                         line, re.S | re.I)
        if field:
            return [ActionCommand(verb="type_in", args={
                "n": int(field.group(1)), "text": field.group(2),
                "enter": bool(field.group(3))}, raw=line)]
        tab = re.match(r"(select_tab|close_tab)\s+\"?(\d+)\"?\s*\.?$", line)
        if tab:
            return [ActionCommand(verb=tab.group(1), args={"n": int(tab.group(2))},
                                  raw=line.strip())]
        return consume(self, line)
    LineActionParser._consume_line = consume_line

    def tabbed(execute):
        async def run(self, cmd, frame):
            if cmd.verb in ("type", "press", "hotkey", "type_in", "select_tab", "close_tab",
                            "click_text"):
                try:
                    to_front()
                except Exception:
                    pass
            if cmd.verb == "type":
                try:
                    problem = type_target()
                except Exception:
                    problem = None
                if problem:
                    return ActionResult(command=cmd, ok=False, error=problem, elapsed_ms=0.0)
                try:
                    text = str(cmd.args.get("text", ""))
                    if front_app()[0] == "Calculator":
                        # A whole sum typed at once ("12*34="): cleared first, typed as keys,
                        # and the display read back, so the answer is on the result itself.
                        start = time.perf_counter()
                        sum_ = re.sub(r"\s+", "", text).replace("×", "*").replace("÷", "/").replace("−", "-")
                        if re.fullmatch(r"[0-9.+\-*/()%]+=?", sum_) and sum_[:1].isdigit():
                            for _ in range(4):
                                # (one escape clears the entry, not a sum left pending: "12×"
                                # left from before made 12*34 into 12×12×34 = 4,896)
                                press_keys("escape")
                                time.sleep(0.12)
                                if calculator_display() in ([], ["0"]):
                                    break
                            type_keys(sum_ if sum_.endswith("=") else sum_ + "=")
                            time.sleep(0.45)
                            shows = calculator_display()
                            note = f"verified: Calculator's display shows {' = '.join(shows)}" if shows else ""
                            return ActionResult(command=cmd, ok=True, note=note,
                                                elapsed_ms=(time.perf_counter() - start) * 1000.0)
                    type_keys(text)
                    return ActionResult(command=cmd, ok=True, elapsed_ms=30.0)
                except Exception:
                    pass  # the executor's own way
            if cmd.verb in ("click", "double_click", "right_click") and "x" in cmd.args:
                note = ""
                try:
                    note = landing(cmd, frame)
                except Exception:
                    pass
                if cmd.verb == "click":
                    # A click by its position, on a web page: if a link or a button lies there,
                    # it is pressed as the page's element (the mouse on a link's middle did not
                    # open it, in Edge).
                    try:
                        from cu.desktop import browsers
                        if front_app()[0] in browsers():
                            x, y = coords_to_logical(cmd.args["x"], cmd.args["y"], frame=frame, coord_space=COORDS[0])
                            ref = pressable_at(x, y)
                            if ref is not None:
                                start = time.perf_counter()
                                state = window_state()
                                if press_element(ref, x, y) == "pressed":
                                    took = await asyncio.to_thread(changed, state, "the click")
                                    return ActionResult(command=cmd, ok=True, note=took or note,
                                                        elapsed_ms=(time.perf_counter() - start) * 1000.0)
                    except Exception:
                        pass
                result = await execute(self, cmd, frame)
                return dataclasses.replace(result, note=note) if note and result.ok else result
            if cmd.verb in ("press", "hotkey") and [str(k).lower() for k in cmd.args.get("keys") or []] in (
                    ["cmd", "w"], ["command", "w"]):
                # cmd+w closes whichever tab is current: for "close the previous tab" that was
                # the wrong one, and the check afterwards let it pass. With several tabs open
                # the tab is named by its number instead.
                try:
                    tabs = front_tabs()
                except Exception:
                    tabs = []
                if len(tabs) > 1:
                    listing = "; ".join(f"{i} {t[1][:30]!r}" + (" (current)" if t[2] else "")
                                        for i, t in enumerate(tabs, 1))
                    return ActionResult(command=cmd, ok=False, elapsed_ms=0.0, error=(
                        "cmd+w is not used while several tabs are open: say which tab with "
                        f"`close_tab N`. Tabs: {listing}"))
            if cmd.verb == "open_app" and re.fullmatch(
                    r"\s*(google( chrome)?|chrome|谷歌(浏览器)?)\s*", str(cmd.args.get("text", "")), re.I):
                from skydive_agent.actions.executor import _installed
                if not _installed("Google Chrome"):
                    # "Open Google" on a Mac without Chrome is the website, in the browser there
                    # is: opening the default browser instead was reported as done, and the
                    # next request then worked on whatever page was in front.
                    cmd = ActionCommand(verb="open_url", args={"text": "https://www.google.com"},
                                        raw='open_url "https://www.google.com"')
            if cmd.verb in ("press", "hotkey"):
                keys = [str(k).lower() for k in cmd.args.get("keys") or []]
                combo = "+".join(keys)
                if front_app()[0] == "Finder" and len(keys) == 3 and set(keys[:2]) == {"cmd", "shift"} \
                        and keys[2] in "dohaulrcfik":
                    # The local model's memory of these is unreliable (cmd+shift+d for
                    # Downloads: it is Desktop), and each wrong one cost a round with the
                    # verifier. The Go menu names the folder.
                    return ActionResult(command=cmd, ok=False, elapsed_ms=0.0, error=(
                        f"{combo} is not used here: to show a folder in Finder, `menu \"Go\" \"Downloads\"` "
                        "(the folder's name as the Go menu shows it)"))
                if combo in ("mute", "unmute", "volumeup", "volumedown", "volume_up", "volume_down"):
                    # The Mac's sound, by the system's own command (no key for it is posted)
                    import subprocess
                    script = {"mute": "set volume with output muted",
                              "unmute": "set volume without output muted"}.get(combo) or (
                        "set volume output volume ((output volume of (get volume settings)) "
                        + ("+" if "up" in combo else "-") + " 12)")
                    done = subprocess.run(["osascript", "-e", script], capture_output=True, timeout=5)
                    ok = done.returncode == 0
                    return ActionResult(command=cmd, ok=ok, elapsed_ms=40.0,
                                        note="verified: the Mac's sound is " + {
                                            "mute": "muted", "unmute": "on again"}.get(combo, "changed") if ok else "",
                                        error=None if ok else "the volume could not be changed")
                # Keys are pressed from here (cu.control): through the app the same shortcut
                # had no effect in Finder, four times out of four.
                try:
                    if combo == "cmd+t":
                        # A new tab is confirmed by the count of tabs (and waited for: the
                        # next action then finds it there)
                        before = len(front_tabs())
                        start = time.perf_counter()
                        press_keys(combo)
                        note = ""
                        for _ in range(12):
                            time.sleep(0.08)
                            now = len(front_tabs())
                            if now > before or (before == 0 and now >= 2):
                                note = f"verified: a new tab is open and current ({now} tabs now)"
                                break
                        return ActionResult(command=cmd, ok=True, note=note,
                                            elapsed_ms=(time.perf_counter() - start) * 1000.0)
                    if combo in ("cmd+w", "cmd+n", "cmd+[", "cmd+]"):
                        state = window_state()
                        start = time.perf_counter()
                        press_keys(combo)
                        note = await asyncio.to_thread(changed, state, combo)
                        return ActionResult(command=cmd, ok=True, note=note,
                                            elapsed_ms=30.0 + (time.perf_counter() - start) * 1000.0)
                    press_keys(combo)
                    if combo in ("cmd+up", "home", "cmd+down", "end"):
                        start = time.perf_counter()
                        note = await asyncio.to_thread(at_edge, combo in ("cmd+up", "home"))
                        return ActionResult(command=cmd, ok=True, note=note,
                                            elapsed_ms=30.0 + (time.perf_counter() - start) * 1000.0)
                    return ActionResult(command=cmd, ok=True, elapsed_ms=30.0)
                except Exception:
                    pass  # a key name cu does not know: the app's own way
            if cmd.verb == "open_url":
                # A blank tab in front (just opened by cmd+t, or by the first half of a
                # sentence) is where the page goes: opening another left the blank one behind.
                try:
                    done = navigate_blank(str(cmd.args.get("text", "")))
                except Exception:
                    done = False
                if done:
                    proof = await asyncio.to_thread(proven, cmd)
                    return ActionResult(command=cmd, ok=True, note=proof, elapsed_ms=0.0)
            if cmd.verb == "scroll" and abs(int(cmd.args.get("dy", 0) or 0)) >= 1000:
                # A scroll this large means "to the top" or "to the bottom": the key for it
                # gets there whatever the page's length, and the screen confirms it. In a
                # browser only (cmd+up in Finder is the enclosing folder).
                from cu.desktop import browsers
                if front_app()[0] in browsers():
                    top = int(cmd.args["dy"]) < 0
                    start = time.perf_counter()
                    try:
                        press_keys("cmd+up" if top else "cmd+down")
                        note = await asyncio.to_thread(at_edge, top)
                        if note:
                            return ActionResult(command=cmd, ok=True, note=note,
                                                elapsed_ms=(time.perf_counter() - start) * 1000.0)
                    except Exception:
                        pass  # the wheel, as written
            if cmd.verb == "scroll":
                # Whether the page moved is seen on the screen, not assumed: "已向下滚动页面" was
                # said twice in the user's session over a Safari page that had not moved
                # (the pointer lay over something that takes the wheel for itself).
                from cu.desktop import browsers
                start = time.perf_counter()
                try:
                    # The pointer goes there first, and what its arrival changes (a link lit up
                    # under it) is in the "before": a page at its end then reads as not moved.
                    from cu import control
                    from cu.desktop import screen_points
                    width, height = screen_points()
                    control.move(float(cmd.args["x"]) / 1000.0 * width, float(cmd.args["y"]) / 1000.0 * height)
                    await asyncio.sleep(0.1)
                except Exception:
                    pass
                try:
                    from cu.desktop import screen_points as _points
                    _w, _h = _points()
                    spot = (float(cmd.args["x"]) / 1000.0 * _w, float(cmd.args["y"]) / 1000.0 * _h)
                except Exception:
                    spot = None
                before = await asyncio.to_thread(screen_patch, spot)
                dy = int(cmd.args.get("dy", 0) or 0)
                result = None
                if dy and not int(cmd.args.get("dx", 0) or 0):
                    # The wheel is turned here, in lines (negative is down, in every app). The
                    # app's own scroll went down in Edge and UP in Safari for the same command:
                    # "scroll down" did nothing at the top of a Safari page, and "scroll up a
                    # bit" sent one to its end.
                    try:
                        from cu import control
                        from cu.desktop import screen_points
                        width, height = screen_points()
                        notches = max(1, min(25, round(abs(dy) / 45)))
                        await asyncio.to_thread(control.scroll, float(cmd.args["x"]) / 1000.0 * width,
                                                float(cmd.args["y"]) / 1000.0 * height, -notches if dy > 0 else notches)
                        result = ActionResult(command=cmd, ok=True, elapsed_ms=0.0)
                    except Exception:
                        result = None
                if result is None:
                    result = await execute(self, cmd, frame)
                if not result.ok or before is None:
                    return result
                moved = await asyncio.to_thread(patch_moved, before)
                how = ""
                if not moved and front_app()[0] in browsers() and int(cmd.args.get("dy", 0) or 0) != 0:
                    down = int(cmd.args.get("dy", 0)) > 0
                    try:
                        # (Page Down / Page Up only: arrow keys sent a Safari page at its top to
                        # its very end, twice.)
                        # (whatever the scroll's size: on a Google results page the wheel moved
                        # nothing at all, and "already at the end" was then said of a page at its top)
                        press_keys("pagedown" if down else "pageup")
                        how = " (by Page Down/Up, a screenful: the wheel had no effect where the pointer was)"
                        moved = await asyncio.to_thread(patch_moved, before)
                    except Exception:
                        pass
                elapsed = (time.perf_counter() - start) * 1000.0
                if moved:
                    return ActionResult(command=cmd, ok=True, note="verified: scrolled" + how, elapsed_ms=elapsed)
                way = "top" if int(cmd.args.get("dy", 0) or 0) < 0 else "end"
                return ActionResult(command=cmd, ok=False, elapsed_ms=elapsed, error=(
                    f"nothing on the screen moved: most likely it is already at its {way} (then do not scroll again: "
                    f"tell the user so in `done`). Only if X Y was plainly not over the part that scrolls (a video, a "
                    "toolbar, another pane), scroll once more with X Y inside the list, sidebar or page"))
            if cmd.verb == "open_url":
                # In the browser the user has in front (Safari was in front and "go to Amazon"
                # opened it in the default browser instead; the user had to ask again).
                from cu.desktop import browsers
                name = front_app()[0]
                url = str(cmd.args.get("text", "")).strip().strip("\"'")
                if name in browsers() and url:
                    import subprocess
                    if not re.match(r"^[a-z][a-z0-9+.-]*:", url, re.I):
                        url = "https://" + url
                    start = time.perf_counter()
                    try:
                        subprocess.run(["open", "-a", name, url], check=True, timeout=5)
                        proof = await asyncio.to_thread(proven, cmd)
                        return ActionResult(command=cmd, ok=True, note=proof,
                                            elapsed_ms=(time.perf_counter() - start) * 1000.0)
                    except Exception:
                        pass  # the executor's own way
            if cmd.verb in ("open_app", "open_url", "scroll"):
                # These either happened or did not, and the system can say which: with that
                # on the result ("verified: ..."), the task needs no second opinion.
                result = await execute(self, cmd, frame)
                if result.ok:
                    try:
                        proof = await asyncio.to_thread(proven, cmd)
                    except Exception:
                        proof = ""
                    if proof:
                        result = dataclasses.replace(result, note=proof)
                return result
            if cmd.verb == "click_el":
                start = time.perf_counter()
                try:
                    from cu import control
                    from cu.axtree import _frame
                    n = int(cmd.args["n"])
                    if not 1 <= n <= len(PAGE):
                        return ActionResult(command=cmd, ok=False, elapsed_ms=0.0, error=(
                            f"there is no element {n}: the list has {len(PAGE)} (see `Page elements in view`)"))
                    kind, label, where, ref, center = PAGE[n - 1]
                    box = _frame(ref)  # (where it is now: the page may have moved since it was listed)
                    x, y = (box[0] + box[2] / 2, box[1] + box[3] / 2) if box and box[2] > 1 else center
                    state = window_state()
                    press_element(None if kind == "field" else ref, x, y)
                    what = f"{kind} {n} {label!r}" + (f" ({where})" if where else "")
                    note = ""
                    if kind == "link":  # a link that was followed shows in the window's title or tabs
                        note = await asyncio.to_thread(changed, state, f"the click on {what}")
                    return ActionResult(command=cmd, ok=True, note=note or f"clicked {what}",
                                        elapsed_ms=(time.perf_counter() - start) * 1000.0)
                except Exception as problem:
                    return ActionResult(command=cmd, ok=False, error=str(problem), elapsed_ms=0.0)
            if cmd.verb == "click_icon":
                start = time.perf_counter()
                try:
                    icons = edge_icons(0.3)
                    n = int(cmd.args["n"])
                    if not 1 <= n <= len(icons):
                        return ActionResult(command=cmd, ok=False, elapsed_ms=0.0, error=(
                            f"there is no icon {n}: the left edge has {len(icons)}"
                            + (": " + "; ".join(f"{i} {label!r}" for i, (label, _) in enumerate(icons[:14], 1)) if icons else "")))
                    from cu import control
                    label, (x, y) = icons[n - 1]
                    control.click(x, y)
                    # (the icon was found by its place in the system's own list: nothing to judge by eye)
                    return ActionResult(command=cmd, ok=True, note=f"verified: clicked icon {n} of the left edge, {label!r}",
                                        elapsed_ms=(time.perf_counter() - start) * 1000.0)
                except Exception as problem:
                    return ActionResult(command=cmd, ok=False, error=str(problem), elapsed_ms=0.0)
            if cmd.verb not in ("select_tab", "close_tab", "click_text", "type_in", "menu"):
                return await execute(self, cmd, frame)
            start = time.perf_counter()
            try:
                note = ""
                if cmd.verb == "menu":
                    # menu "Go" "Downloads": the menu bar's item, then the item in it, as one
                    # command (three model turns for it, one for each click and one to say so,
                    # were most of a Finder request's time)
                    error = None
                    state = window_state()
                    for depth, label in enumerate(cmd.args.get("path") or []):
                        error = click_text(str(label))
                        if error:
                            if depth == 0:  # (the menus are named as this system shows them)
                                names = menu_bar()
                                if names:
                                    error = (f"the menu bar has no {str(label)!r}: its menus are "
                                             + ", ".join(names) + ". Use these names as written")
                            else:  # (the menu is open and the item is not in it: closed again)
                                items = menu_items(str(cmd.args["path"][depth - 1]))
                                if items:
                                    # (where the item is, if another menu has it: "Close" is not
                                    # in Window, File has "Close Window")
                                    want = str(label).strip().lower()
                                    here = str(cmd.args["path"][depth - 1])
                                    pairs = [(m, entry) for m in menu_bar() if m != here
                                             for entry in menu_items(m) if want and want in entry.lower()]
                                    # (items that begin with the word first, in the menu's own
                                    # order: "Close Window" before "Close All")
                                    found = ([p for p in pairs if p[1].lower().startswith(want)]
                                             + [p for p in pairs if not p[1].lower().startswith(want)])[:2]
                                    found = [f'menu "{m}" "{entry}"' for m, entry in found]
                                    error = f"the {here} menu has no {str(label)!r}. "
                                    if found:
                                        error += "Did you mean: " + " or ".join(found) + "? "
                                    error += f"The {here} menu's items are " + ", ".join(items[:20])
                                try:
                                    press_keys("escape")
                                except Exception:
                                    pass
                            break
                        time.sleep(0.15)
                    if error is None:
                        note = await asyncio.to_thread(effect, str(cmd.args["path"][-1]), state)
                elif cmd.verb == "click_text":
                    state = window_state()
                    error = click_text(str(cmd.args.get("text", "")))
                    if error is None and LAST_CLICK[0] != "AXMenuBarItem":  # (a menu opening shows nothing yet)
                        note = await asyncio.to_thread(shown, str(cmd.args.get("text", "")))
                        if not note and LAST_CLICK[0] in ("AXLink", "AXTab"):  # (a link followed: the title or tabs changed)
                            note = await asyncio.to_thread(changed, state, f"the click on {str(cmd.args.get('text', ''))[:40]!r}")
                elif cmd.verb == "type_in":
                    error = type_in(int(cmd.args["n"]), str(cmd.args.get("text", "")),
                                    bool(cmd.args.get("enter")))
                    if error is None and cmd.args.get("enter"):
                        note = await asyncio.to_thread(searched, str(cmd.args.get("text", "")))
                else:
                    before = front_tabs()
                    n = int(cmd.args["n"])
                    error = tab_command(cmd.verb, n)
                    if error is None and cmd.verb == "select_tab":
                        for _ in range(8):
                            now = front_tabs()
                            if 1 <= n <= len(now) and now[n - 1][2]:
                                note = f"verified: tab {n} ({now[n - 1][1][:40]!r}) is now the current tab"
                                break
                            time.sleep(0.06)
                    if error is None and cmd.verb == "close_tab" and 1 <= n <= len(before):
                        after = front_tabs()
                        if len(after) < len(before):  # (a window's last-but-one tab takes the tab bar with it)
                            # (only "close this one" is settled by it: which tab was meant
                            # by "the previous one" is still a judgment)
                            trail = _TAB_TRAIL.get(front_app()[0], [])
                            now = next((t[1] for t in before if t[2]), "")
                            titles = [t[1] for t in before]
                            was = next((t for t in reversed(trail) if t != now and t in titles), None)
                            kind = "verified-current" if before[n - 1][2] else (
                                "verified-previous" if was is not None and before[n - 1][1] == was
                                else "verified-tab")  # (settles it when the tab was named by number)
                            note = f"{kind}: the tab {before[n - 1][1][:40]!r} is closed [tab {n}]"
                if error is None and note:
                    return ActionResult(command=cmd, ok=True, note=note,
                                        elapsed_ms=(time.perf_counter() - start) * 1000)
            except Exception as problem:
                error = str(problem)
            return ActionResult(command=cmd, ok=error is None, error=error,
                                elapsed_ms=(time.perf_counter() - start) * 1000)
        return run
    from skydive_agent.api.skydive_session import _SkydiveWireExecutor

    # MiniSkydive types with whatever modifier keys are down at that moment: after a hotkey,
    # "cat litter" in Edge became cmd+t and opened blank tabs. cu's typing clears the flags.
    def type_text(self, text):
        from cu import control
        control.type_text(text)
    MacOSExecutor._type_text_sync = type_text
    MacOSExecutor.execute = tabbed(MacOSExecutor.execute)
    _SkydiveWireExecutor.execute = tabbed(_SkydiveWireExecutor.execute)

    feed, flush = LineActionParser.feed, LineActionParser.flush
    LineActionParser.feed = lambda self, delta: split(feed(self, delta))
    LineActionParser.flush = lambda self: split(flush(self))
    SkyDiveRuntime._splash = True
    guard.allow_all()  # (only so that every open app may be named in the State line)


def inco_key() -> str:
    key = os.environ.get("INCO_API_KEY", "") or os.environ.get("SKYDIVE_API_TOKEN", "")
    path = Path(os.environ.get("INCO_ENV", Path.home() / ".config/inco.env"))
    if not key and path.exists():
        for line in path.read_text().splitlines():
            if line.strip().startswith(("INCO_API_KEY=", "export INCO_API_KEY=")):
                key = line.split("=", 1)[1].strip().strip("\"'")
    if not key:  # the app can still send one (its Model panel)
        print("No Inco key: set INCO_API_KEY, ~/.config/inco.env, or the key in the app.",
              flush=True)
    return key


def endpoint(cfg, name: str):
    """`cfg` (an LLMConfig) pointed at `name`: `local`, or an Inco model."""
    cfg.dialect = "qwen4"  # enable_thinking in chat_template_kwargs, reasoning_effort for slow
    if name == "local" or "/" in name:  # the local model, by its id too
        with urllib.request.urlopen(SPLASH + "/models", timeout=10) as r:
            cfg.base_url, cfg.model = SPLASH, json.load(r)["data"][0]["id"]
        cfg.api_key_cleared = True
    elif name in HOSTED:
        cfg.base_url, cfg.model, cfg.api_key_value = INCO, name, inco_key()
        cfg.api_key_cleared = False
    else:
        sys.exit(f"model must be local or one of {', '.join(HOSTED)}")
    return cfg


class Verifier(UnifiedDualModeLLM):
    """The slow mode on a hosted model: it is sent the whole conversation, but only its
    newest screenshots (older ones as a line of text). Judging a task takes the screen
    before and after, and every further image is upload and reading time."""
    IMAGES = 3

    def build_low_reflect_payload(self, messages):
        left, out = self.IMAGES, []
        for message in reversed(messages):
            content = message.get("content")
            if isinstance(content, list):
                parts = []
                for part in reversed(content):
                    if part.get("type") == "image_url":
                        if left > 0:
                            left -= 1
                        else:
                            part = {"type": "text", "text": "(an earlier screenshot)"}
                    parts.insert(0, part)
                message = {**message, "content": parts}
            out.insert(0, message)
        payload = super().build_low_reflect_payload(out)
        last = out[-1].get("content") if out else ""
        text = last if isinstance(last, str) else " ".join(
            part.get("text", "") for part in last if isinstance(part, dict))
        if "has acted once and has not reported yet" in text:
            # One self-contained action to check against the screen and the State line: no
            # thinking (1.5 s against 2.2-3.8). Anything longer keeps its thinking.
            payload["thinking"] = {"type": "disabled"}
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            payload.pop("reasoning_effort", None)
            payload["max_tokens"] = 400
        return payload


class Llm(UnifiedDualModeLLM):
    """MiniSkydive's client, with the slow mode on another endpoint if `slow` is given."""

    def __init__(self, cfg, slow=None, **kwargs):
        super().__init__(cfg, **kwargs)
        self.slow = slow

    def for_session(self, session_id):
        return Llm(self.cfg, self.slow, http_client=self._client, session_id=session_id)

    def build_fast_action_payload(self, messages):
        payload = super().build_fast_action_payload(messages)
        if self.cfg.base_url == INCO:
            payload["thinking"] = {"type": "disabled"}
        return payload

    async def judge(self, prompt: str) -> str:
        """One word from the fast model on a text-only question (about 0.15 s locally)."""
        payload = {"model": self.cfg.model, "messages": [{"role": "user", "content": prompt}],
                   "max_tokens": 6, "temperature": 0,
                   "chat_template_kwargs": {"enable_thinking": False}}
        if self.cfg.base_url == INCO:
            payload["thinking"] = {"type": "disabled"}
        reply = await self._client.post(self._endpoint(), headers=self._headers(), json=payload)
        return str(reply.json()["choices"][0]["message"].get("content") or "")

    async def reflect_low_thinking(self, messages):
        if self.slow is None:
            return await super().reflect_low_thinking(messages)
        result = await self.slow.reflect_low_thinking(messages)
        self.last_usage = self.slow.last_usage
        return result


def on_main(function):
    """`function` run on the main thread, where the asyncio loop is: which app is in front
    (the guard and the mask both ask) is only kept current there. MiniSkydive calls its
    frame provider from worker threads; one such frame showed the app that had been in
    front."""
    def call(*args):
        if threading.current_thread() is threading.main_thread():
            return function(*args)
        done = concurrent.futures.Future()

        def run():
            try:
                done.set_result(function(*args))
            except BaseException as error:
                done.set_exception(error)
        LOOP[0].call_soon_threadsafe(run)
        return done.result(timeout=20)
    return call


LOOP = [None]  # the running loop, set when the runtime starts


def frames(hosted: bool, max_edge: int, quality: int, main: bool = True):
    """The screen for the model: `cu`'s capture, masked if it leaves this Mac."""
    from cu.desktop import capture_screen

    def provide(seq: int) -> ScreenFrame:
        shot = capture_screen(points=True)
        if hosted:
            shot = remote.view(shot)
        if max(shot.size) > max_edge:
            scale = max_edge / max(shot.size)
            shot = shot.resize((round(shot.width * scale), round(shot.height * scale)))
        data = io.BytesIO()
        shot.convert("RGB").save(data, "JPEG", quality=quality)
        return ScreenFrame(jpeg_bytes=data.getvalue(), width=shot.width, height=shot.height,
                           seq=seq)
    return on_main(provide) if main else provide  # (the mask asks which app is in front)


class Guarded:
    """MiniSkydive's macOS executor behind `cu.guard`: a refused action is an error result,
    which the model reads as it reads any failed action."""

    def __init__(self, hosted: bool):
        self.guard, self.hosted = guard.Guard(), hosted
        self.guard.anywhere = True
        self.inner = MacOSExecutor(coord_space="pixel")

    def _points(self, args: dict, frame):
        pairs = [(args[a], args[b]) for a, b in (("x", "y"), ("x1", "y1"), ("x2", "y2"),
                                                  ("cx", "cy")) if a in args and b in args]
        pairs += [tuple(p[:2]) for p in args.get("points") or []]
        return [coords_to_logical(x, y, frame=frame, coord_space="pixel") for x, y in pairs]

    def _check(self, cmd, frame) -> str | None:
        """Raises Refused; returns a result's text if the action was done here."""
        verb, args = cmd.verb.lower(), cmd.args
        if verb == "open_app":
            from cu.desktop import DesktopAgent
            return DesktopAgent._open(self, str(args.get("text", "")))
        if verb == "open_url":
            return self._open_url(str(args.get("text", "")))
        if verb not in POINTER | {"type", "press", "hotkey"} or "color" in args:
            return None
        if self.hosted and remote.private_front():
            raise Refused(f"{guard.frontmost()[0]} is private: its window is not shown to "
                          "this model and it is not operated; open another app")
        if verb in POINTER:
            for x, y in self._points(args, frame):
                self.guard.point(x, y, drag=verb in ("drag", "stroke", "circle", "ellipse"))
        elif verb == "type":
            self.guard.keyboard(text=str(args.get("text", "")))
        else:
            self.guard.keyboard(combo="+".join(args.get("keys") or []))
        return None

    def _open_url(self, url: str) -> str:
        """A page in the browser the agent may use: Edge's InPrivate window when Edge is the
        browser (never the user's own Edge windows), else the browser in use."""
        from cu.desktop import _edge_inprivate, _until_front, the_browser
        from cu.do import EDGE_BINARY
        url = url.strip().strip("\"'")
        if "://" not in url:
            url = "https://" + url
        if not url.startswith(("http://", "https://")):
            raise Refused("open_url opens web pages only")
        browser = the_browser()
        if browser == guard.EDGE:
            self.guard.edge = True
            _edge_inprivate()
            subprocess.Popen([EDGE_BINARY, "--inprivate", url], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
        elif browser:
            subprocess.run(["open", "-a", browser, url], capture_output=True)
            _until_front(browser, min_seconds=0.3)
        else:
            raise Refused("no browser is installed")
        return f"opened {url} in {browser}"

    async def execute(self, cmd, frame):
        start = time.perf_counter()
        try:
            done = self._check(cmd, frame)  # on the main thread: see on_main
        except Refused as refusal:
            return ActionResult(command=cmd, ok=False, error=f"not allowed: {refusal}",
                                elapsed_ms=(time.perf_counter() - start) * 1000)
        except Exception as error:  # the guard could not look (Accessibility): do not act
            return ActionResult(command=cmd, ok=False, error=f"not done: {error}",
                                elapsed_ms=(time.perf_counter() - start) * 1000)
        if done is not None:
            return ActionResult(command=cmd, ok=True,
                                elapsed_ms=(time.perf_counter() - start) * 1000)
        return await self.inner.execute(cmd, frame)


def runtime(fast: str, slow: str | None, memory: str = "desktop", guarded: bool = False,
            asr: str = "omni", asr_port: int = 0, stock: bool = False) -> SkyDiveRuntime:
    """MiniSkydive's runtime as it ships (its own capture, executor, prompt and shell tool),
    with only the endpoints chosen here. `guarded` puts cu's guard and mask around it."""
    import copy
    if not stock:
        with_state()
    cfg = AppConfig()
    endpoint(cfg.llm, fast)
    slow_llm = None
    if slow and slow != fast:
        slow_cfg = endpoint(copy.deepcopy(cfg.llm), slow)
        slow_llm = (Verifier if slow_cfg.base_url == INCO else UnifiedDualModeLLM)(slow_cfg)
    hosted = INCO in (cfg.llm.base_url, slow_llm.cfg.base_url if slow_llm else "")
    if asr == "omni":  # else its built-in SenseVoice
        # Qwen3-ASR 1.7B (4-bit) where it is served: "Edge浏览器" and "Downloads 文件夹" right
        # where the 0.6B heard "A H浏览器" and "Download 的子文件夹", at 0.1-0.25 s a sentence
        # against 0.05; else the 0.6B.
        for port in ((asr_port,) if asr_port else (8182, 8178)):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as r:
                    served = json.load(r)["data"][0]["id"]
            except (OSError, ValueError, KeyError, IndexError):
                continue
            cfg.asr.mode, cfg.asr.model = "http", served
            cfg.asr.endpoint = f"http://127.0.0.1:{port}/v1/audio/transcriptions"
            cfg.asr.api_key_cleared = True
            print(f"speech: {served} on {port}", flush=True)
            break
        else:
            print("speech: Splash Omni is not up (8182, 8178): the built-in SenseVoice", flush=True)
    cfg.context.runs_dir = str(HERE.parent / "runs" / "miniskydive")
    # The cache is read back in after a trim whenever the FAST model is the local one. ("not
    # hosted" was false as soon as the slow model was Inco's, so after every trim the next
    # request, or the screenshot taken as the user began to speak, paid for it: 4.7 s.)
    # (One re-read, not two: the screenshot put in at a task's end already reads the new
    # prefix into the cache. A second request for the same thing at the same moment left the
    # request after it waiting nine seconds all the same.)
    cfg.context.prefill_on_rollover = False
    # The history is kept short, and trimmed while nothing is going on. MiniSkydive lets it
    # grow to 90% of a 128K window and then cuts it to half in the middle of a request: the
    # model then reads 63K tokens again before its first action (21 s for "scroll down a
    # bit more", in the user's own session). Here it is cut to about 21K once it passes 42K,
    # after a task has ended, and the new prefix is read back into the cache at once (a few
    # seconds, in the background); only a single very long task still trims in mid-request.
    # (Not shorter than this: at 10K, trimmed after almost every request, the model began to
    # copy its last turn: it scrolled again when asked to close the page, and wrote its
    # `done` line several times over.)
    # Trimmed less often: the re-read after a trim is about ten seconds of the model's time,
    # and a request that arrives during it waits. The history's length costs nothing while
    # its prefix is cached, and a restart begins from a short digest, so it is let grow to
    # about 70K (some forty requests) before it is cut back to 21K.
    # (Later, from sessions of forty-five requests: a trim is not free even when its re-read
    # runs in the background. The request that follows it within ten seconds still waits, and
    # with less of the session to go by the model once answered "Click talk" with "我在听，
    # 请说。". So trims are made rare, and less is cut: at about 108K, back to 32K, which is
    # once in fifty requests or so.)
    cfg.context.rollover_idle_ratio = 0.85
    cfg.context.evict_target_ratio = 0.25
    cfg.context.evict_high_ratio = 0.93
    cfg.context.desktop_memory_id = memory  # its history on disk, carried across runs
    cfg.vad.speech_dbfs, cfg.vad.hangover_ms = -50.0, 300
    agent = cfg.agent  # the values of MiniSkydive's config.toml
    agent.dry_run, agent.reflect_mode, agent.auto_capture_screen = False, "always", True
    agent.post_action_settle_ms, agent.watch_max_edge, agent.jpeg_quality = 180, 1280, 60
    if not stock:
        # The local model places a point well only in normalized coordinates (22/24 against
        # 6/24 in pixels, on Finder); a 1024-wide frame costs it 0.6 s where 1280 costs 0.9.
        agent.coord_space, agent.reflect_mode, agent.watch_max_edge = "normalized", "auto", 1024
        agent.post_action_settle_ms = 60  # then until the screen is still (direct_frame)
        # The local model either gets there in a few steps or flounders (Finder's dialogs):
        # after five without `done` the planner takes over with exact commands.
        agent.fast_burst_max_steps = 5
        agent.speculate_on_speech = True  # (see SkyDiveRuntime.speculate)
        # The live watch asks the local model about every change of the screen: with one
        # lane, that stood in the way of the user's own request (1.9 s to prime instead of
        # 0.7). It looks less often, and only at larger changes.
        agent.watch_min_interval_s, agent.watch_min_change_ratio = 2.0, 0.06
        agent.watch_post_action_cooldown_s = 2.5
        from cu import capture
        capture.EXCLUDE.add("ai.inco.splash-skydive")  # its own bar is not what the user works on
        SkyDiveRuntime.already_true = staticmethod(already_true)
        SkyDiveRuntime.direct_frame = staticmethod(frames(False, agent.watch_max_edge,
                                                          agent.jpeg_quality, main=False))
    agent.proactive_screen_watch, agent.think_frame_interval_ms = True, 220
    llm = Llm(cfg.llm, slow_llm)
    COORDS[0] = agent.coord_space
    if not guarded:
        # cu's capture (ScreenCaptureKit, about 60 ms) where MiniSkydive's own, without its
        # app, takes 5.5 s a frame here (CGDisplayCreateImage). The app sends its own frames.
        return SkyDiveRuntime(cfg, llm=llm, frame_provider=frames(
            False, agent.watch_max_edge, agent.jpeg_quality))
    agent.allow_slow_bash = False
    guard.allow_all()
    rt = SkyDiveRuntime(cfg, llm=llm, executor=Guarded(hosted),
                        frame_provider=frames(hosted, agent.watch_max_edge, agent.jpeg_quality))
    rt.memory.system_prompt += NOTE + (MASKED if hosted else "")
    return rt


def log(start: float):
    def show(event):
        d, kind = event.data, event.type
        if kind in ("frame.captured", "context.stats", "input.accepted", "action.emit"):
            return
        text = {"action.result": lambda: f"{d.get('raw')}  -> "
                + ("ok" if d.get("ok") else str(d.get("error"))) + f"  ({d.get('elapsed_ms')} ms)",
                "reflection.json": lambda: f"{json.dumps(d.get('decision'), ensure_ascii=False)}"
                f"  ({d.get('elapsed_ms')} ms)"}.get(kind, lambda: json.dumps(
                    d, ensure_ascii=False)[:300])()
        print(f"[{time.monotonic() - start:7.2f}] {kind}: {text}", flush=True)
    return show


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="miniskydive.brain", description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=["serve", "say"])
    parser.add_argument("text", nargs="*", help="say: the requests, in order")
    parser.add_argument("--fast", default=os.environ.get("SKYDIVE_MODEL") or "auto",
                        help="local, or an Inco model (default: local if this branch's "
                        "Splash server is up, else Kimi)")
    parser.add_argument("--stock", action="store_true", help="without the State line, the "
                        "tab and label commands, normalized coordinates and settled "
                        "screenshots (the prompt in skydive_agent is ours either way)")
    parser.add_argument("--slow", default="auto", help="the verifier and planner's model "
                        "(default: Kimi if there is an Inco key, else --fast's)")
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--guarded", action="store_true", help="cu's guard in front of each "
                        "action, masked screenshots for a hosted model, and no shell tool "
                        "(default: MiniSkydive as it ships)")
    parser.add_argument("--asr", choices=["omni", "sensevoice"], default="omni")
    parser.add_argument("--exit-with-parent", action="store_true", help="serve: stop when the "
                        "process that started this one (the app) is gone; a brain left "
                        "behind kept capturing the screen and slowed every other capture")
    parser.add_argument("--memory", default="desktop", help="the name of the history kept on "
                        "disk and restored at the start (a new name starts with none)")
    args = parser.parse_args(argv)

    import ApplicationServices
    if not ApplicationServices.AXIsProcessTrusted():
        if args.mode == "say":
            sys.exit("This needs Accessibility permission for the app running this terminal.")
        # Started by the app before it has been granted Accessibility: serve anyway (the
        # app shows what to grant); the State line and tab commands work once it is.
        print("No Accessibility permission yet: grant it to Splash Skydive.", flush=True)
    # On the seven-request scenario (LIVE.md): local fast + Kimi verifying was right on all
    # seven at 1.7 s a step; Kimi alone the same at 3 s a step; local alone missed one.
    if args.fast == "auto":
        try:
            urllib.request.urlopen(SPLASH + "/models", timeout=3).close()
            args.fast = "local"
        except OSError:
            args.fast = HOSTED[0]
    if args.slow == "auto":
        args.slow = HOSTED[0] if inco_key() else None
    print(f"models: fast {args.fast}, slow {args.slow or args.fast}", flush=True)
    rt = runtime(args.fast, args.slow, args.memory, args.guarded, args.asr, stock=args.stock)
    began = time.monotonic()
    if args.mode == "serve":  # the engine's own lines ([VAD], [ASR], [FAST] ...) with the time
        import builtins
        from skydive_agent.agent import runtime as _runtime
        from skydive_agent.api import skydive_session as _session

        def stamped(*parts, **kwargs):
            builtins.print(f"[{time.monotonic() - began:7.2f}]", *parts, **kwargs)
        _runtime.print = _session.print = stamped
    rt.event_log = log(began)
    rt.on_event(rt.event_log)
    if args.mode == "serve":
        import uvicorn
        from skydive_agent.api.server import create_app
        server = uvicorn.Server(uvicorn.Config(create_app(rt.cfg, runtime=rt),
                                               host="127.0.0.1", port=args.port))

        async def serve():
            LOOP[0] = asyncio.get_running_loop()
            if args.exit_with_parent:
                parent = os.getppid()

                async def watch():
                    while os.getppid() == parent:
                        await asyncio.sleep(2)
                    server.should_exit = True
                asyncio.create_task(watch())
            await server.serve()
        asyncio.run(serve())
        return 0

    async def typed():
        LOOP[0] = asyncio.get_running_loop()
        for text in args.text:
            began = time.monotonic()
            print(f"\n=== {text}", flush=True)
            result = await rt.submit_text(text, wait=True)
            steps = result.get("steps") or []
            print(f"=== {result.get('status')}: {len(steps)} steps, "
                  f"{time.monotonic() - began:.1f} s", flush=True)
        await rt.aclose()
    asyncio.run(typed())
    return 0


if __name__ == "__main__":
    sys.exit(main())
