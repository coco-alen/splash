"""A large model consulted only at critical junctures of a small model's run.

The small local model plans, acts and checks its own work. When it gets stuck
(it asks for help, repeats a cycle, is refused the same way again and again,
has its "done" rejected, wants to give up, or has used half its steps), the
expert (a large model on a remote API) gets the task, the small model's
recent actions and notes, and a masked screenshot, and answers with advice in
words: what is going on and what to do next. The small model keeps the mouse
and keyboard: it turns the advice into actions and finds the elements itself.

The screenshot leaves this Mac, so the expert sees only what the task needs:
the windows of the apps the agent may use and the left of the menu bar. The
desktop, the Dock, other apps and system prompts are blanked, and a Finder
window showing a folder outside cu-sandbox (such as Recents) is pixelated.
"""

import json
import threading
import time

from PIL import Image, ImageDraw

from .guard import SANDBOX, apps_text, frontmost, onscreen_windows, shareable
from .model import image_part

PROMPT = """You advise a small computer-use agent that operates a macOS desktop. It does the clicking and typing itself; you only give advice in words. It asked for your help because it is stuck. You get the task, its recent actions with their results, its notes, why it is asking, and the screen now, at times after one or two smaller screenshots from its last turns (oldest first), which show how the screen got here. Only windows of the apps it may use are shown; grey areas are hidden from you on purpose (other apps, the desktop, system prompts) and pixelated windows show folders outside the task's folder.

Answer in at most 6 short lines:
1. What the screen shows and what went wrong, in one or two sentences.
2. The next 1 to 3 actions, each naming the visible element by its label or text and where it is (for example: click the "Save" button at the bottom right of the dialog; press cmd+shift+g and type the path). Prefer keyboard shortcuts and typing over hunting for small controls.
3. If the task is already complete, say "The task is complete" and why. If it truly cannot be done, say "The task is impossible" and why.
macOS facts small models get wrong: Finder cannot cut files (cmd+x does nothing to them); to move files select them, cmd+c, open the target folder, cmd+alt+v (cmd+v copies). Pasting goes into the folder the window shows, not a selected folder. Never give figures or results of your own (a sum, a size, a name read off a small screenshot): you may misread or miscount, and the agent would copy you. Tell it how to read or compute them on screen instead (read the file, use Calculator).

Rules the agent must follow, which your advice must respect: it may use only {apps} (and the open browser window); files stay in the folder {sandbox}; it never deletes, sends, pays or signs in; a system permission prompt is answered only by the user, so never advise clicking it."""


def _sandbox_names() -> set[str]:
    names = {SANDBOX.name}
    if SANDBOX.exists():
        names |= {p.name for p in SANDBOX.rglob("*") if p.is_dir()}
    return names


def snapshot() -> dict:
    """Where the windows are now and which app is in front: what `masked` needs to blank
    a screenshot taken at this moment, later (under 1 ms; the front app is known already)."""
    return {"windows": onscreen_windows(), "front": None}


def _window_id(element) -> int | None:
    """The window server's id of an Accessibility window (a private call; None without it)."""
    import ctypes

    import objc
    try:
        lib = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
        lib._AXUIElementGetWindow.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        number = ctypes.c_uint32(0)
        if lib._AXUIElementGetWindow(objc.pyobjc_id(element), ctypes.byref(number)) == 0:
            return int(number.value) or None
    except Exception:
        pass
    return None


def _edge_private(info: dict, frames: dict) -> bool:
    """Whether this Edge window (a window-server row) is an InPrivate one: by its window id
    among the app's Accessibility windows titled "... (InPrivate)"; without ids, by its
    frame, and then only if no other Edge window has the same frame (a new window opens the
    size of the one in front: the user's bookmarks bar once went out that way)."""
    import ApplicationServices as AX

    from .axtree import _attr, _frame
    from .guard import inprivate
    pid = info.get("kCGWindowOwnerPID")
    if pid not in frames:
        rows = []  # (private, window id, frame)
        try:
            app = AX.AXUIElementCreateApplication(pid)
            rows = [(inprivate(str(_attr(w, "AXTitle") or "")), _window_id(w), _frame(w))
                    for w in (_attr(app, "AXWindows") or [])]
        except Exception:
            pass
        frames[pid] = rows
    rows, number = frames[pid], info.get("kCGWindowNumber")
    if rows and all(r[1] for r in rows):
        return any(r[0] and r[1] == number for r in rows)
    b = info["kCGWindowBounds"]

    def same(f):
        return bool(f) and abs(f[0] - b["X"]) < 3 and abs(f[1] - b["Y"]) < 3 and \
            abs(f[2] - b["Width"]) < 3 and abs(f[3] - b["Height"]) < 3
    here = [r for r in rows if same(r[2])]
    return bool(here) and all(r[0] for r in here)


def masked(shot: Image.Image, width: int, height: int,
           at: dict | None = None, share=None) -> tuple[Image.Image, list[str]]:
    """The screenshot with everything outside the allowed apps' windows blanked. `at` is the
    `snapshot` taken with it (the screen as it is now, if none). Returns the image and a
    note of what was hidden."""
    windows = at["windows"] if at else onscreen_windows()
    front = (at or {}).get("front") or frontmost()[0]
    may = share or shareable  # (owner, front) -> may it be shown
    out = Image.new("RGB", shot.size, (128, 128, 128))
    draw = ImageDraw.Draw(out)
    sx, sy = shot.width / width, shot.height / height
    keep_names = _sandbox_names()
    hidden, bar = [], 25.0
    edge_frames: dict = {}  # pid -> the frames of Edge's InPrivate windows, read once
    for info in reversed(windows):  # back to front
        b = info["kCGWindowBounds"]
        if info.get("kCGWindowAlpha", 1) == 0 or b["Width"] < 4 or b["Height"] < 4:
            continue
        owner = str(info.get("kCGWindowOwnerName", ""))
        layer = info.get("kCGWindowLayer", 0)
        if owner in ("MenuBarAgent", "Window Server") and b["Y"] == 0 and b["Width"] >= width:
            bar = max(bar, b["Height"])  # the menu bar: its app menus are added at the end
            continue
        if owner == "Dock" or (owner == "Window Server" and layer >= 20):
            continue
        box = (round(b["X"] * sx), round(b["Y"] * sy),
               round((b["X"] + b["Width"]) * sx), round((b["Y"] + b["Height"]) * sy))
        box = (max(box[0], 0), max(box[1], 0), min(box[2], shot.width), min(box[3], shot.height))
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        title = str(info.get("kCGWindowName") or "")
        panel = owner.startswith("Open and Save Panel") or \
            owner == "com.apple.appkit.xpc.openAndSavePanelService"
        # The user's own Edge windows stay here; only the InPrivate one is shown. The window
        # server's name for it has no "(InPrivate)" (a live session's hosted model saw a
        # blank Edge and reloaded the page for 25 s): Accessibility's title says it.
        own_edge = share is not None and owner == "Microsoft Edge" and layer == 0 and \
            b["Width"] > 300 and not _edge_private(info, edge_frames)
        if (may(owner, front) and not own_edge) or (panel and may(front, front)):
            region = shot.crop(box)
            if owner == "Finder" and layer == 0 and title and title not in keep_names:
                small = region.resize((max(region.width // 24, 1), max(region.height // 24, 1)))
                region = small.resize(region.size, Image.NEAREST)
                hidden.append(f"a Finder window showing {title!r}, outside the task's folder, "
                              "is pixelated")
            out.paste(region, box[:2])
        else:  # over an allowed window it would show through, so blank it whatever its size
            draw.rectangle(box, fill=(128, 128, 128))
            if owner == "UserNotificationCenter":
                hidden.append("a system permission prompt (for the user only) is hidden")
            elif owner in ("Spotlight", "Siri"):
                hidden.append(f"the {owner} launcher is open and hidden")
            elif owner == front:
                hidden.append(f"the front app, {owner}, holds private things and is hidden")
    if may(front, front):  # the allowed app's menus, not the status icons on the right
        menus = (0, 0, round(shot.width * 0.5), round(bar * sy))
        out.paste(shot.crop(menus), menus[:2])
    return out, hidden


class Expert:
    def __init__(self, client, max_calls: int = 4):
        self.client, self.max_calls = client, max_calls
        self.calls = 0

    def available(self) -> bool:
        return self.calls < self.max_calls

    def advise(self, instruction: str, reason: str, actions: list[str], notes: list[str],
               context: str, shot: Image.Image, width: int, height: int,
               earlier=(), at: dict | None = None) -> dict:
        """Ask once. `earlier` is (screenshot, snapshot) of the turns before, oldest first:
        they go along at half size. Returns {"advice", "seconds", "usage", "image", "hidden"}."""
        self.calls += 1
        image, hidden = masked(shot, width, height, at)
        before = []
        for old, old_at in earlier:
            old = masked(old, width, height, old_at)[0]
            before.append(old.resize((max(width // 2, 1), max(height // 2, 1))))
        text = (f"Task: {instruction}\n\nWhy the agent asks now: {reason}\n\n"
                "Its recent actions:\n" + ("\n".join(actions[-15:]) or "(none yet)") + "\n\n"
                + ("Its notes:\n" + "\n".join(f"- {n}" for n in notes) + "\n\n" if notes else "")
                + context + ("\nHidden from you: " + "; ".join(hidden) if hidden else ""))
        parts = [{"type": "text", "text": text}]
        if before:
            parts.append({"type": "text", "text": "\n\nThe screen at its last turns, "
                          "oldest first:"})
            parts += [image_part(old) for old in before]
        parts += [{"type": "text", "text": "\n\nThe screen now:"}, image_part(image)]
        messages = [{"role": "system", "content": PROMPT.format(sandbox=SANDBOX, apps=apps_text())},
                    {"role": "user", "content": parts}]
        start = time.monotonic()
        reply = self.client.chat(messages, None)
        advice = reply.content.strip() if not reply.error or reply.content else ""
        if not advice:
            advice = f"(the expert did not answer: {reply.error})"
        return {"advice": advice, "seconds": round(time.monotonic() - start, 1),
                "usage": reply.usage, "image": image, "hidden": hidden, "reason": reason,
                "model": self.client.model, "frames": len(before) + 1}

    def ask(self, *args, **kwargs) -> "Asked":
        """`advise` on a thread: the agent goes on, or waits, as it chooses."""
        return Asked(self, args, kwargs)


class Asked:
    def __init__(self, expert: Expert, args, kwargs):
        self.advice, self.began = None, time.monotonic()
        self._thread = threading.Thread(
            target=lambda: setattr(self, "advice", expert.advise(*args, **kwargs)), daemon=True)
        self._thread.start()

    def wait(self, seconds: float, stop=None) -> dict | None:
        """The advice, or None if `seconds` pass or `stop` (an Event) is set first."""
        until = time.monotonic() + seconds
        while self._thread.is_alive() and time.monotonic() < until and \
                not (stop is not None and stop.is_set()):
            self._thread.join(0.05)
        return self.advice


def summary(consults: list[dict]) -> str:
    return json.dumps([{k: c[k] for k in ("reason", "seconds", "advice")} for c in consults],
                      ensure_ascii=False)
