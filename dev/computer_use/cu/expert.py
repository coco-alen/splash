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
import time

from PIL import Image, ImageDraw

from .guard import APPS, SANDBOX, frontmost, onscreen_windows
from .model import image_part

PROMPT = """You advise a small computer-use agent that operates a macOS desktop. It does the clicking and typing itself; you only give advice in words. It asked for your help because it is stuck. You get the task, its recent actions with their results, its notes, why it is asking, and the screen now. Only windows of the apps it may use are shown; grey areas are hidden from you on purpose (other apps, the desktop, system prompts) and pixelated windows show folders outside the task's folder.

Answer in at most 6 short lines:
1. What the screen shows and what went wrong, in one or two sentences.
2. The next 1 to 3 actions, each naming the visible element by its label or text and where it is (for example: click the "Save" button at the bottom right of the dialog; press cmd+shift+g and type the path). Prefer keyboard shortcuts and typing over hunting for small controls.
3. If the task is already complete, say "The task is complete" and why. If it truly cannot be done, say "The task is impossible" and why.
macOS facts small models get wrong: Finder cannot cut files (cmd+x does nothing to them); to move files select them, cmd+c, open the target folder, cmd+alt+v (cmd+v copies). Pasting goes into the folder the window shows, not a selected folder. Never give figures or results of your own (a sum, a size, a name read off a small screenshot): you may misread or miscount, and the agent would copy you. Tell it how to read or compute them on screen instead (read the file, use Calculator).

Rules the agent must follow, which your advice must respect: it may use only Finder, TextEdit, Calculator, Preview, Numbers, Pages, Keynote and the open browser window; files stay in the folder {sandbox}; it never deletes, sends, pays or signs in; a system permission prompt is answered only by the user, so never advise clicking it."""


def _sandbox_names() -> set[str]:
    names = {SANDBOX.name}
    if SANDBOX.exists():
        names |= {p.name for p in SANDBOX.rglob("*") if p.is_dir()}
    return names


def masked(shot: Image.Image, width: int, height: int) -> tuple[Image.Image, list[str]]:
    """The screenshot (already in screen points) with everything outside the allowed apps'
    windows blanked. Returns the image and a note of what was hidden."""
    out = Image.new("RGB", shot.size, (128, 128, 128))
    draw = ImageDraw.Draw(out)
    sx, sy = shot.width / width, shot.height / height
    keep_names = _sandbox_names()
    hidden, bar = [], 25.0
    for info in reversed(onscreen_windows()):  # back to front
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
        if owner in APPS or owner.startswith("Open and Save Panel") or \
                owner == "com.apple.appkit.xpc.openAndSavePanelService":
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
    if frontmost()[0] in APPS:  # the allowed app's menus, not the status icons on the right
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
               context: str, shot: Image.Image, width: int, height: int) -> dict:
        """Ask once. Returns {"advice", "seconds", "usage", "image", "hidden"}."""
        self.calls += 1
        image, hidden = masked(shot, width, height)
        text = (f"Task: {instruction}\n\nWhy the agent asks now: {reason}\n\n"
                "Its recent actions:\n" + ("\n".join(actions[-15:]) or "(none yet)") + "\n\n"
                + ("Its notes:\n" + "\n".join(f"- {n}" for n in notes) + "\n\n" if notes else "")
                + context + ("\nHidden from you: " + "; ".join(hidden) if hidden else "")
                + "\n\nThe screen now:")
        messages = [{"role": "system", "content": PROMPT.format(sandbox=SANDBOX)},
                    {"role": "user", "content": [{"type": "text", "text": text},
                                                 image_part(image)]}]
        start = time.monotonic()
        reply = self.client.chat(messages, None)
        advice = reply.content.strip() if not reply.error or reply.content else ""
        if not advice:
            advice = f"(the expert did not answer: {reply.error})"
        return {"advice": advice, "seconds": round(time.monotonic() - start, 1),
                "usage": reply.usage, "image": image, "hidden": hidden, "reason": reason,
                "model": self.client.model}


def summary(consults: list[dict]) -> str:
    return json.dumps([{k: c[k] for k in ("reason", "seconds", "advice")} for c in consults],
                      ensure_ascii=False)
