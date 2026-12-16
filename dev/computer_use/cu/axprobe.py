"""Grounding on real app UIs: the targets come from macOS accessibility.

For each app, the harness opens a typical window, walks its accessibility
tree for controls that have a label (buttons, checkboxes, menu buttons, pop-up
buttons, text fields, tabs) and a frame on screen, and asks the model to click
one by its label, seeing a screenshot of the whole screen. A probe hits when
the click lands inside the control's frame. Nothing is clicked.
"""

import random
import time

import ApplicationServices as AX
from AppKit import NSRunningApplication

from . import suite
from .desktop import capture_screen, screen_points
from .model import image_part
from .native import pid_of

ROLES = {"AXButton": "button", "AXCheckBox": "checkbox", "AXMenuButton": "menu button",
         "AXPopUpButton": "pop-up button", "AXTextField": "text field", "AXRadioButton": "tab",
         "AXSearchField": "search field", "AXComboBox": "combo box"}


def _attr(element, name):
    err, value = AX.AXUIElementCopyAttributeValue(element, name, None)
    return value if err == 0 else None


def _frame(element):
    pos, size = _attr(element, "AXPosition"), _attr(element, "AXSize")
    if pos is None or size is None:
        return None
    ok1, p = AX.AXValueGetValue(pos, AX.kAXValueCGPointType, None)
    ok2, s = AX.AXValueGetValue(size, AX.kAXValueCGSizeType, None)
    if not (ok1 and ok2):
        return None
    return (p.x, p.y, s.width, s.height)


def controls(pid: int, limit: int = 3000) -> list[dict]:
    root = AX.AXUIElementCreateApplication(pid)
    windows = _attr(root, "AXWindows") or []
    queue, out = list(windows), []
    width, height = screen_points()
    while queue and limit:
        limit -= 1
        element = queue.pop(0)
        role = _attr(element, "AXRole")
        if role in ROLES:
            label = _attr(element, "AXTitle") or _attr(element, "AXDescription") or \
                _attr(element, "AXHelp") or ""
            frame = _frame(element)
            if label and frame and frame[2] >= 8 and frame[3] >= 8 and frame[0] >= 0 and \
                    frame[1] >= 0 and frame[0] + frame[2] <= width and frame[1] + frame[3] <= height:
                out.append({"role": ROLES[role], "label": str(label).strip(), "frame": frame})
        queue.extend(_attr(element, "AXChildren") or [])
    # Keep labels that name exactly one control, so the question has one answer.
    counts = {}
    for c in out:
        counts[c["label"].lower()] = counts.get(c["label"].lower(), 0) + 1
    return [c for c in out if counts[c["label"].lower()] == 1 and len(c["label"]) <= 40]


def _open(app: str, setup: str):
    suite.quit_apps()
    suite.hide_other_apps()
    suite.osascript(setup)
    time.sleep(3)
    pid = pid_of(app.replace(" Creator Studio", ""))
    NSRunningApplication.runningApplicationWithProcessIdentifier_(pid).activateWithOptions_(0)
    time.sleep(1.5)
    return pid


SCENES = [
    ("Finder", 'tell application "Finder"\nactivate\nopen (POSIX file "%s" as alias)\n'
               'set bounds of front Finder window to {100, 80, 1300, 800}\nend tell' % suite.SANDBOX),
    ("TextEdit", 'tell application "TextEdit"\nactivate\nopen (POSIX file "%s/notes.txt")\nend tell'
     % suite.SANDBOX),
    ("Calculator", 'tell application "Calculator" to activate'),
    ("Numbers Creator Studio", 'tell application "Numbers Creator Studio"\nactivate\nopen (POSIX file '
                               '"%s/budget.csv")\nend tell' % suite.SANDBOX),
    ("Keynote Creator Studio", 'tell application "Keynote Creator Studio"\nactivate\nmake new '
                               'document\nend tell'),
]


def run(run_obj, client, per_app: int = 12, seed: int = 7):
    """Ask `per_app` grounding questions in each scene; record them as probes."""
    from .desktop import system_prompt as desktop_prompt
    from .desktop import tool
    rng = random.Random(seed)
    width, height = screen_points()
    suite.build_sandbox()
    n = 0
    for app, setup in SCENES:
        pid = _open(app, setup)
        found = controls(pid)
        rng.shuffle(found)
        shot = capture_screen().resize((width, height))
        for c in found[:per_app]:
            x, y, w, h = c["frame"]
            question = f"Click the {c['label']} {c['role']} in {app.replace(' Creator Studio', '')}."
            messages = [{"role": "system", "content": desktop_prompt(width, height)},
                        {"role": "user", "content": [{"type": "text", "text": f"Task: {question} "
                         "Answer with one left_click."}, image_part(shot)]}]
            reply = client.chat(messages, [tool()])
            action = reply.action or {}
            coord = action.get("coordinate") or []
            points, hit, why = [], False, reply.error or f"no coordinate in {action}"
            if len(coord) >= 2:
                px, py = float(coord[0]) / 1000 * width, float(coord[1]) / 1000 * height
                points = [(px, py)]
                hit = x <= px <= x + w and y <= py <= y + h
                why = f"{abs(px - (x + w / 2)):.0f},{abs(py - (y + h / 2)):.0f} pt from center of a " \
                      f"{w:.0f}x{h:.0f} target"
            from .desktop import mark
            rel = run_obj.save_jpeg(mark(shot, points, (x, y, x + w, y + h)), f"ax/{n:03d}.jpg")
            run_obj.record({"kind": "probe", "task": app, "instruction": question,
                            "probe_kind": "real-ui", "target": c["label"], "hit": hit, "why": why,
                            "seconds": [reply.seconds],
                            "trace": [{"step": 0, "image": rel, "action": reply.action,
                                       "seconds": reply.seconds, "result": why,
                                       "reasoning": reply.reasoning, "content": reply.content}]})
            print(f"  {app}: {question} -> {'hit' if hit else 'MISS'} ({why})", flush=True)
            n += 1
    suite.quit_apps()
