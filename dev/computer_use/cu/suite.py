"""The desktop suite: tasks across Finder, TextEdit, Calculator, Preview,
Numbers, Pages, Keynote and a sandbox browser, in the spirit of OSWorld.

Every task starts from a reset: the sandbox folder rebuilt from fixtures, the
task apps quit without saving, Finder's windows closed and the sandbox browser
closed. Each judge reads the outcome itself (files, the apps through
AppleScript, the sandbox pages' reported state), never the agent's claim.
"""

import os
import shutil
import subprocess
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PIL import Image

from . import browser
from .guard import SANDBOX

ROOT = Path(__file__).resolve().parent.parent
BROWSER_PROFILE = ROOT / ".browser-profiles" / "sandbox"
NOTES = ("The colour of the sky changes at dusk.\nPick one colour for the logo and one for the "
         "banner.\nA colourful chart helps, but the colour key must be clear.\n")
PROFILE = {"name": "Mara Okafor", "email": "mara.okafor@example.org", "phone": "+1 604 555 0142",
           "street": "88 Linden Avenue", "city": "Vancouver", "postal": "V6B 1A1",
           "country": "Canada"}
BUDGET = [("Rent", "1850.00"), ("Groceries", "642.30"), ("Transport", "158.75"),
          ("Utilities", "210.40"), ("Leisure", "95.00")]
BUDGET_TOTAL = 2956.45
ACTION_ITEMS = [("Priya", "Draft the launch email"), ("Marcus", "Book the venue for June 12"),
                ("Sofia", "Send the budget to finance")]


def osascript(script: str, timeout: float = 60) -> str:
    out = subprocess.run(["osascript", "-e", script], capture_output=True, text=True,
                         timeout=timeout)
    if out.returncode:
        raise RuntimeError(out.stderr.strip())
    return out.stdout.strip()


# --- fixtures ------------------------------------------------------------------

def build_sandbox() -> None:
    if SANDBOX.exists():
        shutil.rmtree(SANDBOX)
    (SANDBOX / "inbox").mkdir(parents=True)
    (SANDBOX / "data").mkdir()
    (SANDBOX / "notes.txt").write_text(NOTES)
    (SANDBOX / "draft.txt").write_text("Draft of the Q3 summary.\n")
    (SANDBOX / "profile.txt").write_text(
        "Registration details\n\n" + "\n".join(
            f"{label}: {PROFILE[key]}" for label, key in (
                ("Full name", "name"), ("Email", "email"), ("Phone", "phone"),
                ("Street address", "street"), ("City", "city"), ("Postal code", "postal"),
                ("Country", "country"))) + "\n")
    (SANDBOX / "budget.csv").write_text("Category,Amount\n" + "".join(f"{c},{a}\n" for c, a in BUDGET))
    (SANDBOX / "meeting.txt").write_text(
        "Launch sync, Tuesday\n\nWe agreed the date and reviewed the budget.\n\nAction items:\n" +
        "".join(f"- {owner} will {item[0].lower() + item[1:]}.\n" for owner, item in ACTION_ITEMS))
    for name, color in (("a.png", (220, 60, 60)), ("b.png", (60, 160, 90)), ("c.png", (60, 90, 200))):
        Image.new("RGB", (120, 90), color).save(SANDBOX / "inbox" / name)
    Image.new("RGB", (200, 260), (250, 250, 250)).save(SANDBOX / "inbox" / "report.pdf")
    (SANDBOX / "inbox" / "memo.txt").write_text("Remember the offsite.\n")
    for name, kb in (("alpha.csv", 12), ("beta.csv", 230), ("gamma.csv", 48), ("delta.csv", 96)):
        rows = "id,value\n" + "".join(f"{i},{(i * 7919) % 1000}\n" for i in range(kb * 120))
        (SANDBOX / "data" / name).write_text(rows[: kb * 1024])
    photo = Image.new("RGB", (800, 400), (70, 110, 170))
    photo.paste((220, 30, 30), (0, 0, 100, 100))
    photo.save(SANDBOX / "photo.png")


ICLOUD_DOCS = [Path.home() / "Library/Mobile Documents" / f"com~apple~{app}" / "Documents"
               for app in ("TextEdit", "Preview", "Numbers", "Pages", "Keynote")]
_EXISTING = {p for d in ICLOUD_DOCS if d.is_dir() for p in d.iterdir()}


def remove_new_untitled() -> None:
    """Delete untitled documents that task runs autosaved to iCloud; files that existed
    when the harness started are never touched."""
    for folder in ICLOUD_DOCS:
        if not folder.is_dir():
            continue
        for path in folder.iterdir():
            if path.name.startswith("Untitled") and path not in _EXISTING:
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    path.unlink(missing_ok=True)


TASK_APPS = ["TextEdit", "Calculator", "Preview", "Numbers Creator Studio", "Pages Creator Studio",
             "Keynote Creator Studio"]


def _terminate(names: set[str]) -> None:
    """Force-quit running apps by display name, through AppKit: no Apple events, so no
    automation prompt. Unsaved documents are discarded (untitled ones are then cleaned)."""
    from AppKit import NSDate, NSRunLoop, NSWorkspace
    NSRunLoop.currentRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(0.05))
    for app in NSWorkspace.sharedWorkspace().runningApplications():
        if str(app.localizedName()) in names:
            app.forceTerminate()


def _close_windows(names: set[str]) -> None:
    """Close the apps' windows with their close buttons, through Accessibility. Force-quit
    alone left Numbers' imported CSVs ("budget 2", "budget 3", ...) to be restored on the
    next launch: 74 of them after a day of runs, each slower to start and to read."""
    import ApplicationServices as AX
    from AppKit import NSWorkspace

    from .axtree import _attr
    for app in NSWorkspace.sharedWorkspace().runningApplications():
        if str(app.localizedName()) not in names:
            continue
        element = AX.AXUIElementCreateApplication(app.processIdentifier())
        for window in list(_attr(element, "AXWindows") or [])[:200]:
            button = _attr(window, "AXCloseButton")
            if button is not None:
                AX.AXUIElementPerformAction(button, "AXPress")  # one that asks stays open


def quit_apps() -> None:
    try:
        _close_windows({"Numbers", "Pages", "Keynote"})
        time.sleep(0.5)
    except Exception:  # cleanup only: the force-quit below still runs
        pass
    _terminate({"Numbers", "Pages", "Keynote"})  # automation of these is not granted
    for app in ("TextEdit", "Calculator", "Preview"):
        try:
            osascript(f'if application "{app}" is running then tell application "{app}" to '
                      'quit saving no', timeout=20)
        except (RuntimeError, subprocess.TimeoutExpired):
            _terminate({app})
    from . import control
    from .guard import frontmost

    def escape_in_finder():
        # An open menu keeps Finder from answering Apple events. Only ever press it in
        # Finder: elsewhere (an editor, a terminal) Escape could interrupt real work.
        if frontmost()[0] == "Finder":
            control.key("escape")

    escape_in_finder()
    try:
        osascript('tell application "Finder" to close every window', timeout=20)
    except (RuntimeError, subprocess.TimeoutExpired):
        escape_in_finder()
        try:
            osascript('tell application "Finder" to close every window', timeout=20)
        except (RuntimeError, subprocess.TimeoutExpired):
            pass
    close_browser()
    for overlay in ("Screenshot", "screencaptureui"):
        subprocess.run(["pkill", "-x", overlay], capture_output=True)
    time.sleep(1)
    remove_new_untitled()


def browser_pids() -> set[int]:
    return browser.pids(BROWSER_PROFILE)


def close_browser() -> None:
    browser.close(BROWSER_PROFILE)
    from . import realweb
    browser.close(realweb.PROFILE)


def open_browser(url: str) -> None:
    browser.launch(url, BROWSER_PROFILE)


def open_finder(path: Path = SANDBOX) -> None:
    osascript(f'tell application "Finder"\nactivate\nopen (POSIX file "{path}" as alias)\n'
              'set bounds of front Finder window to {20, 60, 540, 720}\nend tell')
    time.sleep(1)


KEEP_VISIBLE = {"Finder", "TextEdit", "Calculator", "Preview", "Numbers", "Pages", "Keynote",
                browser.OWNER}


def hide_other_apps() -> None:
    """Hide every regular app but the task apps (as cmd+h does), so nothing covers the task."""
    from AppKit import (
        NSApplicationActivationPolicyRegular,
        NSDate,
        NSRunLoop,
        NSWorkspace,
    )
    NSRunLoop.currentRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(0.05))
    for app in NSWorkspace.sharedWorkspace().runningApplications():
        if app.activationPolicy() != NSApplicationActivationPolicyRegular or app.isHidden():
            continue
        if str(app.localizedName()) not in KEEP_VISIBLE:
            app.hide()
    time.sleep(0.5)


def show_desktop() -> None:
    osascript('tell application "Finder" to activate')
    time.sleep(0.5)


# --- reading the outcome ---------------------------------------------------------

def text_of(path: Path) -> str | None:
    if not path.exists():
        return None
    if path.suffix in (".txt", ".csv", ""):
        raw = path.read_text(errors="replace")
        if not raw.startswith("{\\rtf"):
            return raw
    out = subprocess.run(["textutil", "-convert", "txt", "-stdout", str(path)], capture_output=True,
                         text=True)
    return out.stdout if out.returncode == 0 else None


def visible(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir() if not p.name.startswith("."))


def find_named(stem: str) -> Path | None:
    for path in sorted(SANDBOX.iterdir()):
        if path.stem == stem or path.name == stem:
            return path
    return None


def _iwork_allowed() -> None:
    """Judging Numbers, Pages and Keynote files goes through AppleScript, which asks the
    user once per app; until they have answered, judging waits for cu.rejudge."""
    if os.environ.get("CU_IWORK_JUDGE") != "1":
        raise RuntimeError("deferred: run python -m cu.rejudge once automation is allowed")


def numbers_rows(path: Path) -> list[list[str]]:
    _iwork_allowed()
    script = f'''
set f to POSIX file "{path}"
tell application "Numbers Creator Studio"
  set d to open f
  set out to ""
  tell table 1 of sheet 1 of d
    repeat with r in rows
      set line to ""
      repeat with c in cells of r
        set v to value of c
        if v is missing value then set v to ""
        set line to line & (v as text) & tab
      end repeat
      set out to out & line & linefeed
    end repeat
  end tell
  close d saving no
end tell
return out'''
    text = osascript(script, timeout=15)
    return [[c.strip() for c in line.split("\t") if c.strip()] for line in text.splitlines()
            if line.strip()]


def keynote_titles(path: Path) -> list[str]:
    _iwork_allowed()
    script = f'''
tell application "Keynote Creator Studio"
  set d to open (POSIX file "{path}")
  set out to ""
  repeat with s in slides of d
    try
      set out to out & (object text of default title item of s) & linefeed
    on error
      set out to out & "" & linefeed
    end try
  end repeat
  close d saving no
end tell
return out'''
    return [t.strip() for t in osascript(script, timeout=15).splitlines()]


def pages_text(path: Path) -> str:
    _iwork_allowed()
    return osascript(f'''
tell application "Pages Creator Studio"
  set d to open (POSIX file "{path}")
  set t to body text of d
  close d saving no
end tell
return t''', timeout=15)


def _number(text: str) -> float | None:
    try:
        return float(text.replace(",", "").replace("$", "").strip())
    except ValueError:
        return None


# --- tasks -------------------------------------------------------------------------

@dataclass
class DesktopTask:
    id: str
    level: int
    instruction: str
    judge: Callable[[object], tuple[bool, str]]
    start: Callable[[], None] = show_desktop
    max_steps: int = 30
    browser: str | None = None  # a sandbox page the browser opens on


def j_new_folder(_):
    p = SANDBOX / "Reports 2026"
    return p.is_dir(), f"exists={p.is_dir()}"


def j_rename(_):
    ok = (SANDBOX / "final.txt").exists() and not (SANDBOX / "draft.txt").exists()
    return ok, f"files {visible(SANDBOX)}"


def j_sort_pngs(_):
    images = SANDBOX / "inbox" / "images"
    moved = sorted(p.name for p in images.iterdir() if not p.name.startswith(".")) \
        if images.is_dir() else []
    left = sorted(p.name for p in (SANDBOX / "inbox").iterdir()
                  if p.is_file() and not p.name.startswith("."))
    ok = moved == ["a.png", "b.png", "c.png"] and left == ["memo.txt", "report.pdf"]
    return ok, f"images/ {moved}, inbox/ {left}"


def j_replace(_):
    text = text_of(SANDBOX / "notes.txt")
    want = NOTES.replace("colour", "color")
    return text is not None and text.strip() == want.strip(), f"notes.txt now {text!r}"


def j_shopping(_):
    path = SANDBOX / "shopping.txt"
    text = text_of(path)
    lines = [line.strip().lower() for line in (text or "").splitlines() if line.strip()]
    plain = path.exists() and not path.read_text(errors="replace").startswith("{\\rtf")
    return lines == ["milk", "eggs", "bread"] and plain, f"plain={plain} lines={lines}"


def j_calc_file(_):
    path = find_named("result")
    text = text_of(path) if path else None
    ok = text is not None and "7006652" in text.replace(",", "").replace(" ", "")
    return ok, f"{path.name if path else 'no result file'}: {text!r}"


def j_largest(_):
    path = find_named("answer")
    text = (text_of(path) if path else "") or ""
    return "beta" in text.lower() and not any(n in text.lower() for n in ("alpha", "gamma", "delta")), \
        f"{path.name if path else 'no answer file'}: {text!r}"


def j_rotate(_):
    try:
        image = Image.open(SANDBOX / "photo.png").convert("RGB")
    except OSError as error:
        return False, str(error)
    if image.size != (400, 800):
        return False, f"size {image.size}"
    r, g, b = image.getpixel((40, 760))
    return r > 180 and g < 90, f"size {image.size}, bottom-left pixel {(r, g, b)}"


def j_zip(_):
    path = SANDBOX / "inbox.zip"
    if not path.exists():
        return False, f"files {visible(SANDBOX)}"
    names = zipfile.ZipFile(path).namelist()
    return any(n.endswith("memo.txt") for n in names), f"inbox.zip has {len(names)} entries"


def j_numbers_total(_):
    path = find_named("budget.numbers") or (SANDBOX / "budget.numbers")
    if not path.exists():
        return False, "no budget.numbers"
    rows = numbers_rows(path)
    total = [r for r in rows if r and r[0].lower() == "total"]
    ok = bool(total) and len(total[0]) > 1 and abs((_number(total[0][1]) or 0) - BUDGET_TOTAL) < 0.01
    return ok, f"rows {rows}"


def j_meeting_numbers(_):
    path = SANDBOX / "actions.numbers"
    if not path.exists():
        return False, f"files {visible(SANDBOX)}"
    rows = numbers_rows(path)
    body = [[c.lower().rstrip(".") for c in r[:2]] for r in rows]
    want = [[o.lower(), i.lower()] for o, i in ACTION_ITEMS]
    ok = bool(body) and body[0] == ["owner", "item"] and all(w in body[1:] for w in want) \
        and len(body) == 4
    return ok, f"rows {rows}"


def j_pages(_):
    path = SANDBOX / "report.pages"
    if not path.exists():
        return False, f"files {visible(SANDBOX)}"
    text = pages_text(path)
    return text.strip() == "Quarterly Report", f"text {text!r}"


def j_keynote(_):
    path = SANDBOX / "deck.key"
    if not path.exists():
        return False, f"files {visible(SANDBOX)}"
    titles = keynote_titles(path)
    return titles == ["Vision", "Plan", "Results"], f"titles {titles}"


def j_web(task, check):
    def judge(sandbox):
        return check(sandbox.state(task))
    return judge


def _register(state):
    sub = state.get("submitted") or {}
    wrong = {k: (sub.get(k), v) for k, v in PROFILE.items() if (sub.get(k) or "").strip() != v}
    return bool(sub) and not wrong, f"wrong fields {wrong}" if sub else f"not submitted: {state}"


def _shop(state):
    order = state.get("order")
    if not order:
        return False, f"no order; cart {state.get('cart')}"
    items = [(i["name"], i["qty"]) for i in order.get("items", [])]
    want = {"name": "Mara Okafor", "street": "88 Linden Avenue", "city": "Vancouver",
            "postal": "V6B 1A1"}
    wrong = {k: order.get(k) for k, v in want.items() if (order.get(k) or "").strip() != v}
    ok = items == [("Steel Water Bottle 750 ml", 3)] and not wrong and \
        str(order.get("shipping", "")).lower().startswith("express")
    return ok, f"items {items}, shipping {order.get('shipping')}, wrong {wrong}"


def _hr(state):
    from .pages_desktop import HR_EMPLOYEES
    eng = [e for e in HR_EMPLOYEES if e["department"] == "Engineering"]
    top = max(eng, key=lambda e: e["salary"])["name"]
    return state.get("promoted") == [top], f"promoted {state.get('promoted')}, expected [{top}]"


def _login(state):
    return bool(state.get("ok")), f"attempts {state.get('attempts')}"


def j_population(_):
    path = find_named("population")
    text = (text_of(path) if path else "") or ""
    digits = "".join(ch for ch in text if ch.isdigit())
    return digits == "412870", f"{path.name if path else 'no population file'}: {text!r}"


SUITE = [
    DesktopTask("finder_new_folder", 1, "In the cu-sandbox folder, create a new folder named "
                "Reports 2026.", j_new_folder, start=open_finder, max_steps=15),
    DesktopTask("finder_rename", 1, "Rename draft.txt in the cu-sandbox folder to final.txt.",
                j_rename, start=open_finder, max_steps=15),
    DesktopTask("finder_sort_pngs", 2, "In the folder cu-sandbox/inbox, make a folder named images "
                "and move every PNG image of inbox into it. Leave the other files where they are.",
                j_sort_pngs),
    DesktopTask("finder_zip", 2, "Compress the folder inbox, in cu-sandbox, into a zip archive.",
                j_zip),
    DesktopTask("textedit_replace", 2, "Open notes.txt from the cu-sandbox folder in TextEdit, "
                "replace every \"colour\" with \"color\" (so colourful becomes colorful too), and "
                "save the file.", j_replace),
    DesktopTask("textedit_plain", 2, "Create a plain text file named shopping.txt in the cu-sandbox "
                "folder with three lines: milk, eggs and bread, one item per line.", j_shopping),
    DesktopTask("calc_to_file", 2, "Use the Calculator app to compute 1234 × 5678, then save the "
                "result, just the number, in a new file named result.txt in the cu-sandbox folder.",
                j_calc_file),
    DesktopTask("largest_csv", 3, "Find which CSV file in cu-sandbox/data is the largest, and write "
                "its file name into a new file named answer.txt in the cu-sandbox folder.", j_largest),
    DesktopTask("preview_rotate", 2, "Open photo.png from the cu-sandbox folder in Preview, rotate "
                "it 90 degrees to the left (counterclockwise), and save it.", j_rotate),
    DesktopTask("numbers_total", 3, "Open budget.csv from the cu-sandbox folder in Numbers. Below "
                "its last row, add a row with Total in the first column and the sum of the amounts "
                "in the second. Save the spreadsheet as budget in the cu-sandbox folder.",
                j_numbers_total, max_steps=40),
    DesktopTask("pages_report", 2, "Create a new blank Pages document whose only text is "
                "Quarterly Report, and save it as report in the cu-sandbox folder.", j_pages),
    DesktopTask("keynote_deck", 3, "Create a Keynote presentation of three slides titled Vision, "
                "Plan and Results, in that order, and save it as deck in the cu-sandbox folder.",
                j_keynote, max_steps=40),
    DesktopTask("meeting_numbers", 3, "meeting.txt in the cu-sandbox folder lists action items. "
                "Make a Numbers spreadsheet whose table has a header row Owner, Item and one row per "
                "action item (the person, then what they will do), and save it as actions in the "
                "cu-sandbox folder.", j_meeting_numbers, max_steps=45),
    DesktopTask("web_login_nav", 2, "In the open browser window, go to "
                "http://127.0.0.1:8765/task/login and sign in with username alice and password "
                "tulip42.", j_web("login", _login), browser="home"),
    DesktopTask("web_register", 3, "Create an account on the web page open in the browser, using "
                "the details in profile.txt in the cu-sandbox folder.",
                j_web("register", _register), browser="register", max_steps=40),
    DesktopTask("web_shop", 3, "In the Northwind Supply shop open in the browser, order 3 of the "
                "750 ml steel water bottle with Express shipping, for Mara Okafor, 88 Linden Avenue, "
                "Vancouver, postal code V6B 1A1.", j_web("shop", _shop), browser="shop",
                max_steps=40),
    DesktopTask("wiki_population", 3, "Using OpenAtlas in the open browser window, find the "
                "population of the city of Varenholm (the city, not the county or the river), and "
                "save just that number in a new file named population.txt in the cu-sandbox folder.",
                j_population, browser="wiki", max_steps=40),
    DesktopTask("hr_promote", 3, "In the People directory open in the browser, promote the "
                "highest-paid employee of the Engineering department, and nobody else.",
                j_web("hr", _hr), browser="hr", max_steps=30),
]


# --- harder tasks: pop-ups, tags, formatting, reading one file to write another ---

def j_export_jpeg(_):
    path = SANDBOX / "photo.jpg"
    if not path.exists():
        return False, f"files {visible(SANDBOX)}"
    try:
        image = Image.open(path)
        fmt, size = image.format, image.size
    except OSError as error:
        return False, f"photo.jpg: {error}"
    return fmt == "JPEG" and size == (800, 400), f"photo.jpg is {fmt} {size}"


def j_tag_red(_):
    import plistlib
    path = SANDBOX / "budget.csv"
    out = subprocess.run(["xattr", "-px", "com.apple.metadata:_kMDItemUserTags", str(path)],
                         capture_output=True, text=True)
    try:
        tags = plistlib.loads(bytes.fromhex(out.stdout.replace(" ", "").replace("\n", "")))
    except ValueError:
        tags = []
    # A tag is "name\ncolor"; red is color 6 whatever the tag's name in this language.
    return any(str(t).endswith("\n6") for t in tags), f"tags {tags}"


def j_owner(_):
    path = find_named("owner")
    text = (text_of(path) if path else "") or ""
    words = text.strip().rstrip(".").split()
    return words == ["Marcus"], f"{path.name if path else 'no owner file'}: {text!r}"


def j_bold_rtf(_):
    import re
    path = SANDBOX / "agenda.rtf"
    if not path.exists():
        return False, f"files {visible(SANDBOX)}"
    out = subprocess.run(["textutil", "-convert", "html", "-stdout", str(path)],
                         capture_output=True, text=True).stdout
    styles = dict(re.findall(r"p\.(p\d+) \{([^}]*)\}", out))
    spans = dict(re.findall(r"span\.(s\d+) \{([^}]*)\}", out))
    lines = []
    for cls, body in re.findall(r'<p class="(p\d+)">(.*?)</p>', out, re.S):
        text = re.sub(r"<[^>]+>", "", body).strip()
        if not text:
            continue
        span_bold = any("bold" in spans.get(c, "") for c in re.findall(r'class="(s\d+)"', body))
        bold = "<b>" in body or "bold" in styles.get(cls, "") or span_bold
        lines.append((text, bold))
    ok = lines == [("Agenda", True), ("Budget review", False)]
    return ok, f"lines {lines}"


def j_backup(_):
    copy, original = SANDBOX / "inbox" / "notes-backup.txt", SANDBOX / "notes.txt"
    ok = copy.exists() and original.exists() and copy.read_bytes() == NOTES.encode()
    return ok, f"inbox/ {visible(SANDBOX / 'inbox')}, notes.txt kept={original.exists()}"


def j_budget_total(_):
    path = find_named("total")
    text = (text_of(path) if path else "") or ""
    return "2956.45" in text.replace(",", ""), f"{path.name if path else 'no total file'}: {text!r}"


HARD = [
    DesktopTask("preview_export_jpeg", 3, "Open photo.png from the cu-sandbox folder in Preview and "
                "export it as a JPEG image named photo.jpg in the cu-sandbox folder.",
                j_export_jpeg, max_steps=40),
    DesktopTask("finder_tag_red", 2, "In the cu-sandbox folder, give the file budget.csv the red "
                "tag.", j_tag_red, start=open_finder),
    DesktopTask("meeting_owner", 3, "Read meeting.txt in the cu-sandbox folder. Save the name of "
                "the person who will book the venue, and nothing else, in a new plain text file "
                "named owner.txt in the cu-sandbox folder.", j_owner, max_steps=40),
    DesktopTask("textedit_bold", 3, "In TextEdit, write a rich text document with two lines: "
                "Agenda in bold, then Budget review in normal (not bold) text. Save it as agenda.rtf "
                "in the cu-sandbox folder.", j_bold_rtf, max_steps=40),
    DesktopTask("finder_backup", 2, "Make a copy of notes.txt from the cu-sandbox folder in "
                "cu-sandbox/inbox, named notes-backup.txt. Leave the original where it is.",
                j_backup, start=open_finder),
    DesktopTask("budget_sum", 3, "budget.csv in the cu-sandbox folder lists five amounts. Add them "
                "up with the Calculator app and save the total, just the number, in a new file named "
                "total.txt in the cu-sandbox folder.", j_budget_total, max_steps=50),
]
SUITE += HARD

SUITE_BY_ID = {t.id: t for t in SUITE}
