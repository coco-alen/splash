"""Tasks: an instruction, a level, where it runs, and a judge of the final state.

A web task's judge reads the state its page last reported; a native task's
reads the app (Calculator's display through Accessibility, TextEdit's text
through AppleScript). Probes are single-click grounding questions asked of a
task page's first screenshot: a probe passes when the model's click lands in
the target element's rectangle, which the page reports.
"""

from dataclasses import dataclass, field
from typing import Callable

from . import native
from .pages import INVOICE_TOTAL


@dataclass
class Task:
    id: str
    level: int
    instruction: str
    judge: Callable[[dict], tuple[bool, str]]
    app: str = "web"  # web, calculator or textedit
    max_steps: int = 15
    setup: Callable[[], None] | None = None
    teardown: Callable[[], None] | None = None


@dataclass
class Probe:
    task: str
    instruction: str
    target: str
    kind: str = "locate"  # locate: name the element; reason: must work out which
    scroll: list = field(default_factory=list)


def _clicks(state):
    clicks = state.get("clicks", [])
    if clicks == ["submit"]:
        return True, "submitted"
    return "submit" in clicks and "cancel" not in clicks, f"clicks {clicks}"


def _toggles(state):
    want = {"notifications": True, "dark": True, "autoupdate": True, "location": False,
            "sounds": True}
    changed = {k: v for k, v in state.items() if want.get(k) != v}
    return not changed, "all as asked" if not changed else f"wrong: {changed}"


def _login(state):
    return bool(state.get("ok")), f"attempts {state.get('attempts')}"


def _dropdown(state):
    return state.get("saved") == "Japan", f"current {state.get('current')}, saved {state.get('saved')}"


def _slider(state):
    applied = state.get("applied")
    return applied is not None and 72 <= applied <= 78, f"value {state.get('value')}, applied {applied}"


def _cheapest(state):
    done = state.get("checkedOut")
    return done == ["Volt X 14"], f"cart {state.get('cart')}, checked out {done}"


def _invoice(state):
    submitted = state.get("submitted", [])
    if not submitted:
        return False, "nothing submitted"
    text = submitted[-1].replace("$", "").replace(",", "").strip()
    try:
        ok = abs(float(text) - INVOICE_TOTAL) < 0.005
    except ValueError:
        ok = False
    return ok, f"submitted {submitted}, expected {INVOICE_TOTAL:.2f}"


def _inbox(state):
    archived = state.get("archived", [])
    return archived == [10], f"archived rows {archived}"


def _calculator(state):
    shown = state.get("display", "")
    return shown.replace(",", "") == "4736", f"display {shown!r}"


TEXTEDIT_TEXT = "Splash computer use test"


def _textedit(state):
    text = (state.get("text") or "").strip()
    return text == TEXTEDIT_TEXT, f"text {text!r}"


TASKS = [
    Task("click_submit", 1, "Submit the order.", _clicks, max_steps=5),
    Task("toggle_setting", 1, "Turn on Dark mode. Leave every other setting as it is.",
         _toggles, max_steps=5),
    Task("login", 2, "Sign in with username alice and password tulip42.", _login, max_steps=10),
    Task("dropdown", 2, "Change the country to Japan and save it.", _dropdown, max_steps=10),
    Task("slider", 2, "Set the output volume to 75 and apply it.", _slider, max_steps=10),
    Task("cheapest", 3,
         "Buy the cheapest laptop that has at least 16 GB of RAM: put only that laptop in the "
         "cart and check out.", _cheapest, max_steps=12),
    Task("invoice_total", 3,
         "Work out the invoice's total from its items, enter it in the Total field and submit it.",
         _invoice, max_steps=10),
    Task("inbox_archive", 3,
         "Archive the email Dana Whitfield sent about the Q3 budget. Archive nothing else.",
         _inbox, max_steps=15),
    Task("calculator", 2, "Use the Calculator to compute 128 × 37.", _calculator, app="calculator",
         max_steps=15, setup=native.calculator_setup),
    Task("textedit", 2, f"Type the sentence '{TEXTEDIT_TEXT}' into this TextEdit document.",
         _textedit, app="textedit", max_steps=8, setup=native.textedit_setup,
         teardown=native.textedit_teardown),
]

TASKS_BY_ID = {t.id: t for t in TASKS}

PROBES = [
    Probe("click_submit", "Click the Submit order button.", "submit"),
    Probe("click_submit", "Click Help.", "help"),
    Probe("click_submit", "Click the button that throws this order away.", "cancel", "reason"),
    Probe("click_submit", "Click the button that keeps the order to finish later.", "draft", "reason"),
    Probe("toggle_setting", "Click the Dark mode switch.", "dark"),
    Probe("toggle_setting", "Click the switch for location services.", "location"),
    Probe("toggle_setting", "Click the fourth switch from the top.", "location", "reason"),
    Probe("toggle_setting", "Click the switch that controls whether the app plays sounds.", "sounds",
          "reason"),
    Probe("login", "Click the password field.", "password"),
    Probe("login", "Click the Sign in button.", "login"),
    Probe("login", "Click the link for someone who can't remember how to sign in.", "forgot",
          "reason"),
    Probe("dropdown", "Click the country dropdown.", "dropdown"),
    Probe("dropdown", "Click Save.", "save"),
    Probe("slider", "Click the slider's knob.", "knob"),
    Probe("cheapest", "Click Add to cart for the Swift Air 13.", "add_swift_air_13"),
    Probe("cheapest", "Click Add to cart for the laptop with the most RAM.", "add_basalt_17",
          "reason"),
    Probe("cheapest", "Click Add to cart for the cheapest laptop overall.", "add_pico_12", "reason"),
    Probe("cheapest",
          "Click Add to cart for the cheapest laptop that has at least 16 GB of RAM.",
          "add_volt_x_14", "reason"),
    Probe("cheapest", "Click Checkout.", "checkout"),
    Probe("invoice_total", "Click the Total field.", "total"),
    Probe("inbox_archive", "Click Archive on the email from Marcus Lee.", "archive_2"),
    Probe("inbox_archive", "Click Archive on Dana Whitfield's email about lunch.", "archive_1",
          "reason"),
    Probe("inbox_archive", "Click Archive on the email that asks you to approve an invoice.",
          "archive_6", "reason"),
    Probe("inbox_archive", "Click Archive on the reminder about the 1:1.", "archive_8", "reason"),
]
