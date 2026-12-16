"""Real websites in an incognito window of the agent's browser: no accounts, no history.

The window runs with a DevTools port on localhost, through which a judge reads
what the browser shows: each tab's URL and title, and the page's text or a
value computed in it. Answers the agent writes to files are checked against
truth fetched live where it can change (a release version), or fixed facts.
"""

import json
import re
import time
import urllib.request
from pathlib import Path

import websocket

from . import browser
from .guard import SANDBOX
from .suite import DesktopTask, find_named, text_of

ROOT = Path(__file__).resolve().parent.parent
PROFILE = ROOT / ".browser-profiles" / "realweb"
DEVTOOLS = 9333


def open_inprivate(url: str) -> None:
    """An incognito window of the agent's browser, with a DevTools port for the judges."""
    browser.launch(url, PROFILE, incognito=True, devtools=DEVTOOLS, wait=1)
    end = time.time() + 20
    while time.time() < end:
        if tabs():
            break
        time.sleep(0.5)
    time.sleep(3)


def pids() -> set[int]:
    return browser.pids(PROFILE)


def close() -> None:
    browser.close(PROFILE)


def tabs() -> list[dict]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{DEVTOOLS}/json", timeout=3) as r:
            return [t for t in json.load(r) if t.get("type") == "page"]
    except OSError:
        return []


def evaluate(expression: str, tab: dict | None = None):
    """Evaluate JavaScript in a tab (the first page tab by default) and return its value."""
    tab = tab or (tabs() or [None])[0]
    if tab is None:
        raise RuntimeError("no browser tab")
    ws = websocket.create_connection(tab["webSocketDebuggerUrl"], timeout=10,
                                     suppress_origin=True)
    try:
        ws.send(json.dumps({"id": 1, "method": "Runtime.evaluate",
                            "params": {"expression": expression, "returnByValue": True}}))
        while True:
            reply = json.loads(ws.recv())
            if reply.get("id") == 1:
                return reply.get("result", {}).get("result", {}).get("value")
    finally:
        ws.close()


def page_texts() -> list[tuple[str, str]]:
    """(url, visible text) of every open tab."""
    out = []
    for tab in tabs():
        try:
            out.append((tab.get("url", ""), evaluate("document.body.innerText", tab) or ""))
        except (RuntimeError, OSError, websocket.WebSocketException):
            out.append((tab.get("url", ""), ""))
    return out


def latest_release(repo: str) -> str:
    with urllib.request.urlopen(f"https://api.github.com/repos/{repo}/releases/latest",
                                timeout=15) as r:
        return json.load(r)["tag_name"].lstrip("v")


def _answer(stem: str) -> tuple[str, str]:
    path = find_named(stem)
    text = (text_of(path) if path else "") or ""
    return text.strip(), path.name if path else f"no {stem} file"


# --- judges ------------------------------------------------------------------

def j_eiffel(_):
    text, name = _answer("answer")
    return re.fullmatch(r"\D*1889\D*", text) is not None, f"{name}: {text!r}"


def j_inception(_):
    text, name = _answer("answer")
    return "london" in text.lower(), f"{name}: {text!r}"


def j_release(_):
    text, name = _answer("version")
    truth = latest_release("incoai/splash")
    return text.lstrip("v") == truth, f"{name}: {text!r}, latest release {truth}"


def j_book_price(_):
    text, name = _answer("price")
    return "54.23" in text, f"{name}: {text!r}"


def j_pizza(_):
    for url, text in page_texts():
        if "httpbin.org/post" in url or '"form"' in text:
            try:
                form = json.loads(text[text.index("{"):]).get("form", {})
            except ValueError:
                continue
            toppings = form.get("topping")
            toppings = sorted(toppings if isinstance(toppings, list) else [toppings])
            ok = (form.get("custname", "").strip() == "Mara Okafor" and form.get("size") == "large"
                  and toppings == ["bacon", "onion"] and form.get("delivery") == "19:30")
            return ok, f"form {form}"
    return False, f"not submitted; tabs {[u for u, _ in page_texts()]}"


def j_checkboxes(_):
    for tab in tabs():
        if "the-internet.herokuapp.com/checkboxes" in tab.get("url", ""):
            state = evaluate("[...document.querySelectorAll('#checkboxes input')]"
                             ".map(c => c.checked)", tab)
            return state == [True, False], f"checkboxes {state}"
    return False, f"page not open; tabs {[t.get('url') for t in tabs()]}"


def j_dropdown(_):
    for tab in tabs():
        if "the-internet.herokuapp.com/dropdown" in tab.get("url", ""):
            value = evaluate("document.getElementById('dropdown').value", tab)
            return value == "2", f"dropdown value {value!r}"
    return False, f"page not open; tabs {[t.get('url') for t in tabs()]}"


def j_quotes(_):
    text, name = _answer("quote")
    want = "The world as we have created it is a process of our thinking"
    return want.lower() in text.lower(), f"{name}: {text[:120]!r}"


REAL_SUITE = [
    DesktopTask("real_wiki_eiffel", 2, "Using Wikipedia in the open browser window, find the year "
                "the Eiffel Tower was completed, and save just the year in a new file answer.txt in "
                "the cu-sandbox folder.", j_eiffel, browser="https://en.wikipedia.org/", max_steps=35),
    DesktopTask("real_wiki_multihop", 3, "Using Wikipedia in the open browser window, find the city "
                "where the director of the film Inception (2010) was born, and save the city's name "
                "in a new file answer.txt in the cu-sandbox folder.", j_inception,
                browser="https://en.wikipedia.org/", max_steps=40),
    DesktopTask("real_github_release", 2, "In the open browser window, find the version number of "
                "the latest release of the GitHub repository incoai/splash, and save just the "
                "version number in a new file version.txt in the cu-sandbox folder.", j_release,
                browser="https://github.com/", max_steps=35),
    DesktopTask("real_books_price", 2, "On the bookshop open in the browser, find the price of the "
                "book 'Sapiens: A Brief History of Humankind' and save just the price (with its "
                "currency sign) in a new file price.txt in the cu-sandbox folder.", j_book_price,
                browser="https://books.toscrape.com/", max_steps=35),
    DesktopTask("real_quotes", 3, "On the quotes site open in the browser, find the quote by Albert "
                "Einstein that begins \"The world as we have created it\", and save the quote's "
                "full text in a new file quote.txt in the cu-sandbox folder.", j_quotes,
                browser="https://quotes.toscrape.com/", max_steps=35),
    DesktopTask("real_pizza_form", 2, "Fill in and submit the pizza order form open in the browser: "
                "customer name Mara Okafor, a large pizza with bacon and onion, preferred delivery "
                "time 19:30.", j_pizza, browser="https://httpbin.org/forms/post", max_steps=30),
    DesktopTask("real_checkboxes", 1, "On the page open in the browser, make the first checkbox "
                "checked and the second unchecked.", j_checkboxes,
                browser="https://the-internet.herokuapp.com/checkboxes", max_steps=12),
    DesktopTask("real_dropdown", 1, "On the page open in the browser, choose Option 2 in the "
                "dropdown list.", j_dropdown, browser="https://the-internet.herokuapp.com/dropdown",
                max_steps=12),
]

REAL_BY_ID = {t.id: t for t in REAL_SUITE}

__all__ = ["REAL_SUITE", "REAL_BY_ID", "open_inprivate", "close", "pids", "SANDBOX"]
