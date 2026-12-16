"""Native macOS apps as task environments: setup, and reading their state."""

import subprocess
import time

import ApplicationServices as AX
from AppKit import NSRunningApplication


def osascript(script: str) -> str:
    out = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=20)
    if out.returncode:
        raise RuntimeError(out.stderr.strip())
    return out.stdout.strip()


def pid_of(name: str) -> int | None:
    """By pgrep: NSWorkspace's list only updates on a run loop, which a script has not."""
    out = subprocess.run(["pgrep", "-x", name], capture_output=True, text=True).stdout.split()
    return int(out[0]) if out else None


def activate(pid: int) -> None:
    app = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
    if app is not None:
        app.activateWithOptions_(0)


def _attr(element, name):
    err, value = AX.AXUIElementCopyAttributeValue(element, name, None)
    return value if err == 0 else None


def static_texts(pid: int, limit: int = 400) -> list[str]:
    """Every AXStaticText value in the app's windows, breadth first."""
    root = AX.AXUIElementCreateApplication(pid)
    queue, out = [root], []
    while queue and limit:
        limit -= 1
        element = queue.pop(0)
        if _attr(element, "AXRole") == "AXStaticText":
            value = _attr(element, "AXValue")
            if value:
                out.append(str(value))
        queue.extend(_attr(element, "AXChildren") or [])
    return out


def calculator_setup() -> None:
    osascript('tell application "Calculator" to activate')
    time.sleep(1.0)


def calculator_state() -> dict:
    pid = pid_of("Calculator")
    texts = static_texts(pid) if pid else []
    # The display is the last number-like text: the result line sits below the expression.
    numbers = [t.replace("‎", "").strip() for t in texts]
    numbers = [t for t in numbers if t.replace(",", "").replace(".", "").lstrip("-").isdigit()]
    return {"display": numbers[-1] if numbers else "", "texts": texts[:20]}


def textedit_setup() -> None:
    osascript('tell application "TextEdit"\nactivate\nmake new document\nend tell')
    time.sleep(1.0)


def textedit_state() -> dict:
    try:
        return {"text": osascript('tell application "TextEdit" to get text of front document')}
    except RuntimeError as error:
        return {"error": str(error)}


def textedit_teardown() -> None:
    try:
        osascript('tell application "TextEdit" to close front document saving no')
    except RuntimeError:
        pass


NATIVE_APPS = {
    "calculator": ("Calculator", calculator_state),
    "textedit": ("TextEdit", textedit_state),
}
