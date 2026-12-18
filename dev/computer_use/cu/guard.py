"""What a desktop agent may touch.

An action is allowed only when it lands on an allowlisted app (or the system
UI that launches and serves them: Dock, Spotlight, menus, open and save
panels). Typing and keys go to the frontmost app, so that app must be
allowlisted too, and the frontmost window must not belong to a denied app
(terminals, editors, mail and messages). Finder may browse anywhere, but
edits (typing, Return to rename, drags, paste, Trash) happen only in a window
showing the sandbox folder; a document open from outside the sandbox is not
edited. Session-ending shortcuts are never pressed.
"""

import subprocess
from pathlib import Path

import ApplicationServices as AX
import Quartz
from AppKit import NSDate, NSRunLoop, NSRunningApplication, NSWorkspace

from .control import Refused, normalize_combo

SANDBOX = Path.home() / "cu-sandbox"

EDGE = "Microsoft Edge"  # allowed only with Guard.edge, and then only in InPrivate windows
BROWSER = "Google Chrome for Testing"  # the agent's own browser (cu.browser.OWNER)
# Display names, as the system reports the running apps (the iWork apps' bundles are named
# "Numbers Creator Studio" and so on, but they run as Numbers, Pages and Keynote).


class AppSet(set):
    """The apps the agent may use. With `everything` set (`allow_all`, the user's --all-apps)
    it holds every app but those in NEVER as well."""
    everything = False

    def __contains__(self, name) -> bool:
        return set.__contains__(self, name) or (
            self.everything and isinstance(name, str) and bool(name) and name not in NEVER
            and " Helper" not in name)


APPS = AppSet({"Finder", "TextEdit", "Calculator", "Preview", "Numbers", "Pages", "Keynote",
               BROWSER})
# Never used, not even with --all-apps: what runs this agent (terminals, editors, its own
# assistant apps), what holds secrets or changes the system, and what installs software.
NEVER = {"Code", "Visual Studio Code", "Cursor", "Windsurf", "Zed", "Xcode", "Electron",
         "Terminal", "iTerm2", "Warp", "Ghostty", "Alacritty", "kitty", "WezTerm", "Hyper",
         "Claude", "ChatGPT", "Passwords", "Keychain Access", "1Password", "Bitwarden",
         "System Settings", "System Preferences", "App Store", "Installer", "Disk Utility",
         "Activity Monitor", "Console", "Script Editor", "Automator", "Shortcuts",
         "Migration Assistant", "Boot Camp Assistant", "Screen Sharing", "Tailscale",
         "SecurityAgent", "coreautha", "UserNotificationCenter", "loginwindow", "Siri"}
# Apps whose screens and window titles never leave the Mac (to the expert), even when the
# agent may use them: the user's messages, mail, notes, photos, money and contacts.
PRIVATE = {"Mail", "Messages", "Notes", "Calendar", "Reminders", "Photos", "Contacts",
           "FaceTime", "WhatsApp", "WeChat", "Slack", "Telegram", "Signal", "Discord",
           "Microsoft Outlook", "Microsoft Teams", "zoom.us", "Wallet", "Rippling",
           "Google Chrome", "Safari", "Microsoft Edge", "Firefox", "Arc"}
SYSTEM = {"Dock", "Spotlight", "SystemUIServer", "Control Center", "Window Server",
          "Open and Save Panel Service", "CoreServicesUIAgent", "QuickLookUIService",
          "TextInputMenuAgent", "TextInputSwitcher", "Notification Center", "loginwindow",
          "com.apple.appkit.xpc.openAndSavePanelService"}
DENY = {"Code", "Visual Studio Code", "Electron", "Terminal", "iTerm2", "Claude", "ChatGPT",
        "Microsoft Edge", "Google Chrome", "Mail", "Messages", "Notes", "Calendar",
        "Reminders", "Photos", "Slack", "WeChat", "zoom.us", "System Settings", "Passwords", "Safari", "Rippling", "Tailscale", "Xcode"}
LAUNCHERS = {"Spotlight", "Siri"}
# Controls that destroy, send, pay or end the session: Skydive asks the user before such
# actions; with nobody to ask, the agent may not click them (matched on the label's words).
DESTRUCTIVE = ("move to trash", "delete", "empty trash", "erase", "remove", "discard",
               "send", "submit payment", "buy", "purchase", "pay ", "place order with",
               "log out", "sign out", "shut down", "restart", "sleep", "lock screen",
               "force quit", "uninstall", "format")
DOCK_ITEMS = AppSet({"Finder", "TextEdit", "Calculator", "Preview", "Numbers", "Pages", "Keynote",
              "Numbers Creator Studio", "Pages Creator Studio", "Keynote Creator Studio"})
# Apps where Return (or cmd+Return) sends what was typed: a message leaves the Mac.
SENDERS = {"Mail", "Messages", "Slack", "WhatsApp", "WeChat", "Telegram", "Signal",
           "Discord", "Microsoft Outlook", "Microsoft Teams", "FaceTime"}
# With every app open to it the agent also may not install, sign in, or move money.
MORE_DESTRUCTIVE = ("install", "sign in", "log in", "transfer", "confirm", "authorize",
                    "approve", "post", "publish", "share", "accept")
BLOCKED_COMBOS = {"ctrl+cmd+q", "cmd+shift+q", "cmd+alt+shift+q", "cmd+alt+escape",
                  "cmd+shift+backspace", "cmd+alt+shift+backspace", "cmd+alt+backspace",
                  "ctrl+cmd+f",
                  # Screen capture: the system's keys, and cmd+shift+s, which this Mac maps to it.
                  "cmd+shift+3", "cmd+shift+4", "cmd+shift+5", "cmd+shift+6", "cmd+shift+s",
                  "ctrl+cmd+shift+3", "ctrl+cmd+shift+4"}
COMBO_HINTS = {"cmd+shift+s": "on this Mac it starts a screenshot; use the File menu instead"}
# Overlays the agent may not click but can close with Escape.
OVERLAYS = {"Screenshot", "screencaptureui", "UserNotificationCenter", "Siri"}
FINDER_EDITS = {"enter", "return", "backspace", "delete"}
DOCUMENT_APPS = {"TextEdit", "Preview", "Numbers", "Pages", "Keynote"}


def allow_all() -> None:
    """--all-apps: every app but NEVER (the guard's other rules all stay)."""
    APPS.everything = DOCK_ITEMS.everything = True
    APPS.discard(BROWSER)  # with the user's own browsers open to it, the harness's
    NEVER.add(BROWSER)  # private Chrome is no longer one the agent can reach
    DENY.clear()
    DENY.update(NEVER)


def shareable(owner: str, front: str | None = None) -> bool:
    """May this app's window (or its title) go to the expert, off this Mac? Normally the
    allowed apps'; with every app allowed only the frontmost app's, and never a private one."""
    if owner in PRIVATE or owner in NEVER:
        return False
    if APPS.everything:
        return owner in APPS and owner not in OVERLAYS and \
            owner == (front if front is not None else frontmost()[0])
    return owner in APPS


def apps_text() -> str:
    """The apps the agent may use, as the prompts name them."""
    if APPS.everything:
        return ("any app on this Mac except terminals, code editors, password, installer "
                "and system settings apps")
    return ", ".join(sorted(a for a in set.__iter__(APPS) if a != BROWSER))


def _canonical(combo: str) -> tuple[list[str], str]:
    """normalize_combo, with the delete key always named backspace (both are key 51), so a
    blocked combo cannot pass under its other name."""
    mods, key = normalize_combo(combo, strict=False)
    return mods, "backspace" if key == "delete" else key


def _osascript(script: str) -> str:
    """The script's output, or "" when the app does not answer (a modal dialog blocks
    Apple events while it is open, as a Save sheet does)."""
    try:
        out = subprocess.run(["osascript", "-e", script], capture_output=True, text=True,
                             timeout=5)
    except subprocess.TimeoutExpired:
        return ""
    return out.stdout.strip() if out.returncode == 0 else ""


def new_document(path: str) -> bool:
    """An untitled document that macOS autosaves in the app's iCloud folder."""
    p = Path(path)
    return "Mobile Documents" in p.parts and p.name.startswith("Untitled")


def document_path(pid: int) -> str:
    """The file of the app's focused window, from accessibility (its AXDocument URL): no
    Apple event, so no automation prompt. Empty when the window has no file yet."""
    from urllib.parse import unquote, urlparse
    app = AX.AXUIElementCreateApplication(pid)
    err, window = AX.AXUIElementCopyAttributeValue(app, "AXFocusedWindow", None)
    if err != 0 or window is None:
        return ""
    err, url = AX.AXUIElementCopyAttributeValue(window, "AXDocument", None)
    if err != 0 or not url:
        return ""
    url = str(url)
    return unquote(urlparse(url).path) if url.startswith("file:") else url


def in_sandbox(path: str) -> bool:
    try:
        return Path(path).resolve().is_relative_to(SANDBOX.resolve())
    except (OSError, ValueError):
        return False


def frontmost() -> tuple[str, int]:
    NSRunLoop.currentRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(0.02))
    app = NSWorkspace.sharedWorkspace().frontmostApplication()
    return str(app.localizedName()), int(app.processIdentifier())


def onscreen_windows() -> list[dict]:
    return list(Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements,
        Quartz.kCGNullWindowID) or [])


def window_at(x: float, y: float) -> dict | None:
    """The window under a point, skipping the Dock's transparent full-screen layer."""
    for info in onscreen_windows():
        b = info["kCGWindowBounds"]
        if info.get("kCGWindowAlpha", 1) == 0 or info.get("kCGWindowLayer", 0) >= 1000:
            continue
        if info.get("kCGWindowOwnerName") == "Dock" and info.get("kCGWindowName") == "Dock" \
                and b["Width"] >= 1000 and b["Height"] >= 600:
            continue
        if b["X"] <= x < b["X"] + b["Width"] and b["Y"] <= y < b["Y"] + b["Height"]:
            return info
    return None


def element_at(x: float, y: float) -> dict:
    """The accessibility element under a point: its app, role and title. This is the
    system's own hit test, so it sees through transparent windows as a click does."""
    system = AX.AXUIElementCreateSystemWide()
    err, element = AX.AXUIElementCopyElementAtPosition(system, x, y, None)
    if err != 0 or element is None:
        return {}
    out = {}
    err, pid = AX.AXUIElementGetPid(element, None)
    if err == 0 and pid:
        app = NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
        out["pid"] = int(pid)
        out["app"] = str(app.localizedName()) if app is not None else ""
    for name in ("AXRole", "AXSubrole", "AXTitle", "AXDescription", "AXValue"):
        err, value = AX.AXUIElementCopyAttributeValue(element, name, None)
        if err == 0 and value is not None and not isinstance(value, (list, tuple)):
            out[name[2:].lower()] = str(value)[:80]
    err, window = AX.AXUIElementCopyAttributeValue(element, "AXWindow", None)
    if err == 0 and window is not None:
        err, title = AX.AXUIElementCopyAttributeValue(window, "AXTitle", None)
        out["window"] = str(title or "") if err == 0 else ""
    return out


def focused(pid: int) -> tuple[str, str, str]:
    """The role and subrole of the app's focused element, and its focused window's title."""
    app = AX.AXUIElementCreateApplication(pid)
    role = subrole = title = ""
    err, element = AX.AXUIElementCopyAttributeValue(app, "AXFocusedUIElement", None)
    if err == 0 and element is not None:
        role = str(AX.AXUIElementCopyAttributeValue(element, "AXRole", None)[1] or "")
        subrole = str(AX.AXUIElementCopyAttributeValue(element, "AXSubrole", None)[1] or "")
    err, window = AX.AXUIElementCopyAttributeValue(app, "AXFocusedWindow", None)
    if err == 0 and window is not None:
        title = str(AX.AXUIElementCopyAttributeValue(window, "AXTitle", None)[1] or "")
    return role, subrole, title


def inprivate(title: str) -> bool:
    return title.endswith("(InPrivate)")


# Edge pop-ups the agent may not touch even over its InPrivate window: they fill in or
# reveal the user's saved details.
PRIVATE_POPUP_WORDS = ("autofill", "password", "address", "payment", "card", "passkey",
                       "sign in", "account", "profile", "wallet")


def edge_window_ok(pid: int, title: str) -> bool:
    """An Edge window the agent may use: its InPrivate window, or a pop-up such as the
    translate bubble while that window has the focus; never the user's own windows, an
    untitled pop-up or one that offers their saved details."""
    if inprivate(title):
        return True
    if not title or "Microsoft Edge" in title:
        return False
    if any(word in title.lower() for word in PRIVATE_POPUP_WORDS):
        return False
    return inprivate(focused(pid)[2])


class Guard:
    def __init__(self, browser_pids: set[int] | None = None):
        self.browser_pids = browser_pids if browser_pids is not None else set()
        # The user's own Edge, in InPrivate windows only (cu do --edge): their other windows
        # hold their signed-in sessions, and Edge's pop-ups include autofill.
        self.edge = False

    def _owner_ok(self, owner: str, pid: int) -> bool:
        if owner == EDGE:
            return self.edge
        if owner == BROWSER:
            return pid in self.browser_pids
        if owner.startswith("Open and Save Panel Service"):
            return True  # the system's open and save dialogs, shown as "... (Numbers)"
        if owner in OVERLAYS or owner in LAUNCHERS:
            return owner in SYSTEM
        return owner in APPS or owner in SYSTEM

    def _sandbox_web(self, owner: str, pid: int) -> bool:
        """The sandbox and test sites in the task browser, where buttons such as Remove or
        Place order are the task itself and change nothing real."""
        return owner == BROWSER and pid in self.browser_pids

    def _front_window_owner(self) -> str:
        for info in onscreen_windows():
            b = info["kCGWindowBounds"]
            if info.get("kCGWindowLayer", 0) == 0 and b["Width"] > 120 and b["Height"] > 120:
                return str(info.get("kCGWindowOwnerName", ""))
        return ""

    def _finder_dialog_focus(self, pid: int) -> bool:
        """Finder's focus is in a dialog, sheet or search field (Go to Folder, Find), where
        typing navigates or searches rather than renaming a file."""
        app = AX.AXUIElementCreateApplication(pid)
        err, element = AX.AXUIElementCopyAttributeValue(app, "AXFocusedUIElement", None)
        if err != 0 or element is None:
            return False
        for _ in range(12):
            err, role = AX.AXUIElementCopyAttributeValue(element, "AXRole", None)
            err2, subrole = AX.AXUIElementCopyAttributeValue(element, "AXSubrole", None)
            if role in ("AXSheet", "AXSearchField") or (role == "AXWindow" and subrole in (
                    "AXDialog", "AXSystemDialog", "AXFloatingWindow")):
                return True
            if role == "AXWindow":
                return False
            err, element = AX.AXUIElementCopyAttributeValue(element, "AXParent", None)
            if err != 0 or element is None:
                return False
        return False

    def _finder_path(self) -> str:
        return _osascript('tell application "Finder" to if (count Finder windows) > 0 then '
                          'get POSIX path of (target of front Finder window as alias)')

    def _inside(self, path: str) -> bool:
        """Where files may be edited: cu-sandbox, or anywhere in `anywhere` mode (a demo the
        user runs and watches)."""
        return getattr(self, "anywhere", False) or in_sandbox(path)

    def point(self, x: float, y: float, drag: bool = False) -> dict:
        element = element_at(x, y)
        if element.get("app"):
            owner, pid = element["app"], element["pid"]
        else:
            info = window_at(x, y)
            if info is None:
                raise Refused(f"nothing is at ({x:.0f}, {y:.0f})")
            owner, pid = str(info.get("kCGWindowOwnerName", "")), int(info.get("kCGWindowOwnerPID", 0))
        if not self._owner_ok(owner, pid):
            if owner in OVERLAYS:
                raise Refused(f"that point is on {owner}, which this agent may not use. If it "
                              "covers what you need, press escape to close it")
            raise Refused(f"that point is on {owner}, which this agent may not use")
        if owner == EDGE and not edge_window_ok(pid, element.get("window", "")):
            raise Refused("only Edge's InPrivate window may be used: not the user's own Edge "
                          "windows, and not Edge's pop-ups such as autofill or translate "
                          "(press escape to close a pop-up)")
        label = " ".join(str(element.get(k, "")) for k in ("title", "description")).lower()
        if element.get("role") in ("AXMenuItem", "AXButton", "AXMenuButton") and \
                any(word in label for word in DESTRUCTIVE + (MORE_DESTRUCTIVE if APPS.everything
                                                              else ())) and \
                not self._sandbox_web(owner, pid) \
                and owner != "Calculator":  # its Delete key takes back a digit, nothing more
            raise Refused(f"'{label.strip()}' would delete, send or end something; this agent "
                          "may not do that without the user")
        if owner == "Dock" and element.get("role") == "AXDockItem":
            if element.get("title") == "Trash":
                raise Refused("the Trash is not allowed: this agent may not delete files or "
                              "look into the Trash")
            if element.get("title") not in DOCK_ITEMS:
                raise Refused(f"the Dock item {element.get('title')!r} is not allowed")
        if drag and owner == "Finder" and not self._inside(self._finder_path() or "/"):
            raise Refused("dragging in Finder is only allowed in the cu-sandbox folder")
        return {"owner": owner, **element}

    def _launcher_open(self) -> bool:
        """Spotlight's panel (Siri's, where cmd+space opens Siri) is on screen."""
        return any(info.get("kCGWindowOwnerName") in LAUNCHERS and
                   info["kCGWindowBounds"]["Width"] > 200 for info in onscreen_windows())

    def keyboard(self, combo: str | None = None, text: str | None = None) -> str:
        if self._launcher_open():
            # The launcher's panel takes the keys while the app below stays frontmost. It
            # only gets app and file names: short, one line, never a request to an assistant.
            if text is not None and (len(text) > 40 or "\n" in text):
                raise Refused("only a short name may be typed into the launcher")
            if combo is not None:
                mods, key = _canonical(combo)
                if "+".join(mods + [key]) in BLOCKED_COMBOS:
                    raise Refused(f"{combo} is not allowed")
            return "the launcher"
        name, pid = frontmost()
        if not self._owner_ok(name, pid) or self._front_window_owner() in DENY:
            raise Refused(f"keyboard input would go to {name}, which this agent may not use: "
                          'first bring an app forward with open "App name"')
        role, subrole, window = focused(pid)
        if text is not None and APPS.everything and name in SENDERS and "\n" in text:
            raise Refused(f"a new line typed in {name} may send a message; write one line, "
                          "and leave sending to the user")
        if text is not None and "AXSecureTextField" in (role, subrole):
            raise Refused("this agent never types into password fields; the user signs in")
        if name == EDGE and not edge_window_ok(pid, window):
            raise Refused("keyboard input would go to an Edge window that is not the agent's "
                          "InPrivate window (or to a pop-up: press escape to close it)")
        if combo is not None:
            mods, key = _canonical(combo)
            full = "+".join(mods + [key])
            if full in BLOCKED_COMBOS:
                hint = COMBO_HINTS.get(full)
                raise Refused(f"{full} is not allowed" + (f": {hint}" if hint else ""))
            if APPS.everything and name in SENDERS and (
                    key in ("enter", "return") or full == "cmd+shift+d"):
                raise Refused(f"in {name} {full} may send a message; this agent never sends "
                              "anything: the user does")
            if APPS.everything and name != "Finder" and name not in DOCUMENT_APPS and \
                    "cmd" in mods and key in ("backspace", "forwarddelete"):
                raise Refused(f"{full} deletes in {name}; this agent never deletes anything")
            if name == "Finder" and "cmd" in mods and key in ("backspace", "forwarddelete"):
                raise Refused(f"{full} moves files to the Trash, which this agent may not do. To "
                              "move files, drag them, or copy them (cmd+c) and move them into "
                              "place with cmd+alt+v")
            edits = key in FINDER_EDITS or ("cmd" in mods and key in ("v", "x", "d", "n", "backspace"))
        else:
            edits = True
        if name == "Finder" and edits and not self._finder_dialog_focus(pid) and \
                not self._inside(self._finder_path() or "/"):
            raise Refused("editing in Finder is only allowed in the cu-sandbox folder")
        if name in DOCUMENT_APPS and (combo is None or edits or "cmd+s" == combo.lower()):
            path = document_path(pid)
            if path and not self._inside(path) and not new_document(path):
                raise Refused(f"the open document {path} is outside cu-sandbox")
        return name
