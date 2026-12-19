"""Numbered accessibility elements the agent can act on by number.

Adapted from open-skydive's element table (MIT, github.com/Anil-matcha/open-skydive,
src/openskydive/elements.py and its client): each turn the controls of the
frontmost window (and any open menu) are listed as #N with role, label, value
and center. The agent may then write `press_element` or `type_element` with
the number instead of a coordinate: no grounding error, and a control hidden
behind a small icon is found by its label. Before acting, the element is read
again; if its role, label or place changed since the list, the action is
refused as stale and the agent uses the next turn's list.

Pressing uses the element's AXPress action when it has one, and otherwise a
click at its center, so the safety guard sees every press like a click.
"""

from dataclasses import dataclass

import ApplicationServices as AX

from .axtree import ROLES, SKIP_CHILDREN, _attr, _frame, _text
from .control import Refused

ACTIONABLE = {"AXButton", "AXCheckBox", "AXRadioButton", "AXPopUpButton", "AXMenuButton",
              "AXTextField", "AXTextArea", "AXSearchField", "AXComboBox", "AXMenuItem",
              "AXMenuBarItem", "AXTab", "AXLink", "AXSlider", "AXIncrementor", "AXCell", "AXRow",
              "AXDisclosureTriangle"}
TEXT_ROLES = {"AXTextField", "AXTextArea", "AXSearchField", "AXComboBox"}


@dataclass
class Element:
    n: int
    ref: object
    role: str
    label: str
    value: str
    frame: tuple
    enabled: bool
    focused: bool
    in_menu: bool = False  # inside an open menu, which covers whatever is behind it

    @property
    def center(self) -> tuple[float, float]:
        x, y, w, h = self.frame
        return x + w / 2, y + h / 2

    def line(self, width: int, height: int) -> str:
        cx, cy = self.center
        bits = [f"#{self.n} {ROLES.get(self.role, self.role)}"]
        if self.label:
            bits.append(f'"{_text(self.label)}"')
        if self.value:
            if self.role in ("AXCheckBox", "AXRadioButton"):
                bits.append("checked" if self.value == "1" else "unchecked")
            else:
                bits.append(f'value "{_text(self.value, 60)}"')
        if not self.enabled:
            bits.append("disabled")
        if self.focused:
            bits.append("(focused)")
        bits.append(f"at [{round(cx / width * 1000)}, {round(cy / height * 1000)}]")
        return " ".join(bits)


def _label(element, role: str) -> str:
    label = _attr(element, "AXTitle") or _attr(element, "AXDescription") or ""
    if not label and role in TEXT_ROLES:
        label = _attr(element, "AXPlaceholderValue") or ""
    if not label:  # a row or cell is named by its first text
        for child in (_attr(element, "AXChildren") or [])[:4]:
            if _attr(child, "AXRole") in ("AXStaticText", "AXTextField"):
                label = _attr(child, "AXValue") or ""
                if label:
                    break
    return str(label)


def _value(element, role: str) -> str:
    value = _attr(element, "AXValue")
    if value is None or isinstance(value, (list, tuple)):
        return ""
    return str(value)


class Table:
    """The frontmost app's numbered elements; read() refreshes it."""

    def __init__(self, width: int, height: int, limit: int = 80, budget: int = 5000):
        self.width, self.height, self.limit, self.budget = width, height, limit, budget
        self.elements: list[Element] = []
        self.pid = None
        self.menu_at = None  # where a context menu was opened (a right-click), until it closes

    def _context_menu(self):
        """The context menu opened at `menu_at`, if it is still open. It hangs off the element
        that was right-clicked (Finder's list view), not off the app or a window's top."""
        if self.menu_at is None:
            return None
        x, y = self.menu_at
        wide = AX.AXUIElementCreateSystemWide()
        for dx, dy in ((20, 10), (20, 30), (-20, 10), (20, -30)):  # menus open beside the point
            err, element = AX.AXUIElementCopyElementAtPosition(wide, x + dx, y + dy, None)
            for _ in range(4):
                if err != 0 or element is None:
                    break
                if _attr(element, "AXRole") == "AXMenu":
                    return element
                element = _attr(element, "AXParent")
        self.menu_at = None  # closed
        return None

    def read(self, pid: int) -> list[Element]:
        self.pid = pid
        app = AX.AXUIElementCreateApplication(pid)
        roots = []
        window = _attr(app, "AXFocusedWindow")
        if window is None:  # a context menu is tracking: no window has focus
            window = next((c for c in _attr(app, "AXChildren") or []
                           if _attr(c, "AXRole") == "AXWindow"), None)
        if window is not None:
            roots.append(window)
        menubar = _attr(app, "AXMenuBar")
        if menubar is not None:  # menus that are open: their menu-bar item is selected
            for item in _attr(menubar, "AXChildren") or []:
                if not _attr(item, "AXSelected"):
                    continue
                for menu in _attr(item, "AXChildren") or []:
                    if _attr(menu, "AXRole") == "AXMenu" and _frame(menu):
                        roots.insert(0, menu)
        menu = self._context_menu()
        if menu is not None:  # before the window, whose sidebar may hold the same labels
            roots.insert(0, menu)  # ("Red" is a context menu's tag and a sidebar tag)
        focused = _attr(app, "AXFocusedUIElement")
        menus = [r for r in roots if _attr(r, "AXRole") == "AXMenu"]
        out, queue, seen = [], [(r, r in menus) for r in roots], 0
        while queue and len(out) < self.limit and seen < self.budget:
            seen += 1
            element, in_menu = queue.pop(0)
            role = _attr(element, "AXRole")
            frame = _frame(element)
            if role in ACTIONABLE and frame and frame[2] > 2 and frame[3] > 2:
                cx, cy = frame[0] + frame[2] / 2, frame[1] + frame[3] / 2
                if 0 <= cx <= self.width and 0 <= cy <= self.height:
                    label, value = _label(element, role), _value(element, role)
                    if label or value or role in TEXT_ROLES:
                        out.append(Element(len(out) + 1, element, role, label, value, frame,
                                           _attr(element, "AXEnabled") is not False,
                                           focused is not None and AX.CFEqual(element, focused),
                                           in_menu))
            if role not in SKIP_CHILDREN:
                queue.extend((c, in_menu) for c in _attr(element, "AXChildren") or [])
        # The menu bar's own items ("File", "View"), last: a window's control of the same
        # name comes first. Without them click "View" waited 1.2 s for the label and then
        # asked the model for a point (2 s, cu harness).
        for item in (_attr(menubar, "AXChildren") or []) if menubar is not None else []:
            frame, label = _frame(item), _label(item, "AXMenuBarItem")
            if frame and label and label != "Apple" and frame[2] > 2 and \
                    not any(e.ref is item or (e.role == "AXMenuBarItem" and e.label == label)
                            for e in out):
                out.append(Element(len(out) + 1, item, "AXMenuBarItem", label, "", frame,
                                   _attr(item, "AXEnabled") is not False, False, False))
        self.elements = out
        return out

    def text(self) -> str:
        if not self.elements:
            return ""
        return ("\nElements of the frontmost window (act on one with press_element or "
                "type_element and its number; the coordinates are on the 0-1000 scale):\n"
                + "\n".join(e.line(self.width, self.height) for e in self.elements))

    def get(self, n) -> Element:
        try:
            n = int(str(n).lstrip("#"))
        except ValueError:
            raise Refused(f"element {n!r} is not a number from the list") from None
        if not 1 <= n <= len(self.elements):
            raise Refused(f"there is no element #{n} in the latest list")
        element = self.elements[n - 1]
        role, frame = _attr(element.ref, "AXRole"), _frame(element.ref)
        if role != element.role or frame is None or \
                max(abs(a - b) for a, b in zip(frame, element.frame)) > 4 or \
                _label(element.ref, role) != element.label:
            raise Refused(f"element #{n} changed since the list (stale); use the newest list")
        return element


def press(element: Element) -> bool:
    """AXPress the element. False when it has no press action (click it instead)."""
    names = AX.AXUIElementCopyActionNames(element.ref, None)
    actions = names[1] if isinstance(names, tuple) else names
    if not actions or "AXPress" not in actions:
        return False
    return AX.AXUIElementPerformAction(element.ref, "AXPress") == 0


def focus(element: Element) -> bool:
    return AX.AXUIElementSetAttributeValue(element.ref, "AXFocused", True) == 0
