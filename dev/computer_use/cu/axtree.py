"""A compact outline of the frontmost window from macOS accessibility.

Each turn the agent may get, beside the screenshot, the controls of the
frontmost app's focused window and any open sheet or menu: role, label,
value and center on the screenshot's 0-1000 scale, the focused one marked.
Values the screenshot shows small (a field's text, a checkbox's state) are
then exact.
"""

import ApplicationServices as AX

ROLES = {
    "AXButton": "button", "AXCheckBox": "checkbox", "AXRadioButton": "radio",
    "AXPopUpButton": "pop-up", "AXMenuButton": "menu button", "AXTextField": "text field",
    "AXTextArea": "text area", "AXSearchField": "search field", "AXComboBox": "combo box",
    "AXMenuItem": "menu item", "AXMenuBarItem": "menu", "AXTab": "tab", "AXLink": "link",
    "AXSlider": "slider", "AXIncrementor": "stepper", "AXCell": "cell", "AXRow": "row",
    "AXStaticText": "text", "AXHeading": "heading", "AXDisclosureTriangle": "disclosure",
}
SKIP_CHILDREN = {"AXTextArea"}  # its runs of text are in its value


def _attr(element, name):
    err, value = AX.AXUIElementCopyAttributeValue(element, name, None)
    return value if err == 0 else None


def _frame(element):
    pos, size = _attr(element, "AXPosition"), _attr(element, "AXSize")
    if pos is None or size is None:
        return None
    ok1, p = AX.AXValueGetValue(pos, AX.kAXValueCGPointType, None)
    ok2, s = AX.AXValueGetValue(size, AX.kAXValueCGSizeType, None)
    return (p.x, p.y, s.width, s.height) if ok1 and ok2 else None


def _text(value, limit=60) -> str:
    text = str(value).replace("\n", "⏎ ").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def outline(pid: int, width: int, height: int, limit: int = 70, budget: int = 4000) -> str:
    app = AX.AXUIElementCreateApplication(pid)
    roots = []
    for name in ("AXFocusedWindow",):
        window = _attr(app, name)
        if window is not None:
            roots.append(window)
    menubar = _attr(app, "AXMenuBar")
    if menubar is not None:  # only menus that are open: their items are on screen
        for item in _attr(menubar, "AXChildren") or []:
            for menu in _attr(item, "AXChildren") or []:
                if _attr(menu, "AXRole") == "AXMenu" and _frame(menu):
                    roots.append(menu)
    focused = _attr(app, "AXFocusedUIElement")
    lines, queue, seen = [], list(roots), 0
    while queue and len(lines) < limit and seen < budget:
        seen += 1
        element = queue.pop(0)
        role = _attr(element, "AXRole")
        frame = _frame(element)
        on_screen = frame is not None and frame[2] > 2 and frame[3] > 2 and \
            0 <= frame[0] + frame[2] / 2 <= width and 0 <= frame[1] + frame[3] / 2 <= height
        if role in ROLES and on_screen:
            label = _attr(element, "AXTitle") or _attr(element, "AXDescription") or ""
            value = _attr(element, "AXValue")
            if role == "AXStaticText":
                label, value = value or label, None
            if role in ("AXRow", "AXCell") and not label:
                label = None
            if label or value not in (None, "") or role in ("AXTextField", "AXTextArea",
                                                             "AXSearchField"):
                cx = round((frame[0] + frame[2] / 2) / width * 1000)
                cy = round((frame[1] + frame[3] / 2) / height * 1000)
                bits = [f"- {ROLES[role]}"]
                if label:
                    bits.append(f'"{_text(label)}"')
                if value not in (None, "") and not isinstance(value, (list, tuple)):
                    if role in ("AXCheckBox", "AXRadioButton"):
                        bits.append("checked" if str(value) == "1" else "unchecked")
                    else:
                        bits.append(f'value "{_text(value, 80)}"')
                if _attr(element, "AXEnabled") is False:
                    bits.append("disabled")
                if focused is not None and AX.CFEqual(element, focused):
                    bits.append("(focused)")
                bits.append(f"at [{cx}, {cy}]")
                lines.append(" ".join(bits))
        if role not in SKIP_CHILDREN:
            queue.extend(_attr(element, "AXChildren") or [])
    return "\n".join(lines)
