"""The agent's model: a Splash server's chat endpoint with one computer_use tool."""

import base64
import io
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

ACTIONS = ["left_click", "double_click", "right_click", "type", "key", "scroll",
           "left_click_drag", "wait", "terminate"]


def coordinate_text(mode: str, width: int, height: int) -> str:
    if mode == "norm1000":
        # Plain wording: naming pixels or a size led Qwen4 to "convert" its 0-1000 answers.
        return "[x, y], each from 0 to 1000, relative to the image."
    return (f"[x, y] in pixels of the screenshot, which is {width} x {height}: [0, 0] is its "
            "top-left corner.")


def tool(mode: str, width: int, height: int) -> dict:
    where = coordinate_text(mode, width, height)
    return {"type": "function", "function": {
        "name": "computer_use",
        "description": "Perform one mouse or keyboard action on the window in the latest screenshot.",
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string", "enum": ACTIONS, "description":
                       "left_click, double_click, right_click: click at coordinate. "
                       "type: type text into the focused field. "
                       "key: press a key or combination given in text, such as enter, tab, "
                       "escape, backspace or cmd+a. "
                       "scroll: scroll at coordinate by scroll_amount notches, negative scrolls "
                       "down. left_click_drag: press at coordinate and release at end_coordinate. "
                       "wait: wait a second. terminate: stop, the task done or impossible."},
            "coordinate": {"type": "array", "items": {"type": "number"}, "description": where},
            "end_coordinate": {"type": "array", "items": {"type": "number"},
                               "description": "Where a drag ends, " + where},
            "text": {"type": "string", "description": "Text to type, or the key to press."},
            "scroll_amount": {"type": "integer"},
            "status": {"type": "string", "enum": ["success", "failure"],
                       "description": "For terminate: whether the task is done."},
        }, "required": ["action"]},
    }}


def system_prompt(mode: str, width: int, height: int) -> str:
    return (
        "You operate a macOS application window for the user. Each turn you see a screenshot of "
        "the window. Choose the single next action and call the computer_use tool exactly once. "
        "Coordinates are " + coordinate_text(mode, width, height) + " Aim at the center of the "
        "element. Click a text field before typing into it. Look at the newest screenshot to "
        "check what your last action did before you choose the next one. When the task is done, "
        "call computer_use with action terminate and status success; if it cannot be done, "
        "status failure."
    )


def image_part(image) -> dict:
    """A screenshot as a JPEG data URL: under 1 ms to encode and about a fifth of a PNG's
    size (a 907x589 frame: 0.8 ms and 120 KB, against 14 ms and 576 KB)."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=92)
    data = base64.b64encode(buf.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + data}}


@dataclass
class Reply:
    action: dict | None
    content: str
    reasoning: str
    seconds: float
    usage: dict = field(default_factory=dict)
    error: str | None = None
    raw_call: dict | None = None


TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def _parse_arguments(arguments) -> dict:
    if isinstance(arguments, dict):
        return arguments
    return json.loads(arguments)


def parse(message: dict) -> tuple[dict | None, dict | None]:
    for call in message.get("tool_calls") or []:
        fn = call.get("function", {})
        if fn.get("name") == "computer_use":
            return _parse_arguments(fn.get("arguments") or "{}"), call
    match = TOOL_CALL.search(message.get("content") or "")
    if match:
        body = json.loads(match.group(1))
        return _parse_arguments(body.get("arguments", body)), None
    return None, None


class Client:
    """A local Splash server (by port), or any OpenAI-compatible endpoint (url, key, model)."""

    def __init__(self, port: int | None = None, reasoning: str | None = None,
                 max_tokens: int = 4096, thinking_budget: int | None = None,
                 timeout: float = 600, url: str | None = None, api_key: str | None = None,
                 model: str | None = None):
        self.url = (url or f"http://127.0.0.1:{port}/v1").rstrip("/")
        self.api_key = api_key
        self.reasoning = reasoning
        self.max_tokens = max_tokens
        self.thinking_budget = thinking_budget
        self.timeout = timeout
        self.model = model or self.model_id()

    def _headers(self) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        return headers

    def model_id(self) -> str:
        request = urllib.request.Request(self.url + "/models", headers=self._headers())
        with urllib.request.urlopen(request, timeout=10) as r:
            return json.load(r)["data"][0]["id"]

    def chat(self, messages, tools, max_tokens: int | None = None,
             reasoning: str | None = None, thinking_budget: int | None = None) -> Reply:
        body = {"model": self.model, "messages": messages,
                "max_tokens": max_tokens or self.max_tokens, "temperature": 0}
        if tools:
            body["tools"] = tools
        if reasoning or self.reasoning:
            body["reasoning_effort"] = reasoning or self.reasoning
        if thinking_budget or self.thinking_budget:
            body["thinking_token_budget"] = thinking_budget or self.thinking_budget
        request = urllib.request.Request(self.url + "/chat/completions",
                                         data=json.dumps(body).encode(), headers=self._headers())
        start = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as r:
                reply = json.load(r)
        except urllib.error.HTTPError as error:
            return Reply(None, "", "", time.monotonic() - start,
                         error=f"HTTP {error.code}: {error.read().decode()[:500]}")
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            return Reply(None, "", "", time.monotonic() - start, error=f"no reply: {error}")
        seconds = time.monotonic() - start
        message = reply["choices"][0]["message"]
        try:
            action, call = parse(message)
            error = None if action else "no computer_use call"
        except (json.JSONDecodeError, AttributeError) as exc:
            action, call, error = None, None, f"bad tool arguments: {exc}"
        return Reply(action, message.get("content") or "", message.get("reasoning_content") or "",
                     seconds, reply.get("usage", {}), error, call)
