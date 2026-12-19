"""A hosted model as the executor: the same session interface as `cu.session.Session`, over
an OpenAI-compatible chat endpoint (Inco's DeepSeek Fast). The endpoint keeps no state, so
the conversation is kept here and sent whole each turn, with only the newest screenshots.

What leaves the Mac: the instruction, the lines' results and screenshots in which only the
front app's windows show (`view`); apps that hold the user's messages, mail, notes, photos
or money (`KEPT`), and those the agent never uses, are always blank.
"""

import json
import threading
import time
import urllib.error
import urllib.request

from . import guard

IMAGES = 4  # screenshots kept in what is sent; older ones become a line of text
# Never shown to the hosted model, in front or not. Browsers are shown when in front: the
# user asked for the hosted model to work in them.
KEPT = guard.PRIVATE - {"Google Chrome", "Safari", "Microsoft Edge", "Firefox", "Arc"}


def shown(owner: str, front: str) -> bool:
    return owner == front and owner not in KEPT and owner not in guard.NEVER \
        and owner not in guard.OVERLAYS and owner in guard.APPS


def view(shot):
    """`shot` as the hosted model may see it."""
    from .desktop import screen_points
    from .expert import masked
    w, h = screen_points()
    return masked(shot, w, h, share=shown)[0]


def private_front() -> bool:
    """The app in front is one the hosted model never sees: the local model works there."""
    return guard.frontmost()[0] in KEPT  # (a terminal in front is only blank to it)


class RemoteSession:
    sees_stream = False  # the screen's idle stream does not go here: the first frame must

    def __init__(self, client, messages, **extra):
        self.client, self.extra = client, extra
        self.max_tokens = 400 if extra.get("thinking") else 2000  # thinking counts in it
        self.messages = list(messages)
        self._lock = threading.Lock()

    def append(self, messages, prefill: bool = False) -> dict:
        with self._lock:
            self.messages += messages
        return {}

    def _body(self) -> list:
        """The conversation as sent: messages of one role in a row joined (frames follow a
        task's opening), and all but the newest screenshots left out."""
        out = []
        with self._lock:
            messages = list(self.messages)
        for m in messages:
            content = m["content"]
            parts = [{"type": "text", "text": content}] if isinstance(content, str) \
                else list(content)
            if out and out[-1]["role"] == m["role"] and m["role"] != "system":
                out[-1]["content"] += parts
            else:
                out.append({"role": m["role"], "content": parts})
        left = IMAGES
        for m in reversed(out):
            for i in range(len(m["content"]) - 1, -1, -1):
                if m["content"][i].get("type") == "image_url":
                    if left > 0:
                        left -= 1
                    else:
                        m["content"][i] = {"type": "text", "text": "(an earlier screenshot)"}
        for m in out:
            if m["role"] != "user":  # system and assistant turns are text
                m["content"] = "\n".join(p.get("text", "") for p in m["content"])
        return out

    def stream(self, on_text, **fields):
        body = {"model": self.client.model, "messages": self._body(), "stream": True,
                "temperature": 0, "max_tokens": fields.get("max_tokens", self.max_tokens),
                "stream_options": {"include_usage": True}, **self.extra}
        start, content, usage, finished = time.monotonic(), [], {}, True
        for attempt in range(3):
            request = urllib.request.Request(self.client.url + "/chat/completions",
                                             json.dumps(body).encode(), self.client._headers())
            try:
                response = urllib.request.urlopen(request, timeout=60)
                break
            except urllib.error.HTTPError as error:
                if error.code not in (429, 500, 502, 503) or attempt == 2:
                    raise RuntimeError(f"executor: HTTP {error.code}: "
                                       f"{error.read().decode()[:200]}") from None
                time.sleep(1.5 * (attempt + 1))
        try:
            for raw in response:
                line = raw.decode().strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[6:])
                usage = chunk.get("usage") or usage
                for choice in chunk.get("choices") or []:
                    text = (choice.get("delta") or {}).get("content")
                    if text:
                        content.append(text)
                        if on_text(text) is False:
                            finished = False
                            return "".join(content), usage, time.monotonic() - start, finished
        finally:
            response.close()
        return "".join(content), usage, time.monotonic() - start, finished

    def close(self):
        pass
