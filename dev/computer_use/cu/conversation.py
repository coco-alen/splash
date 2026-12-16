"""The agent's conversation with the model: Chat requests, or a Splash
computer-use session (/v1/computer/sessions) that keeps the conversation in
the server.

The agent keeps the messages either way. With a session, each request sends
the server only the messages it has not had yet: a frame goes over once and
is prefilled there at background priority, and a decision sends nothing but
the session's id. Decisions are not appended in the server; the agent's own
copy of the reply goes with the next append, so both copies stay the same.
Dropping old screenshots (a rebase) starts a new session.
"""

import json
import threading
import time
import urllib.error
import urllib.request

from .model import Reply, parse


class Conversation:
    def __init__(self, client, session: bool = False):
        self.client, self.session = client, session
        self.id, self.sent = None, 0
        self._lock = threading.Lock()

    # --- Chat ------------------------------------------------------------------

    def chat(self, messages, tools) -> Reply:
        if not self.session:
            return self.client.chat(messages, tools)
        with self._lock:
            self._sync(messages, tools, prefill=False)
            start = time.monotonic()
            try:
                reply = self._post("/computer/decide", {"session": self.id, "append": False})
            except urllib.error.HTTPError as error:
                return Reply(None, "", "", time.monotonic() - start,
                             error=f"HTTP {error.code}: {error.read().decode()[:500]}")
            except (urllib.error.URLError, TimeoutError, OSError) as error:
                return Reply(None, "", "", time.monotonic() - start, error=f"no reply: {error}")
            return _reply(reply, time.monotonic() - start)

    def prefill(self, messages, tools) -> None:
        """Read `messages` into the model's cache without a decision."""
        if not self.session:
            self.client.chat(messages, tools, max_tokens=1)
            return
        with self._lock:
            self._sync(messages, tools, prefill=True)

    def rebase(self, messages) -> None:
        """Earlier messages changed (old screenshots dropped): start over."""
        with self._lock:
            if self.id is not None:
                self._delete()
            self.id, self.sent = None, 0

    def close(self) -> None:
        with self._lock:
            if self.id is not None:
                self._delete()
            self.id = None

    # --- the session -----------------------------------------------------------

    def _sync(self, messages, tools, prefill: bool):
        if self.id is None:
            body = {"model": self.client.model, "temperature": 0,
                    "max_tokens": self.client.max_tokens, "messages": messages[:1]}
            if tools:
                body["tools"] = tools
            if self.client.reasoning:
                body["reasoning_effort"] = self.client.reasoning
            if self.client.thinking_budget:
                body["thinking_token_budget"] = self.client.thinking_budget
            self.id = self._post("/computer/sessions", body)["id"]
            self.sent = 1
        new = messages[self.sent:]
        if new:
            self._post("/computer/append", {"session": self.id, "messages": new,
                                            "prefill": prefill})
            self.sent = len(messages)

    def _post(self, path: str, body: dict) -> dict:
        request = urllib.request.Request(self.client.url + path, json.dumps(body).encode(),
                                         self.client._headers())
        with urllib.request.urlopen(request, timeout=self.client.timeout) as r:
            return json.load(r)

    def _delete(self):
        request = urllib.request.Request(f"{self.client.url}/computer/sessions/{self.id}",
                                         headers=self.client._headers(), method="DELETE")
        try:
            urllib.request.urlopen(request, timeout=30).close()
        except OSError:
            pass


def _reply(reply: dict, seconds: float) -> Reply:
    message = reply["choices"][0]["message"]
    try:
        action, call = parse(message)
        error = None if action else "no computer_use call"
    except (json.JSONDecodeError, AttributeError) as exc:
        action, call, error = None, None, f"bad tool arguments: {exc}"
    return Reply(action, message.get("content") or "", message.get("reasoning_content") or "",
                 seconds, reply.get("usage", {}), error, call)
