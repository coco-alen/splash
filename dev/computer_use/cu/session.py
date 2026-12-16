"""A client of one Splash computer-use session (/v1/computer/sessions), safe to
use from the streaming thread and the agent at once: appends go in the order
they are made."""

import json
import threading
import time
import urllib.error
import urllib.request


class Session:
    def __init__(self, client, messages, tools, **chat):
        self.client = client
        self._lock = threading.Lock()
        body = {"model": client.model, "temperature": 0, "max_tokens": client.max_tokens,
                "messages": messages, "tools": tools, **chat}
        if client.reasoning:
            body.setdefault("reasoning_effort", client.reasoning)
        self.id = self._post("/computer/sessions", body)["id"]

    def append(self, messages, prefill: bool = False) -> dict:
        with self._lock:
            return self._post("/computer/append", {"session": self.id, "messages": messages,
                                                   "prefill": prefill})

    def decide(self, then=None, **fields) -> tuple[dict, dict, float]:
        """The next reply, appended to the session; (message, usage, seconds). `then(message)`
        gives messages to append right after it, before any frame the stream sends (a tool
        result must follow its call)."""
        start = time.monotonic()
        with self._lock:
            reply = self._post("/computer/decide", {"session": self.id, **fields})
            seconds = time.monotonic() - start
            message = reply["choices"][0]["message"]
            follow = then(message) if then else None
            if follow:
                self._post("/computer/append", {"session": self.id, "messages": follow,
                                                "prefill": False})
        return message, reply.get("usage", {}), seconds

    def close(self):
        request = urllib.request.Request(f"{self.client.url}/computer/sessions/{self.id}",
                                         headers=self.client._headers(), method="DELETE")
        try:
            urllib.request.urlopen(request, timeout=30).close()
        except OSError:
            pass

    def _post(self, path, body):
        request = urllib.request.Request(self.client.url + path, json.dumps(body).encode(),
                                         self.client._headers())
        try:
            with urllib.request.urlopen(request, timeout=self.client.timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"{path}: HTTP {error.code}: {error.read().decode()[:300]}") \
                from None
