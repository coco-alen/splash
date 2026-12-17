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
                "messages": messages, **chat}
        if tools:
            body["tools"] = tools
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

    def stream(self, on_text, **fields) -> tuple[str, dict, float, bool]:
        """A streamed decision, not appended in the server (the caller appends what it used).
        `on_text(text)` gets each piece of the reply as it is written and returns False to stop
        reading, which cancels the rest. Returns (content, usage, seconds, finished)."""
        body = {"session": self.id, "append": False, "stream": True, **fields}
        request = urllib.request.Request(self.client.url + "/computer/decide",
                                         json.dumps(body).encode(), self.client._headers())
        start, content, usage, finished = time.monotonic(), [], {}, True
        response = urllib.request.urlopen(request, timeout=self.client.timeout)
        try:
            for raw in response:
                line = raw.decode().strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[6:])
                if chunk.get("error"):
                    raise RuntimeError(f"decide: {chunk['error']}")
                usage = chunk.get("usage") or usage
                for choice in chunk.get("choices") or []:
                    text = (choice.get("delta") or {}).get("content")
                    if text:
                        content.append(text)
                        if on_text(text) is False:
                            finished = False
                            return "".join(content), usage, time.monotonic() - start, finished
        finally:
            response.close()  # an early close cancels the rest of the decision
        return "".join(content), usage, time.monotonic() - start, finished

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
