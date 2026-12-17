"""Computer-use sessions: a desktop streamed into one conversation the
server keeps.

A computer-use agent shows the model the screen after every action and asks
for the next one. Sent as Chat requests, each request carries the whole
conversation again, every screenshot included, and an agent that drops old
screenshots to keep requests small breaks the cached prefix where it drops
them. A session keeps the conversation here instead: the client appends each
frame (and its tool results, and what the user said) once, the server reads
it into the cache at once, at background priority, while the client waits for
the screen to settle, and a decision then generates from the session's end,
with all but its last few tokens cached.

    POST   /v1/computer/sessions        Chat fields (model, messages, tools,
                                        reasoning_effort, ...) -> {id}
    POST   /v1/computer/append          {session, messages, prefill?,
                                        cancel_decision?}
    POST   /v1/computer/decide          {session, max_tokens?, ...} -> a Chat
                                        completion; its message is appended
    GET    /v1/computer/sessions/{id}   the session's size
    DELETE /v1/computer/sessions/{id}

A prefill is a one-token generation of the session at background priority,
whose cached prompt the next request resumes from; the token is discarded.
A decision waits for the session's prefills, so it never reads the same frame
a second time, and a new append may cancel a decision in flight.
"""

import re
import secrets
import threading
import time
import weakref
from dataclasses import dataclass, field
from functools import partial

from .. import json_codec
from ..errors import APIError
from ..metrics import usage_dict
from . import openai

SESSION_PATH = re.compile(r"/v1/computer/sessions/(cs_[0-9a-f]{24})")
# Fields of a session's own; the rest of a create body is the Chat request
# every prefill and decision of the session is built from.
_SESSION_FIELDS = {
    "session",
    "messages",
    "stream",
    "stream_options",
    "prefill",
    "cancel_decision",
    "append",
}
# How long a decision waits for the session's prefills before it reads the
# frames itself.
PREFILL_WAIT_SECONDS = 30.0


@dataclass(eq=False)
class Session:
    id: str
    chat: dict
    messages: list
    size: int
    created: float = field(default_factory=time.monotonic)
    used: float = field(default_factory=time.monotonic)
    prefills: int = 0
    decision: object | None = None
    lock: threading.Condition = field(default_factory=threading.Condition)

    def info(self):
        return {
            "id": self.id,
            "object": "computer.session",
            "messages": len(self.messages),
            "bytes": self.size,
            "prefilling": self.prefills,
            "deciding": self.decision is not None,
        }


class SessionStore:
    """At most `max_sessions` sessions and `max_bytes` of their messages;
    the least recently used goes first, and one unused for `idle_seconds`."""

    def __init__(self, max_sessions=8, max_bytes=192 << 20, idle_seconds=3600.0):
        self.max_sessions, self.max_bytes, self.idle_seconds = (
            max_sessions,
            max_bytes,
            idle_seconds,
        )
        self._sessions = {}
        self._lock = threading.Lock()

    def create(self, chat, messages):
        session = Session(
            "cs_" + secrets.token_hex(12),
            chat,
            list(messages),
            json_codec.encoded_size(messages),
        )
        with self._lock:
            self._sessions[session.id] = session
            self._evict(keep=session)
        return session

    def get(self, session_id):
        if not isinstance(session_id, str):
            raise APIError(400, "session must be a session id")
        with self._lock:
            self._expire()
            session = self._sessions.get(session_id)
        if session is None:
            raise APIError(404, "computer-use session not found", "not_found_error")
        session.used = time.monotonic()
        return session

    def grew(self, session, size):
        with self._lock:
            session.size += size
            self._evict(keep=session)

    def delete(self, session_id):
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def stats(self):
        with self._lock:
            return {
                "sessions": len(self._sessions),
                "bytes": sum(s.size for s in self._sessions.values()),
            }

    def _expire(self):
        now = time.monotonic()
        for key in [
            k for k, s in self._sessions.items() if now - s.used > self.idle_seconds
        ]:
            del self._sessions[key]

    def _evict(self, keep):
        self._expire()
        by_age = sorted(self._sessions.values(), key=lambda s: s.used)
        while by_age and (
            len(self._sessions) > self.max_sessions
            or sum(s.size for s in self._sessions.values()) > self.max_bytes
        ):
            oldest = by_age.pop(0)
            if oldest is keep:
                if len(self._sessions) == 1 and keep.size > self.max_bytes:
                    raise APIError(
                        413,
                        "the computer-use session is too large; start a "
                        "new one with fewer screenshots",
                        "session_too_large",
                    )
                continue
            del self._sessions[oldest.id]


def _messages(body, *, required):
    messages = body.get("messages")
    if messages is None and not required:
        return []
    if (
        not isinstance(messages, list)
        or not messages
        or not all(
            isinstance(m, dict) and isinstance(m.get("role"), str) for m in messages
        )
    ):
        raise APIError(400, "messages must be a non-empty list of messages with a role")
    return messages


def _chat(session, overrides):
    """The Chat request of the session as it stands, with a request's own
    fields over the session's."""
    chat = {
        **session.chat,
        **{k: v for k, v in overrides.items() if k not in _SESSION_FIELDS},
    }
    chat["messages"] = list(session.messages)
    chat["stream"] = False
    return chat


def post_session(exchange, body, deadline):
    messages = _messages(body, required=False)
    chat = {k: v for k, v in body.items() if k not in _SESSION_FIELDS}
    session = exchange.app.computer_sessions.create(chat, messages)
    exchange.send_json(200, session.info())


def get_session(exchange, session_id):
    try:
        session = exchange.app.computer_sessions.get(session_id)
    except APIError as error:
        exchange.safe_error(error)
        return
    exchange.send_json(200, session.info())


def delete_session(exchange, session_id):
    store = exchange.app.computer_sessions
    try:
        session = store.get(session_id)
    except APIError as error:
        exchange.safe_error(error)
        return
    with session.lock:
        if session.decision is not None:
            exchange.app.backend.cancel(session.decision)
    store.delete(session_id)
    exchange.send_json(
        200, {"id": session_id, "object": "computer.session", "deleted": True}
    )


def post_append(exchange, body, deadline):
    store = exchange.app.computer_sessions
    session = store.get(body.get("session"))
    messages = _messages(body, required=True)
    prefill = body.get("prefill", True)
    cancel = body.get("cancel_decision", False)
    if not isinstance(prefill, bool) or not isinstance(cancel, bool):
        raise APIError(400, "prefill and cancel_decision must be booleans")
    with session.lock:
        if cancel and session.decision is not None:
            exchange.app.backend.cancel(session.decision)
        session.messages.extend(messages)
    store.grew(session, json_codec.encoded_size(messages))
    if not prefill:
        exchange.send_json(200, session.info())
        return None
    chat = _chat(session, {"priority": "background", **body})
    chat["max_tokens"] = 1
    chat.pop("max_completion_tokens", None)
    exchange.reserve_input(session.size)
    job = exchange.app.prepare(chat, deadline=deadline)
    with session.lock:
        session.prefills += 1
    released = threading.Event()

    def answer(job):
        try:
            result = exchange.collect(job).result
        finally:
            _prefilled(session, released)
        exchange.send_json(200, {**session.info(), "usage": usage_dict(result, job)})

    # A prefill the server never submits (its client left first) must not hold
    # the session's decisions: its count drops when the job goes.
    weakref.finalize(job, _prefilled, session, released)
    return job, answer


def _prefilled(session, released):
    if released.is_set():
        return
    released.set()
    with session.lock:
        session.prefills -= 1
        session.lock.notify_all()


def post_decide(exchange, body, deadline):
    session = exchange.app.computer_sessions.get(body.get("session"))
    append = body.get("append", True)
    streamed = body.get("stream", False)
    if not isinstance(append, bool) or not isinstance(streamed, bool):
        raise APIError(400, "append and stream must be booleans")
    with session.lock:
        session.lock.wait_for(
            lambda: session.prefills == 0,
            timeout=min(PREFILL_WAIT_SECONDS, max(deadline - time.monotonic(), 0)),
        )
    chat = _chat(session, {"priority": "foreground", **body})
    exchange.reserve_input(session.size)
    job = exchange.app.prepare(chat, deadline=deadline)
    with session.lock:
        session.decision = job

    def collect(**callbacks):
        try:
            return exchange.collect(job, **callbacks)
        finally:
            with session.lock:
                if session.decision is job:
                    session.decision = None

    def remember(collected):
        """The reply's message, appended to the session when asked."""
        message = {"role": "assistant", "content": collected.content or None}
        if collected.tool_calls:
            message["tool_calls"] = collected.tool_calls
        if append:
            # The reasoning stays out: a template renders an earlier turn
            # without it, so the next request's prompt matches this one's.
            with session.lock:
                session.messages.append(
                    {**message, "content": message["content"] or ""}
                )
            exchange.app.computer_sessions.grew(
                session, json_codec.encoded_size(message)
            )
        return message

    def answer(job):
        collected = collect()
        message = remember(collected)
        if collected.reasoning:
            message["reasoning_content"] = collected.reasoning
        response = openai.completion_response(
            exchange.app.response_model,
            job,
            collected.result,
            message,
            collected.called,
        )
        response["session"] = session.info()
        exchange.send_json(200, response)

    def answer_streamed(job):
        """Chat completion chunks as the decision is written, so the agent can act on
        its first command while the model writes the next; the last chunk carries the
        usage and the session."""
        chunk = partial(
            openai.stream_chunk,
            exchange.app.response_model,
            job.public_id,
            job.created_at,
        )
        started = False

        def start():
            nonlocal started
            started = True
            exchange.start_event_stream()
            exchange.sse(chunk({"role": "assistant", "content": ""}))

        def keepalive():
            if started:
                exchange.sse(chunk({}))
            else:
                exchange.sse_keepalive()

        def run():
            collected = collect(
                on_start=start,
                streaming=True,
                on_text=lambda field, text: exchange.sse(chunk({field: text})),
                on_tool_delta=lambda delta: exchange.sse(
                    chunk({"tool_calls": [delta]})
                ),
                on_idle=keepalive,
            )
            remember(collected)
            exchange.sse(
                chunk({}, openai.finish_reason(collected.result, collected.called))
            )
            final = chunk({}, usage=usage_dict(collected.result, job))
            final["session"] = session.info()
            exchange.sse(final)
            exchange.sse("[DONE]")

        def send_error(error):
            exchange.sse(exchange.errors.payload(error))
            exchange.sse("[DONE]")

        exchange.guarded_stream(job, run, send_error)

    return job, answer_streamed if streamed else answer
