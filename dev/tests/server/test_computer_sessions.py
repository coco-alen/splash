import json
import threading

from dev.tests.server_fixtures import FakeRuntime, HarnessTestCase, Plan
from server import protocol as native_wire
from server.dialects import computer


def _post(harness, path, body):
    status, _, payload = harness.request("POST", path, body)
    return status, json.loads(payload)


class ComputerSessionTests(HarnessTestCase):
    def _session(self, harness, **fields):
        body = {
            "model": "test-model",
            "messages": [{"role": "system", "content": "operate the desktop"}],
            "temperature": 0,
            **fields,
        }
        status, session = _post(harness, "/v1/computer/sessions", body)
        self.assertEqual(status, 200)
        self.assertTrue(session["id"].startswith("cs_"))
        self.assertEqual(session["messages"], 1)
        return session["id"]

    def test_append_prefills_at_background_priority_with_one_token(self):
        runtime = FakeRuntime(Plan([[4]]))
        harness = self.harness(runtime)
        session = self._session(harness)
        status, answer = _post(
            harness,
            "/v1/computer/append",
            {"session": session, "messages": [{"role": "user", "content": "frame 1"}]},
        )
        self.assertEqual(status, 200)
        self.assertEqual(answer["messages"], 2)
        self.assertIn("prompt_tokens", answer["usage"])
        frame = runtime.requests[0].frame
        self.assertEqual(frame.logical_max_output_tokens, 1)
        self.assertEqual(frame.priority, native_wire.RequestPriority.BACKGROUND)
        rendered, _ = harness.tokenizer.templates[-1]
        self.assertEqual(
            [m["content"] for m in rendered], ["operate the desktop", "frame 1"]
        )

    def test_append_without_prefill_submits_nothing(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        session = self._session(harness)
        status, answer = _post(
            harness,
            "/v1/computer/append",
            {
                "session": session,
                "messages": [{"role": "user", "content": "frame"}],
                "prefill": False,
            },
        )
        self.assertEqual((status, answer["messages"]), (200, 2))
        self.assertEqual(runtime.requests, [])

    def test_decide_generates_from_the_whole_session_and_appends_its_reply(self):
        runtime = FakeRuntime(Plan([[4]]), Plan([[1], [26], [27]]), Plan([[4]]))
        harness = self.harness(runtime)
        session = self._session(harness, max_tokens=64)
        _post(
            harness,
            "/v1/computer/append",
            {"session": session, "messages": [{"role": "user", "content": "frame"}]},
        )
        status, response = _post(harness, "/v1/computer/decide", {"session": session})
        self.assertEqual(status, 200)
        self.assertEqual(response["object"], "chat.completion")
        message = response["choices"][0]["message"]
        self.assertEqual(message["content"], "answer\n")
        self.assertEqual(message["reasoning_content"], "because ")
        self.assertEqual(response["session"]["messages"], 3)
        frame = runtime.requests[1].frame
        self.assertEqual(frame.priority, native_wire.RequestPriority.FOREGROUND)
        self.assertEqual(frame.logical_max_output_tokens, 64)
        # The next request renders the decision as an ordinary earlier turn.
        _post(
            harness,
            "/v1/computer/append",
            {"session": session, "messages": [{"role": "user", "content": "next"}]},
        )
        rendered, _ = harness.tokenizer.templates[-1]
        self.assertEqual(
            [(m["role"], m["content"]) for m in rendered],
            [
                ("system", "operate the desktop"),
                ("user", "frame"),
                ("assistant", "answer\n"),
                ("user", "next"),
            ],
        )

    def test_decide_can_leave_the_session_unchanged(self):
        harness = self.harness(FakeRuntime(Plan([[4]])))
        session = self._session(harness)
        _post(
            harness,
            "/v1/computer/append",
            {
                "session": session,
                "messages": [{"role": "user", "content": "frame"}],
                "prefill": False,
            },
        )
        status, response = _post(
            harness, "/v1/computer/decide", {"session": session, "append": False}
        )
        self.assertEqual((status, response["session"]["messages"]), (200, 2))

    def test_unknown_session_and_bad_messages_are_refused(self):
        harness = self.harness(FakeRuntime())
        status, _ = _post(
            harness,
            "/v1/computer/append",
            {
                "session": "cs_" + "0" * 24,
                "messages": [{"role": "user", "content": "x"}],
            },
        )
        self.assertEqual(status, 404)
        session = self._session(harness)
        status, _ = _post(
            harness, "/v1/computer/append", {"session": session, "messages": []}
        )
        self.assertEqual(status, 400)
        status, _ = _post(
            harness, "/v1/computer/decide", {"session": session, "stream": "yes"}
        )
        self.assertEqual(status, 400)

    def test_a_streamed_decision_sends_chunks_and_appends_its_reply(self):
        runtime = FakeRuntime(Plan([[1], [26], [27]]), Plan([[4]]))
        harness = self.harness(runtime)
        session = self._session(harness)
        _post(
            harness,
            "/v1/computer/append",
            {
                "session": session,
                "messages": [{"role": "user", "content": "frame"}],
                "prefill": False,
            },
        )
        status, content_type, payload = harness.request(
            "POST", "/v1/computer/decide", {"session": session, "stream": True}
        )
        self.assertEqual(status, 200)
        self.assertTrue(content_type.startswith("text/event-stream"))
        events = [
            line[len("data: ") :]
            for line in payload.decode().splitlines()
            if line.startswith("data: ")
        ]
        self.assertEqual(events[-1], "[DONE]")
        chunks = [json.loads(e) for e in events[:-1]]
        content = "".join(
            c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"]
        )
        self.assertEqual(content, "answer\n")
        self.assertEqual(chunks[-1]["session"]["messages"], 3)
        self.assertIn("prompt_tokens", chunks[-1]["usage"])
        _post(
            harness,
            "/v1/computer/append",
            {"session": session, "messages": [{"role": "user", "content": "next"}]},
        )
        rendered, _ = harness.tokenizer.templates[-1]
        self.assertEqual(rendered[-2], {"role": "assistant", "content": "answer\n"})

    def test_get_and_delete(self):
        harness = self.harness(FakeRuntime())
        session = self._session(harness)
        status, _, payload = harness.request("GET", f"/v1/computer/sessions/{session}")
        self.assertEqual((status, json.loads(payload)["messages"]), (200, 1))
        status, _, payload = harness.request(
            "DELETE", f"/v1/computer/sessions/{session}"
        )
        self.assertEqual((status, json.loads(payload)["deleted"]), (200, True))
        status, _, _ = harness.request("GET", f"/v1/computer/sessions/{session}")
        self.assertEqual(status, 404)

    def test_decide_waits_for_the_sessions_prefill(self):
        prefill = Plan([[4]], block=True)
        runtime = FakeRuntime(prefill, Plan([[4]]))
        harness = self.harness(runtime)
        session = self._session(harness)
        results = {}

        def append():
            results["append"] = _post(
                harness,
                "/v1/computer/append",
                {"session": session, "messages": [{"role": "user", "content": "f"}]},
            )

        def decide():
            results["decide"] = _post(
                harness, "/v1/computer/decide", {"session": session}
            )

        appender = threading.Thread(target=append)
        appender.start()
        self.assertTrue(prefill.started.wait(2))
        decider = threading.Thread(target=decide)
        decider.start()
        decider.join(0.3)
        # The decision is not submitted while the prefill runs.
        self.assertEqual(len(runtime.requests), 1)
        prefill.release.set()
        appender.join(3)
        decider.join(3)
        self.assertEqual(results["append"][0], 200)
        self.assertEqual(results["decide"][0], 200)
        self.assertEqual(len(runtime.requests), 2)


class SessionStoreTests(HarnessTestCase):
    def test_least_recently_used_session_goes_first(self):
        store = computer.SessionStore(max_sessions=2)
        first = store.create({}, [])
        second = store.create({}, [])
        store.get(first.id)
        third = store.create({}, [])
        self.assertEqual(store.stats()["sessions"], 2)
        store.get(first.id)
        store.get(third.id)
        with self.assertRaises(computer.APIError):
            store.get(second.id)

    def test_one_session_over_the_byte_cap_is_refused(self):
        store = computer.SessionStore(max_bytes=10)
        session = store.create({}, [])
        with self.assertRaises(computer.APIError) as raised:
            store.grew(session, 100)
        self.assertEqual(raised.exception.status, 413)
