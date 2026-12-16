"""How much of a step's latency a streaming computer-use mode could remove, measured
offline: python -m cu.streamprobe RUN TASK [--frames N] [--port P]

Replays a recorded task's screenshots and actions through the model three ways and
times each decision. Nothing is clicked or typed.

- drop: the harness today. Older screenshots are replaced by text, which edits
  earlier messages, so the cached prefix ends there.
- append: the conversation only grows; each request resumes where the last ended.
- prewarm: append, and as each frame "arrives" a prefill-only request (one output
  token) reads it, as an engine streaming the desktop would while the previous
  action runs. The decision request then finds everything but a few tokens cached.
- session: the server keeps the conversation (/v1/computer/sessions): each frame
  is sent once and prefilled there at background priority, and a decision sends
  only the session's id.

Each mode gets its own system prompt, so none reuses another's cache.
"""

import argparse
import json
import statistics
import time
import urllib.request
import uuid

from PIL import Image

from .desktop import _drop_old_images, system_prompt, tool
from .model import image_part
from .server import RUNS


def chat(port: int, model: str, messages, max_tokens: int, tools=True) -> tuple[float, dict]:
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
            "reasoning_effort": "low"}
    if tools:
        body["tools"] = [tool()]
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=600) as r:
        reply = json.load(r)
    return time.monotonic() - start, reply.get("usage", {})


def post(port: int, path: str, body: dict) -> tuple[float, dict]:
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=600) as r:
        reply = json.load(r)
    return time.monotonic() - start, reply


def replay_session(port: int, model: str, shots) -> list[dict]:
    w, h = shots[0][0].size
    _, session = post(port, "/v1/computer/sessions", {
        "model": model, "temperature": 0, "reasoning_effort": "low", "max_tokens": 120,
        "tools": [tool()],
        "messages": [{"role": "system",
                      "content": f"[session {uuid.uuid4().hex[:8]}]\n" + system_prompt(w, h)}]})
    sid, out = session["id"], []
    for i, (image, entry) in enumerate(shots):
        text = ("Task: (replayed)\n\n" if i == 0 else "") + entry.get("context", "") + \
            "\nThe screen now:"
        warm, _ = post(port, "/v1/computer/append", {"session": sid, "messages": [
            {"role": "user", "content": [{"type": "text", "text": text}, image_part(image)]}]})
        seconds, reply = post(port, "/v1/computer/decide", {"session": sid, "append": False})
        usage = reply.get("usage", {})
        details = usage.get("prompt_tokens_details") or {}
        out.append({"step": i + 1, "seconds": round(seconds, 2), "prewarm": round(warm, 2),
                    "prompt": usage.get("prompt_tokens"), "cached": details.get("cached_tokens"),
                    "reuse_end": details.get("reuse_end")})
        call = {"id": f"call_{i}", "type": "function",
                "function": {"name": "computer_use", "arguments": json.dumps(entry["action"])}}
        post(port, "/v1/computer/append", {"session": sid, "prefill": False, "messages": [
            {"role": "assistant", "content": entry.get("content") or "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call["id"],
             "content": str(entry.get("result", ""))[:300]}]})
        print("session", out[-1], flush=True)
    urllib.request.urlopen(urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/computer/sessions/{sid}", method="DELETE"), timeout=30)
    return out


def frames(run: str, task: str, n: int):
    for line in (RUNS / run / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("kind") == "task" and r["id"] == task:
            steps = [e for e in r["trace"] if isinstance(e.get("step"), int) and e.get("action")]
            for e in steps[:n]:
                yield Image.open(RUNS / run / e["image"]).convert("RGB"), e
            return
    raise SystemExit(f"{task} not in {run}")


def replay(port: int, model: str, mode: str, shots) -> list[dict]:
    w, h = shots[0][0].size
    messages = [{"role": "system", "content": f"[{mode} {uuid.uuid4().hex[:8]}]\n" +
                 system_prompt(w, h)}]
    out = []
    for i, (image, entry) in enumerate(shots):
        text = ("Task: (replayed)\n\n" if i == 0 else "") + entry.get("context", "") + \
            "\nThe screen now:"
        messages.append({"role": "user", "content": [{"type": "text", "text": text},
                                                     image_part(image)]})
        if mode == "drop":
            _drop_old_images(messages, 3)
        warm = None
        if mode == "prewarm":
            warm, _ = chat(port, model, messages, 1, tools=True)
        seconds, usage = chat(port, model, messages, 120)
        details = usage.get("prompt_tokens_details") or {}
        out.append({"step": i + 1, "seconds": round(seconds, 2), "prewarm": warm and round(warm, 2),
                    "prompt": usage.get("prompt_tokens"), "cached": details.get("cached_tokens"),
                    "reuse_end": details.get("reuse_end")})
        call = {"id": f"call_{i}", "type": "function",
                "function": {"name": "computer_use", "arguments": json.dumps(entry["action"])}}
        messages.append({"role": "assistant", "content": entry.get("content") or "",
                         "tool_calls": [call]})
        messages.append({"role": "tool", "tool_call_id": call["id"],
                         "content": str(entry.get("result", ""))[:300]})
        print(mode, out[-1], flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("task")
    p.add_argument("--frames", type=int, default=12)
    p.add_argument("--port", type=int, default=8101)
    p.add_argument("--modes", default="drop,append,prewarm")
    args = p.parse_args()
    with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/v1/models") as r:
        model = json.load(r)["data"][0]["id"]
    shots = list(frames(args.run, args.task, args.frames))
    results = {mode: replay_session(args.port, model, shots) if mode == "session"
               else replay(args.port, model, mode, shots) for mode in args.modes.split(",")}
    print("\nmode     decision s (median, mean)   prompt tokens (median)   cached (median)")
    for mode, rows in results.items():
        s = [r["seconds"] for r in rows[1:]]  # the first step has nothing to reuse
        print(f"{mode:8} {statistics.median(s):6.2f} {statistics.mean(s):6.2f}"
              f"   {statistics.median(r['prompt'] for r in rows):8.0f}"
              f"   {statistics.median(r['cached'] or 0 for r in rows):8.0f}")
    for mode in ("prewarm", "session"):
        if mode in results:
            warm = [r["prewarm"] for r in results[mode][1:]]
            print(f"{mode} prefill (hidden behind the action and settle): median "
                  f"{statistics.median(warm):.2f} s")


if __name__ == "__main__":
    main()
