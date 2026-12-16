"""One local HTTP server for the sandbox pages and the dashboard.

Sandbox: /task/<id> pages, /api/nav (where the sandbox window should be),
/api/state and /api/layout (what the pages report). Dashboard: / lists runs,
/run/<name> shows a run's tasks step by step with their screenshots,
/compare sets the runs side by side.
"""

import html
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from .pages import PAGES

RUNS = Path(__file__).resolve().parent.parent / "runs"


def all_pages() -> dict:
    try:
        from .pages_desktop import DESKTOP_PAGES
    except ImportError:
        DESKTOP_PAGES = {}
    return {**PAGES, **DESKTOP_PAGES}


class Sandbox:
    def __init__(self):
        self.lock = threading.Lock()
        self.nav = "/task/home?managed=1"
        self.nav_time = time.time()
        self.states: dict[str, tuple[float, dict]] = {}
        self.layouts: dict[str, tuple[float, dict]] = {}

    def go(self, task: str) -> float:
        with self.lock:
            self.nav = f"/task/{task}?managed=1"
            self.nav_time = time.time()
            self.states.pop(task, None)
            self.layouts.pop(task, None)
            return self.nav_time

    def wait_layout(self, task: str, since: float, timeout: float = 15) -> dict:
        end = time.time() + timeout
        while time.time() < end:
            with self.lock:
                got = self.layouts.get(task)
            if got and got[0] >= since:
                return got[1]
            time.sleep(0.1)
        raise TimeoutError(f"page {task} did not load")

    def layout(self, task: str) -> dict | None:
        with self.lock:
            got = self.layouts.get(task)
        return got[1] if got else None

    def state(self, task: str) -> dict:
        with self.lock:
            got = self.states.get(task)
        return got[1] if got else {}


# --- dashboard ---------------------------------------------------------------

CSS = """
:root { --bg: #f6f7f9; --fg: #1b2230; --muted: #657084; --card: #fff; --line: #dde2ea;
        --ok: #1e8e3e; --bad: #c5221f; --accent: #2f6fde; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #14171c; --fg: #e6e9ef; --muted: #9aa4b5; --card: #1d2129; --line: #2e343f;
          --ok: #5bb974; --bad: #f28b82; --accent: #8ab4f8; } }
body { margin: 0; background: var(--bg); color: var(--fg); font: 14px -apple-system, sans-serif; }
main { max-width: 1200px; margin: 0 auto; padding: 20px 16px 60px; }
a { color: var(--accent); text-decoration: none; }
h1 { font-size: 22px; } h2 { font-size: 17px; margin-top: 28px; }
table { border-collapse: collapse; width: 100%; background: var(--card); }
th, td { padding: 7px 10px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; }
th { color: var(--muted); font-weight: 600; }
.ok { color: var(--ok); font-weight: 600; } .bad { color: var(--bad); font-weight: 600; }
.muted { color: var(--muted); }
.step { display: grid; grid-template-columns: minmax(0, 560px) 1fr; gap: 16px; background: var(--card);
        border: 1px solid var(--line); border-radius: 10px; padding: 12px; margin: 10px 0; }
.step img { width: 100%; border-radius: 6px; border: 1px solid var(--line); }
pre { white-space: pre-wrap; word-break: break-word; font-size: 12px; margin: 6px 0; }
details summary { cursor: pointer; color: var(--muted); }
@media (max-width: 760px) { .step { grid-template-columns: 1fr; } }
"""


def _doc(title: str, body: str, refresh: bool = False) -> bytes:
    meta = "<meta http-equiv='refresh' content='3'>" if refresh else ""
    return (f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width, initial-scale=1'>{meta}<title>{html.escape(title)}"
            f"</title><style>{CSS}</style></head><body><main>{body}</main></body></html>").encode()


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_run(name: str) -> tuple[dict, list[dict]]:
    run = RUNS / name
    meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").exists() else {}
    return meta, _jsonl(run / "results.jsonl")


def summarize(results: list[dict]) -> dict:
    tasks = [r for r in results if r["kind"] == "task"]
    probes = [r for r in results if r["kind"] == "probe"]
    out = {}
    if tasks:
        out["tasks"] = f"{sum(r['success'] for r in tasks)}/{len(tasks)}"
        out["steps"] = round(sum(r["steps"] for r in tasks) / len(tasks), 1)
    if probes:
        out["probes"] = f"{sum(r['hit'] for r in probes)}/{len(probes)}"
    calls = [s for r in results for s in r.get("seconds", [])]
    if calls:
        out["s_per_call"] = round(sum(calls) / len(calls), 1)
    return out


def page_index() -> bytes:
    rows = []
    for run in sorted(RUNS.glob("*"), reverse=True):
        if not (run / "meta.json").exists():
            continue
        meta, results = load_run(run.name)
        s = summarize(results)
        state = "running" if not meta.get("finished") else ""
        rows.append(
            f"<tr><td><a href='/run/{html.escape(run.name)}'>{html.escape(run.name)}</a> "
            f"<span class='muted'>{state}</span></td><td>{html.escape(meta.get('model', ''))}</td>"
            f"<td>{meta.get('mode', '')}</td><td>{meta.get('reasoning') or 'default'}</td>"
            f"<td>{s.get('tasks', '')}</td><td>{s.get('probes', '')}</td>"
            f"<td>{s.get('steps', '')}</td><td>{s.get('s_per_call', '')}</td></tr>")
    body = ("<h1>Computer use runs</h1><p><a href='/compare'>Compare models</a></p><table><tr>"
            "<th>Run</th><th>Model</th><th>Mode</th><th>Reasoning</th><th>Tasks done</th>"
            "<th>Probes hit</th><th>Steps/task</th><th>s/call</th></tr>" + "".join(rows) + "</table>")
    return _doc("Computer use runs", body, refresh=any("running" in r for r in rows))


def _step_html(run: str, step: dict) -> str:
    action = json.dumps(step.get("action"), ensure_ascii=False) if step.get("action") else ""
    note = step.get("result", "")
    img = f"<img src='/files/{html.escape(run)}/{html.escape(step['image'])}' loading='lazy'>" \
        if step.get("image") else ""
    if step.get("zoom"):
        img += f"<img src='/files/{html.escape(run)}/{html.escape(step['zoom'])}' loading='lazy'>"
    thought = step.get("reasoning") or ""
    content = step.get("content") or ""
    extra = ""
    if thought:
        extra += f"<details><summary>reasoning ({len(thought)} chars)</summary><pre>" \
                 f"{html.escape(thought)}</pre></details>"
    if content:
        extra += f"<pre>{html.escape(content[:2000])}</pre>"
    if step.get("verify"):
        extra += f"<pre>check: {html.escape(step['verify'].get('content', ''))}</pre>"
    if step.get("expert"):
        ex = step["expert"]
        extra += (f"<div><b>Expert</b> <span class='muted'>{html.escape(str(ex.get('model', '')))}"
                  f", {ex.get('seconds', 0)} s: {html.escape(ex.get('reason', ''))}</span>"
                  f"<pre>{html.escape(ex.get('advice', ''))}</pre></div>")
        if ex.get("image"):
            img += f"<img src='/files/{html.escape(run)}/{html.escape(ex['image'])}' loading='lazy'>"
    if step.get("context"):
        extra += f"<div class='muted'>{html.escape(step['context'])}</div>"
    return (f"<div class='step'><div>{img}</div><div><b>Step {step.get('step', '')}</b> "
            f"<span class='muted'>{step.get('seconds', 0):.1f} s</span>"
            f"<pre>{html.escape(action)}</pre><div class='muted'>{html.escape(note)}</div>{extra}"
            "</div></div>")


def page_run(name: str) -> bytes:
    meta, results = load_run(name)
    s = summarize(results)
    head = (f"<p><a href='/'>All runs</a></p><h1>{html.escape(name)}</h1><p>Model "
            f"<b>{html.escape(meta.get('model', ''))}</b> · coordinates {meta.get('coords')} · "
            f"reasoning {meta.get('reasoning') or 'default'} · " +
            " · ".join(f"{k} {v}" for k, v in s.items()) + "</p>")
    rows, sections = [], []
    for r in results:
        if r["kind"] == "task":
            verdict = "<span class='ok'>done</span>" if r["success"] else "<span class='bad'>failed</span>"
            rows.append(f"<tr><td><a href='#{r['id']}'>{r['id']}</a></td><td>L{r['level']}</td>"
                        f"<td>{verdict}</td><td>{r['steps']}</td><td>{html.escape(r['why'])}</td></tr>")
            steps = "".join(_step_html(name, st) for st in r.get("trace", []))
            sections.append(f"<h2 id='{r['id']}'>{r['id']} · {html.escape(r['instruction'])}</h2>"
                            f"<p>{verdict} <span class='muted'>{html.escape(r['why'])}</span></p>{steps}")
        else:
            verdict = "<span class='ok'>hit</span>" if r["hit"] else "<span class='bad'>miss</span>"
            rows.append(f"<tr><td>{r['task']}</td><td>{r['probe_kind']}</td><td>{verdict}</td>"
                        f"<td>{r['seconds'][0]:.1f} s</td><td>{html.escape(r['instruction'])}</td></tr>")
            sections.append(f"<h2>{html.escape(r['instruction'])}</h2><p>{verdict} "
                            f"<span class='muted'>{html.escape(r.get('why', ''))}</span></p>"
                            + _step_html(name, r["trace"][0]))
    table = "<table>" + "".join(rows) + "</table>"
    return _doc(name, head + table + "".join(sections), refresh=not meta.get("finished"))


def page_compare() -> bytes:
    runs = []
    for run in sorted(RUNS.glob("*")):
        if (run / "meta.json").exists():
            meta, results = load_run(run.name)
            runs.append((run.name, meta, results))
    ids = []
    for _, _, results in runs:
        for r in results:
            key = (r["kind"], r.get("id") or r["instruction"])
            if key not in ids:
                ids.append(key)
    head = "".join(f"<th><a href='/run/{html.escape(n)}'>{html.escape(m.get('model', n))}</a><br>"
                   f"<span class='muted'>{m.get('mode')} · {m.get('reasoning') or 'default'}</span></th>"
                   for n, m, _ in runs)
    rows = []
    for kind, key in ids:
        cells = []
        for _, _, results in runs:
            match = [r for r in results if r["kind"] == kind and (r.get("id") or r["instruction"]) == key]
            if not match:
                cells.append("<td></td>")
                continue
            r = match[-1]
            ok = r["success"] if kind == "task" else r["hit"]
            extra = f" ({r['steps']} steps)" if kind == "task" else ""
            cells.append(f"<td class='{'ok' if ok else 'bad'}'>{'✓' if ok else '✗'}{extra}</td>")
        rows.append(f"<tr><td>{kind}</td><td>{html.escape(key)}</td>{''.join(cells)}</tr>")
    body = (f"<p><a href='/'>All runs</a></p><h1>Compare</h1><table><tr><th></th><th>Task or probe</th>"
            f"{head}</tr>{''.join(rows)}</table>")
    return _doc("Compare", body)


def make_handler(sandbox: Sandbox):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, body: bytes, kind="text/html; charset=utf-8", code=200):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = unquote(self.path.split("?")[0])
            if path.startswith("/task/") and path[6:] in all_pages():
                return self._send(all_pages()[path[6:]].encode())
            if path == "/api/nav":
                return self._send(json.dumps({"path": sandbox.nav}).encode(), "application/json")
            if path == "/":
                return self._send(page_index())
            if path == "/compare":
                return self._send(page_compare())
            if path.startswith("/run/") and (RUNS / path[5:]).is_dir():
                return self._send(page_run(path[5:]))
            if path.startswith("/files/"):
                file = (RUNS / path[7:]).resolve()
                if RUNS in file.parents and file.is_file():
                    kind = "image/jpeg" if file.suffix == ".jpg" else "image/png"
                    return self._send(file.read_bytes(), kind)
            self._send(b"not found", "text/plain", 404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            now = time.time()
            with sandbox.lock:
                if self.path == "/api/state":
                    sandbox.states[body["task"]] = (now, body["state"])
                elif self.path == "/api/layout":
                    sandbox.layouts[body["task"]] = (now, body)
            self._send(b"{}", "application/json")

    return Handler


def serve(port: int, sandbox: Sandbox | None = None) -> tuple[ThreadingHTTPServer, Sandbox]:
    sandbox = sandbox or Sandbox()
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(sandbox))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, sandbox
