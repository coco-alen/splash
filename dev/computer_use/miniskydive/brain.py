"""MiniSkydive's brain (github.com/MiG-NJU/MiniSkydive, Apache-2.0) on this branch's models.

Its runtime is used as it is: one conversation that only grows, a fast mode (no thinking, one
action per screenshot, pixel coordinates) and a slow mode (thinking, a JSON verdict and plan).
By default nothing else is changed: its own screen capture, executor, prompt and shell tool
(the user's decision of 2026-12-19: reach MiniSkydive's level first). Only the endpoints differ:

  models   fast and slow may be different endpoints: the local Qwen4 on this branch's Splash
           server (`local`) or an Inco model (`kimi-k3.1-pro:fast`, `deepseek-v4.1-flash:fast`)
  speech   Splash Omni's Qwen3-ASR over HTTP (--asr sensevoice for its built-in one)

With --guarded, cu's protections are put around it: each action passes `cu.guard`, a hosted
model sees only the front app's windows, and the slow mode's `run_bash` is off.

    .venv/bin/python -m miniskydive.brain serve [--fast MODEL] [--slow MODEL]
    .venv/bin/python -m miniskydive.brain say "Open Calculator" ...   (typed, one after another)

`serve` listens on 8790 as MiniSkydive does: POST /v1/input/text {"text": ...}, and the
microphone through its own client, `skydive-agent mic --url ws://127.0.0.1:8790/v1/stream`.
"""

import argparse
import asyncio
import concurrent.futures
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

from skydive_agent.actions.executor import MacOSExecutor, coords_to_logical
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.config import AppConfig
from skydive_agent.llm.client import UnifiedDualModeLLM
from skydive_agent.types import ActionResult, ScreenFrame

from cu import guard, remote
from cu.control import Refused

HERE = Path(__file__).resolve().parent
SPLASH, INCO = "http://127.0.0.1:8101/v1", "https://api.inco.ai/v1"
HOSTED = ("kimi-k3.1-pro:fast", "deepseek-v4.1-flash:fast")
POINTER = {"click", "double_click", "right_click", "drag", "mouse_down", "mouse_up", "scroll",
           "stroke", "circle", "ellipse"}  # (circle and ellipse with color= are overlay ink)


# Added to MiniSkydive's system prompt (which is otherwise its own, unchanged).
NOTE = """
On this Mac:
- `run_bash` is NOT available in either mode: never put it in next_action_plan and never escalate for it. Do the task through the GUI commands; `recall_history` still works.
- An action may come back as `not allowed: ...`: that app, window or control is off limits here. Do not retry it; take another route or tell the user with `say`.
- In Microsoft Edge only the InPrivate window is used (`open_app "Microsoft Edge"` brings it up, `open_url` opens there). Use cmd+t for a new tab; never cmd+n, which opens a window that is off limits.
"""
MASKED = ("- Screenshots show only the windows of the app in front; everything else is flat "
          "gray. A gray screen means the app in front is private or has no window: use "
          "`open_app` rather than clicking on gray.\n")


# What cu live gives its model and MiniSkydive does not (LIVE.md, "history and state"): the
# state a screenshot does not show, and what a request does and does not cover. Added to
# MiniSkydive's prompt and to each turn; --stock leaves both out.
RULES = """
Understanding the request (both modes):
- Each turn ends with a `State:` line read from the system, not from the picture: the app in front, the tabs of its front window left to right with the current one marked, how many windows it has, the other open apps. Trust it for which tabs and windows exist, and compare it with the State of earlier turns to see what your actions changed.
- Do what was asked and no more. Stay in the app, window and tab in use. Never quit an app, close or reload other tabs or windows, or move to another app unless the request says so.
- "The previous / last / other one" (page, tab, window, document, file) is the one that was in use BEFORE the current one, as the turns above show: never the current one. `hotkey cmd+w` closes the CURRENT tab or window, so it is wrong for "the previous one": click the close button on that tab itself (in a tab bar it appears when the pointer is over the tab: `move` there first), or switch to it, close it, and return to where the user was.
- Tabs have two commands of their own here, for any app with a tab bar (browsers, Finder, editors): `select_tab N` and `close_tab N`, where N is the tab's number in the State line. Always use them instead of clicking in a tab bar or pressing cmd+w: `close_tab N` closes exactly that tab and leaves the user on the tab they were on.
- `open_url` already opens its page in a new tab: do not press cmd+t before it (that leaves a blank tab behind).
- In LOW_THINK_REFLECT, check the State line: the task is complete only if the thing the user named changed, and nothing else did. If the wrong tab, window or file was closed or changed, the task is NOT complete: plan to restore it (cmd+shift+t reopens a closed browser tab) and then do what was asked.
"""


def front_tabs():
    """The tab buttons of the front window, left to right: [(element, title, current)]."""
    import ApplicationServices as AX

    from cu.axtree import _attr
    _, pid = guard.frontmost()
    window = _attr(AX.AXUIElementCreateApplication(pid), "AXFocusedWindow")
    from cu.axtree import _frame
    tabs, queue, seen, places = [], [(window, 0)] if window is not None else [], 0, set()
    while queue and seen < 1500:
        element, depth = queue.pop(0)
        seen += 1
        role = _attr(element, "AXRole")
        if role == "AXRadioButton" and _attr(element, "AXSubrole") == "AXTabButton":
            place = tuple(round(v) for v in (_frame(element) or (len(tabs), 0, 0, 0)))
            if place not in places:  # Edge lists each tab three times
                places.add(place)
                title = re.sub(r" - (Sleeping|Memory usage).*$", "", str(
                    _attr(element, "AXTitle") or _attr(element, "AXDescription") or ""))
                tabs.append((element, title, bool(_attr(element, "AXValue")), place))
        elif role != "AXWebArea" and depth < 9:
            queue.extend((c, depth + 1) for c in _attr(element, "AXChildren") or [])
    return sorted(tabs, key=lambda t: (t[3][1] // 30, t[3][0]))  # left to right


def tab_command(verb: str, n: int) -> str | None:
    """select_tab N / close_tab N on the front window, through Accessibility: the tab is
    chosen by its place in the State line, not by a click on a small target (closing a tab
    by pixels took Kimi a dozen clicks in Finder, and sometimes the wrong tab). Closing a
    tab that is not the current one returns to the current one. Returns an error or None."""
    import ApplicationServices as AX

    from cu import control
    tabs = front_tabs()
    if not 1 <= n <= len(tabs):
        return f"there is no tab {n}: the front window has {len(tabs)} tab(s)"
    current = next((i for i, t in enumerate(tabs, 1) if t[2]), n)
    if verb == "select_tab" or n != current:
        AX.AXUIElementPerformAction(tabs[n - 1][0], "AXPress")
        time.sleep(0.25)
    if verb == "close_tab":
        control.key("cmd+w", strict=False)  # (strict is the suite's sandbox rule)
        time.sleep(0.3)
        back = current if current < n else current - 1
        tabs = front_tabs()
        if n != current and 1 <= back <= len(tabs):
            AX.AXUIElementPerformAction(tabs[back - 1][0], "AXPress")
            time.sleep(0.15)
    return None


def state_line() -> str:
    """The front app, its front window's tabs (numbered as select_tab and close_tab take
    them), its window count and the other open apps."""
    from cu.desktop import app_state
    try:
        name = guard.frontmost()[0]
        rest = re.sub(r"\. (Tabs of the front .*? window, left to right: .*?\)|The front .*? "
                      r"window has one tab)(?=\. |$)", "", app_state(), flags=re.S)
        tabs = front_tabs()
        listed = ""
        if len(tabs) > 1:
            shown = "; ".join(f"{i} {t[1][:40]!r}" + (" (current)" if t[2] else "")
                              for i, t in enumerate(tabs, 1))
            listed = (f" Its front window has {len(tabs)} tabs, left to right: {shown}. "
                      "To switch to or close a tab: `select_tab N` / `close_tab N`.")
        return f"State: {name} is in front.{listed}{rest.lstrip('.')}".rstrip() + \
            ("" if rest.endswith(".") or not rest else ".")
    except Exception:
        return ""


def with_state():
    """Every runtime (the app makes one per session) gets RULES in its prompt and the State
    line on each turn. Patched on the classes, since the sessions build their own."""
    from skydive_agent.context.memory import SharedKVCacheMemory32K
    if getattr(SkyDiveRuntime, "_splash", False):
        return
    made, append = SkyDiveRuntime.__init__, SharedKVCacheMemory32K.append_user

    def init(self, *args, **kwargs):
        made(self, *args, **kwargs)
        self.memory.system_prompt += RULES

    def append_user(self, text, **kwargs):
        if text.startswith("[MODE:") and threading.current_thread() is threading.main_thread():
            text = text + "\n" + state_line()
        return append(self, text, **kwargs)
    SkyDiveRuntime.__init__, SharedKVCacheMemory32K.append_user = init, append_user

    # The local model sometimes writes `say "..." and done "..."` on one line, which the
    # parser takes as one long reply (shown, and spoken): split it back into two commands.
    from skydive_agent.actions.parser import LineActionParser
    from skydive_agent.types import ActionCommand

    def split(commands):
        out = []
        for cmd in commands:
            text = str(cmd.args.get("text", "")) if cmd.verb == "say" else ""
            both = re.match(r'(.*?)"\s*(?:and|then|,|;)?\s*done\s+"?(.*)$', text, re.S)
            if both:
                out.append(ActionCommand(verb="say", args={"text": both.group(1)},
                                         raw=f'say "{both.group(1)}"'))
                out.append(ActionCommand(verb="done", args={"text": both.group(2)},
                                         raw=f'done "{both.group(2)}"'))
            else:
                out.append(cmd)
        return out
    # select_tab N / close_tab N: parsed here, and done here whichever executor is in use
    # (MiniSkydive's own, or the app session's).
    consume = LineActionParser._consume_line

    def consume_line(self, line):
        line = re.sub(r"\s*</?(tool_call|tool_response|think)\b.*$", "", line)  # stray tags
        line = line.strip().strip("`").strip()  # the plan quotes commands in backticks
        tab = re.match(r"(select_tab|close_tab)\s+\"?(\d+)\"?\s*\.?$", line)
        if tab:
            return [ActionCommand(verb=tab.group(1), args={"n": int(tab.group(2))},
                                  raw=line.strip())]
        return consume(self, line)
    LineActionParser._consume_line = consume_line

    def tabbed(execute):
        async def run(self, cmd, frame):
            if cmd.verb not in ("select_tab", "close_tab"):
                return await execute(self, cmd, frame)
            start = time.perf_counter()
            try:
                error = tab_command(cmd.verb, int(cmd.args["n"]))
            except Exception as problem:
                error = str(problem)
            return ActionResult(command=cmd, ok=error is None, error=error,
                                elapsed_ms=(time.perf_counter() - start) * 1000)
        return run
    from skydive_agent.api.skydive_session import _SkydiveWireExecutor

    # MiniSkydive types with whatever modifier keys are down at that moment: after a hotkey,
    # "cat litter" in Edge became cmd+t and opened blank tabs. cu's typing clears the flags.
    def type_text(self, text):
        from cu import control
        control.type_text(text)
    MacOSExecutor._type_text_sync = type_text
    MacOSExecutor.execute = tabbed(MacOSExecutor.execute)
    _SkydiveWireExecutor.execute = tabbed(_SkydiveWireExecutor.execute)

    feed, flush = LineActionParser.feed, LineActionParser.flush
    LineActionParser.feed = lambda self, delta: split(feed(self, delta))
    LineActionParser.flush = lambda self: split(flush(self))
    SkyDiveRuntime._splash = True
    guard.allow_all()  # (only so that every open app may be named in the State line)


def inco_key() -> str:
    key = os.environ.get("INCO_API_KEY", "") or os.environ.get("SKYDIVE_API_TOKEN", "")
    path = Path(os.environ.get("INCO_ENV", Path.home() / ".config/inco.env"))
    if not key and path.exists():
        for line in path.read_text().splitlines():
            if line.strip().startswith(("INCO_API_KEY=", "export INCO_API_KEY=")):
                key = line.split("=", 1)[1].strip().strip("\"'")
    if not key:  # the app can still send one (its Model panel)
        print("No Inco key: set INCO_API_KEY, ~/.config/inco.env, or the key in the app.",
              flush=True)
    return key


def endpoint(cfg, name: str):
    """`cfg` (an LLMConfig) pointed at `name`: `local`, or an Inco model."""
    cfg.dialect = "qwen4"  # enable_thinking in chat_template_kwargs, reasoning_effort for slow
    if name == "local" or "/" in name:  # the local model, by its id too
        with urllib.request.urlopen(SPLASH + "/models", timeout=10) as r:
            cfg.base_url, cfg.model = SPLASH, json.load(r)["data"][0]["id"]
        cfg.api_key_cleared = True
    elif name in HOSTED:
        cfg.base_url, cfg.model, cfg.api_key_value = INCO, name, inco_key()
        cfg.api_key_cleared = False
    else:
        sys.exit(f"model must be local or one of {', '.join(HOSTED)}")
    return cfg


class Llm(UnifiedDualModeLLM):
    """MiniSkydive's client, with the slow mode on another endpoint if `slow` is given."""

    def __init__(self, cfg, slow=None, **kwargs):
        super().__init__(cfg, **kwargs)
        self.slow = slow

    def for_session(self, session_id):
        return Llm(self.cfg, self.slow, http_client=self._client, session_id=session_id)

    def build_fast_action_payload(self, messages):
        payload = super().build_fast_action_payload(messages)
        if self.cfg.base_url == INCO:
            payload["thinking"] = {"type": "disabled"}
        return payload

    async def reflect_low_thinking(self, messages):
        if self.slow is None:
            return await super().reflect_low_thinking(messages)
        result = await self.slow.reflect_low_thinking(messages)
        self.last_usage = self.slow.last_usage
        return result


def on_main(function):
    """`function` run on the main thread, where the asyncio loop is: which app is in front
    (the guard and the mask both ask) is only kept current there. MiniSkydive calls its
    frame provider from worker threads; one such frame showed the app that had been in
    front."""
    def call(*args):
        if threading.current_thread() is threading.main_thread():
            return function(*args)
        done = concurrent.futures.Future()

        def run():
            try:
                done.set_result(function(*args))
            except BaseException as error:
                done.set_exception(error)
        LOOP[0].call_soon_threadsafe(run)
        return done.result(timeout=20)
    return call


LOOP = [None]  # the running loop, set when the runtime starts


def frames(hosted: bool, max_edge: int, quality: int):
    """The screen for the model: `cu`'s capture, masked if it leaves this Mac."""
    from cu.desktop import capture_screen

    @on_main
    def provide(seq: int) -> ScreenFrame:
        shot = capture_screen(points=True)
        if hosted:
            shot = remote.view(shot)
        if max(shot.size) > max_edge:
            scale = max_edge / max(shot.size)
            shot = shot.resize((round(shot.width * scale), round(shot.height * scale)))
        data = io.BytesIO()
        shot.convert("RGB").save(data, "JPEG", quality=quality)
        return ScreenFrame(jpeg_bytes=data.getvalue(), width=shot.width, height=shot.height,
                           seq=seq)
    return provide


class Guarded:
    """MiniSkydive's macOS executor behind `cu.guard`: a refused action is an error result,
    which the model reads as it reads any failed action."""

    def __init__(self, hosted: bool):
        self.guard, self.hosted = guard.Guard(), hosted
        self.guard.anywhere = True
        self.inner = MacOSExecutor(coord_space="pixel")

    def _points(self, args: dict, frame):
        pairs = [(args[a], args[b]) for a, b in (("x", "y"), ("x1", "y1"), ("x2", "y2"),
                                                  ("cx", "cy")) if a in args and b in args]
        pairs += [tuple(p[:2]) for p in args.get("points") or []]
        return [coords_to_logical(x, y, frame=frame, coord_space="pixel") for x, y in pairs]

    def _check(self, cmd, frame) -> str | None:
        """Raises Refused; returns a result's text if the action was done here."""
        verb, args = cmd.verb.lower(), cmd.args
        if verb == "open_app":
            from cu.desktop import DesktopAgent
            return DesktopAgent._open(self, str(args.get("text", "")))
        if verb == "open_url":
            return self._open_url(str(args.get("text", "")))
        if verb not in POINTER | {"type", "press", "hotkey"} or "color" in args:
            return None
        if self.hosted and remote.private_front():
            raise Refused(f"{guard.frontmost()[0]} is private: its window is not shown to "
                          "this model and it is not operated; open another app")
        if verb in POINTER:
            for x, y in self._points(args, frame):
                self.guard.point(x, y, drag=verb in ("drag", "stroke", "circle", "ellipse"))
        elif verb == "type":
            self.guard.keyboard(text=str(args.get("text", "")))
        else:
            self.guard.keyboard(combo="+".join(args.get("keys") or []))
        return None

    def _open_url(self, url: str) -> str:
        """A page in the browser the agent may use: Edge's InPrivate window when Edge is the
        browser (never the user's own Edge windows), else the browser in use."""
        from cu.desktop import _edge_inprivate, _until_front, the_browser
        from cu.do import EDGE_BINARY
        url = url.strip().strip("\"'")
        if "://" not in url:
            url = "https://" + url
        if not url.startswith(("http://", "https://")):
            raise Refused("open_url opens web pages only")
        browser = the_browser()
        if browser == guard.EDGE:
            self.guard.edge = True
            _edge_inprivate()
            subprocess.Popen([EDGE_BINARY, "--inprivate", url], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
        elif browser:
            subprocess.run(["open", "-a", browser, url], capture_output=True)
            _until_front(browser, min_seconds=0.3)
        else:
            raise Refused("no browser is installed")
        return f"opened {url} in {browser}"

    async def execute(self, cmd, frame):
        start = time.perf_counter()
        try:
            done = self._check(cmd, frame)  # on the main thread: see on_main
        except Refused as refusal:
            return ActionResult(command=cmd, ok=False, error=f"not allowed: {refusal}",
                                elapsed_ms=(time.perf_counter() - start) * 1000)
        except Exception as error:  # the guard could not look (Accessibility): do not act
            return ActionResult(command=cmd, ok=False, error=f"not done: {error}",
                                elapsed_ms=(time.perf_counter() - start) * 1000)
        if done is not None:
            return ActionResult(command=cmd, ok=True,
                                elapsed_ms=(time.perf_counter() - start) * 1000)
        return await self.inner.execute(cmd, frame)


def runtime(fast: str, slow: str | None, memory: str = "desktop", guarded: bool = False,
            asr: str = "omni", asr_port: int = 8178, stock: bool = False) -> SkyDiveRuntime:
    """MiniSkydive's runtime as it ships (its own capture, executor, prompt and shell tool),
    with only the endpoints chosen here. `guarded` puts cu's guard and mask around it."""
    import copy
    if not stock:
        with_state()
    cfg = AppConfig()
    endpoint(cfg.llm, fast)
    slow_llm = None
    if slow and slow != fast:
        slow_llm = UnifiedDualModeLLM(endpoint(copy.deepcopy(cfg.llm), slow))
    hosted = INCO in (cfg.llm.base_url, slow_llm.cfg.base_url if slow_llm else "")
    if asr == "omni":  # else its built-in SenseVoice
        cfg.asr.mode, cfg.asr.model = "http", "mlx-community/Qwen3-ASR-0.6B-4bit"
        cfg.asr.endpoint = f"http://127.0.0.1:{asr_port}/v1/audio/transcriptions"
        cfg.asr.api_key_cleared = True
    cfg.context.runs_dir = str(HERE.parent / "runs" / "miniskydive")
    cfg.context.prefill_on_rollover = not hosted
    cfg.context.desktop_memory_id = memory  # its history on disk, carried across runs
    cfg.vad.speech_dbfs, cfg.vad.hangover_ms = -50.0, 300
    agent = cfg.agent  # the values of MiniSkydive's config.toml
    agent.dry_run, agent.reflect_mode, agent.auto_capture_screen = False, "always", True
    agent.post_action_settle_ms, agent.watch_max_edge, agent.jpeg_quality = 180, 1280, 60
    agent.proactive_screen_watch, agent.think_frame_interval_ms = True, 220
    llm = Llm(cfg.llm, slow_llm)
    if not guarded:
        # cu's capture (ScreenCaptureKit, about 60 ms) where MiniSkydive's own, without its
        # app, takes 5.5 s a frame here (CGDisplayCreateImage). The app sends its own frames.
        return SkyDiveRuntime(cfg, llm=llm, frame_provider=frames(
            False, agent.watch_max_edge, agent.jpeg_quality))
    agent.allow_slow_bash = False
    guard.allow_all()
    rt = SkyDiveRuntime(cfg, llm=llm, executor=Guarded(hosted),
                        frame_provider=frames(hosted, agent.watch_max_edge, agent.jpeg_quality))
    rt.memory.system_prompt += NOTE + (MASKED if hosted else "")
    return rt


def log(start: float):
    def show(event):
        d, kind = event.data, event.type
        if kind in ("frame.captured", "context.stats", "input.accepted", "action.emit"):
            return
        text = {"action.result": lambda: f"{d.get('raw')}  -> "
                + ("ok" if d.get("ok") else str(d.get("error"))) + f"  ({d.get('elapsed_ms')} ms)",
                "reflection.json": lambda: f"{json.dumps(d.get('decision'), ensure_ascii=False)}"
                f"  ({d.get('elapsed_ms')} ms)"}.get(kind, lambda: json.dumps(
                    d, ensure_ascii=False)[:300])()
        print(f"[{time.monotonic() - start:7.2f}] {kind}: {text}", flush=True)
    return show


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="miniskydive.brain", description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=["serve", "say"])
    parser.add_argument("text", nargs="*", help="say: the requests, in order")
    parser.add_argument("--fast", default=os.environ.get("SKYDIVE_MODEL") or "auto",
                        help="local, or an Inco model (default: local if this branch's "
                        "Splash server is up, else Kimi)")
    parser.add_argument("--stock", action="store_true", help="MiniSkydive's prompt and turns "
                        "untouched: without the State line and the rules on scope")
    parser.add_argument("--slow", default="auto", help="the verifier and planner's model "
                        "(default: Kimi if there is an Inco key, else --fast's)")
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--guarded", action="store_true", help="cu's guard in front of each "
                        "action, masked screenshots for a hosted model, and no shell tool "
                        "(default: MiniSkydive as it ships)")
    parser.add_argument("--asr", choices=["omni", "sensevoice"], default="omni")
    parser.add_argument("--exit-with-parent", action="store_true", help="serve: stop when the "
                        "process that started this one (the app) is gone; a brain left "
                        "behind kept capturing the screen and slowed every other capture")
    parser.add_argument("--memory", default="desktop", help="the name of the history kept on "
                        "disk and restored at the start (a new name starts with none)")
    args = parser.parse_args(argv)

    import ApplicationServices
    if not ApplicationServices.AXIsProcessTrusted():
        if args.mode == "say":
            sys.exit("This needs Accessibility permission for the app running this terminal.")
        # Started by the app before it has been granted Accessibility: serve anyway (the
        # app shows what to grant); the State line and tab commands work once it is.
        print("No Accessibility permission yet: grant it to Splash Skydive.", flush=True)
    # On the seven-request scenario (LIVE.md): local fast + Kimi verifying was right on all
    # seven at 1.7 s a step; Kimi alone the same at 3 s a step; local alone missed one.
    if args.fast == "auto":
        try:
            urllib.request.urlopen(SPLASH + "/models", timeout=3).close()
            args.fast = "local"
        except OSError:
            args.fast = HOSTED[0]
    if args.slow == "auto":
        args.slow = HOSTED[0] if inco_key() else None
    print(f"models: fast {args.fast}, slow {args.slow or args.fast}", flush=True)
    rt = runtime(args.fast, args.slow, args.memory, args.guarded, args.asr, stock=args.stock)
    rt.on_event(log(time.monotonic()))
    if args.mode == "serve":
        import uvicorn
        from skydive_agent.api.server import create_app
        server = uvicorn.Server(uvicorn.Config(create_app(rt.cfg, runtime=rt),
                                               host="127.0.0.1", port=args.port))

        async def serve():
            LOOP[0] = asyncio.get_running_loop()
            if args.exit_with_parent:
                parent = os.getppid()

                async def watch():
                    while os.getppid() == parent:
                        await asyncio.sleep(2)
                    server.should_exit = True
                asyncio.create_task(watch())
            await server.serve()
        asyncio.run(serve())
        return 0

    async def typed():
        LOOP[0] = asyncio.get_running_loop()
        for text in args.text:
            began = time.monotonic()
            print(f"\n=== {text}", flush=True)
            result = await rt.submit_text(text, wait=True)
            steps = result.get("steps") or []
            print(f"=== {result.get('status')}: {len(steps)} steps, "
                  f"{time.monotonic() - began:.1f} s", flush=True)
        await rt.aclose()
    asyncio.run(typed())
    return 0


if __name__ == "__main__":
    sys.exit(main())
