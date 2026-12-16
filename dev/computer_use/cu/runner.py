"""The agent loop, probes, and their records.

A run writes runs/<name>/meta.json, results.jsonl (one line per task or
probe, with its trace of steps) and the screenshot of every step, marked with
where the action landed.
"""

import json
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw

from . import browser, control, native, screen
from .model import Client, image_part, system_prompt, tool
from .server import RUNS, Sandbox
from .tasks import PROBES, TASKS_BY_ID, Task

EDGE = browser.OWNER  # the sandbox window's browser (Chrome for Testing, see cu.browser)
TITLE_BAR = 32  # a browser app window's title bar, in points
PROFILE = Path(__file__).resolve().parent.parent / ".browser-profiles" / "window"
WINDOW = (80, 60, 1100, 760)  # x, y, width, height in points


class Aborted(Exception):
    pass


class WebEnv:
    """An isolated browser app window showing the sandbox pages."""

    def __init__(self, sandbox: Sandbox, port: int):
        self.sandbox, self.port = sandbox, port
        self.pid = None

    def open(self):
        x, y, w, h = WINDOW
        if self._window() is None:
            browser.launch(f"http://127.0.0.1:{self.port}/task/home?managed=1", PROFILE, app=True,
                           position=(x, y), size=(w, h), wait=0)
        end = time.time() + 30
        while time.time() < end:
            if self._window():
                return
            time.sleep(0.5)
        raise TimeoutError("the sandbox window did not open")

    def _window(self):
        out = subprocess.run(["pgrep", "-f", f"user-data-dir={PROFILE}"], capture_output=True,
                             text=True).stdout.split()
        for pid in map(int, out):
            w = screen.find(EDGE, pid=pid)
            if w:
                self.pid = pid
                return w
        return None

    def go(self, task: str) -> tuple[screen.Window, dict]:
        since = self.sandbox.go(task)
        layout = self.sandbox.wait_layout(task, since)
        time.sleep(0.6)
        return self.window(), layout

    def window(self) -> screen.Window:
        w = self._window()
        if w is None:
            raise Aborted("the sandbox window closed")
        return w

    def snapshot(self, task: str, scale: float):
        """The window's screenshot, its page's layout, and the content's offset in points."""
        window, layout = self.go(task)
        image = model_image(screen.capture(window), window, scale)
        return image, layout, ((window.w - layout["inner"][0]) / 2, window.h - layout["inner"][1])


class HeadlessEnv:
    """Sandbox pages rendered by the headless browser: no window, nothing on screen."""

    def __init__(self, sandbox: Sandbox, port: int):
        self.sandbox, self.port = sandbox, port
        self.profile = Path(tempfile.mkdtemp(prefix="cu-edge-"))

    def open(self):
        pass

    def snapshot(self, task: str, scale: float):
        _, _, w, h = WINDOW
        h -= TITLE_BAR
        since = self.sandbox.go(task)
        path = self.profile / "shot.png"
        browser.headless_screenshot(f"http://127.0.0.1:{self.port}/task/{task}", self.profile,
                                    path, w, h)
        layout = self.sandbox.wait_layout(task, since)
        image = Image.open(path).convert("RGB").resize((round(w * scale), round(h * scale)),
                                                       Image.LANCZOS)
        return image, layout, (0.0, 0.0)


def model_image(capture: Image.Image, window: screen.Window, scale: float) -> Image.Image:
    size = (round(window.w * scale), round(window.h * scale))
    return capture.resize(size, Image.LANCZOS) if capture.size != size else capture


def image_point(coord, image: Image.Image, coords: str) -> tuple[float, float]:
    x, y = float(coord[0]), float(coord[1])
    if coords == "norm1000":
        return x / 1000 * image.width, y / 1000 * image.height
    return x, y


def to_point(coord, image: Image.Image, window: screen.Window, coords: str, scale: float):
    x, y = image_point(coord, image, coords)
    return window.x + x / scale, window.y + y / scale


def mark(image: Image.Image, points, rect=None) -> Image.Image:
    out = image.copy()
    draw = ImageDraw.Draw(out)
    if rect:
        draw.rectangle(rect, outline=(30, 160, 60), width=3)
    for i, (x, y) in enumerate(points):
        r = 10
        draw.ellipse((x - r, y - r, x + r, y + r), outline=(230, 30, 30), width=3)
        draw.line((x - 16, y, x + 16, y), fill=(230, 30, 30), width=2)
        draw.line((x, y - 16, x, y + 16), fill=(230, 30, 30), width=2)
        if i:
            px, py = points[i - 1]
            draw.line((px, py, x, y), fill=(230, 30, 30), width=3)
    return out


class Run:
    def __init__(self, client: Client, mode: str, coords: str, scale: float, label: str = ""):
        self.client, self.coords, self.scale = client, coords, scale
        model = client.model_id()
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        short = model.split("/")[-1].replace(":", "-")
        self.name = f"{stamp}_{short}_{mode}" + (f"_{label}" if label else "")
        self.dir = RUNS / self.name
        self.dir.mkdir(parents=True)
        self.meta = {"model": model, "mode": mode, "coords": coords, "scale": scale,
                     "reasoning": client.reasoning, "thinking_budget": client.thinking_budget,
                     "started": stamp, "finished": False}
        self._write_meta()

    def _write_meta(self):
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=1))

    def record(self, result: dict):
        with open(self.dir / "results.jsonl", "a") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")

    def finish(self):
        self.meta["finished"] = True
        self._write_meta()

    def save(self, image: Image.Image, rel: str) -> str:
        path = self.dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)
        return rel

    def save_jpeg(self, image: Image.Image, rel: str) -> str:
        path = self.dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path, format="JPEG", quality=85)
        return rel

    # --- probes: one click each, nothing executed ---------------------------

    def probes(self, env, only: set[str] | None = None):
        current = None
        for n, probe in enumerate(PROBES):
            if only and probe.task not in only:
                continue
            if probe.task != current:
                image, layout, (left, top) = env.snapshot(probe.task, self.scale)
                current = probe.task
            rect = layout["rects"][probe.target]
            box = [(left + rect[0]) * self.scale, (top + rect[1]) * self.scale,
                   (left + rect[0] + rect[2]) * self.scale, (top + rect[1] + rect[3]) * self.scale]
            messages = [
                {"role": "system", "content": system_prompt(self.coords, image.width, image.height)},
                {"role": "user", "content": [
                    {"type": "text", "text": f"Task: {probe.instruction}\nAnswer with one "
                                             "left_click."}, image_part(image)]},
            ]
            reply = self.client.chat(messages, [tool(self.coords, image.width, image.height)])
            hit, why, points = False, reply.error or "", []
            action = reply.action or {}
            if action.get("coordinate") and len(action["coordinate"]) >= 2:
                ix, iy = image_point(action["coordinate"], image, self.coords)
                points = [(ix, iy)]
                hit = box[0] <= ix <= box[2] and box[1] <= iy <= box[3]
                cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                why = f"{abs(ix - cx):.0f},{abs(iy - cy):.0f} px from the target's center"
            elif not why:
                why = f"no coordinate in {action}"
            rel = self.save(mark(image, points, box), f"probes/{n:02d}_{probe.target}.png")
            self.record({"kind": "probe", "task": probe.task, "instruction": probe.instruction,
                         "probe_kind": probe.kind, "target": probe.target, "hit": hit, "why": why,
                         "seconds": [reply.seconds], "usage": reply.usage,
                         "trace": [{"step": 0, "image": rel, "action": reply.action,
                                    "seconds": reply.seconds, "result": why,
                                    "reasoning": reply.reasoning, "content": reply.content}]})
            print(f"  probe {probe.task}/{probe.target}: {'hit' if hit else 'MISS'} "
                  f"({reply.seconds:.1f}s) {why}", flush=True)

    # --- live tasks -----------------------------------------------------------

    def task(self, task: Task, env: WebEnv, history_images: int = 2):
        if task.app == "web":
            env.go(task.id)
            pid = env.pid
            get_window = env.window
        else:
            if task.setup:
                task.setup()
            owner, _ = native.NATIVE_APPS[task.app]
            pid = native.pid_of(owner)

            def get_window():
                w = screen.find(owner, pid=pid)
                if w is None:
                    raise Aborted(f"no {owner} window")
                return w
        native.activate(pid)
        time.sleep(0.5)
        if task.app == "calculator":
            control.key("escape")
            control.key("escape")
            time.sleep(0.3)

        trace, seconds, messages = [], [], []
        status = None
        for step in range(1, task.max_steps + 1):
            if control.aborted():
                raise Aborted("mouse in the top-left corner")
            if screen.frontmost_pid() != pid:
                native.activate(pid)
                time.sleep(0.5)
            window = get_window()
            image = model_image(screen.capture(window), window, self.scale)
            if not messages:
                messages = [
                    {"role": "system", "content": system_prompt(self.coords, image.width, image.height)},
                    {"role": "user", "content": [{"type": "text", "text": f"Task: {task.instruction}"},
                                                 image_part(image)]}]
            else:
                messages.append({"role": "user", "content": [
                    {"type": "text", "text": "The window now:"}, image_part(image)]})
            _drop_old_images(messages, history_images)
            reply = self.client.chat(messages, [tool(self.coords, image.width, image.height)])
            seconds.append(reply.seconds)
            entry = {"step": step, "seconds": reply.seconds, "action": reply.action,
                     "reasoning": reply.reasoning, "content": reply.content, "usage": reply.usage}
            points = []
            if reply.action is None:
                result = f"no action: {reply.error}"
                messages.append({"role": "assistant", "content": reply.content or "(no tool call)"})
                messages.append({"role": "user", "content": "Call the computer_use tool with your "
                                                            "next action."})
            else:
                result, points = self._act(reply.action, image, window)
                call = reply.raw_call or {"id": f"call_{step}", "type": "function", "function": {
                    "name": "computer_use", "arguments": json.dumps(reply.action)}}
                messages.append({"role": "assistant", "content": reply.content,
                                 "tool_calls": [call]})
                messages.append({"role": "tool", "tool_call_id": call.get("id", f"call_{step}"),
                                 "content": result})
            entry["result"] = result
            entry["image"] = self.save(mark(image, points), f"{task.id}/step_{step:02d}.png")
            trace.append(entry)
            print(f"  {task.id} step {step} ({reply.seconds:.1f}s): "
                  f"{json.dumps(reply.action)} -> {result}", flush=True)
            if reply.action and reply.action.get("action") == "terminate":
                status = reply.action.get("status", "success")
                break
            time.sleep(0.8)

        time.sleep(0.5)
        window = get_window()
        final = model_image(screen.capture(window), window, self.scale)
        trace.append({"step": "final", "seconds": 0, "image": self.save(final, f"{task.id}/final.png"),
                      "result": "final state"})
        state = env.sandbox.state(task.id) if task.app == "web" else native.NATIVE_APPS[task.app][1]()
        success, why = task.judge(state)
        if task.teardown:
            task.teardown()
        self.record({"kind": "task", "id": task.id, "level": task.level,
                     "instruction": task.instruction, "success": success, "why": why,
                     "claimed": status, "steps": len(trace) - 1, "seconds": seconds,
                     "state": state, "trace": trace})
        print(f"  => {task.id}: {'DONE' if success else 'FAILED'} ({why})", flush=True)
        return success

    def _act(self, action: dict, image: Image.Image, window: screen.Window):
        kind = action.get("action")

        def point(key="coordinate"):
            coord = action.get(key)
            if not coord or len(coord) < 2:
                raise control.Refused(f"{kind} needs {key}")
            px, py = to_point(coord, image, window, self.coords, self.scale)
            if not window.contains(px, py):
                raise control.Refused(f"point {coord} is outside the window")
            return px, py, ((px - window.x) * self.scale, (py - window.y) * self.scale)

        try:
            if kind in ("left_click", "double_click", "right_click"):
                x, y, p = point()
                control.click(x, y, "right" if kind == "right_click" else "left",
                              2 if kind == "double_click" else 1)
                return f"{kind} done", [p]
            if kind == "type":
                control.type_text(str(action.get("text", "")))
                return "typed", []
            if kind == "key":
                control.key(str(action.get("text", "")))
                return "key pressed", []
            if kind == "scroll":
                x, y, p = point() if action.get("coordinate") else (
                    window.x + window.w / 2, window.y + window.h / 2,
                    (window.w * self.scale / 2, window.h * self.scale / 2))
                control.scroll(x, y, int(action.get("scroll_amount") or -3))
                return "scrolled", [p]
            if kind == "left_click_drag":
                x1, y1, p1 = point()
                x2, y2, p2 = point("end_coordinate")
                control.drag(x1, y1, x2, y2)
                return "dragged", [p1, p2]
            if kind == "wait":
                time.sleep(1)
                return "waited", []
            if kind == "terminate":
                return "terminated", []
            raise control.Refused(f"unknown action {kind!r}")
        except control.Refused as refused:
            return f"refused: {refused}", []


def _drop_old_images(messages, keep: int):
    seen = 0
    for message in reversed(messages):
        content = message.get("content")
        if not isinstance(content, list):
            continue
        has = any(part.get("type") == "image_url" for part in content)
        if has:
            seen += 1
            if seen > keep:
                message["content"] = [p if p.get("type") != "image_url" else
                                      {"type": "text", "text": "(older screenshot omitted)"}
                                      for p in content]


def run_tasks(run: Run, env: WebEnv, ids: list[str]):
    for task_id in ids:
        try:
            run.task(TASKS_BY_ID[task_id], env)
        except Aborted as stop:
            print(f"aborted: {stop}", flush=True)
            break
