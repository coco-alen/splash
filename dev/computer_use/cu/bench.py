"""Run the desktop suite with a DesktopAgent and record every step."""

import shutil
import time

from . import browser, control, realweb, screen, suite
from .desktop import DesktopAgent
from .guard import Guard
from .native import activate
from .runner import Run


def run_suite(client, sandbox, port: int, ids: list[str], label: str = "",
              history_images: int = 3, verify: int = 2, idle: float = 120,
              ax: bool = False, grounder=None, expert=None, elements: bool = False,
              stream: bool = False, session: bool = False, plan: bool = False,
              lines: bool = False) -> Run:
    guard = Guard()
    planner = None
    if plan:  # plan ahead with a streamed screen (cu.planner); needs a session server
        from .planner import PlanAgent
        planner = PlanAgent(client, guard)
    if lines:  # a few streamed command lines at a time (cu.lines)
        from .lines import LineAgent
        planner = LineAgent(client, guard, expert=expert)
    agent = DesktopAgent(client, guard, history_images=history_images, verify=verify, ax=ax,
                         grounder=grounder, expert=expert, elements=elements, stream=stream,
                         session=session)
    run = Run(client, "desktop", "norm1000", 1.0, label)
    run.meta.update({"history_images": history_images, "verify": verify, "ax": ax,
                     "elements": elements, "stream": stream or session, "session": session,
                     "plan": plan, "lines": lines,
                     "grounder": grounder.reasoning if grounder else None,
                     "expert": {"model": expert.client.model, "url": expert.client.url,
                                "reasoning": expert.client.reasoning,
                                "max_calls": expert.max_calls} if expert else None})
    run._write_meta()
    print(f"{run.name}: http://127.0.0.1:{port}/run/{run.name}", flush=True)
    try:
        queue = [(task_id, 0) for task_id in ids]
        while queue:
            task_id, attempt = queue.pop(0)
            task = suite.SUITE_BY_ID.get(task_id) or realweb.REAL_BY_ID[task_id]
            control.wait_until_unlocked()
            control.wait_until_idle(idle)
            print(f"[{task.id}] {task.instruction}", flush=True)
            suite.quit_apps()
            suite.hide_other_apps()
            suite.build_sandbox()
            with sandbox.lock:
                sandbox.states.clear()
            if task.browser and task.browser.startswith("http"):
                realweb.open_inprivate(task.browser)
                guard.browser_pids = realweb.pids()
            elif task.browser:
                suite.open_browser(f"http://127.0.0.1:{port}/task/{task.browser}")
                guard.browser_pids = suite.browser_pids()
            if task.browser:
                for w in screen.windows(browser.OWNER):
                    if w.pid in guard.browser_pids:
                        activate(w.pid)
                        break
                time.sleep(1)
            else:
                guard.browser_pids = set()
                task.start()
            trace = []

            def record(entry, image, zoom, task_id=task.id):
                n = entry["step"]
                name = f"{n:02d}" if isinstance(n, int) else str(n)
                entry["image"] = run.save_jpeg(image, f"{task_id}/step_{name}.jpg")
                if zoom is not None:
                    entry["zoom"] = run.save_jpeg(zoom, f"{task_id}/zoom_{name}.jpg")
                seen_by_expert = entry.pop("_expert_image", None)
                if seen_by_expert is not None:
                    entry["expert"]["image"] = run.save_jpeg(seen_by_expert,
                                                             f"{task_id}/expert_{name}.jpg")
                trace.append(entry)

            started = time.time()
            steps = max(task.max_steps, {1: 15, 2: 40, 3: 50}[task.level])
            try:
                if planner is not None:
                    outcome = planner.run(task.instruction, record, anywhere=False)
                else:
                    outcome = agent.run(task.instruction, steps, record)
            except Exception as error:  # one task's crash must not end the night's run
                import traceback
                traceback.print_exc()
                outcome = {"status": f"harness error: {error}", "seconds": [], "steps": len(trace)}
            if outcome["status"] == "interrupted":
                print(f"  {task.id}: interrupted by someone using the Mac; it runs again later",
                      flush=True)
                if attempt < 3:
                    queue.append((task_id, attempt + 1))
                continue
            unjudged = False
            try:
                success, why = task.judge(sandbox)
            except Exception as error:  # a judge that cannot read the outcome: judge it later
                success, why, unjudged = False, f"judge error: {error}", True
            if suite.SANDBOX.exists():  # keep the outcome, to judge again later
                shutil.copytree(suite.SANDBOX, run.dir / task.id / "sandbox", dirs_exist_ok=True)
            run.record({"kind": "task", "id": task.id, "level": task.level,
                        "instruction": task.instruction, "success": success, "why": why,
                        "claimed": outcome["status"], "steps": outcome["steps"],
                        "rejections": outcome.get("rejections", 0), "seconds": outcome["seconds"],
                        "consults": outcome.get("consults", []),
                        "counts": outcome.get("counts", {}),
                        "unjudged": unjudged,
                        "wall": round(time.time() - started, 1), "trace": trace})
            print(f"  => {task.id}: {'DONE' if success else 'FAILED'} ({why}) "
                  f"[{outcome['steps']} steps, {len(outcome.get('consults', []))} consults, "
                  f"{time.time() - started:.0f}s]", flush=True)
            if outcome["status"] == "aborted":
                print("aborted by the mouse in the corner", flush=True)
                break
    finally:
        suite.quit_apps()
        run.finish()
    return run
