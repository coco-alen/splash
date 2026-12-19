"""python -m cu {app,probe,run}: see dev/computer_use/README.md."""

import argparse
import sys
import time

from . import runner
from .model import Client
from .server import serve
from .tasks import TASKS


def main():
    if sys.argv[1:2] == ["do"]:  # one instruction on the real desktop (cu/do.py)
        from .do import main as do
        sys.exit(do(sys.argv[2:]))
    if sys.argv[1:2] == ["voicetest"]:  # spoken commands in place of the microphone
        from .voicetest import run
        sys.exit(run(sys.argv[2:]))
    if sys.argv[1:2] == ["harness"]:  # the harness timed with no model (cu/harness.py)
        from .harness import main as harness
        sys.exit(harness(sys.argv[2:]))
    if sys.argv[1:2] == ["live"]:  # task after task, in one session (cu/live.py)
        from .live import main as live
        sys.exit(live(sys.argv[2:]))
    parser = argparse.ArgumentParser(prog="cu")
    sub = parser.add_subparsers(dest="command", required=True)
    app = sub.add_parser("app", help="serve the dashboard")
    app.add_argument("--port", type=int, default=8765)
    for name, text in (("probe", "ask one-click grounding questions; nothing is clicked"),
                       ("run", "run window tasks with the real mouse and keyboard"),
                       ("desktop", "run the desktop suite: whole screen, several apps"),
                       ("axprobe", "grounding on real app windows; opens apps, clicks nothing")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--model-port", type=int, required=True, help="the Splash server's port")
        p.add_argument("--port", type=int, default=8765, help="sandbox and dashboard port")
        p.add_argument("--coords", choices=["norm1000", "pixel"], default="norm1000")
        p.add_argument("--scale", type=float, default=1.0,
                       help="screenshot pixels sent per screen point")
        p.add_argument("--reasoning", help="reasoning_effort: none, low, medium or high")
        p.add_argument("--thinking-budget", type=int)
        p.add_argument("--max-tokens", type=int, default=4096)
        p.add_argument("--tasks", nargs="*", help="task ids (default: all)")
        p.add_argument("--label", default="")
        p.add_argument("--history-images", type=int, default=3)
        p.add_argument("--verify", type=int, default=2, help="times a done claim may be rejected")
        p.add_argument("--ax", action="store_true", help="add the accessibility outline each turn")
        p.add_argument("--ground", help="reasoning effort of a second call that places each click "
                       "on the planner's target (e.g. low); off by default")
        p.add_argument("--expert", help="a large model asked only at critical junctures, e.g. "
                       "kimi-k3.1-pro:fast; its key comes from --expert-key-env")
        p.add_argument("--expert-url", default="https://api.inco.ai/v1")
        p.add_argument("--expert-key-env", default="INCO_API_KEY")
        p.add_argument("--expert-reasoning", default="low")
        p.add_argument("--expert-max", type=int, default=4, help="consults per task")
        p.add_argument("--elements", action="store_true", help="list the frontmost window's "
                       "elements as #N each turn, for press_element and type_element")
        p.add_argument("--stream", action="store_true", help="append-only conversation, each "
                       "frame prefilled while the screen settles (v7)")
        p.add_argument("--session", action="store_true", help="--stream through a Splash "
                       "computer-use session, which keeps the conversation in the server")
        p.add_argument("--plan", action="store_true", help="plan each task ahead and stream "
                       "the screen into a session (cu.planner); --session's server needed")
        p.add_argument("--lines", action="store_true", help="a few streamed command lines at "
                       "a time, run as they are written (cu.lines)")
    args = parser.parse_args()

    if args.command == "app":
        serve(args.port)
        print(f"Dashboard: http://127.0.0.1:{args.port}/", flush=True)
        while True:
            time.sleep(3600)

    if args.command in ("run", "desktop", "axprobe"):
        import ApplicationServices
        if not ApplicationServices.AXIsProcessTrusted():
            sys.exit("Live runs need Accessibility permission for the app running this terminal: "
                     "System Settings > Privacy & Security > Accessibility.")

    client = Client(args.model_port, args.reasoning, args.max_tokens, args.thinking_budget)
    _, sandbox = serve(args.port)
    if args.command == "axprobe":
        from . import axprobe, control
        control.wait_until_idle(120)
        run = runner.Run(client, "axprobe", "norm1000", 1.0, args.label)
        print(f"{run.name}: http://127.0.0.1:{args.port}/run/{run.name}", flush=True)
        try:
            axprobe.run(run, client)
        finally:
            run.finish()
        return
    if args.command == "desktop":
        from . import bench, realweb, suite
        ids = args.tasks or [t.id for t in suite.SUITE + realweb.REAL_SUITE]
        print("Push the mouse into the screen's top-left corner to stop.", flush=True)
        expert = None
        if args.expert:
            import os

            from .expert import Expert
            key = os.environ.get(args.expert_key_env)
            if not key:
                sys.exit(f"--expert needs its API key in ${args.expert_key_env}")
            expert = Expert(Client(None, args.expert_reasoning, 8192, url=args.expert_url,
                                   api_key=key, model=args.expert, timeout=180),
                            args.expert_max)
        run = bench.run_suite(client, sandbox, args.port, ids, args.label, args.history_images,
                              args.verify, ax=args.ax,
                              grounder=Client(args.model_port, args.ground, 2048) if args.ground
                              else None, expert=expert, elements=args.elements,
                              stream=args.stream, session=args.session, plan=args.plan,
                              lines=args.lines)
        print(f"finished: http://127.0.0.1:{args.port}/run/{run.name}", flush=True)
        return
    env = (runner.WebEnv if args.command == "run" else runner.HeadlessEnv)(sandbox, args.port)
    env.open()
    run = runner.Run(client, args.command, args.coords, args.scale, args.label)
    print(f"{run.name}: http://127.0.0.1:{args.port}/run/{run.name}", flush=True)
    try:
        if args.command == "probe":
            run.probes(env, set(args.tasks) if args.tasks else None)
        else:
            ids = args.tasks or [t.id for t in TASKS]
            print("Push the mouse into the screen's top-left corner to stop.", flush=True)
            runner.run_tasks(run, env, ids)
    finally:
        run.finish()
        sandbox.go("home")
    print(f"finished: http://127.0.0.1:{args.port}/run/{run.name}", flush=True)


if __name__ == "__main__":
    main()
