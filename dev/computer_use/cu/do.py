"""Run one instruction on the real desktop:

    python -m cu do "Open Calculator and work out a 15% tip on 86.40"

The agent sees the whole screen and drives the real mouse and keyboard, with
the same guard as the benchmarks except that files may be edited anywhere
(--sandbox keeps them in ~/cu-sandbox). It never deletes, sends, pays or logs
out, and never touches terminals, VS Code, AI apps, Passwords or System
Settings. Touching the mouse or keyboard, or pushing the pointer into the
top-left corner, stops it at once.

Apps it may use: Finder, TextEdit, Calculator, Preview, Numbers, Pages,
Keynote; --allow adds others (--allow Notes --allow Safari). --browser URL
opens the agent's own browser (Chrome for Testing, a fresh profile with
sign-in, sync, autofill and passwords off) on that page first. Every step is
recorded; the dashboard shows the run.
"""

import argparse
import sys
import time
import urllib.error
import urllib.request

from . import browser, control, guard
from .desktop import DesktopAgent
from .runner import Run
from .suite import ROOT

# Never allowed, whatever --allow says: the agent's own controls and the user's secrets.
HARD_DENY = {"Code", "Visual Studio Code", "Electron", "Terminal", "iTerm2", "Claude",
             "ChatGPT", "Passwords", "System Settings", "Keychain Access"}
DEMO_PROFILE = ROOT / ".browser-profiles" / "demo"


def _has_sessions(port: int) -> bool:
    """Whether the Splash server offers computer-use sessions (a build of this branch)."""
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/computer/sessions/cs_"
                                     + "0" * 24)
    try:
        urllib.request.urlopen(request, timeout=5)
    except urllib.error.HTTPError as error:
        return error.code == 404 and b"session not found" in error.read()
    except OSError:
        return False
    return True


def main(argv=None):
    p = argparse.ArgumentParser(prog="cu do", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("instruction")
    p.add_argument("--model-port", type=int, default=8101)
    p.add_argument("--port", type=int, default=8765, help="dashboard port")
    p.add_argument("--allow", action="append", default=[], metavar="APP",
                   help="another app the agent may use (its name as the Dock shows it)")
    p.add_argument("--sandbox", action="store_true", help="edit files only in ~/cu-sandbox")
    p.add_argument("--browser", metavar="URL", help="open the agent's browser on URL first")
    p.add_argument("--max-steps", type=int, default=40)
    p.add_argument("--reasoning", help="reasoning_effort for the model")
    p.add_argument("--expert", help="a large model asked when the agent is stuck (see README)")
    p.add_argument("--countdown", type=float, default=5)
    args = p.parse_args(argv)

    import ApplicationServices
    if not ApplicationServices.AXIsProcessTrusted():
        sys.exit("This needs Accessibility permission for the app running this terminal: "
                 "System Settings > Privacy & Security > Accessibility.")
    for app in args.allow:
        if app in HARD_DENY:
            sys.exit(f"{app} is never allowed")
        guard.APPS.add(app)
        guard.DOCK_ITEMS.add(app)
        guard.DENY.discard(app)

    from .model import Client
    from .server import serve
    client = Client(args.model_port, args.reasoning, 8192)
    session = _has_sessions(args.model_port)
    expert = None
    if args.expert:
        import os

        from .expert import Expert
        key = os.environ.get("INCO_API_KEY")
        if not key:
            sys.exit("--expert needs its API key in $INCO_API_KEY")
        expert = Expert(Client(None, "high", 8192, url="https://api.inco.ai/v1", api_key=key,
                               model=args.expert, timeout=180))
    try:
        serve(args.port)
        dashboard = f"http://127.0.0.1:{args.port}"
    except OSError:  # a dashboard is already serving there; it shows this run too
        dashboard = f"http://127.0.0.1:{args.port}"

    g = guard.Guard()
    g.anywhere = not args.sandbox
    if args.browser:
        browser.launch(args.browser, DEMO_PROFILE)
        g.browser_pids = browser.pids(DEMO_PROFILE)
    agent = DesktopAgent(client, g, elements=True, session=session, stream=True,
                         expert=expert)
    run = Run(client, "do", "norm1000", 1.0, "demo")
    run.meta.update({"instruction": args.instruction, "session": session,
                     "anywhere": g.anywhere, "allowed": sorted(guard.APPS)})
    run._write_meta()
    print(f"Model: {client.model} on port {args.model_port}"
          f" ({'computer-use session' if session else 'chat requests'})")
    print(f"Watch: {dashboard}/run/{run.name}")
    print(f"Starting in {args.countdown:.0f} s. Hands off the mouse and keyboard; touching "
          "either, or pushing the pointer into the top-left corner, stops the agent.",
          flush=True)
    time.sleep(args.countdown)

    trace = []

    def record(entry, image, zoom):
        n = entry["step"]
        name = f"{n:02d}" if isinstance(n, int) else str(n)
        entry["image"] = run.save_jpeg(image, f"do/step_{name}.jpg")
        if zoom is not None:
            entry["zoom"] = run.save_jpeg(zoom, f"do/zoom_{name}.jpg")
        seen = entry.pop("_expert_image", None)
        if seen is not None:
            entry["expert"]["image"] = run.save_jpeg(seen, f"do/expert_{name}.jpg")
        trace.append(entry)

    from .suite import ICLOUD_DOCS
    before = {f for d in ICLOUD_DOCS if d.is_dir() for f in d.iterdir()}
    started = time.time()
    try:
        outcome = agent.run(args.instruction, args.max_steps, record)
    finally:
        if args.browser:
            browser.close(DEMO_PROFILE)
    wall = time.time() - started
    status = outcome["status"]
    notes = [str(e["action"].get("note")) for e in trace
             if isinstance(e.get("action"), dict) and e["action"].get("note")]
    run.record({"kind": "task", "id": "do", "level": 0, "instruction": args.instruction,
                "success": status == "success", "why": "the agent's own verdict (no judge)",
                "claimed": status, "steps": outcome["steps"],
                "rejections": outcome.get("rejections", 0), "seconds": outcome["seconds"],
                "consults": outcome.get("consults", []), "wall": round(wall, 1),
                "trace": trace})
    run.finish()
    print(f"\n{status} after {outcome['steps']} steps in {wall:.0f} s")
    if status == "interrupted":
        print("(stopped because the mouse or keyboard was used)")
    if notes:
        print("Agent's notes:\n" + "\n".join(f"  - {n}" for n in notes))
    # Apps autosave untitled documents to iCloud, even ones the agent left unsaved.
    made = sorted({f for d in ICLOUD_DOCS if d.is_dir() for f in d.iterdir()} - before)
    if made:
        print("Untitled documents the apps autosaved to iCloud during the run (delete them "
              "if you do not want them):\n" + "\n".join(f"  {f}" for f in made))
    print(f"Steps: {dashboard}/run/{run.name} (run python -m cu app to browse runs later)")
    if control.aborted():
        print("(stopped from the top-left corner)")
    return 0 if status == "success" else 1


if __name__ == "__main__":
    sys.exit(main())
