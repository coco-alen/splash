"""Run one instruction on the real desktop:

    python -m cu do "Open Calculator and work out a 15% tip on 86.40"

The agent sees the whole screen and drives the real mouse and keyboard, with
the same guard as the benchmarks except that files may be edited anywhere
(--sandbox keeps them in ~/cu-sandbox). It never deletes, sends, pays or logs
out, and never touches terminals, VS Code, AI apps, Passwords or System
Settings. Touching the mouse or keyboard, or pushing the pointer into the
top-left corner, stops it at once.

Apps it may use: Finder, TextEdit, Calculator, Preview, Numbers, Pages,
Keynote; --allow adds others (--allow Notes --allow Safari). --edge URL opens
an InPrivate window of the user's Microsoft Edge on that page: the agent may
use that window only, never the user's own Edge windows or Edge's pop-ups
(autofill among them), and the InPrivate windows are closed at the end.
--browser URL opens the agent's own browser instead (Chrome for Testing, a
fresh profile with sign-in, sync, autofill and passwords off). In any app it
never types into a password field. Every step is
recorded; the dashboard shows the run.
"""

import argparse
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import browser, control, guard
from .desktop import DesktopAgent
from .runner import Run
from .suite import ROOT

# Never allowed, whatever --allow says: the agent's own controls and the user's secrets.
HARD_DENY = guard.NEVER
DEMO_PROFILE = ROOT / ".browser-profiles" / "demo"
DEFAULT_EXPERT = "kimi-k3.1-pro:fast"
INCO_ENV = Path.home() / ".config" / "inco.env"


def _inco_key() -> str:
    """The Inco API key: $INCO_API_KEY, else an `export INCO_API_KEY=...` line in
    ~/.config/inco.env (or the file $INCO_ENV names). Never stored in the repository."""
    import os
    import re
    key = os.environ.get("INCO_API_KEY", "")
    path = Path(os.environ.get("INCO_ENV", INCO_ENV))
    if not key and path.is_file():
        match = re.search(r"INCO_API_KEY=['\"]?([^'\"\s]+)", path.read_text())
        key = match.group(1) if match else ""
    return key
EDGE_BINARY = "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"


def open_edge_inprivate(url: str) -> None:
    import subprocess
    subprocess.Popen([EDGE_BINARY, "--inprivate", url], stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)
    time.sleep(3)
    web_accessibility(True)


def web_accessibility(on: bool, timeout: float = 6.0) -> None:
    """Edge, like Chromium, builds its pages' accessibility tree only for assistive
    software: ask for it, and wait until the page's elements appear, so steps can find
    links and fields by their labels."""
    import subprocess

    import ApplicationServices as AX

    from .desktop import screen_points
    from .elements import Table
    pids = subprocess.run(["pgrep", "-x", "Microsoft Edge"], capture_output=True,
                          text=True).stdout.split()
    if not pids:
        return
    app = AX.AXUIElementCreateApplication(int(pids[0]))
    AX.AXUIElementSetAttributeValue(app, "AXEnhancedUserInterface", on)
    if not on:
        return
    table, end = Table(*screen_points(), limit=60, budget=4000), time.monotonic() + timeout
    while time.monotonic() < end:
        table.read(int(pids[0]))
        if any(e.role in ("AXLink", "AXStaticText", "AXCell") or e.role == "AXTextField"
               and e.label and "address" not in e.label.lower() for e in table.elements):
            return
        time.sleep(0.4)


def close_edge_inprivate() -> int:
    """Close Edge's InPrivate windows through their close buttons (accessibility; no
    Apple event, so no automation prompt). Closing the last one discards their data."""
    import subprocess

    import ApplicationServices as AX
    closed = 0
    for pid in subprocess.run(["pgrep", "-x", "Microsoft Edge"], capture_output=True,
                              text=True).stdout.split():
        app = AX.AXUIElementCreateApplication(int(pid))
        err, windows = AX.AXUIElementCopyAttributeValue(app, "AXWindows", None)
        for window in (windows or []) if err == 0 else []:
            title = AX.AXUIElementCopyAttributeValue(window, "AXTitle", None)[1] or ""
            if guard.inprivate(str(title)):
                err, button = AX.AXUIElementCopyAttributeValue(window, "AXCloseButton", None)
                if err == 0 and button is not None:
                    AX.AXUIElementPerformAction(button, "AXPress")
                    closed += 1
    return closed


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
    p.add_argument("--all-apps", action="store_true",
                   help="let the agent use every app except terminals, code editors, password, "
                        "installer and system apps; it still never deletes, sends, pays, "
                        "installs or signs in, and private apps' screens never go to the expert")
    p.add_argument("--allow", action="append", default=[], metavar="APP",
                   help="another app the agent may use (its name as the Dock shows it)")
    p.add_argument("--sandbox", action="store_true", help="edit files only in ~/cu-sandbox")
    p.add_argument("--browser", metavar="URL", help="open the agent's browser on URL first")
    p.add_argument("--edge", metavar="URL", nargs="?", const="about:blank",
                   help="let the agent use an InPrivate window of Microsoft Edge, opened on URL")
    p.add_argument("--max-steps", type=int, default=40)
    p.add_argument("--reasoning", help="reasoning_effort for the model")
    p.add_argument("--expert", default=DEFAULT_EXPERT,
                   help="the large model asked when the agent is stuck (default %(default)s, used "
                   "when an Inco key is found: $INCO_API_KEY or ~/.config/inco.env)")
    p.add_argument("--no-expert", action="store_true", help="never ask the large model")
    p.add_argument("--countdown", type=float, default=3)
    p.add_argument("--stepwise", action="store_true", help="decide every action with the "
                   "model, instead of a few streamed command lines at a time")
    args = p.parse_args(argv)

    import ApplicationServices
    if not ApplicationServices.AXIsProcessTrusted():
        sys.exit("This needs Accessibility permission for the app running this terminal: "
                 "System Settings > Privacy & Security > Accessibility.")
    if args.all_apps:
        if args.browser:
            p.error("--browser (the harness's own Chrome) is not used with --all-apps: "
                    "the agent uses the browsers on this Mac")
        guard.allow_all()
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
    key = _inco_key()
    if args.expert and not args.no_expert and key:
        from .expert import Expert
        expert = Expert(Client(None, "low", 8192, url="https://api.inco.ai/v1", api_key=key,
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
    if args.edge:
        g.edge = True
        guard.DENY.discard(guard.EDGE)
        open_edge_inprivate(args.edge)
    planning = session and not args.stepwise
    if planning:
        from .lines import LineAgent
        agent = LineAgent(client, g, expert=expert)
    else:
        agent = DesktopAgent(client, g, elements=True, session=session, stream=True,
                             expert=expert)
    run = Run(client, "do", "norm1000", 1.0, "demo")
    run.meta.update({"instruction": args.instruction, "session": session, "edge": bool(args.edge),
                     "planning": planning,
                     "anywhere": g.anywhere, "allowed": sorted(guard.APPS), "all_apps": guard.APPS.everything})
    run._write_meta()
    print(("Kimi is consulted when the agent is stuck." if expert else
           "No large model (no Inco key found, or --no-expert)."))
    print(f"Model: {client.model} on port {args.model_port}"
          f" ({'computer-use session' if session else 'chat requests'}"
          f"{', a few command lines at a time, screen streamed' if planning else ', step by step'})")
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
        if planning:
            outcome = agent.run(args.instruction, record, anywhere=g.anywhere,
                                browser="Microsoft Edge, its InPrivate window only"
                                if g.edge else "Google Chrome for Testing")
        else:
            outcome = agent.run(args.instruction, args.max_steps, record)
    finally:
        if args.browser:
            browser.close(DEMO_PROFILE)
        if args.edge:
            print(f"Closed {close_edge_inprivate()} InPrivate Edge window(s).")
            web_accessibility(False)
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
    if outcome.get("answer"):
        notes.append(outcome["answer"])
    if notes:
        print("Agent's answer and notes:\n" + "\n".join(f"  - {n}" for n in notes))
    if planning:
        model = sum(outcome["seconds"])
        print(f"Model: {len(outcome['seconds'])} turns, {model:.1f} s"
              + (f", {len(outcome['consults'])} consults of the expert" if outcome.get("consults")
                 else "") + "; screen stream: "
              f"{outcome['frames']} frames read in {outcome['prefill_seconds']} s, alongside")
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
