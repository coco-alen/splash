"""The harness on its own: how fast and how surely the Mac is driven and the screen comes
back, with no model in the loop.

    python -m cu harness            (run it when the Mac is free: it uses the real screen)

Part 1 times the pieces of a frame: the grab, the resize and JPEG, the mask a hosted model
gets, the window list. Part 2 runs the agent's own code (`LineAgent.task`: the same line
parser, guard, settle and frames as a live task) against a scripted session that answers at
once, so all the time measured is the harness's: per command, how long the line takes, and
per turn, how long after the last action the next screenshot is ready for the model. Each
script is repeated and every refusal or wrong result is counted.
"""

import argparse
import statistics
import subprocess
import sys
import time

from . import guard

# (name, what must hold afterwards, the turns: each a reply the "model" gives at once)
SCRIPTS = [
    ("calculator", "result",
     ['open "Calculator"\nkey escape\ntype "37*49="\nlook "the result"', 'done "ok"']),
    ("textedit", "text",
     ['open "TextEdit"\ntype "milk\\neggs\\nbread"\nlook "the list"',
      'key cmd+a\nkey cmd+b\nlook "bold"',
      'key cmd+a\ntype "second pass"\nlook "the text"', 'done "ok"']),
    ("labels", None,
     ['open "Calculator"\nkey escape\npress "7"\npress "8"\npress "9"\nlook "789"',
      'click "View"\nlook "the menu"', 'key escape\nlook "closed"', 'done "ok"']),
    ("switching", None,
     ['open "Finder"\nlook "finder"', 'open "TextEdit"\nlook "textedit"',
      'open "Calculator"\nlook "calculator"', 'open "Safari"\nlook "safari"',
      'open "Finder"\nlook "finder"', 'done "ok"']),
    ("scrolling", None,
     ['open "Safari"\nkey cmd+l\ntype "https://en.wikipedia.org/wiki/MacOS"\nkey enter\n'
      'wait 3\nlook "the page"', 'scroll down 8\nlook "lower"', 'scroll down 8\nlook "lower"',
      'scroll up 8\nlook "higher"', 'done "ok"']),
    ("weblinks", None,
     ['open "Safari"\nkey cmd+l\ntype "https://en.wikipedia.org/wiki/MacOS"\nkey enter\n'
      'wait 3\nlook "the page"', 'click "View history"\nwait 3\nlook "history"',
      'click "Article"\nwait 3\nlook "article"', 'click "Talk"\nwait 3\nlook "talk"',
      'done "ok"']),
]


class Scripted:
    """A session that answers each turn at once with the next scripted reply."""
    sees_stream = False

    def __init__(self, turns):
        self.turns, self.frames, self.bytes, self.appended_at = list(turns), 0, 0, []

    def append(self, messages, prefill: bool = False):
        for message in messages:
            for part in message["content"] if isinstance(message["content"], list) else []:
                if part.get("type") == "image_url":
                    self.frames += 1
                    self.bytes += len(part["image_url"]["url"]) * 3 // 4
                    self.appended_at.append(time.monotonic())
        return {}

    def stream(self, on_text, **fields):
        reply = self.turns.pop(0) if self.turns else 'done "ok"'
        began = time.monotonic()
        on_text(reply + "\n")
        return reply, {}, time.monotonic() - began, True

    def close(self):
        pass


def pieces(n: int = 40) -> dict:
    """Milliseconds for each piece of a frame, median and worst of `n`."""
    from PIL import Image

    from . import remote
    from .desktop import capture_screen, screen_points, windows_text
    from .model import image_part
    g = guard.Guard()
    w, h = screen_points()
    size = (round(w * 0.6), round(h * 0.6))
    out: dict = {}

    def timed(name, fn):
        took = []
        for _ in range(n):
            began = time.perf_counter()
            result = fn()
            took.append((time.perf_counter() - began) * 1000)
        out[name] = (statistics.median(took), max(took))
        return result

    shot = timed("grab the screen", lambda: capture_screen(points=True))
    part = timed("resize + JPEG", lambda: image_part(shot.resize(size, Image.BILINEAR,
                                                                 reducing_gap=2.0)))
    timed("mask for the hosted model", lambda: remote.view(shot))
    timed("window list", lambda: windows_text(g))
    timed("front app", guard.frontmost)
    out["frame size"] = (len(part["image_url"]["url"]) * 3 / 4 / 1024, size)
    return out


def run_scripts(repeat: int, only=None, client=None) -> list[dict]:
    from .lines import LineAgent
    from .stream import Streamer
    g = guard.Guard()
    g.anywhere = True
    agent = LineAgent(client, g, verify_end=False)
    agent.stop_on_touch = False
    rows = []
    for name, _, turns in SCRIPTS:
        if only and name not in only:
            continue
        for i in range(repeat):
            session = Scripted(turns)
            cache = agent._describe_cache = {}
            from .desktop import windows_text
            stream = Streamer(session, lambda: windows_text(g), scale=agent.frame_scale)
            stream.paused.set()
            stream.start()
            trace = []
            agent.locates = 0
            began = time.monotonic()
            try:
                outcome = agent.task(session, stream, f"harness script {name}",
                                     lambda entry, image, zoom: trace.append(entry),
                                     opening=[{"role": "user", "content": name}])
            except Exception as error:
                outcome = {"status": f"error: {error}"}
            finally:
                stream.stop()
                del cache
            rows.append({"script": name, "run": i, "status": outcome.get("status"),
                         "wall": time.monotonic() - began, "trace": trace,
                         "frames": session.frames, "kb": session.bytes / 1024,
                         "locates": getattr(agent, "locates", 0)})
            time.sleep(0.5)
    return rows


def report(rows: list[dict]) -> None:
    by_command: dict = {}
    gaps, parts, bad = [], {}, []
    for row in rows:
        for entry in row["trace"]:
            timing = entry.get("timing") or {}
            action = entry.get("action") or {}
            if "line" in timing:
                kind = action.get("action") or str(entry.get("line", "?")).split()[0]
                by_command.setdefault(kind, []).append(timing["line"] * 1000)
                if str(entry.get("result", "")).startswith("refused"):
                    bad.append((row["script"], row["run"], entry.get("line") or action,
                                entry["result"][:90]))
            elif "gap_before" in timing and timing["gap_before"]:
                gaps.append(timing["gap_before"] * 1000)
                for key, value in (timing.get("gap_parts") or {}).items():
                    parts.setdefault(key, []).append(value * 1000)
        if row["status"] != "success":
            bad.append((row["script"], row["run"], "task", row["status"]))

    def line(name, values):
        values = sorted(values)
        p90 = values[min(len(values) - 1, int(len(values) * 0.9))]
        print(f"  {name:<24}{len(values):>4}   median {statistics.median(values):6.0f} ms   "
              f"p90 {p90:6.0f} ms   worst {values[-1]:6.0f} ms")

    print("\nOne command line, from the model's line to the action done:")
    for kind in sorted(by_command):
        line(kind, by_command[kind])
    print("\nFrom a turn's last line to the next screenshot ready for the model:")
    if gaps:
        line("all of it", gaps)
        for key in sorted(parts):
            line("  " + key, parts[key])
    print("\nWhole scripts:")
    for name in dict.fromkeys(r["script"] for r in rows):
        mine = [r for r in rows if r["script"] == name]
        ok = sum(r["status"] == "success" for r in mine)
        print(f"  {name:<12} {ok}/{len(mine)} ran clean   median {statistics.median(r['wall'] for r in mine):5.1f} s   "
              f"{mine[0]['frames']} frames, {mine[0]['kb'] / max(mine[0]['frames'], 1):.0f} KB each")
    asked = sum(r.get("locates", 0) for r in rows)
    print(f"\nLabels the Accessibility tree did not have, found by asking the local model "
          f"for a point: {asked}")
    for row in rows:
        for entry in row["trace"]:
            if (entry.get("timing") or {}).get("line", 0) > 0.8:
                print(f"   slow: {row['script']} {entry.get('action')} "
                      f"{entry['timing']['line'] * 1000:.0f} ms -> {str(entry.get('result'))[:70]}")
    print(f"\nRefusals and failures: {len(bad)}")
    for item in bad:
        print("  ", item)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="cu harness", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--model-port", type=int, default=8101,
                   help="the local model, asked only where a label is not in the "
                        "Accessibility tree (default %(default)s)")
    p.add_argument("--only", nargs="*", help="script names: " +
                   ", ".join(name for name, _, _ in SCRIPTS))
    args = p.parse_args(argv)
    guard.allow_all()
    print("A frame's pieces (median, worst):")
    for name, value in pieces().items():
        if name == "frame size":
            print(f"  {name:<28} {value[0]:.0f} KB at {value[1][0]}x{value[1][1]}")
        else:
            print(f"  {name:<28} {value[0]:6.1f} ms   {value[1]:6.1f} ms")
    from .model import Client
    try:
        client = Client(args.model_port, None, 2048)
    except Exception:
        client = None  # no server: a label not found is then an error, and counted
    rows = run_scripts(args.repeat, args.only, client)
    report(rows)
    for app in ("Calculator",):  # leave little behind
        subprocess.run(["osascript", "-e", f'tell application "{app}" to quit'],
                       capture_output=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
