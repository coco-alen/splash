"""The agent, kept running: task after task in one computer-use session.

    python -m cu live

It starts the Splash server if none answers, opens one session, and then takes
commands until Ctrl+C: for now typed lines (voice comes next, LIVE.md). Between
tasks the screen keeps streaming into the session, so a task starts from a
screen the model has already read. A new command stops the one running, before
its next line; "stop" only stops. The session is kept from task to task ("now
make it bold" works) and rebuilt, with notes of what was done, when it grows
long.

Safety is as in `cu do`: the same guard and the same apps. Someone using the
mouse or keyboard does not end a task here (you are at the Mac, talking to it);
pushing the pointer into the top-left corner stops the task at once.
"""

import argparse
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import control, guard
from .do import DEFAULT_EXPERT, HARD_DENY, _has_sessions, _inco_key
from .runner import Run

MODEL = "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M"
REPO = Path(__file__).resolve().parents[3]
# Said with every request: the desktop is cluttered with what earlier requests left, and
# without it the model started a Calculator task with cmd+` and clicks on the window
# under Edge (cu voicetest).
HOW = ('Start with open "App name" to bring the app the request needs to the front (it '
       "opens it if needed), then use its keys; click by label, not by X Y, unless nothing "
       "else works.")
# Backchannels: heard while the agent works, they are not requests (SGLive ignores them).
FILLERS = {"uh", "um", "uh huh", "mm", "mhm", "hmm", "ok", "okay", "yeah", "yes", "right",
           "sure", "alright", "all right", "good", "nice", "cool", "thanks", "thank you",
           "嗯", "嗯嗯", "啊", "哦", "噢", "好", "好的", "嗯好的", "行", "可以", "对", "是",
           "谢谢", "明白", "知道了", "啊哈", "啊哈哈", "哈哈", "嗯哼", "呃", "额", "嗯嗯嗯"}
STOP_WORDS = {"stop", "stop it", "stop that", "cancel", "wait", "hold on", "never mind",
              "停", "停下", "停止", "等一下", "等等", "算了", "别动", "取消"}
IDLE_FRAME_GAP = 2.0  # seconds between frames while no task runs
REBASE_TOKENS = 14000  # the session is rebuilt past this length, between tasks
REBASE_IDLE_FRAMES = 10  # or after this many frames read in while idle


def ensure_server(port: int, model: str, log=print) -> None:
    """Start this checkout's Splash server on `port` unless one already answers there."""
    import urllib.request

    def up():
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2).close()
            return True
        except OSError:
            return False

    if up():
        return
    log(f"Starting the Splash server on port {port} ({model}); this takes a minute...")
    out = open(Path(subprocess.run(["getconf", "DARWIN_USER_TEMP_DIR"], capture_output=True,
                                   text=True).stdout.strip() or "/tmp") / "cu-live-server.log",
               "w")
    subprocess.Popen([str(REPO / "splash"), "serve", "--model", model, "--offline", "--port",
                      str(port)], stdout=out, stderr=subprocess.STDOUT, cwd=REPO,
                     start_new_session=True)
    for _ in range(300):
        if up():
            return
        time.sleep(1)
    sys.exit(f"The Splash server did not come up; see {out.name}")


class Live:
    def __init__(self, agent, run: Run, anywhere: bool, say=None, log=print):
        self.agent, self.run, self.anywhere = agent, run, anywhere
        self.say = say or (lambda text, kind="say": None)  # spoken, when there is a voice
        self.log = log
        self.commands: queue.Queue = queue.Queue()
        self.notes: list[str] = []  # what was asked and how it ended, for a rebuilt session
        self.busy = threading.Event()
        self.session = self.stream = None
        self.done = 0
        self._idle_from = 0  # frames sent when the session last went idle
        self.current = None  # the request running now
        self.last = None  # (request, status, answer) of the last one finished
        self.revising = None  # the request a new utterance interrupted

    # --- commands in ---------------------------------------------------------------

    def submit(self, text: str) -> None:
        """A command from the keyboard or the microphone. It stops the task running."""
        text = " ".join(text.split())
        self.agent.hold.clear()  # the words are known: lines may run again
        if not text:
            return
        bare = text.lower().strip(" .!?。！？，,、~")
        if bare in FILLERS or bare.replace(",", "").replace("，", "") in FILLERS:
            self.log(f"  (\"{text}\": a filler, not a request; ignored)")
            return
        if self.busy.is_set():
            self.agent.interrupt.set()
            self.revising = self.current  # what was running: the new words may revise it
        if bare in STOP_WORDS:
            if not self.busy.is_set():
                self.log("  (nothing is running)")
            return
        self.commands.put(text)

    # --- the session ---------------------------------------------------------------

    def warm(self) -> None:
        """A fresh session that has read the screen as it is, and keeps reading it."""
        if self.stream is not None:
            self.stream.stop()
            self.session.close()
        first = "You get tasks one at a time. Until one comes, only watch the screen."
        if self.notes:
            first += "\nEarlier tasks, oldest first:\n" + "\n".join(self.notes[-8:])
        self.session, self.stream = self.agent.open(self.anywhere,
                                                    first=[{"role": "user", "content": first}])
        self.agent.context_tokens = 0
        self._idle()
        self.stream.send()  # the screen now, read in before the first task is spoken

    def _idle(self) -> None:
        self.stream.min_gap = IDLE_FRAME_GAP
        self._idle_from = self.stream.frames_sent
        self.stream.paused.clear()

    def _stale(self) -> bool:
        return self.agent.context_tokens > REBASE_TOKENS or \
            self.stream.frames_sent - self._idle_from > REBASE_IDLE_FRAMES

    # --- one task --------------------------------------------------------------------

    def task(self, text: str) -> dict:
        self.done += 1
        n, trace = self.done, []

        def record(entry, image, zoom):
            name = entry["step"] if isinstance(entry["step"], str) else f"{entry['step']:02d}"
            entry["image"] = self.run.save_jpeg(image, f"task{n:02d}/step_{name}.jpg")
            seen = entry.pop("_expert_image", None)
            if seen is not None:
                entry["expert"]["image"] = self.run.save_jpeg(seen,
                                                              f"task{n:02d}/expert_{name}.jpg")
            trace.append(entry)

        started = time.time()
        self.busy.set()
        try:
            self.current = text
            opening, instruction = self._opening(text)
            outcome = self.agent.task(self.session, self.stream, instruction, record,
                                      opening=[{"role": "user", "content": opening}])
        finally:
            self.busy.clear()
        status, answer = outcome["status"], outcome.get("answer") or ""
        wall = time.time() - started
        self.run.record({"kind": "task", "id": f"task{n:02d}", "level": 0, "instruction": text,
                         "success": status == "success",
                         "why": "the agent's own verdict (no judge)", "claimed": status,
                         "steps": outcome["steps"], "seconds": outcome["seconds"],
                         "consults": outcome.get("consults", []), "wall": round(wall, 1),
                         "counts": outcome.get("counts", {}), "trace": trace})
        self.notes.append(f'- "{text}": {status}' + (f" ({answer})" if answer else ""))
        self.last = (text, status, answer)
        # The session goes on: close the task in it, so the next one starts clean.
        closing = {"success": f'done "{answer}"', "stopped": "(stopped)"}.get(status, "(ended)")
        told = {"success": "That task is finished.",
                "stopped": "The user stopped that task. Leave it as it is."}.get(
                    status, f"That task ended: {status}.")
        self.session.append([{"role": "assistant", "content": closing},
                             {"role": "user", "content": told + " Wait for the next task."}],
                            prefill=True)
        self.say(answer if status == "success" and answer else
                 {"success": "Done.", "stopped": "Stopped.",
                  "out of turns": "I could not finish that."}.get(status, "That did not work."),
                 "done")
        self.log(f"  => {status} in {wall:.0f} s, {outcome['steps']} turns"
                 + (f": {answer}" if answer else ""))
        return outcome

    def _opening(self, text: str) -> tuple[str, str]:
        """The new words with the request before them (SGLive keeps the session's requests in
        memory): "still that task", "no, Edge" or "it did not work" refer to it."""
        unfinished = True  # the new words most likely go on with it
        if self.revising:
            before, how = self.revising, "it was running and these words stopped it"
        elif self.last:
            before, unfinished = self.last[0], self.last[1] != "success"
            how = f"it ended: {self.last[1]}" + (f", {self.last[2]}" if self.last[2] else "")
        else:
            return f"The user says: {text}\n{HOW}", text
        self.revising = None
        return (f'The previous request was: "{before}" ({how}).\n'
                f"The user now says: {text}\n"
                "If these words correct, continue, repeat or complain about the previous "
                "request, carry that request out (as corrected), going on from the screen as it "
                "is. If they are a new request, do the new one. If they ask for nothing on the "
                "screen, reply with one done line.\n" + HOW), \
            (f'{before} (then the user said: "{text}")' if unfinished else text)

    # --- the loop ----------------------------------------------------------------------

    def loop(self, until_empty: bool = False) -> None:
        self.warm()
        self.log("Ready. Type a task and press return (\"stop\" stops one; Ctrl+C quits).")
        self.say("Ready.", "event")
        while True:
            try:
                text = self.commands.get(timeout=1.0)
            except queue.Empty:
                if until_empty:
                    return
                if self._stale():  # idle and long: a fresh session, with notes
                    self.warm()
                continue
            while not until_empty and not self.commands.empty():
                text = self.commands.get()  # several typed while busy: the last one counts
            while control.aborted():  # the pointer is still in the stop corner
                time.sleep(0.5)
            self.log(f"> {text}")
            try:
                self.task(text)
            except Exception as error:  # a task lost is not the session lost
                self.log(f"  => failed: {error}")
                self.busy.clear()
                self.warm()
                continue
            if self._stale():
                self.warm()
            else:
                self._idle()

    def close(self) -> None:
        if self.stream is not None:
            self.stream.stop()
            self.session.close()
        self.run.finish()


def main(argv=None):
    p = argparse.ArgumentParser(prog="cu live", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-port", type=int, default=8101)
    p.add_argument("--model", default=MODEL, help="the model to serve if no server is up")
    p.add_argument("--port", type=int, default=8765, help="dashboard port")
    p.add_argument("--all-apps", action="store_true",
                   help="let the agent use every app except terminals, code editors, password, "
                        "installer and system apps; it still never deletes, sends, pays, "
                        "installs or signs in, and private apps' screens never go to the expert")
    p.add_argument("--allow", action="append", default=[], metavar="APP",
                   help="another app the agent may use (its name as the Dock shows it)")
    p.add_argument("--sandbox", action="store_true", help="edit files only in ~/cu-sandbox")
    p.add_argument("--expert", default=DEFAULT_EXPERT,
                   help="the large model asked when the agent is stuck (default %(default)s, "
                   "used when an Inco key is found: $INCO_API_KEY or ~/.config/inco.env)")
    p.add_argument("--no-expert", action="store_true", help="never ask the large model")
    p.add_argument("--no-voice", action="store_true",
                   help="typed commands only: no microphone, no speech")
    p.add_argument("--quiet", action="store_true", help="listen, but do not speak")
    p.add_argument("--language", help="the language you speak, such as en or Chinese "
                   "(default: detected)")
    p.add_argument("--voice", default="ryan", help="the speaker (default %(default)s; "
                   "aiden, dylan, eric, ono_anna, ryan, serena, sohee, uncle_fu, vivian)")
    p.add_argument("--speech-speed", type=float, default=1.8,
                   help="how much faster than the model speaks the voice plays, pitch kept "
                        "(default 1.8)")
    p.add_argument("--omni", metavar="PATH", help="the splash-omni command, if not on PATH")
    p.add_argument("--asr-port", type=int, default=8178)
    p.add_argument("--tts-port", type=int, default=8179)
    p.add_argument("--task", action="append", default=[], metavar="TEXT",
                   help="run this task and quit (may be repeated): for scripts and tests")
    args = p.parse_args(argv)

    import ApplicationServices
    if not ApplicationServices.AXIsProcessTrusted():
        sys.exit("This needs Accessibility permission for the app running this terminal: "
                 "System Settings > Privacy & Security > Accessibility.")
    if args.all_apps:
        guard.allow_all()
    for app in args.allow:
        if app in HARD_DENY:
            sys.exit(f"{app} is never allowed")
        guard.APPS.add(app)
        guard.DOCK_ITEMS.add(app)
        guard.DENY.discard(app)

    ensure_server(args.model_port, args.model)
    if not _has_sessions(args.model_port):
        sys.exit(f"The server on port {args.model_port} has no computer-use sessions: it must "
                 "be this branch's Splash (./splash serve ...).")
    from .lines import LineAgent
    from .model import Client
    from .server import serve
    client = Client(args.model_port, None, 8192)
    expert, key = None, _inco_key()
    if args.expert and not args.no_expert and key:
        from .expert import Expert
        expert = Expert(Client(None, "low", 8192, url="https://api.inco.ai/v1", api_key=key,
                               model=args.expert, timeout=180))
    try:
        serve(args.port)
    except OSError:  # a dashboard is already serving there; it shows this run too
        pass
    g = guard.Guard()
    g.anywhere = not args.sandbox
    agent = LineAgent(client, g, expert=expert)
    agent.stop_on_touch = False
    agent.conversational = True  # a remark gets a reply, not a task
    run = Run(client, "live", "norm1000", 1.0, "live")
    run.meta.update({"planning": True, "anywhere": g.anywhere, "allowed": sorted(guard.APPS), "all_apps": guard.APPS.everything})
    run._write_meta()
    print(f"Model: {client.model} on port {args.model_port}; "
          + ("Kimi is asked when the agent is stuck." if expert else "no large model."))
    print(f"Watch: http://127.0.0.1:{args.port}/run/{run.name}")
    mouth = ears = None
    voice = not args.no_voice and not args.task
    if voice:
        from .voice import Ears, Mouth, ensure_speech
        ensure_speech(args.asr_port, None if args.quiet else args.tts_port, args.omni)
        if not args.quiet:
            mouth = Mouth(args.tts_port, args.voice, args.language, speed=args.speech_speed)
            agent.say = mouth.say
    live = Live(agent, run, g.anywhere, say=mouth.say if mouth else None)
    if voice:
        def heard(text, waited):
            print(f"  heard ({waited * 1000:.0f} ms after you stopped): {text}", flush=True)
            live.submit(text)

        def speaking():  # SGLive: no action starts while the user speaks
            agent.hold.set()

        ears = Ears(args.asr_port, heard, started=speaking, ended=agent.hold.clear,
                    mouth=mouth, language=args.language).start()
        print("Listening: say a task. \"Stop\" stops one. "
              + ("" if mouth is None or not mouth.open_air else
                 "(On the Mac's speakers I cannot hear you while I speak; headphones lift "
                 "that.)"))

    def typed():
        for line in sys.stdin:
            live.submit(line)

    for text in args.task:
        live.submit(text)
    if not args.task:
        threading.Thread(target=typed, daemon=True).start()
    try:
        live.loop(until_empty=bool(args.task))
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        agent.interrupt.set()
        if ears is not None:
            ears.stop()
        live.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
