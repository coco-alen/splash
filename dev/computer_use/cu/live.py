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
import re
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
# How the model is to read what was said (SGLive: "names can be misheard and noise can turn
# into stray words"; Open Skydive gives its planner the last utterances, not one instruction).
# With the conversation and this note Qwen4 reads "wireless year buds" as earbuds and "divide
# that by tree" as by three; with the newest words alone it did nothing useful.
SPEECH_NOTE = (
    "These are speech transcripts: a word may be misheard as other words that sound like it "
    "(the same thing said twice can come out as \"cat letter\", \"cat later\" and \"cat "
    "ladder\"), and noise adds stray words. Read the newest words against what was said "
    "before and what the screen shows, and take the reading that makes sense there; when the "
    "user repeats a request in other words, it is the same request. If the newest words "
    "correct, continue or repeat an earlier request, carry that request out as corrected, from "
    "the screen as it is. A complaint (\"what are you doing\", \"you didn't do it\") means "
    "the last request is still not done: do it now, another way; never apologise, and never "
    "say you will wait. A wish (\"I want to search for X\", \"I need some pictures of "
    "X\") is a request: do it now, with your best guess at what is meant; never answer that "
    "you are ready or ask the user to go ahead. Words that break off (\"open the browser and\") are the start of a "
    "request: do the part that is clear. If they are a new request, do it; only if they ask "
    "for nothing on the screen, reply with one done line.")
# With a hosted executor the local model writes only this.
BRIEF = ("Do not act yet. Reply with exactly one line and nothing after it:\n"
         "heard \"<the request rewritten as one precise instruction>\"\n"
         "The instruction is for another agent, which sees the screen but did not hear the "
         "user: name the app or the site and the exact words to type or click, put misheard "
         "words right (a word that is not something one asks of a computer is a misheard "
         "one: \"open brother\" is \"open the browser\", \"cat leather box\" in a shop "
         "is \"cat litter box\"), and replace \"it\", \"that\" and \"the second one\" with what "
         "they refer to. Only if the user asks for nothing to be done on the screen, reply "
         "instead: done \"<a short spoken reply>\".")
# Backchannels are not requests (SGLive routes them to "ignore"): an utterance made only
# of these words is dropped, however they are strung together ("Okay. Uh.", "嗯好的").
FILLER_WORDS = {"uh", "um", "er", "erm", "ah", "oh", "eh", "huh", "mm", "mhm", "hmm", "hm",
                "ok", "okay", "yeah", "yep", "yes", "right", "sure", "alright", "all", "so",
                "well", "good", "nice", "cool", "great", "thanks", "thank", "you", "i", "see",
                "got", "it", "ha", "haha", "aha", "uh-huh", "mhmm"}
FILLER_CHARS = "嗯啊哦噢呃额好的行对是哈哼呀吧嘛啦哎唉喔谢明白知道了可以"
# Stopping early is the safe direction: whole-utterance stop words (repeats too), or a clear
# phrase anywhere in what was said (after SGLive's STOP_WORDS).
STOP = re.compile(
    r"^\W*(?:(?:stop|halt|cancel|wait|hold on|never ?mind|停|停下|停止|别动|等等|等一下|算了|取消)"
    r"\W*)+$|\bstop (?:it|that|now)\b|停下来|急停", re.I)


# Words that open a correction of what was just asked: a new turn, not more of the sentence.
CORRECTION = re.compile(r"^\W*(no\b|nope\b|not\b|wait\b|actually\b|i mean\b|i said\b|不对|不是|错了|"
                        r"等等|我是说|我说的是)", re.I)


def is_filler(text: str) -> bool:
    words = re.sub(r"[^\w\s]", " ", text.lower()).split()
    if not words:
        return True
    latin = [w for w in words if w.isascii()]
    rest = "".join(w for w in words if not w.isascii())
    return all(w in FILLER_WORDS for w in latin) and not rest.strip(FILLER_CHARS)


def is_stop(text: str) -> bool:
    return bool(STOP.search(text.strip()))


def same_words(a: str, b: str) -> bool:
    def norm(t):
        return re.sub(r"[^\w]", "", t.lower())
    return norm(a) == norm(b)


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
        self.said: list[tuple[str, str]] = []  # (words, how it went), the conversation
        self.executor = None  # a hosted model's client: it carries out what is asked
        self.executor_extra: dict = {}
        self.heard_as: list[tuple[str, str]] = []  # (as understood, transcript)
        self._hearing = (0.0, "")
        self.spec = None  # words a task was started on at a pause, not final yet
        self.piece = None  # (words, when they ended) of the last utterance, for stitching
        self.discard = False  # the running task began on half a sentence: drop it

    # --- commands in ---------------------------------------------------------------

    def partial(self, text: str) -> None:
        """Words so far, while the user still speaks: only "stop" acts on them."""
        if is_stop(text) and self.busy.is_set() and self.spec is None:
            self.agent.interrupt.set()

    def maybe(self, text: str) -> None:
        """The words at a short pause, before they are final (Open Skydive starts on a
        partial; SGLive computes the first step during the silence). The task is opened and
        the model writes its first lines, but the hold keeps every line from running until
        `submit` confirms the words, about a quarter second later; if the user goes on
        speaking, the task is dropped for the whole sentence."""
        text = " ".join(text.split())
        if not text or is_filler(text):
            return
        if is_stop(text):
            if self.busy.is_set():
                self.agent.interrupt.set()
            return
        if self.busy.is_set() or not self.commands.empty() or self.spec is not None:
            return  # something runs: the final words decide what happens to it
        self.spec, self.discard = text, False
        self.agent.hold.set()
        self.commands.put((text, True))

    def submit(self, text: str, timing: dict | None = None) -> None:
        """A command from the keyboard or the microphone, final. It stops the task running."""
        text = " ".join(text.split())
        spec, self.spec = self.spec, None
        now = time.monotonic()
        if timing and text and not is_filler(text):
            # A sentence said with pauses arrives in pieces ("...a shopping list." "Milk."
            # "Eggs." "And bread."): words begun within 1.5 s of the last piece's end go on
            # with it, and the task starts again on the whole sentence.
            began = now - timing.get("wait_s", 0) - timing.get("speech_s", 0)
            going_on = self.piece and began - self.piece[1] < 1.5 and not is_stop(text) \
                and not is_stop(self.piece[0]) and not CORRECTION.match(text)
            if going_on:
                text = f"{self.piece[0]} {text}"
                if self.busy.is_set() and spec is None:
                    self.discard = True  # the task begun on the first pieces: void
                    self.agent.interrupt.set()
                    spec = ""  # (handled: not a revision of that task)
            self.piece = (text, now - timing.get("wait_s", 0))
        if spec is not None and text and same_words(spec, text):
            self.agent.hold.clear()  # the task already begun was begun on these words
            return
        if spec:  # the sentence went on (or came to nothing): that start is void
            self.discard = True
            self.agent.interrupt.set()
        self.agent.hold.clear()  # the words are known: lines may run again
        if not text:
            return
        if is_filler(text):
            self.log(f"  (\"{text}\": not a request; ignored)")
            return
        if self.busy.is_set() and spec is None:
            self.agent.interrupt.set()
            self.revising = self.current  # what was running: the new words may revise it
        if is_stop(text):
            if not self.busy.is_set():
                self.log("  (nothing is running)")
            return
        self.commands.put((text, False))

    def hearing(self) -> str:
        """What the recognizer is to lean toward: the apps running, the window in front
        and the last requests as they were understood. It stays on this Mac."""
        now = time.monotonic()
        if now - self._hearing[0] > 2.0:
            import AppKit
            apps = sorted({a.localizedName() for a in AppKit.NSWorkspace.sharedWorkspace()
                           .runningApplications() if a.activationPolicy() == 0}
                          | {"Safari", "Finder", "Calculator", "TextEdit"})
            front = guard.frontmost()[0]
            self._hearing = (now, "Spoken commands to an assistant that operates a Mac, in "
                             "English or Chinese. Apps: " + ", ".join(apps[:25]) + ". In "
                             f"front: {front}. Typical words: open, the browser, search "
                             "for, click, type, scroll down, go back, new tab, close, "
                             "window, Google, stop.")
        before = "; ".join(w for w, _ in self.heard_as[-3:])
        return self._hearing[1] + (f" Said before: {before}." if before else "")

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

    def task(self, text: str, speculative: bool = False) -> dict:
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
        heard = []

        def on_heard(meant):  # the model's reading of the transcript, before it acts
            if not heard and not same_words(meant, text):
                self.log(f'  (heard as: "{meant}")')
            heard[:] = [meant]
            self.current = meant

        self.agent.on_heard = on_heard
        try:
            self.current = text
            opening, instruction = self._opening(text)
            if self.executor is not None:
                outcome = self._delegated(text, opening, instruction, record, on_heard)
            else:
                outcome = self.agent.task(self.session, self.stream, instruction, record,
                                          opening=[{"role": "user", "content": opening}])
        finally:
            self.busy.clear()
        status, answer = outcome["status"], outcome.get("answer") or ""
        wall = time.time() - started
        if self.discard:  # begun on half a sentence; the whole one is next in the queue
            self.discard = False
            self.session.append([{"role": "assistant", "content": "(not started)"},
                                 {"role": "user", "content": "The user had not finished "
                                  "speaking; what they said in full comes next."}],
                                prefill=True)
            self.log("  (the sentence went on; starting again on all of it)")
            return outcome
        self.run.record({"kind": "task", "id": f"task{n:02d}", "level": 0, "instruction": text, "heard": heard[0] if heard else None,
                         "success": status == "success",
                         "why": "the agent's own verdict (no judge)", "claimed": status,
                         "steps": outcome["steps"], "seconds": outcome["seconds"],
                         "consults": outcome.get("consults", []), "wall": round(wall, 1),
                         "counts": outcome.get("counts", {}), "trace": trace})
        # What the model took the words to mean goes into the conversation with them: the
        # next transcript is read against requests as understood, not as misheard.
        meant = heard[0] if heard and not same_words(heard[0], text) else None
        self.notes.append(f'- "{meant or text}": {status}' + (f" ({answer})" if answer else ""))
        self.last = (meant or text, status, answer)
        self.heard_as.append((meant or text, text))
        self.said = (self.said + [(text, (f'understood as "{meant}"; ' if meant else "") +
                                   {"success": "done", "stopped": "stopped by the user"}
                                   .get(status, status) + (f": {answer}" if answer else ""))]
                     )[-5:]
        # The session goes on: close the task in it, so the next one starts clean.
        closing = {"success": f'done "{answer}"', "stopped": "(stopped)"}.get(status, "(ended)")
        told = {"success": "That task is finished.",
                "stopped": "The user stopped that task. Leave it as it is."}.get(
                    status, f"That task ended: {status}.")
        self.session.append([{"role": "assistant", "content": closing},
                             {"role": "user", "content": told + " Wait for the next task."}],
                            prefill=True)
        acted = any(not str(entry.get("step", "")).startswith(("turn", "check"))
                    for entry in trace)
        if status == "stopped" or (status == "success" and not answer and not acted):
            pass  # stopped by the user's own words, or nothing done and nothing to say
        else:
            self.say(answer if status == "success" and answer else
                     {"success": "Done.", "out of turns": "I could not finish that."}
                     .get(status, "That did not work."), "done")
        self.log(f"  => {status} in {wall:.0f} s, {outcome['steps']} turns"
                 + (f": {answer}" if answer else ""))
        return outcome

    def _delegated(self, text, opening, instruction, record, on_heard) -> dict:
        """The local model works out what is asked; the hosted model does it. The local one
        has the conversation and has watched the screen, so the misheard and the vague
        ("search it", "the second one") are settled here, and what goes out is one
        instruction that needs neither."""
        from . import remote
        from .lines import system_prompt
        began = time.monotonic()
        self.stream.pause()
        written = []

        def first_line(piece):  # one line is asked for: stop reading at its end
            written.append(piece)
            return "\n" not in "".join(written).strip()

        self.session.append([{"role": "user", "content": opening + "\n" + BRIEF}],
                            prefill=False)
        content, _, took, _ = self.session.stream(first_line, max_tokens=120)
        found = re.search(r'^\s*(heard|hear|done)\b\s*"((?:[^"\\\n]|\\.)+)"', content,
                          re.M | re.I)
        command, meant = (found.group(1).lower(), found.group(2).replace('\\"', "'").strip()) if found \
            else ("heard", text)
        if command == "done" and same_words(meant, text):
            command = "heard"  # the request given back as a reply: it is the request
        line = f'{"done" if command == "done" else "heard"} "{meant}"'
        self.session.append([{"role": "assistant", "content": line}], prefill=True)
        if command in ("done", "fail") or self.agent.interrupt.is_set():
            status = "stopped" if self.agent.interrupt.is_set() else "success"
            return {"status": status, "answer": meant if command == "done" else "",
                    "steps": 1, "seconds": [took], "counts": {"brief_s": round(took, 2)}}
        on_heard(meant)
        if remote.private_front():  # nothing of this app may go out: the local model acts
            return self.agent.task(self.session, self.stream, meant, record, opening=[
                {"role": "user", "content": f"Now carry that out. {HOW}"}])
        self.session.append([{"role": "user", "content": "Another agent carries that out; "
                              "you will be told how it went."}], prefill=True)
        session = remote.RemoteSession(self.executor, [
            {"role": "system", "content": system_prompt(self.anywhere, "", False, False)}],
            **self.executor_extra)
        earlier = "".join(f"\n- {m}" for m, _ in self.heard_as[-3:])
        task = (f"Task: {meant}\n" + (f"Done before this, oldest first:{earlier}\n"
                                      if earlier else "") +
                "Start from the screen as it is. " + HOW + " The words of done are spoken "
                "to the user: one short sentence, in the language of the task.")
        self.stream.filter, self.agent.text_share = remote.view, remote.shown
        try:
            outcome = self.agent.task(session, self.stream, meant, record,
                                      opening=[{"role": "user", "content": task}])
        finally:
            self.stream.filter = self.agent.text_share = None
            getattr(self.agent, "_describe_cache", {}).clear()
        outcome.setdefault("counts", {})["brief_s"] = round(took, 2)
        outcome["counts"]["executor"] = self.executor.model
        self.log(f"  (understood in {took:.1f} s; {self.executor.model} took "
                 f"{time.monotonic() - began - took:.1f} s)")
        return outcome

    def _opening(self, text: str) -> tuple[str, str]:
        """What the model gets for a request: the conversation so far, oldest first, with how
        each request went, and the newest words (Open Skydive: "User said (latest last)";
        SGLive: the session memory). Also the instruction the agent's own checks go by: the
        newest words, joined to the request they most likely go on with when that one was
        stopped or did not succeed."""
        said = list(self.said)
        before, unfinished = None, False
        if self.revising:
            before, unfinished = self.revising, True
            said.append((self.revising, "was running; the newest words stopped it"))
        elif self.last:
            before, unfinished = self.last[0], self.last[1] != "success"
        self.revising = None
        lines = "".join(f'- "{words}" ({how})\n' for words, how in said[-5:])
        opening = ("What the user has said (speech transcripts, oldest first):\n"
                   f'{lines}- "{text}" (now)\n{SPEECH_NOTE}\n{HOW}')
        instruction = f'{before} (then the user said: "{text}")' if before and unfinished \
            else text
        return opening, instruction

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
            text, speculative = text if isinstance(text, tuple) else (text, False)
            if speculative and self.spec is None and self.discard:
                self.discard = False  # the sentence went on before this even started
                continue
            while control.aborted():  # the pointer is still in the stop corner
                time.sleep(0.5)
            self.log(f"> {text}" + ("  (starting at the pause)" if speculative else ""))
            try:
                self.task(text, speculative)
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
    p.add_argument("--executor", metavar="MODEL", nargs="?", const="deepseek-v4.1-flash:fast",
                   help="a hosted model on Inco carries out each request, which the local "
                        "model first puts into one precise instruction (default "
                        "%(const)s). Screenshots of the app in front go to it.")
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
    p.add_argument("--push-to-talk", action="store_true",
                   help="listen only while the right Option key is held, and act the moment "
                        "it is let go: no silence to wait out, nothing heard by accident")
    p.add_argument("--keep-audio", action="store_true",
                   help="keep each utterance's audio in the run folder (to compare recognizers)")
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
    if args.executor:
        if not key:
            sys.exit("--executor needs the Inco key ($INCO_API_KEY or ~/.config/inco.env).")
        live.executor = Client(None, None, 400, url="https://api.inco.ai/v1", api_key=key,
                               model=args.executor, timeout=60)
        live.executor_extra = {"thinking": {"type": "disabled"}}
        print(f"Executor: {args.executor} on Inco carries out what the local model "
              "understood. It is sent screenshots of the app in front (never of mail, "
              "messages, notes, photos or password apps).")
    if voice:
        import json

        def heard(text, timing):
            print(f"\r  heard: {text}   [spoke {timing['speech_s']} s; final "
                  f"{timing['wait_s']} s after your last sound; transcribed in "
                  f"{timing['asr_ms']} ms]", flush=True)
            with open(run.dir / "voice.jsonl", "a") as f:  # where the wait goes, per utterance
                f.write(json.dumps({"t": round(time.time(), 2), "text": text, **timing,
                                    "floor": round(ears.floor)}, ensure_ascii=False) + "\n")
            if mouth is not None and not is_filler(text):
                mouth.tick()
            live.submit(text, timing)

        def speaking():  # SGLive: no action starts while the user speaks
            agent.hold.set()

        def partial(text):
            print(f"\r  ... {text[-90:]}", end="", flush=True)
            live.partial(text)

        def ended():
            if live.spec is None:  # an early start still waits for its final words
                agent.hold.clear()

        keep = None
        if args.keep_audio:  # the user's voice: kept only when asked, only in the run folder
            keep = run.dir / "audio"
            keep.mkdir(exist_ok=True)
        ears = Ears(args.asr_port, heard, started=speaking, ended=ended, mouth=mouth,
                    language=args.language, partial=partial, maybe=live.maybe,
                    talk_key=61 if args.push_to_talk else None, context=live.hearing,
                    keep=keep).start()  # 61: right Option
        print(("Hold the right Option key and speak; let go when done. "
               if args.push_to_talk else "Listening: say a task. ") + "\"Stop\" stops one. "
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
