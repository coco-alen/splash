"""Speech for live mode: the microphone in, a voice out, both through Splash Omni.

Ears cut the microphone into utterances by loudness (an energy VAD, as SGLive
does) and transcribe each with Qwen3-ASR. Transcription starts at the first
short silence, while the speaker may only be pausing; if they go on, the result
is dropped, and if they have finished it is already there (about 30 ms for a
three-second sentence on the 0.6B model, so the wait is the silence itself).

Mouth speaks one short sentence at a time with Qwen3-TTS, streamed: the first
audio comes about 20 ms after the request. A newer sentence replaces one not
yet started, so commentary never queues up behind the work.

On the Mac's own speakers the microphone hears the agent, so Ears are closed
while Mouth speaks; with headphones they stay open and speaking over the agent
cuts it off.
"""

import io
import json
import queue
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path

ASR_MODEL = "mlx-community/Qwen3-ASR-0.6B-4bit"
TTS_MODEL = "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit"
RATE = 16000  # the microphone's sample rate here
BLOCK = 480  # 30 ms


def _ready(port: int) -> bool:
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/ready", timeout=2).close()
        return True
    except OSError:
        return False


def find_omni() -> str | None:
    import shutil
    for path in (shutil.which("splash-omni"),
                 str(Path.home() / "project" / "splash-omni" / "splash-omni")):
        if path and Path(path).exists():
            return path
    return None


def ensure_speech(asr_port: int, tts_port: int | None, omni: str | None, log=print) -> None:
    """Start the Splash Omni servers that do not answer yet: one lane and 4 GiB each (the
    default eight lanes reserve 14 GiB, which the language model's 22 leave no room for)."""
    wanted = [(asr_port, ASR_MODEL)] + ([(tts_port, TTS_MODEL)] if tts_port else [])
    missing = [(port, model) for port, model in wanted if not _ready(port)]
    if not missing:
        return
    omni = omni or find_omni()
    if not omni:
        raise SystemExit("Voice needs Splash Omni: install it, or pass --omni PATH to its "
                         "splash-omni command (or --no-voice to type instead).")
    temp = Path(subprocess.run(["getconf", "DARWIN_USER_TEMP_DIR"], capture_output=True,
                               text=True).stdout.strip() or "/tmp")
    for port, model in missing:
        log(f"Starting Splash Omni on port {port} ({model.split('/')[-1]})...")
        out = open(temp / f"cu-live-omni-{port}.log", "w")
        subprocess.Popen([omni, "serve", "--model", model, "--port", str(port), "--offline",
                          "--lanes", "1", "--max-memory", "4G"], stdout=out,
                         stderr=subprocess.STDOUT, start_new_session=True)
    for port, _ in missing:
        for _ in range(120):
            if _ready(port):
                break
            time.sleep(1)
        else:
            raise SystemExit(f"Splash Omni on port {port} did not come up; see "
                             f"{temp}/cu-live-omni-{port}.log")


def transcribe(port: int, samples: bytes, language: str | None = None) -> str:
    """The words in 16 kHz mono int16 `samples`."""
    wav = io.BytesIO()
    with wave.open(wav, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(samples)
    boundary = uuid.uuid4().hex
    fields = {"model": ASR_MODEL, "response_format": "json"}
    if language:
        fields["language"] = language
    body = b"".join(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n'
                    f"{v}\r\n".encode() for k, v in fields.items())
    body += (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
             'filename="speech.wav"\r\nContent-Type: audio/wav\r\n\r\n').encode()
    body += wav.getvalue() + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/audio/transcriptions", body,
        {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=30) as r:
                return str(json.load(r).get("text", "")).strip()
        except urllib.error.HTTPError as error:
            if error.code != 503 or attempt == 2:  # 503: the engine is restarting (~5 s)
                raise
            time.sleep(3)
    return ""


EXTENSIONS = {"txt": "text file", "csv": "C S V file", "rtf": "rich text file", "pdf": "P D F",
              "png": "P N G image", "jpg": "J P G image", "jpeg": "J P G image",
              "zip": "zip file", "md": "markdown file", "docx": "Word file",
              "xlsx": "Excel file", "numbers": "Numbers file", "pages": "Pages file",
              "key": "Keynote file", "html": "web page", "json": "JSON file"}


def speakable(text: str) -> str:
    """What Qwen3-TTS can say: a path becomes its last name, "notes.txt" becomes "notes text
    file" (spelled-out names and extensions made it speak nonsense for twenty seconds),
    and digits grouped with commas lose the commas' pauses."""
    import re
    text = re.sub(r"(?:~|/Users/[^/\s]+)?(?:/[\w .-]+)+/([\w.-]+)", r"\1", text)

    def name(m):
        stem, ext = m.group(1), m.group(2).lower()
        return f"{stem.replace('_', ' ').replace('-', ' ')} {EXTENSIONS.get(ext, ext + ' file')}"
    text = re.sub(r"\b([\w-]+)\.([A-Za-z][A-Za-z0-9]{1,6})\b", name, text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return " ".join(text.split())


class Stretch:
    """Pitch-kept time compression of a 24 kHz stream (WSOLA): `speed` 1.8 plays a sentence in
    1/1.8 of its time with the same voice, not a higher one. Feed int16 bytes, get int16
    bytes back as soon as they are final; `end()` flushes the tail."""

    def __init__(self, speed: float = 1.8, rate: int = 24000):
        import numpy
        self.np, self.speed = numpy, speed
        self.n = int(rate * 0.04)  # 40 ms frames
        self.hs = self.n // 2  # synthesis hop: Hann windows at half overlap sum to one
        self.ha = int(round(self.hs * speed))  # analysis hop
        self.delta = int(rate * 0.012)  # how far a frame may shift to match the last one
        self.window = numpy.hanning(self.n + 2)[1:-1].astype(numpy.float32)
        self.x = numpy.zeros(0, numpy.float32)  # input not yet used up
        self.x0 = 0  # absolute index of self.x[0]
        self.k = 0  # next output frame
        self.prev = None  # absolute start of the frame taken last
        self.y = numpy.zeros(self.n, numpy.float32)  # output being overlapped

    def _frames(self, final: bool):
        np, out = self.np, []
        while True:
            ideal = self.k * self.ha
            if ideal + self.n + self.delta > self.x0 + len(self.x):
                if not final or ideal >= self.x0 + len(self.x):
                    break
            if self.prev is None:
                pos = ideal
            else:  # the frame that best continues the last one, near where it should be
                natural = self.prev + self.hs
                lo = max(ideal - self.delta, self.x0)
                hi = min(ideal + self.delta, self.x0 + len(self.x) - self.n)
                target = self._seg(natural)
                if hi <= lo or target is None:
                    pos = max(min(ideal, self.x0 + len(self.x) - self.n), self.x0)
                else:
                    region = self.x[lo - self.x0: hi - self.x0 + self.n]
                    scores = np.correlate(region, target, "valid")
                    pos = lo + int(np.argmax(scores))
            seg = self._seg(pos)
            if seg is None:
                break
            self.y[: self.n] += seg * self.window
            out.append(self.y[: self.hs].copy())
            self.y = np.concatenate([self.y[self.hs:], np.zeros(self.hs, np.float32)])
            self.prev, self.k = pos, self.k + 1
            keep = min(self.k * self.ha, self.prev + self.hs) - self.delta - self.x0
            if keep > 0:  # input no later frame can reach
                self.x, self.x0 = self.x[keep:], self.x0 + keep
        return out

    def _seg(self, start: int):
        i = start - self.x0
        if i < 0 or i + self.n > len(self.x):
            if i < 0 or i >= len(self.x):
                return None
            part = self.x[i:]
            return self.np.concatenate([part, self.np.zeros(self.n - len(part), self.np.float32)])
        return self.x[i:i + self.n]

    def feed(self, pcm: bytes) -> bytes:
        np = self.np
        self.x = np.concatenate([self.x, np.frombuffer(pcm, np.int16).astype(np.float32)])
        frames = self._frames(final=False)
        return self._pack(frames)

    def end(self) -> bytes:
        frames = self._frames(final=True)
        return self._pack(frames + [self.y[: self.hs]])

    def _pack(self, frames) -> bytes:
        if not frames:
            return b""
        y = self.np.concatenate(frames)
        return self.np.clip(y, -32768, 32767).astype(self.np.int16).tobytes()


class BreathGate:
    """Quiets breaths between words: 20 ms frames that are well under the voice's level and
    noisy (many zero crossings, no pitch) are faded out. `level` is the voice's loudness,
    known from the reference sentence; it is learned from the speech if not given."""

    def __init__(self, level: float | None = None, rate: int = 24000):
        import numpy
        self.np, self.hop, self.level = numpy, rate // 50, level
        self.gain = 1.0
        self.rest = b""

    def __call__(self, pcm: bytes) -> bytes:
        np = self.np
        pcm, n = self.rest + pcm, len(self.rest + pcm) // (2 * self.hop) * 2 * self.hop
        self.rest = pcm[n:]
        if not n:
            return b""
        x = np.frombuffer(pcm[:n], np.int16).astype(np.float32).reshape(-1, self.hop)
        rms = np.sqrt((x * x).mean(1)) + 1e-6
        loud = float(np.percentile(rms, 90))
        self.level = max(self.level or 0.0, loud) if self.level is None or loud > self.level \
            else self.level
        zc = (np.abs(np.diff(np.sign(x), axis=1)) > 0).mean(1)
        out = np.empty_like(x)
        for i in range(len(x)):
            breath = rms[i] < 0.25 * self.level and zc[i] > 0.12
            quiet = rms[i] < 0.03 * self.level
            want = 0.0 if (breath or quiet) else 1.0
            ramp = np.linspace(self.gain, want, self.hop, dtype=np.float32)  # no clicks
            out[i] = x[i] * ramp
            self.gain = want
        return np.clip(out, -32768, 32767).astype(np.int16).tobytes()

    def flush(self) -> bytes:
        rest, self.rest = self.rest, b""
        return rest


class Mouth:
    """One steady voice, quick: every sentence continues one reference sentence (same timbre,
    loudness and pace; separate requests otherwise each pick their own), sampled cool with a
    fixed seed, breaths gated out, and played `speed` times faster with the pitch kept."""

    REFERENCE = ("Okay. I will open the app, make the change you asked for, save the file, "
                 "and tell you when it is done.")
    STYLE = "Calm, steady and even."

    def __init__(self, port: int, voice: str = "ryan", language: str | None = None, log=print,
                 speed: float = 1.8):
        import sounddevice as sd
        self.sd, self.port, self.voice, self.log, self.speed = sd, port, voice, log, speed
        names = {"en": "english", "zh": "chinese", "de": "german", "it": "italian",
                 "pt": "portuguese", "es": "spanish", "ja": "japanese", "ko": "korean",
                 "fr": "french", "ru": "russian"}
        self.language = names.get((language or "").lower(), (language or "").lower() or None)
        self.speaking = threading.Event()
        self._next: queue.Queue = queue.Queue()
        self._cut = threading.Event()
        self.reference, self.level = None, None
        device = sd.query_devices(kind="output")
        # the Mac's own speakers reach its microphone; headphones do not
        self.open_air = "speaker" in str(device.get("name", "")).lower()
        threading.Thread(target=self._run, daemon=True).start()

    def _body(self, text: str, seed: int = 7, reference: str | None = None) -> bytes:
        return json.dumps({"model": TTS_MODEL, "input": text, "voice": self.voice,
                           "response_format": "pcm", "temperature": 0.3, "seed": seed,
                           "instructions": self.STYLE, "stream": True,
                           **({"reference_speech_id": reference} if reference else {}),
                           **({"language": self.language} if self.language else {})}).encode()

    def _make_reference(self) -> None:
        """Speak the reference sentence (not played) until one comes out of normal length:
        a run-away sample (34 s for a 5 s sentence) would make every continuation bad."""
        import numpy
        words = len(self.REFERENCE.split())
        for seed in (7, 11, 23, 42, 99):
            request = urllib.request.Request(
                f"http://127.0.0.1:{self.port}/v1/audio/speech", self._body(self.REFERENCE, seed),
                {"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=60) as response:
                speech_id = response.headers.get("X-Splash-Speech-Id")
                pcm = response.read()
            x = numpy.frombuffer(pcm[:len(pcm) // 2 * 2], numpy.int16).astype(numpy.float32)
            seconds = len(x) / 24000
            if speech_id and words / 4.5 <= seconds <= words / 1.6:
                frames = x[:len(x) // 480 * 480].reshape(-1, 480)
                self.level = float(numpy.percentile(numpy.sqrt((frames ** 2).mean(1)), 90))
                self.reference = speech_id
                return
        self.reference = None  # no good reference: sentences are spoken on their own

    def say(self, text: str, kind: str = "say") -> None:
        """Speak `text` soon. A sentence still waiting is replaced, unless it is a task's
        answer (kind "done"), which is always spoken."""
        text = speakable(str(text))
        if not text:
            return
        if kind != "done":
            try:
                while True:
                    waiting = self._next.get_nowait()
                    if waiting[1] == "done":  # keep an answer not yet spoken
                        self._next.put(waiting)
                        break
            except queue.Empty:
                pass
        self._next.put((text, kind))

    def stop(self) -> None:
        """Be quiet now (the user is speaking)."""
        self._cut.set()
        try:
            while True:
                self._next.get_nowait()
        except queue.Empty:
            pass

    def _run(self):
        try:
            self._make_reference()  # once, before the first sentence (about 0.5 s)
        except Exception as error:
            self.log(f"  voice: no reference sentence ({error}); each sentence on its own")
        while True:
            text, _ = self._next.get()
            self._cut.clear()
            try:
                self._speak(text)
            except urllib.error.HTTPError as error:
                if error.code == 404 and self.reference:  # the server let the reference go
                    self._make_reference()
                    try:
                        self._speak(text)
                    except Exception as again:
                        self.log(f"  voice: {again}")
                else:
                    self.log(f"  voice: {error}")
            except Exception as error:  # a sentence lost is not the task lost
                self.log(f"  voice: {error}")
            finally:
                self.speaking.clear()

    def _speak(self, text: str) -> None:
        import numpy
        body = self._body(text, reference=self.reference)
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/audio/speech", body,
                                         {"Content-Type": "application/json"})
        gate, stretch = BreathGate(self.level), Stretch(self.speed)
        started = False
        self.speaking.set()
        with urllib.request.urlopen(request, timeout=60) as response, \
                self.sd.RawOutputStream(samplerate=24000, channels=1, dtype="int16") as out:
            odd = b""
            while not self._cut.is_set():
                chunk = response.read(4800)  # 0.1 s
                if not chunk:
                    break
                chunk = odd + chunk
                odd = chunk[len(chunk) - len(chunk) % 2:]
                played = stretch.feed(gate(chunk[:len(chunk) - len(odd)]))
                if not started and played:  # the silence before the first word is not played
                    samples = numpy.frombuffer(played, numpy.int16)
                    sound = numpy.flatnonzero(numpy.abs(samples) > 64)
                    played = samples[sound[0]:].tobytes() if len(sound) else b""
                    started = bool(played)
                if played:
                    out.write(played)
            if not self._cut.is_set():
                out.write(stretch.feed(gate.flush()) + stretch.end())
                time.sleep(0.15)  # the device's own buffer


# Words that open a correction and are often followed by a pause ("No, ... ", "不对，...").
LEAD_IN = re.compile(r"^(no|nope|actually|hmm,? no|not that|不对|不是|错了|不)[.,!?。，！？]*$",
                     re.I)


class Ears:
    """Calls `heard(text, seconds_since_speech_ended)` for each utterance, and
    `started()` when someone begins to speak."""

    def __init__(self, port: int, heard, started=None, ended=None, mouth: Mouth | None = None,
                 language: str | None = None, end_silence: float = 0.55,
                 early: float = 0.24, log=print):
        import numpy
        import sounddevice as sd
        self.np, self.sd = numpy, sd
        self.port, self.heard, self.started = port, heard, started or (lambda: None)
        self.ended = ended or (lambda: None)  # an utterance closed, with words or without
        self.mouth, self.language, self.log = mouth, language, log
        self.end_blocks = round(end_silence * RATE / BLOCK)
        self.early_blocks = round(early * RATE / BLOCK)
        self._blocks: queue.Queue = queue.Queue()
        self.floor = 150.0  # the room's loudness, tracked while nobody speaks
        self.level = 0.0  # the last block's loudness (for a meter)
        self._stop = threading.Event()

    def start(self):
        def callback(indata, frames, when, status):
            self._blocks.put(bytes(indata))

        self._stream = self.sd.RawInputStream(samplerate=RATE, channels=1, dtype="int16",
                                              blocksize=BLOCK, callback=callback)
        self._stream.start()
        threading.Thread(target=self._run, daemon=True).start()
        return self

    def stop(self):
        self._stop.set()
        self._stream.stop()

    def _loud(self, block: bytes) -> float:
        samples = self.np.frombuffer(block, dtype=self.np.int16).astype(self.np.float32)
        return float(self.np.sqrt(self.np.mean(samples * samples))) if len(samples) else 0.0

    def _run(self):
        before: list[bytes] = []  # the last 0.3 s, so an utterance keeps its first sound
        speech: list[bytes] = []
        loud_run = quiet_run = voiced = 0
        guess = None  # (thread, result box, blocks transcribed) started at the first pause
        lead_in, lead_until = "", 0.0  # a lone "No," held for what follows it
        silent_since = time.monotonic()
        warned = False
        while not self._stop.is_set():
            try:
                block = self._blocks.get(timeout=0.1)
            except queue.Empty:
                block = None
            if lead_in and not speech and time.monotonic() > lead_until:
                self.heard(lead_in, 1.2)  # nothing followed: "No." on its own
                self.ended()
                lead_in = ""
            if block is None:
                continue
            level = self.level = self._loud(block)
            if level > 1:
                silent_since = time.monotonic()
            elif not warned and time.monotonic() - silent_since > 5:
                warned = True
                self.log("  The microphone gives only silence: allow it for this terminal in "
                         "System Settings > Privacy & Security > Microphone.")
            closed = self.mouth is not None and self.mouth.open_air and \
                self.mouth.speaking.is_set()
            if closed:  # the agent's own voice: not a command
                before, speech, loud_run, quiet_run, voiced, guess = [], [], 0, 0, 0, None
                continue
            is_speech = level > max(self.floor * 3.0, 260.0)
            if not speech:
                if not is_speech:
                    self.floor = 0.95 * self.floor + 0.05 * level
                    loud_run = 0
                    before = (before + [block])[-10:]
                    continue
                loud_run += 1
                before.append(block)
                if loud_run >= 3:  # 90 ms of sound: someone is speaking
                    speech, before, quiet_run, voiced = before[-13:], [], 0, loud_run
                    if self.mouth is not None:
                        self.mouth.stop()  # barge-in (headphones: the Ears were open)
                    self.started()
                continue
            speech.append(block)
            if is_speech:
                voiced += 1
                quiet_run, guess = 0, None  # they went on: the early transcript is stale
                continue
            quiet_run += 1
            if quiet_run == self.early_blocks and voiced >= 8:
                box: dict = {}
                samples = b"".join(speech)
                thread = threading.Thread(target=self._transcribe, args=(samples, box),
                                          daemon=True)
                thread.start()
                guess = (thread, box)
            if quiet_run >= self.end_blocks or len(speech) > 20 * RATE // BLOCK:  # 20 s at most
                ended = time.monotonic()
                if voiced >= 8:  # a quarter second of voice at least: not a click or a cough
                    if guess is None:
                        box = {}
                        self._transcribe(b"".join(speech), box)
                    else:
                        guess[0].join()
                        box = guess[1]
                    text = box.get("text", "")
                    if text and lead_in:  # what follows a pause after "No," belongs to it
                        text, lead_in = f"{lead_in} {text}", ""
                    if text and LEAD_IN.match(text.strip()) and not lead_in:
                        # a lone "No." or "不对。": wait a moment for the rest of the sentence
                        lead_in, lead_until = text.strip(), time.monotonic() + 1.2
                        speech, loud_run, quiet_run, voiced, guess = [], 0, 0, 0, None
                        continue
                    if text:
                        self.heard(text, time.monotonic() - ended)
                    elif box.get("error"):
                        self.log(f"  transcription failed: {box['error']}")
                self.ended()
                speech, loud_run, quiet_run, voiced, guess = [], 0, 0, 0, None

    def _transcribe(self, samples: bytes, box: dict) -> None:
        try:
            box["text"] = transcribe(self.port, samples, self.language)
        except (OSError, ValueError, urllib.error.URLError) as error:
            box["error"] = str(error)
