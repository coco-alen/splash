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


class Mouth:
    def __init__(self, port: int, voice: str = "ryan", language: str | None = None, log=print):
        import sounddevice as sd
        self.sd, self.port, self.voice, self.log = sd, port, voice, log
        names = {"en": "english", "zh": "chinese", "de": "german", "it": "italian",
                 "pt": "portuguese", "es": "spanish", "ja": "japanese", "ko": "korean",
                 "fr": "french", "ru": "russian"}
        self.language = names.get((language or "").lower(), (language or "").lower() or None)
        self.speaking = threading.Event()
        self._next: queue.Queue = queue.Queue()
        self._cut = threading.Event()
        device = sd.query_devices(kind="output")
        # the Mac's own speakers reach its microphone; headphones do not
        self.open_air = "speaker" in str(device.get("name", "")).lower()
        threading.Thread(target=self._run, daemon=True).start()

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
        while True:
            text, _ = self._next.get()
            self._cut.clear()
            try:
                self._speak(text)
            except Exception as error:  # a sentence lost is not the task lost
                self.log(f"  voice: {error}")
            finally:
                self.speaking.clear()

    def _speak(self, text: str) -> None:
        body = json.dumps({"model": TTS_MODEL, "input": text, "voice": self.voice,
                           "stream": True, "response_format": "pcm",
                           **({"language": self.language} if self.language else {})}).encode()
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/audio/speech", body,
                                         {"Content-Type": "application/json"})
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
                out.write(chunk[:len(chunk) - len(odd)])
            if not self._cut.is_set():
                time.sleep(0.15)  # the device's own buffer


class Ears:
    """Calls `heard(text, seconds_since_speech_ended)` for each utterance, and
    `started()` when someone begins to speak."""

    def __init__(self, port: int, heard, started=None, mouth: Mouth | None = None,
                 language: str | None = None, end_silence: float = 0.55,
                 early: float = 0.24, log=print):
        import numpy
        import sounddevice as sd
        self.np, self.sd = numpy, sd
        self.port, self.heard, self.started = port, heard, started or (lambda: None)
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
        silent_since = time.monotonic()
        warned = False
        while not self._stop.is_set():
            try:
                block = self._blocks.get(timeout=0.5)
            except queue.Empty:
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
                    if text:
                        self.heard(text, time.monotonic() - ended)
                    elif box.get("error"):
                        self.log(f"  transcription failed: {box['error']}")
                speech, loud_run, quiet_run, voiced, guess = [], 0, 0, 0, None

    def _transcribe(self, samples: bytes, box: dict) -> None:
        try:
            box["text"] = transcribe(self.port, samples, self.language)
        except (OSError, ValueError, urllib.error.URLError) as error:
            box["error"] = str(error)
