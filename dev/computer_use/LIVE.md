# Live mode: a voice-driven agent that keeps running

The plan set on 2026-12-17, after the 15-task suite reached 15/15 in about 5 minutes
(STREAMING.md). Speed tuning of the suite is paused; this is what gets built next, in
this order. Each step is usable on its own.

## What it becomes

```
.venv/bin/python -m cu live          # starts what is missing, then listens until Ctrl+C
```

One process holds one computer-use session on the Splash server for as long as it runs.
The screen streams into that session all the time. You speak; the words become a task;
the agent acts and says in a sentence what it is doing. Speaking again interrupts it.
When a task ends it goes back to listening.

```
microphone -> VAD -> Qwen3-ASR (splash-omni) -> instant grammar -> task queue
                                                     |  "stop", "wait", "undo"
screen -> Streamer -> resident session (Qwen4, Splash) -> command lines -> guard -> Mac
                              |  stuck                        |  milestones
                              v                               v
                      Kimi (Inco), optional          Qwen3-TTS (splash-omni) -> speaker
```

## Steps

| # | Step | What it gives | State |
|---|---|---|---|
| A | `cu live`, typed commands: one resident session, task after task, a new command interrupts the running one | continuous operation (roadmap 5); the base for voice | done: three tasks in a row at 4-5 s each, follow-ups understood, first line 0.1 s into a task |
| B | Streaming input: the screen keeps going into the session while idle; a turn starts deciding while the screen settles and is redone if the screen changed | roadmap 1 | idle streaming done (with A); deciding while the screen settles was sized at under 4% of a run and not built (last section) |
| C | Voice in: microphone, energy VAD, Qwen3-ASR 0.6B on splash-omni, speculative transcription while you still speak, an instant grammar for stop / wait / go on | roadmap 3 | built, tested on synthetic speech (three of three utterances, transcript ready when the silence ends); not yet on a real microphone |
| D | Voice out: Qwen3-TTS 0.6B on splash-omni, streamed; one short sentence at a task's start, at a refusal or a change of plan, and at its end | roadmap 4 | built: `say` lines, the task's answer, "I'm stuck"; first audio 45 ms; not yet heard on the speakers |
| E | Expert: on by default with a key, `--no-expert` off; it sees the screen now and the screens the last two turns began from, each masked by the windows of its own moment; it is asked on a thread | roadmap 2 | built: a consult with three frames answers in 3.5-5 s (one frame: 3.3 s; the time is Kimi's own reasoning, about 300 tokens). A stuck agent waits for it, at most 20 s, and a new command ends the wait; an agent that is only slow (half its turns gone) goes on and gets the advice when it arrives |
| F | All apps: `--all-apps` (off unless given) makes the allow-list a deny-list, with the rules below | roadmap 6 | built, checked offline (which apps pass, what the expert sees); not yet run on real apps: that is the user's test |

## What already exists, and what the steps really change

**Streaming input (roadmap 1).** The line agent already sends each turn's frame the
moment its last line has run, and the server reads it in while the screen settles; a
later change follows as a crop. Per turn the gap is about 0.45 s (settle 0.16 s, build
0.10 s, read-in about 0.15 s) of about 2.2 s. So step B can take perhaps 0.2 s a turn
from tasks in a row. Where streaming pays is live mode: with the session resident and
the idle screen already read in, a spoken task needs no session set-up and no first
frame (0.7 s today), so the first action can start about 0.3 s after the words are
known.

**Expert with images (roadmap 2).** Kimi already gets a screenshot with every consult,
masked to the windows of allowed apps, and `--no-expert` turns it off. What is missing:
it sees one frame, not the last few; a consult blocks the agent for about 6 s; and the
masking must be rethought for step F (see below).

**Voice (roadmap 3, 4).** `~/project/splash-omni` has the models on disk (Qwen3-ASR and
Qwen3-TTS, 0.6B and 1.7B) and OpenAI-compatible `/v1/audio/transcriptions` and
`/v1/audio/speech` endpoints. Memory: Qwen4-35B at Q4 takes about 22 GiB of this Mac's
48; the two 0.6B speech models add about 3.

## Decisions taken (say so if any should differ)

- **No browser page for the voice loop.** A page would sit on the screen the agent is
  operating. The microphone is read by the `cu live` process itself; the dashboard
  (`cu app`) shows the transcript, the task and each step, and can be on another display
  or a phone.
- **Interruption.** A new utterance stops the running task at the next line (lines are
  about 0.1 s each); "stop" and "wait" are matched without a model. Touching the mouse
  or keyboard no longer ends everything in live mode: it pauses the agent until you say
  "go on", since you will be at the Mac while you talk to it.
- **Spoken commentary is short and never blocks.** One sentence, written by the local
  model as a `say "..."` line or made from the event (a refusal, a consult, a finish);
  actions do not wait for the audio, and a newer sentence replaces one not yet spoken.
- **The agent's own voice must not be heard as a command.** The microphone is ignored
  while the agent speaks unless the input is much louder than the output (barge-in), or
  headphones are in use.

## Step F: all apps

Today the guard allows seven apps and refuses the rest. With every app open to it, these
stay, whatever the app:

- never types into a password field; never answers a system permission prompt;
- never deletes, sends, pays, signs in or out, or installs: buttons so labelled are refused
  (with every app also install, sign in, log in, transfer, confirm, authorize, approve,
  post, publish, share, accept); Return, cmd+Return and cmd+shift+D in mail and chat apps,
  a typed new line there, and cmd+Backspace outside Finder and the document apps are refused.
  Spoken confirmations ("Send it? Say yes.") could replace some refusals later;
- never touches terminals, code editors, Passwords, Keychain Access, password managers,
  System Settings, the App Store, Installer, Activity Monitor, Script Editor, Shortcuts
  (`guard.NEVER`); Edge stays InPrivate-only, through `--edge`;
- screenshots that leave the Mac (to Kimi) show only the frontmost app's windows, and
  none at all from mail, messages, notes, calendar, photos, contacts, chat apps or the
  user's own browsers (`guard.PRIVATE`), and their window titles are not named either;
  with `--no-expert` nothing leaves the Mac.

## Measured (2026-12-17, M5 Pro, beside Qwen4-35B)

| | |
|---|---|
| Qwen3-ASR 0.6B, a 4 s sentence | 25 ms; a 1.5 s "Stop." 17 ms |
| End of speech to transcript | the end-of-speech silence itself (0.55 s): the transcript is made at 0.24 s of silence and kept if nothing follows |
| Qwen3-TTS 0.6B, first audio | 16 ms at the server, 45 ms through the client; a 3 s sentence is whole in 0.5 s |
| A spoken task's first action after its transcript | 0.1 s (the idle screen is already in the session) |
| Memory | each speech server must be started with `--lanes 1 --max-memory 4G`: the default 8 lanes reserve 14 GiB and Metal runs out beside the language model |

One fault seen in Splash Omni: with the 4 GiB cap, a transcription that runs to its length
limit stops the engine ("length-finished DoneEvent has 183 tokens; expected the maximum
4096"); it restarts in 5 s, and `transcribe` retries. Qwen3-TTS given "draft dot txt to
final dot txt" spoke 13-20 s of nonsense; spoken text now names files as "draft text file"
(and a path by its last name), which takes 4.6 s.

## The voice (2026-12-18, after the first listen)

Heard: many breaths, a timbre that changed from sentence to sentence, too slow. Now:

- **One voice.** Every sentence continues one reference sentence, spoken once at start
  (`reference_speech_id`), with temperature 0.3, a fixed seed and the style "Calm,
  steady and even." The reference is checked for a normal length and made again with
  another seed if it runs away (one did: 34 s for a 5 s sentence). Pitch spread across six
  sentences 37 Hz before, about 12 Hz after; loudness spread 0.36 before, 0.06 after.
- **No breaths.** A gate fades out 20 ms frames well under the voice's level that are
  noisy and unpitched, and the silence before the first word is not played. Breath-like
  gaps in six sentences: 13 before, 0 after.
- **1.8x speed, pitch kept** (`--speech-speed`, the user's choice): WSOLA time
  compression on the stream. 2.4 words a second before, 4.3-5.5 after; first sound 0.1 s
  after the request.
- Tried and not taken: the 1.7B CustomVoice model (pitch spread 56-65 Hz, slower to make);
  a "speak quickly" style (raised Ryan's pitch to about 220 Hz).

## The voice loop (2026-12-18, after the first spoken sessions; SGLive's design)

What went wrong when the user talked to it: "Uh huh" became a task; a complaint about
the last task ("我还是这个任务啊") was answered as small talk; actions started while the
user was still speaking; VS Code, where it is started from, was in front and took every
key; Calculator's history sidebar held the keyboard focus. Now, as in SGLive:

- **Hold while the user speaks.** When the microphone hears speech, the next line waits
  (up to 30 s) until the words are known: a filler lets the task go on, a stop word stops
  it, anything else stops it and becomes the next request.
- **Fillers ignored**: uh huh, okay, 嗯, 好的, 啊哈哈 (what the recogniser makes of "uh huh").
- **The previous request goes with the new words**, with how it ended (or that these
  words just stopped it): a correction, a repeat or a complaint carries it on; a remark
  or a question about the agent gets one spoken line.
- **A lone "No," or "不对，"** waits 1.2 s for the rest of the sentence after the pause.
- Before a task, Finder comes forward if a denied app (VS Code, a terminal) is in front;
  Calculator's sidebar is hidden when it holds the focus; with --all-apps, Edge opens an
  InPrivate window.

`cu voicetest` checks all this without a microphone: spoken clips go into the microphone
code in real time and `cu live` acts on the desktop. Last run: a command answered in 5 s;
a sentence with a pause in it joined into one task; "uh huh" ignored while a task ran; "No,
put apples instead of milk" stopped the task before it typed and changed the list; every
transcript ready at the end of the speech. The 1.7B recogniser was no more accurate than
the 0.6B on ten English and Chinese commands and slower, so 0.6B stays.

## The voice loop, second pass (2026-12-18): from SGLive's and Open Skydive's code

The user's verdict on the first pass: too rigid (one misheard word and the request fails)
and seconds of waiting after speaking. Read: `sglang-omni/examples/sglive/gateway`
(`server.py`, `router.py`, `memory.py`) and `open-skydive/src/openskydive` (`audio/vad.py`,
`audio/voice.py`, `audio/utterance.py`, `brain/prompt.py`, `instant.py`).

| What they do | What changed here |
|---|---|
| SGLive: transcription and the first step start at 0.25 s of silence, committed at 0.6 s. Skydive: the planner starts on a partial transcript and the final one upgrades it | the task is opened at the first 0.2 s pause, its lines held until the words are final (0.45 s); if the sentence goes on it is dropped for the whole sentence |
| Skydive: energy VAD in dB over an adaptive floor, 500 ms hangover; push-to-talk by default | a block is voice only 12 dB over the room and above an eighth of the utterance's own loudness; one loud block in the closing silence does not reopen it; `--push-to-talk` (right Option) ends on release |
| SGLive: "names can be misheard and noise can turn into stray words"; Skydive: "User said (latest last): a \| b \| c" | the model gets the last five utterances with how each went, and a note to read odd words by their sound against the conversation and the screen |
| SGLive: fillers routed to ignore; stop words act on the partial | fillers and stops by their words, not exact phrases; "stop" in a partial transcript stops at once |

Measured (spoken clips, room noise with a loud click twice a second):

| | before | now |
|---|---|---|
| Final transcript after the true end of speech | 4.1 s, and three of five utterances never closed (each click reopened them) | 0.43-0.48 s |
| First action after the end of speech (Calculator request) | 1.2 s at best | 0.24 s |
| "I mean cat ladder" after "search Calculator" | searched "cat ladder" | read as "calculator" |
| "wireless year buds", "divide that by tree", "right hello world" | taken as said, or nothing | earbuds, by three, type hello world |
| "...a shopping list: milk, eggs and bread" said with pauses | n/a (0.55 s end) | five pieces stitched into one request (pieces begun within 1.5 s of the last) |

Also: Finder comes forward only when a key would go to a denied app (it cost every task a
frame); Edge's InPrivate window is raised if open, else opened without 9 s of fixed
waits; a soft tick when an utterance is taken; `voice.jsonl` in the run folder has each
utterance's timing. The 1.7B recogniser is no more accurate than the 0.6B here; Splash
Omni's transcription endpoint takes no context words, which is where hot-word biasing
would go.

## SGLive itself, against `cu live` (2026-12-18)

The user asked to copy SGLive if it does better. `sglive/` is its example at 50d5340 with
one change (the screenshot executor on its own endpoint) and `run_splash.sh`: Splash Omni
for speech to text, this branch's Splash for the router, and the local model or a hosted
one for the executor. The same spoken scenario (`cu voicetest`, same clips) was played into
both (`sglive/tests/splash_voice_ab.py`), both on the local Qwen4-35B:

| | SGLive as shipped | `cu live` |
|---|---|---|
| Room with a click twice a second | nothing acted: every utterance stayed partial (its VAD, a fixed level on 128 ms chunks, is reopened by each click); only "Stop" was heard | all requests done; final 0.45 s after the speech |
| Quiet room: first action after the speech | 0.47-0.81 s | 0.24 s |
| "Open Calculator and work out 37 x 49" | opened Calculator and stopped there (the router took it for "open an app") | 1,813 in 2.5 s |
| "Open TextEdit and type a shopping list ..." | opened TextEdit and stopped there | list typed |
| "No, put apples instead of milk" | one click, then the executor fell over on a literal "click X Y" | list corrected |

SGLive's router and executor are written for a larger model (Qwen3.8-27B, or Claude for the
screen); with the 35B-A3B they misroute. The hosted executor the user named,
`deepseek-v4.1-flash:xfast` on Inco, reads screenshots and answers a step in 1.1-1.4 s with
thinking off, but the workspace allows it 6 requests a minute (half the test calls were
refused), so it cannot drive a step loop until that limit is raised.

From the user's 04:30 session with `cu live`: the model wrote its commands with no line
breaks between them for 40 s (cause not found; a normal and a thinking turn both keep
them in a replay), each refused and written again. Such lines are now split.

## Push-to-talk, a hosted executor, apps opened at once (2026-12-18, evening)

The day's earlier changes (the `heard` line, ASR 1.7B with context, `--executor` with a
local brief) were reverted at the user's word: the result was unusable. What replaced them:

- **Push-to-talk is the default.** The right Option key (`--talk-key`) is held while
  speaking; the sentence is final 0.03 s after the key is let go (a quarter second of tail
  at most), nothing is stitched and nothing is started on a pause. `--open-mic` is the old
  hands-free mode.
- **DeepSeek Fast on Inco carries out the requests** (`--executor`, default
  `deepseek-v4.1-flash:fast`, thinking off; `--local` or no key: the local model). It gets
  the conversation and the same line grammar and guard, and screenshots in which only the
  front app's windows show; mail, messages, notes, photos and password apps never, nor the
  user's own (not InPrivate) Edge windows. With one of those apps in front the local model
  acts. No local brief in between: it put its own mistakes in ("open the brother app").
- **A request that begins by opening an app opens it with no model**
  (`desktop.spoken_open`, `find_app`): "Can open my edge", "Open text edit and type...",
  "打开计算器". In the 19:34 session "open my Edge" waited 6 s before its first line three
  times (SGLive's page was connected to the same local server then; `setup_parts` now
  records where such a wait goes) and the user's next words cancelled it each time. Now:
  Edge's InPrivate window in 0.2-1.0 s, Calculator 0.3-0.8 s; the rest of the sentence
  goes to the model with the app already in front.
- **Every app but the NEVER list is the default** (`--few-apps` for the short list).
- **Open microphone, three filters**: one sentence at the start gives the user's level at
  this microphone; an utterance under 30% of it is dropped untranscribed, and does not
  pause a running task; what passes and is plainly not a request gets `done "not for me"`
  from the model and is dropped without a word.

`cu voicetest` (key held in software): Calculator 1,813 in 5 s, the shopping list in 5 s,
"No, put apples instead of milk" redone in 5 s. `cu voicetest --open-mic`: the voice at
15% of the calibrated level never reached the recogniser; "I told him the meeting moved to
Friday" and "I think she is flying back on Tuesday" at full level were answered "not for
me" in about a second; "Open my Edge" and the Calculator request ran. Not covered: a real
microphone and a real hand on the key; a side remark that sounds like a request ("open
the window") will still be taken as one. DeepSeek at times answers the arithmetic itself
and leaves Calculator untouched.

## The harness on its own (2026-12-18, night): `cu harness`

`python -m cu harness` runs the agent's own task code against a scripted session that
answers at once, so the time is all the harness's. 5 runs each of five scripts (Calculator,
TextEdit, labelled buttons and a menu, app switching, scrolling a web page), 3 of web links:

- A frame: grab 58 ms (worst 175), resize + JPEG 4 ms, mask for the hosted model 30 ms,
  window list 25 ms; 50-140 KB at 907x589.
- From a turn's last line to the next screenshot ready: median 330 ms, p90 550 ms, worst
  580 ms (settling 180 ms, building the frame 120 ms).
- A line: press by label 44 ms, key 215 ms, open 260 ms, scroll 330 ms, type 360 ms (each
  includes waiting out the line before). Enter after a typed address waits 1.0 s.
- 28 of 28 scripts ran clean, no refusals.

Found and fixed by it and by the 20:28 session:
- The hosted model saw Edge's InPrivate window blank: the window server's name for it has
  no "(InPrivate)", so the mask took it for the user's own window. In that session DeepSeek
  wrote no click at all and reloaded the page for 25 s. Now told by the Accessibility title.
- click "View" (a closed menu-bar item) was not in the element table: 1.2 s of waiting,
  then a point asked of the local model (2 s). Now 0.23 s.
Still slow: a link on a web page by its label takes 0.8 s (the page's Accessibility tree is
large), and 1 of 9 was not found and went to the local model for a point (2 s).
Push-to-talk: the key is now read three ways, a voice with the key up prints a hint, and
`cu live --test-key` shows what is seen; why the user's key was not seen is not known.

## What was done and where things stand, for the model (2026-12-18, late)

The user's case: asked to close "the previous (stalled) page", the agent quit the browser
and opened the site in Safari. The hosted model kept nothing between requests (a new
conversation each time, with only the user's words and "done"), and saw no state beyond the
screenshot. Now, for every app alike:

- **The session so far** goes with each request: per request the user's words, every line
  run with its result, and how it ended (`Live._account`, the last six).
- **The state** goes with each screenshot (`desktop.app_state`): the front window's tabs by
  title with the current one marked (any app with a tab bar), how many windows the app has,
  and for the local model the other open apps.
- **No more than asked**: the prompt says to stay in the app, window and tab in use and
  that closing one thing is cmd+w on it; `key cmd+q` is refused unless the request says to
  quit. "The previous" is defined as the one before the current one.
- **The hosted model's own `done` stands.** The end check (the small local model, one
  screenshot, no history) called "close the previous page" unfinished, and the model, told
  so, closed a second tab and then one in another app.
- Prose longer than 240 characters is not taken for a spoken reply.

Scenario, typed, on the screen (Edge: Wikipedia, search, a new tab, "Close the previous
page."; Finder: Documents, a new tab with Downloads, "Close the previous tab."), end state
read back through Accessibility:

| executor | requests right | time for the 7 |
|---|---|---|
| kimi-k3.1-pro:fast, thinking off | 7/7, then 6/7 (wrote its reasoning as the reply once) | 71 s, 50 s |
| kimi-k3.1-pro:fast, thinking on (now the default) | 7/7 | 71 s |
| deepseek-v4.1-flash:fast, before the changes above | wrong on both "close the previous" | 63 s |
| deepseek-v4.1-flash:fast, after | end state right, but it closed both Edge tabs and reopened one; said the wrong tab's name; left Wikipedia for a search engine | 55 s |

Kimi Pro Fast is the default executor (`--executor deepseek-v4.1-flash:fast` for the other).
Not reproduced: Edge's address completion keeping text from being typed.

## What step B's second half can save (sized on v14b, 15/15 in 304 s)

Between turns that run spent 81 s: building the frame 16 s, settling 24 s, waiting for
the frame's read-in after the settle 26 s, a second frame 11 s. The read-in already runs
beside the settle, so deciding while the screen settles can save at most the 24 s of
settle (8% of the run), and less in practice: a decision redone after a late change
costs its own time. It is worth building after the voice loop has been tried, not before.

Looked at again per turn: the wait after a turn is the longer of the settle and the frame's
read-in, and on most of the 120 turns the read-in is the longer one, so an early decision
would overlap nothing. The turns where the read-in had finished before the settle ended
hold 13.5 s of settle in all, part of which the read-in covered already, and the first
line could still not run before the screen is known to be still. So the real gain is
under 4% of a run, for a decision that is at times made twice. Not built: what waits
between turns now is the read-in of the image, not the settle.
