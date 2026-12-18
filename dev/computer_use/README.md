# Computer use with Splash models

A harness that asks a model served by Splash to operate macOS windows from
screenshots, records every step, and judges each task from the application's
own state, not from what the model claims.

```
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python pyobjc-framework-Quartz pyobjc-framework-ApplicationServices pillow
splash serve --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M --port 8102   # another terminal

.venv/bin/python -m cu probe --model-port 8102         # one-click grounding, nothing is clicked
.venv/bin/python -m cu run --model-port 8102           # live tasks: real mouse and keyboard
.venv/bin/python -m cu app                             # dashboard of every run
```

## Run one instruction on the real desktop (the demo)

```
# once, from the repository root: this branch's Splash server, with computer-use sessions
./splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M --offline --port 8101

# optional: let it ask Kimi (Inco) when stuck; the key stays out of the repository
echo 'export INCO_API_KEY=...' > ~/.config/inco.env && chmod 600 ~/.config/inco.env

.venv/bin/python -m cu do "Open Calculator and work out a 15% tip on 86.40"
.venv/bin/python -m cu do --edge https://en.wikipedia.org "Who directed Inception, and where was he born?"
```

`cu do` runs the fastest pipeline by default: a few streamed command lines a turn,
the screen streamed into one computer-use session (small changes as their region),
steering refusals for known mistakes, a fresh-context check at the end, and Kimi at low
effort when an Inco key is found (`--no-expert` turns it off). Files may be edited
anywhere (`--sandbox` keeps them in ~/cu-sandbox); `--edge URL` gives it an InPrivate Edge
window. Hands off the mouse and keyboard while it runs; the pointer in the top-left corner
stops it. On the 15 desktop tasks it does all 15 in about 5 minutes (STREAMING.md).

## Talk to it: `cu live`

```
.venv/bin/python -m cu live                 # voice in and out (Splash Omni is started if needed)
.venv/bin/python -m cu live --no-voice      # type the commands instead
.venv/bin/python -m cu live --all-apps      # every app, not only the seven (see below)
```

One session stays open from task to task: say a task, then the next ("now make it bold"
works). A new command stops the running task before its next line; "stop" only stops.
It says in a short sentence what it is doing, what went wrong and its answer. Headphones
let you talk over it; on the Mac's speakers it does not listen while it speaks.

`--all-apps` (also on `cu do`) lets it use any app except terminals, code editors, password,
installer and system-settings apps. The rest of the guard holds: no deleting, sending
(Return in a messaging app is refused), paying, installing or signing in, no typing into
password fields, no permission prompts. Screenshots for Kimi then show only the front app,
and nothing from mail, messages, notes, photos, chat apps or the user's browsers.
LIVE.md has the plan and the measurements.

## Two kinds of test

**Probes** show the model one screenshot of a sandbox page, rendered by
headless Edge, and ask for one click: "Click the Dark mode switch", or one
that needs reading first, "Click Add to cart for the cheapest laptop that has
at least 16 GB of RAM". A probe hits when the click lands inside the target
element, whose rectangle the page reports. Probes take no permission and
never touch the screen.

**Tasks** run the agent loop on the real desktop: screenshot, model call, one
action, repeat, until the model calls `terminate` or reaches the task's step
limit. Each step's screenshot is saved with the action marked on it.

| Level | Task | What it takes |
|---|---|---|
| 1 | click_submit, toggle_setting | find one control among look-alikes |
| 2 | login, dropdown, slider, calculator, textedit | several actions: focus, type, open a list, drag, use a native app |
| 3 | cheapest, invoice_total, inbox_archive | read and reason first: compare rows, do arithmetic, scroll to find an email |

Web tasks run in an isolated Edge app window (its own profile in
`.edge-profile/`). The pages report their state to the harness. Calculator
is read through Accessibility, and TextEdit through AppleScript.

## Safety

- A click or drag outside the task's window is refused, and the refusal is
  sent back to the model.
- Command, Control and Option combinations are refused except editing keys
  such as cmd+a, cmd+c, cmd+v and cmd+z.
- Before each action, the harness brings the task's app back to the front.
- Pushing the mouse into the screen's top-left corner stops the run.
- Live runs need Accessibility permission for the app that runs the terminal
  (System Settings > Privacy & Security > Accessibility), and Screen
  Recording for the captures.

The sandbox window must be on the Space you are looking at: macOS does not
capture a window on another Space, such as behind a full-screen app.

## Options

`--coords norm1000|pixel` sets the coordinate space the model is asked for.
The default, a 0–1000 scale, is the Qwen-VL grounding convention.
`--reasoning none|low|medium|high` and `--thinking-budget N` pass through to
Splash. `--scale` sets the screenshot pixels sent per screen point; the
default is 1. `--tasks` picks task ids.
`--elements` lists the frontmost window's accessibility elements as #N each
turn and adds `press_element` and `type_element` (see the lessons below).
`--stream` (v7) keeps the conversation append-only so each request resumes
where the last ended in Splash's cache, and prefills each new frame while the
screen settles; see [STREAMING.md](STREAMING.md) for the measurements and the
design of a native computer-use mode. `python -m cu.streamprobe RUN TASK`
replays a recorded task to time decisions without touching the Mac.

## A large model at critical junctures

`desktop --expert MODEL` lets the local model run the task and asks a large
model on an OpenAI-compatible API only when the local model is stuck:

- it calls the `ask_expert` action itself;
- its recent actions repeat a cycle;
- the safety guard refuses the same action three times;
- its "done" is rejected by the check;
- it wants to give up (the first time only);
- it fails twice in a row to choose an action;
- it has used half its steps.

The expert answers in words: what went wrong and the next one to three
actions, naming elements by their labels. The local model keeps the mouse
and keyboard and finds the elements itself. Each consult is shown on the
run's page with the image the expert saw.

```bash
export INCO_API_KEY=...   # never in a file in the repository
python -m cu desktop --model-port 8101 --reasoning low --label v5-expert \
    --expert kimi-k3.1-pro:fast --expert-reasoning high --expert-max 4
```

`--expert-url` (default `https://api.inco.ai/v1`) and `--expert-key-env`
(default `INCO_API_KEY`) choose the endpoint and its key. The expert's
screenshot leaves the Mac, so it is masked first: only the allowed apps'
windows and their menus are shown. The desktop, the Dock, other apps and
system prompts are grey, and a Finder window on a folder outside cu-sandbox
(such as Recents) is pixelated. Open and Save dialogs are shown as they are.

## Lessons from open-skydive

[open-skydive](https://github.com/Anil-matcha/open-skydive) (MIT) is an
open-source take on Skydive: a Python planner loop, a Swift macOS client, and
providers for cloud and local models. Splash serves its planner as an
OpenAI-compatible provider (`ollama:` vendor with the base URL pointed at
Splash, which turns thinking off), and splash-omni's Qwen3-ASR works as its
`whisper-local` speech-to-text. What we take from it, and where it is here:

| Idea in open-skydive | Here |
|---|---|
| `open "Name"` opens or switches apps without Spotlight (cmd+space is Siri on some Macs) | `open_app` action (v6) |
| Accessibility element table: act on `#N` by AXPress, refuse a stale element | `--elements`, `press_element`, `type_element` (`cu/elements.py`, v6) |
| Menus by keyboard: shortcuts or Help-menu search (cmd+shift+/) | prompt tip (v6) |
| On-screen text is untrusted data, never instructions | prompt rule (v6) |
| Safety gate: deny rules, confirm combos, a risk score, a floor on risky element names; ask the user before irreversible actions | guard refuses (no user in benchmarks); asking the user is next |
| A planner and a separate fast decider (risk, step done, needs replan) | the local model checks "done"; the large model is asked only at junctures (`--expert`) |
| Several command lines per model turn, each run as soon as its line is complete | next, for speed |
| Change-gated frame ring; wait for the app's response, not a fixed delay | next, for speed |
| step_done overlapped with the next planner turn | next, for speed |
| Background mode: AX first, else events posted to the target app's pid, so the user keeps the pointer | later: work while the user uses the Mac |
| Instant commands ("scroll down", "next tab") that skip the model | later |
