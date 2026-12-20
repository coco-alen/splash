# Splash Skydive

A macOS app for speaking to your computer and having it act: a floating bar, live captions,
on-screen ink, global shortcuts. It is [MiniSkydive](https://github.com/MiG-NJU/MiniSkydive)'s
app (Apache-2.0, see LICENSE), with these changes:

- **Name and look**: Splash Skydive, in Inco's palette (cream, ink, coral).
- **Engine**: it starts `miniskydive.brain` from `dev/computer_use` (MiniSkydive's runtime on
  this branch's Splash server, Splash Omni and Inco models) instead of `skydive-agent`.
- **Spoken replies**: Settings > General > Voice, or the paintbrush drawer's "Speak Replies".
  Replies are still shown; they are also spoken through Splash Omni's TTS (port 8179), or the
  system voice when that is not running. Start talking and the reply stops.
- **Model presets** in the key drawer: Local Qwen4, Kimi Pro, DeepSeek.

The Swift module and type names are still MiniSkydive's, to keep the diff with upstream small.

## Build and run

    ./scripts/bundle.sh                 # builds build/Splash Skydive.app, registers the brain
    open "build/Splash Skydive.app"

Needs, in `dev/computer_use/.venv`: the engine's dependencies (`uv pip install -e
~/project/MiniSkydive` brings them, then `--no-deps silero-vad`; the engine's code itself is
`dev/computer_use/skydive_agent`, which shadows that install). Running: this branch's Splash
server on 8101 (the local model), Splash Omni on 8178 (speech in) and 8179 (speech out), and
an Inco key for Kimi (`~/.config/inco.env`, `$INCO_API_KEY`, or the app's key drawer).

On first launch macOS asks for Microphone, Accessibility and Screen Recording. The build is
signed ad hoc with a designated requirement that names the app by its identifier
(`scripts/bundle.sh`), so the grants are kept across rebuilds. If a switch in System Settings
is on and the app still reports the permission missing (an entry left by an older build),
run `tccutil reset All ai.inco.splash-skydive` and grant again. Keep only one copy of the
app on the Mac.

Logs: `~/Library/Logs/Splash-Skydive/brain.log`. Settings and the key:
`~/Library/Application Support/Splash-Skydive/`.

## The engine

`miniskydive/brain.py` starts it; the code is `skydive_agent/` (MiniSkydive's package, changed
in place). Two models share one conversation that only grows:

- **Local Qwen4** (this branch's Splash) acts: no thinking, one screenshot per step.
- **Kimi Pro Fast** (Inco) verifies every task that touched the screen and plans the ones the
  local model hands over (`escalate`) or gets wrong; it is sent the newest three screenshots.

What makes it quick and right, each measured on this Mac:

| Change | Effect |
|---|---|
| Coordinates normalized 0..1000, not pixels | the local model's clicks: 22/24 on Finder against 6/24; 15/24 on a web page against 1/24 |
| `click_text "label"` through Accessibility | lands exactly; the fast turn asks for it before `click X Y` |
| `select_tab N` / `close_tab N` and a `State:` line (front app, numbered tabs, windows) | "close the previous tab" in one step |
| Screenshots 1024 wide | 0.6 s to the first token against 0.9 s at 1280 |
| The screen is put into the model's cache when speech starts (`prime_frame`) | first token 0.2 s after the words arrive, against 0.75-1.1 s |
| The post-action screenshot is taken when the screen is still | no more repeating an action because the page had not loaded |
| `done "sentence"` is the reply | one model round and one verifier round fewer per task |
| Typing clears modifier keys | text typed after a shortcut no longer becomes shortcuts |

Measured on 2026-12-19 (typed requests; local Qwen4 acting, Kimi Pro Fast verifying):

| | Baseline (`splash-skydive-baseline-1`) | Now |
|---|---|---|
| Seven requests in Edge and Finder (open, search, new tab, "close the previous one") | 107 s, right | 46-125 s over eight runs (median about 80 s), the end state right in seven |
| The same through the app's own session | not run | 66 s, right |
| A request with one action (open an app, close a tab, scroll) | 6-8 s | acted on in 1.5 s, reply by 3 s, verified by 6 s |
| A question about the screen, spoken (screen primed) | - | first token 0.2 s, answer in 0.7 s |

The spread is the local model in Finder's dialogs: when it guesses shortcuts it needs the
planner two or three times. After five steps without `done` the planner takes over.

Added after the user's own sessions of 2026-12-19:

- **Understood before the sentence is over.** 0.1 s into a pause the words so far are
  transcribed and the local model works out its first step during the rest of the hangover
  (`speculate`); if nothing more is said, that step runs at once. Through the app: "关掉这个
  网页" acted on 0.3 s after the voice stopped, a question answered 0.4 s after.
- **Nothing is claimed before it is checked.** The reply of a task that touched the screen
  is held until the verifier agrees ("searched for X" had been announced over an empty box).
- **`type_in N "text"`** with the page's text fields numbered in the State line: a search
  is one step (the local model's click had landed on Google's logo, not its box).
- **Other talk does not cancel a task**: while one runs, speech is first judged (one word
  from the local model, 0.15 s) to be for the assistant or not.
- Qwen3-ASR 1.7B (4-bit, port 8182) in place of the 0.6B; scroll direction through the app;
  "the browser" is the default browser; a failed command ends its turn's chain.

Later the same day, through the app with spoken (synthesized) requests in Chinese: the seven
requests all end right; an action starts 0.2-1.6 s after the voice stops; the reply comes at
2.6-5 s for a request the system itself can confirm (an app or page opened, a search, a
scroll, "close this tab": no verifier), about 5 s where Kimi checks one action, and 9-19 s
for the two that need several steps in Finder. What got it there: `prime_frame` at the end
of each task, `speculate` at the first pause, `type_in`, the click's landing in its result,
the tab the user was on before named in the State line, cmd+w refused with several tabs
open, and `open_url` reusing a blank tab.

The last run of that day (same seven spoken requests, plus a question; no correction by the
verifier was needed): replies 3.3-3.8 s after the voice stopped for the four browser requests
(the system confirmed each: no Kimi), 6.8-10.2 s for the three in Finder (two or three label
clicks, then Kimi's check), about 40 s of working time in all against the baseline's 107 s.
Further guards from the user's and the tests' failures: keys are pressed from the brain;
Finder's folders go through the Go menu; one tab closed per request; a "done" with nothing
done is checked; nothing written after a screen-changing action in the same turn is run;
"open Google" without Chrome is the website.

Two causes of "it did nothing" found after that, both about where keys go: (1) MiniSkydive's
`open_app` also sent an AppleScript `activate`, for which macOS asks the user to let the app
control Finder, and the prompt took the keys; AppKit activates instead. (2) The bar's panel
keeps the keyboard after a launch or after a request typed into it, while the user's app is
"in front": keys and text are now posted to the user's app's process (`press_keys`,
`type_keys`), not as from the keyboard. With both, the first requests after a fresh start
work (Finder's cmd+t had been lost every time).

`menu "Menu" "Item"` is one command for a menu-bar item (`menu "Go" "Downloads"`): the two
clicks and the model turn between them were most of a Finder request's time. When the front
window is then titled with the item, the system has confirmed it and a two-part request
("open Finder, show Downloads") is answered without the verifier: about 4.7 s after the
request is recognized, from 7-8 s.

More that the system now confirms itself, so that a simple request is answered without the
verifier: a new tab (the count of tabs), a tab switch (the tab list), a tab closed by its
spoken number, an app opened while the request was still being spoken, and a page's top or
bottom (a very large scroll in a browser becomes cmd+up/cmd+down; pressed again once the
screen is still, nothing moves). A request of up to two parts skips the verifier only when
every one of its actions was confirmed this way; longer ones keep one check at the end.
Measured with synthesized speech through the app: open or switch app 1.2-1.9 s after the
request is recognized, tab switch 2.9 s, page top/bottom 3.6 s, Finder folder 4.7 s, new tab
plus folder 6-8 s, three-part requests 11-12 s.

Later additions to the same end. A menu command or a window shortcut (cmd+w, cmd+n) is
confirmed when the app's windows, its front window's title or its tabs change. After the one
confirmed action of a one-thing request, the reply is asked of the local model in text alone
(no new screenshot). A "done" with nothing done goes back to the local model once before the
verifier is asked. A menu or item not found is answered with the names the app really has.
An action under way when a two-half sentence restarts the request is finished and carried
into the restart (it used to be done twice). Synthesized speech through the app: open app
1.5-2.2 s, tab or page requests 2.2-3.6 s, close window 3.5 s, Finder folder 4.4 s, Back
4.9 s, new window 6.2 s.

Three finds from timing the first step and from harder requests. (1) The step worked out
while the user is still speaking was dropped on about half the requests: the screen the model
had seen and the screen at the end of the sentence came from two captures one pixel row
apart in size, and an unchanged screen "moved" 2.4%. Compared like with like, the first
action now starts about 0.55 s after the sentence. (2) Before every key and text the engine
waited 0.6 s for the keyboard to leave the bar, which it never did; keys are posted to the
app's process, so the wait is gone. (3) Calculator: characters typed as text were misread, a
pending sum survives one Escape, and the model clicked buttons one at a time. A sum is now one
`type "12*34="`: cleared until the display reads 0, typed as keys, and the display read back
onto the result (2.6 s for a spoken sum, from never finishing).

The State line written for every turn of the model took 0.33-0.41 s (the front app asked six
times, a leftover 0.12 s second look for tabs); it takes 0.07 s, and for a native app it now
names the app's menus as the app does, since the model now and then wrote them in the
language of the request. When the fast executor stops without its sentence for the user, the
verifier supplies it with its verdict. Three-part requests were the slow case (12-16 s). A three-part request with at
least three actions, every one confirmed by the system, now needs no verifier (12.7 s from
15.7 s for "open Wikipedia, search, scroll down twice": about 3 s an action remains, each
waiting for the screen to settle); two identical scrolls are no longer read as a loop; and a
verdict of the form `say "…" then done` is delivered at once (search-and-summarize 9 s).

From the user's own first session (2026-12-19), what synthesized tests had not shown, and
what was done about each. A scroll said done over a Safari page that had not moved: the app's own scroll went down in
Edge and up in Safari, so the wheel is now turned by the engine (in lines, the same way
everywhere), and a scroll counts only if what is on the screen has shifted (looked for strip
by strip, after it has come to rest: a popup under the pointer or a bounce at the page's end
is not a shift). At the top or the end the reply says so. One step took 21 s: MiniSkydive lets the history grow to 90% of
128K and halves it in mid-request; it is now kept near 10K and trimmed while idle. A site
opened in the default browser with another in front: it opens in the one in front. A search
for "how much is X" ended at "searched": a question is answered from the screen its search
leads to, and that answer is checked. Text for a site's search went into the address bar,
and "Allow" on a location prompt was clicked unasked: the bar is named in the State line,
and consent prompts are left to the user. The user's marker ink was not in the model's
screenshots: the drawing canvas is kept in them (a box drawn in draw mode round two lines of a page was in the model's screenshot, and "what did I circle?" was answered with those two lines, in 2.6 s). Mute and
volume were missing. Side talk drew two replies ("好的，收到。" to "I'm in."): a bare
acknowledgment is no reply, nor is a question in the middle of talk that is not for the
assistant; laughter and coughs never reach the model. A `noop` to plain words of command
("打开 Safari" with Safari in front) is asked about once more. Still by eye, and wrong once:
"the third icon in the sidebar".

Whose words are taken up (the same evening, with a second person and a cat in the room: the
assistant opened YouTube on "放一个…猫和老鼠", said in conversation, and answered a dozen
remarks about moving house). Laughter, coughs and fillers never reach a model. Plain
statements never do either: only words of command, with their verb at the start of a
sentence ("打开…", "帮我…", "把…关掉", "我们去…"), and one short question on its own. Once
three remarks in five minutes were not for the assistant, the room is in conversation
(remembered across a restart, in `runs/miniskydive/room.json`): then only commands are taken
up, no follow-ups, and the assistant does not break in with a question. Outside a conversation
whatever follows a taken-up request within twenty seconds belongs to it (one follow-up).
Push-to-talk always gets through. The cost: a wish stated as a statement ("我想看…") is not
acted on. On the same live conversation afterwards: about 190 remarks in a row set aside,
none put to a model.

The page's own elements (the user's suggestion, after "click this GitHub link" failed
twice in their second session). On every turn in a browser the model is given, with the
screenshot, what the browser itself knows of the page (its Accessibility tree, built from the
page's code): the links in view, each with the address it leads to, and the buttons, numbered
from the top; `click_el N` presses one. "The GitHub link" is then the link whose address is
github.com. Not the raw DOM: that would take a debugging port or JavaScript from Apple Events.
The list is kept to 30 short lines, since every line is read again on every turn (at 48 longer
ones the time to the first token doubled). And how a click is delivered: a mouse click on the
exact middle of a Google result's link did not open it in Edge (tried on purpose, with and
without moving the pointer there first); AXPress on the same element did. Elements found by
number, by name or under a `click X Y` on a web page are therefore pressed through
Accessibility, the mouse only where that is not taken, and a link that was followed is
confirmed by the window's title. Also from that session: talk in the room no longer pauses a
running task or holds its reply; the cache is re-read after a history trim (it never was,
"hosted" being true as soon as the slow model was Inco's), though a request that arrives
during that re-read (about ten seconds) still waits. Synthesized speech, web requests:
2.8-5.7 s each, "click the GitHub link" 4.6-5.5 s (about 44 s, with two failures, when the
user asked).

**Push-to-talk** (Settings > General > Microphone): hold the status box on the bar, or a key
(Right Option by default), and speak; nothing else the microphone picks up is heard.

**Voice.** A sentence said on request (Settings > General > Whose voice > Calibrate) sets the
user's level; an utterance under 30% of it is dropped before it is transcribed, and partial
transcripts of such a voice start nothing. The microphone then runs without automatic gain,
so that loudness means distance. Speech that asks for nothing gets no reply (`noop`). A
sentence continued within 1.6 s of a pause is joined to what came before.

**Tests without a microphone or keyboard**: `POST /v1/app/text {"text": ...}` sends a request
through the connected app's session; `POST /v1/app/audio` plays 24 kHz PCM into it as speech
(`?gain=0.15` for a voice across the room).

## Baseline

The version the user tested and accepted on 2026-12-19 is tagged `splash-skydive-baseline-1`
(app, `miniskydive/brain.py` and `cu` together), with MiniSkydive's package at its commit
`3c16619`. To go back to it:

    git checkout splash-skydive-baseline-1 -- dev/computer_use/splash-skydive dev/computer_use/miniskydive dev/computer_use/cu
    git -C ~/project/MiniSkydive checkout 3c16619
    ./dev/computer_use/splash-skydive/scripts/bundle.sh

No copy of the built app is kept: a second app with the same name and identifier made
macOS attach the user's permission grants to the wrong one. Rebuild from the tag instead.
