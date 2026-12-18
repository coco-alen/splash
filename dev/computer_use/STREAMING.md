# A computer-use mode for Splash: streaming the desktop into one session

Skydive does not loop through "screenshot, think, act, screenshot". It streams the
desktop to the model continuously, so the model already holds the screen when it
has to act, and it hears the user as audio tokens in the same stream. This note
designs that loop for Splash with open models: the desktop streamed into one
long-lived session the engine keeps resident, speech arriving as text from
splash-omni, and short decisions taken from the session's tail.

## What we measured

Qwen4-35B-A3B on Splash 1.8.2, 1512x982 screenshots (1,457 image tokens each),
a recorded 12-step task replayed with `python -m cu.streamprobe`; nothing is
clicked. Decision latency per step, excluding the first:

| How the conversation is sent | Decision (median) | Prompt / cached tokens (median) |
|---|---|---|
| As the harness did: old screenshots replaced by text | 3.21 s | 6,718 / 1,568 |
| Append-only | 1.17 s | 11,809 / 10,176 |
| Append-only, each frame prefilled as it arrives | 0.49 s | 11,810 / 11,792 |

The frame's own prefill takes 0.79 s, which can hide behind the action and the
wait for the screen to settle. A step's output is short (about 85 tokens), so
nearly all of today's 3–5 s per step is prefill that a resident session avoids.

Why the harness lost its cache: replacing an old screenshot edits an earlier
message, so the prompt diverges from the cached one there. Qwen4 is a hybrid
model, and its recurrent state exists only where the engine saved one (the
prompt's replay point, request ends, junctions at least 2,048 tokens past the
resume point), so reuse fell back to an early state (`kv_without_state` in 95 of
121 steps).

## The client-side version, running now (v7, `--stream`)

`cu desktop --stream` keeps the conversation append-only. After each action the
agent captures a frame 0.3 s later and sends it at once as a one-token request
(the prefill), while it waits for the screen to settle. If the settled screen
differs, it follows as a second frame, as a stream would show it. When the
prompt passes 90k tokens, old screenshots are dropped once (one cache miss),
and the session grows again.

Live, on the 15 desktop tasks (Qwen4-35B-A3B; each row is one run, so small
differences are noise):

| Version | Done | Steps | Decision (median) | Wall time | Per step |
|---|---|---|---|---|---|
| v5/v6, Qwen4 only | 15/15 | 262 | 3.50 s | 34.2 min | 7.8 s |
| v6, accessibility elements | 15/15 | 162 | 4.45 s | 25.3 min | 9.4 s |
| v7, + streaming | 14/15 | 207 | 2.46 s | 34.7 min | 10.1 s |
| v7b, + ScreenCaptureKit capture, mean-difference settle | 15/15 | 167 | 0.61 s | 14.5 min | 5.2 s |

v7 alone did not pay off: the `screencapture` tool took 0.4 s a frame and its
stillness test (largest pixel difference) took 2.4 s to settle on a still
screen and often saw a change that was not there, which sent a second frame
the decision had to prefill. Capturing through ScreenCaptureKit (53 ms, ported
from open-skydive) and judging stillness on the mean difference of small
thumbnails (0.5 s) let the prefill hide behind the settle as intended. About
4.6 s of each step is now outside the model: the action, the settle, the guard
and the record; that is the next thing to cut.

## Sessions in the server (done)

`/v1/computer/sessions` (server/dialects/computer.py) keeps the conversation
in the server: the client appends each frame once, the server prefills it at
background priority (a one-token request), and a decision at foreground
priority waits for the session's prefills and generates from its end. An
append can cancel a decision in flight. `cu desktop --session` uses it.

| | v7b (Chat, append-only) | v8 (session) |
|---|---|---|
| Done | 15/15 | 14/15 (the same Finder copy-instead-of-move slip v7b avoided) |
| Decision, median / mean | 0.61 s / 0.92 s | 0.61 s / 1.04 s |
| States restored from the SSD | 12 of 167 (each ~1.6 s) | 0 of 201 |
| Wall time per step | 5.2 s | 5.4 s |
| Frame prefill (replay, 12 frames) | 1.46 s | 0.78 s |

The session sends each screenshot once instead of with every request, which
halves the time to read a frame in, and its states stayed in memory, so
pinning a session's chain in the cache (point 2 below) is not needed yet.
A native prefill-only job (point 1) would save one decoded token per frame.
The time left is in the client: each step spends about 1 s in the model and
4 s in acting, settling, the guard and recording.

## A continuous stream and plans made ahead (v9)

`cu do` (and `cu desktop --plan`) now stream the screen all the time: a thread
grabs it every 150 ms and sends each frame that changed and then held still for
250 ms into the session, read in at background priority while actions run. And
the model plans the whole task in one call, naming elements by their labels; an
executor runs the steps, finds labels through accessibility (asking the model
where a label is on the newest frame when it is missing), checks each step's
expected words, and calls the model again only when a step breaks, at a look
step, or to confirm the end, which a fresh-context checker also checks. After two
broken plans or rejected checks the task goes on step by step.

Short instructions on the real desktop got about twice as fast:

| Instruction | Step by step | Planned ahead |
|---|---|---|
| A 15% tip in Calculator | 16 s, 4 model calls | 7 s, 2 calls (1.2 s) |
| The Inception director's birthplace on Wikipedia (Edge) | 27-34 s, 8-10 calls | 17 s, 4 calls (3.0 s) |

The 15 desktop tasks, multi-step file work through Save and Open dialogs, did not:

| Run | Done | Model calls | Wall time |
|---|---|---|---|
| Step by step (v8) | 14/15 | 201 | 18.1 min |
| Planned, first version | 5/15 | - | - |
| + settle after each step, fresh-context check at the end | 10/15 | 136 | 13.5 min |
| + hand over after two broken plans | 8/15 | 170 | 15.5 min |
| + the document's saved path in each frame and in the check | 13/15 | 184 | 17.0 min |

Qwen4's blind plans break at dialogs (a name typed before the field is ready, a
file saved in the wrong folder, copied instead of moved), and in the last run 11
of the 15 tasks were handed over to the step-by-step agent. Planning ahead pays
for tasks the plan can see through; for the rest the next step is a middle way:
plan a few steps, and have the model glance at the (already streamed) frame after
each step that changes the screen a lot, a short yes-or-replan answer.

## A few streamed command lines at a time (v10, the default of `cu do`)

From open-skydive's planner loop: the model writes short command lines
(`open "App"`, `press "label"`, `click X Y`, `type "text"`, `key cmd+s`,
`expect`, `look`, `help`, `done`) with thinking off; the decision streams
(`/v1/computer/decide` with `stream: true`) and each line runs the moment it is
complete; it writes only the lines it is sure of before it must see the screen,
and its reply, what ran and the new screenshot go into the session at once, read
in while the last action settles. When it stalls it climbs a ladder: a repeated
or failed turn is followed by one turn with thinking on (low effort), then Kimi
is consulted (after a failed thinking turn, three broken turns, two rejected
ends, or half the turn budget). Typing a file name into a one-line field selects
the field first (no more "total.txt.txt"), the final check runs at low effort,
and frames go in at 3/4 of the screen's points (~820 image tokens).

| Run (15 desktop tasks, Qwen4 local, Kimi when stuck) | Done | Kimi consults | Wall time | Median task |
|---|---|---|---|---|
| Step by step (v8) | 14/15 | - | 18.1 min | 52 s |
| Lines, no loop handling | 8/15 | - | 18.1 min | 64 s |
| + the escalation ladder | 13/15 | 4 | 19.3 min | 68 s |
| + low-effort check, 3/4 frames | 11/15 | 4 | 13.8 min | 58 s |
| + file-name fields selected, Kimi at half the turns | 13/15 | 4 | 14.6 min | 29 s |

That last row's Kimi count was a bug: the line agent never reset the expert's
consult budget, so the first task that needed help spent the whole run's four.

## What SGLive does, and what we took (v11)

SGLive (sglang-omni `examples/sglive`, PR 5338, closed 2026-12-17) is a voice
computer-use agent built as a cascade of OpenAI-compatible endpoints: energy VAD,
Qwen3-ASR, an "instant grammar" for stop, dictation and opening apps, one text-only
routing call, then a screenshot executor that writes a few action lines per call,
each run as it is written (the same idea as v10, from Freefall). Its numbers are on
an H200 or 4090s: an executor step is about 0.23 s, end of speech to first action
0.74-1.06 s after speculative ASR.

It does **not** stream video into a model session. Every step is a stateless request
with one fresh screenshot and a short text history (8 turns); its GAPS.md lists the
missing pieces we built into Splash: no KV eviction for a long action loop, no way to
inject into a running session, no prefix-cache hit on image prompts. On an H200 the
image prefill is about 0.1 s and the step is bound by decoding; on this Mac a frame
is about 0.7 s to read in, so the session and the frame overlap still pay here.

What we took:

| From SGLive | Here |
|---|---|
| "NO EFFECT: the screen did not change" from a screen difference | a turn that changed nothing goes in as a sentence, not a frame (no image to read in) |
| `wait` polls until the screen is still | `wait N` ends when the screen holds still, at most N s |
| a failed action comes back with the real options (a select's option list) and the model corrects itself without thinking | a missing label comes back with the window's closest labels; one broken line gets a fast turn, a second one a thinking turn |
| lines stop when the foreground window changes | lines stop when another app comes to the front (other than by `open`) |
| a reply with no command line is handled, not looped on | it is asked again at once, without using a turn |

Not taken: the instant grammar and speculative ASR (they belong to the voice path,
next), the pre-execution confirmation of send / submit / delete / pay (the guard here
refuses those outright).

Other fixes in the same runs: a reply cut at a chat-template marker (Qwen4 at times ends
a line with `<tool_call>`, and one left in the session was copied for 25 turns);
`cmd+click` / `shift+click` (Qwen4 and Kimi both reached for a modifier click to select
several files, and there was none); Finder's "Use .txt" button refused (twice a rich-text
or OpenDocument file renamed to .txt passed both the check and Kimi); a missing label
located without thinking and without waiting on a still screen (3.6 s to about 1 s);
loops matched exactly over six turns.

| Run (same 15 tasks) | Done | Turns | Thinking turns | Kimi | Wall time | Median task |
|---|---|---|---|---|---|---|
| v10d | 13/15 | 188 | 28 | 4 (33 s) | 14.6 min | 29 s |
| v11c (frames skipped, wait, labels, per-task Kimi, wide loops) | 13/15 | 212 | 43 | 16 (125 s) | 15.5 min | 63 s |
| v11d (+ modifier clicks, "Use .ext" refused, fast locate, exact loops) | 13/15 | 166 | 23 | 6 (53 s) | 10.2 min | 35 s |
| v11e (+ a reply with no command asked again at once) | 12/15 | 150 | 19 | 8 (85 s) | 9.5 min | 25 s |

v11e lost preview_rotate to a crash (the grounding call, without thinking, gave its
coordinate as a string; fixed after the run) and finder_backup to a move instead of a
copy, the mirror of finder_sort_pngs' copy instead of a move, which v11d had passed and
v11e failed: copy versus move in Finder is the one mistake that recurs.

Per turn, v11d spends 3.7 s against 4.6 s in v10d. Time executing lines fell from
309 s to 126 s, mostly the locate fix. The gap between turns (settle plus the frame's
read-in) is about 1.0 s at the median; 20 turns of 166 sent no frame at all. What is
left is mostly turns the model wanders through: run to run, one task can take 5 turns
or 13.

## Smaller frames, no end check (v12)

Measured on the server, one frame's read-in at each scale of the screen's points:
1.0, 1.40 s (about 1,450 image tokens); 0.75, 0.71 s; 0.6, 0.44 s (about 530); 0.5,
0.34 s. Kimi's advice took about 6 s at low effort against 13-20 s at high, with the same
diagnosis. Frames now go in at 0.6 and Kimi answers at low effort; a `read "what"` line
ends a turn with the screen at full detail when figures must be read (at 0.6 budget_sum
read 1850.00 as 850). The fresh-context end check went: in 43 checks over three runs it
rejected 3 dones, one wrongly and one on a task that failed anyway, and in v12a its
wrong rejection of a finished textedit_bold cost seven turns. A done written after the
turn's own actions is sent back once to look first (SGLive); one written on a seen
screen ends the task. Steps are recorded on a thread of their own (~30 ms each).

| Run (same 15 tasks) | Done | Turns | Kimi | Wall time | Median task | Gap between turns (median) |
|---|---|---|---|---|---|---|
| v11e (0.75 frames, end check) | 12/15 | 150 | 8 (85 s) | 9.5 min | 25 s | 1.03 s |
| v12a (0.6 frames, Kimi low) | 14/15 | 158 | 10 (60 s) | 9.6 min | 24 s | 0.76 s |
| v12b (+ no end check, read) | 14/15 | 194 | 16 (103 s) | 10.3 min | 39 s | 0.77 s |

The gap is now a settle of 0.26 s and a wait of 0.24 s for the frame's read-in to
finish (medians). The number of turns decides the time: 60% of turns run a single
action, and one task can take 4 turns in one run and 22 in the next.

| Run | Change | Done | Wall time |
|---|---|---|---|
| v12c | asked for fewer one-line turns | 12/15 | 10.7 min |
| v12d | nudge dropped; wait free on a still screen; typing at 8 ms a key | 10/15 | 8.4 min |
| v12e | end check back (0.75 frame); no settle between in-place keystrokes | 12/15 | 12.7 min |
| v12f | right-click menus found; a .txt name refused in a rich-text Save dialog | 12/15 | 9.9 min |
| v12g | bold by cmd+b; Finder's copy and move stated side by side | 14/15 | 9.5 min (median task 21 s) |
| v12h | frames as JPEG (encode ~10 ms, not ~36); click-label parsing | 15/15 | 7.1 min (median task 19 s, 2.87 s a turn, gap 0.71 s) |
| v12i | thinking capped at 384 tokens, the check at 256 | 14/15 | 10.2 min (three wrong check rejections, 25 turns lost) |
| v12j | X Y void on a window layout change, not a highlight; the check scoped to the task's document | 14/15 | 10.3 min |
| v12k | the check also gets the front window cropped in full detail; Find and Replace fields by label | 13/15 | 8.3 min (2.78 s a turn) |
| v12l | the check judges outcomes, not methods; open "path" to reach a folder | 11/15 | 7.3 min (two misread figures off 0.6 frames) |
| v12m | consecutive file clicks in Finder join the selection; a read before typing figures from the screen | 13/15 | 8.3 min (2.58 s a turn) |
| v13a | a small change goes in as its region (~150 image tokens, 0.16 s), a whole frame every fifth time | 13/15 | 7.0 min (2.32 s a turn; gap 0.65 s, read-in wait 0.07 s) |
| v13b | 30 turns a task; cmd+b/i/u right after typing refused in TextEdit | 13/15 | 8.7 min (2.43 s a turn; Kimi gave a wrong sum, which the agent saved) |
| v13c | settle 0.12 s then 0.15 s still (median 0.20 s, from 0.31); Kimi gives no figures | 12/15 | 8.5 min (2.37 s a turn, gap 0.63 s) |
| v13d | tab refused in TextEdit's Find bar | 14/15 | 6.0 min (median task 16 s, 152 turns, 2.39 s a turn) |
| v13e | steering refusals end the turn without a thinking turn; a read before typing in largest/total/count tasks | 14/15 | 6.8 min (2.37 s a turn) |
| v13f | of elements with the same label, the text field is clicked (TextEdit's Replace field) | 15/15 | 5.9 min (median task 18 s, 2.19 s a turn) |
| v13g | a loop by shape needs three turns of it (thinking turns 14, from 23-31) | 15/15 | 5.2 min (144 turns, 2.17 s a turn) |
| v13h | a settle counts stillness from the last change | 12/15 | 7.0 min (2.19 s a turn; the Mac locked itself during the last task) |
| v13i | a frame's window list reused while the windows are the same; paste and format checks across turns | 13/15 | 7.5 min (2.29 s a turn; gap 0.61 s) |
| v13j | frames captured at the screen's points; a read counts for the file in front; tagging by the right-click menu | 14/15 | 7.8 min (2.56 s a turn) |
| v13k | a double-click settles like an open | 15/15 | 5.7 min (median task 16 s, 2.23 s a turn) |
| v13l | no background grabs while the stream is paused | 15/15 | 7.6 min (2.55 s a turn; one 109 s finder_sort_pngs) |
| v13m | a frame's text worked out beside its grab; the front title without a run-loop spin | 15/15 | 4.5 min (median task 15 s, 127 turns, 2.10 s a turn; frame build 0.10 s) |
| v13n | crops up to 45% of the screen (110 of 189 frames), a whole frame every seventh | 15/15 | 6.0 min (175 turns, 2.07 s a turn; gap 0.48 s) |
| v13o | a second frame goes in as its region too | 13/15 | 6.4 min (median task 14 s; gap 0.48 s) |
| v13p | enter refused in Finder with nothing selected (a pasted file is not selected) | 12/15 | 6.3 min (gap 0.43 s) |
| v13q | cmd+f in TextEdit opens Find and Replace; a Save dialog's folder held to the task's | 14/15 | 6.7 min (2.20 s a turn, gap 0.47 s) |
| v13r | two unnamed types in a row refused in the Find bar | 14/15 | 6.6 min (gap 0.48 s) |
| v13s | the cursor left out of the layout that voids X Y; no check rejection on half-seen text | 14/15 | 5.4 min (median task 16 s) |
| v13t | turns ended by a steering refusal do not count against the task (up to 5) | 15/15 | 4.8 min (median task 14 s, 2.07 s a turn) |
| v13u | a paste into the Finder folder the files were copied from refused | 14/15 | 5.4 min (a read of Calculator let misread figures through) |
| v13v | a read counts only of a document or a Finder folder (too strict: replaced) | 12/15 | 8.2 min (gap 0.445 s) |
| v13w | a read counts for typing into another app; the end check gets the task's folders listed | 15/15 | 7.0 min |
| v13x | the check's folder listing with sizes | 13/15 | 7.7 min (curly quotes missed a menu item; the read check refused 3 times) |
| v13y | labels matched without quote marks; a right-click prefers a list item; every app read remembered | 15/15 | 4.8 min (median task 15 s, 165 turns, 1.73 s a turn) |
| v13z | (the same code again) | 15/15 | 5.7 min (2.12 s a turn) |
| v14a | the end check's whole screen at 0.6 (its front-window crop has the detail): 19 s of checks, from ~35 | 14/15 | 7.4 min (median task 13 s) |
| v14b | a typed path needs no read | 15/15 | 5.1 min (median task 13 s) |
| v14c | typing in Finder with no name field open refused | 14/15 | 5.4 min (median task 15 s) |
| v14d | Calculator's Delete allowed; read checks only for tasks that name a file | 13/15 | 7.1 min (median task 20 s): textedit_replace typed both words into Find with enter between; budget_sum typed 1858 for 1850 after a read |
| v14e | the Find bar guard past enter; open takes a file path; Calculator figures checked against the document | 5/5, then stopped (the plan changed: LIVE.md) | finder_rename 10 turns (a file clicked twice opened it), finder_sort_pngs 29 (cmd+down opened the PNGs); both fixed after |
| v15a | after the live-mode refactor (open/task), the later Finder guards, and consults with three frames on a thread | 15/15 | 5.9 min (median task 13 s); four tasks took 50-70 s and 30 turns each (textedit_replace, calc_to_file, largest_csv, budget_sum), 8 consults in all |
| v15b | reads carry exact text (a Finder folder's sizes from disk, a document's text); the end check gets the document's text; figures Calculator or a document holds exactly pass the read check | 15/15 | 4.3 min (median task 13 s), the fastest full run so far; 2 consults (8 in v15a); largest_csv 70 s to 16 s, calc_to_file 50 to 24, budget_sum 60 to 38 |
| v15c | a type line keeps its line breaks until the closing quote | 14/15 | 5.9 min (median task 19 s): textedit_bold made both lines bold (the model's own key order); budget_sum 88 s reading Numbers' table five times (no text area: nothing exact went with the read); the same code ran 4.3 min in v15b, so runs vary by 1.5 min |
| v15d | a read in Numbers or Preview gets the document's figures | 15/15 | 4.8 min (median task 13 s), 3 consults; budget_sum still 73 s and largest_csv 45 s, both sent to read what they had typed right |
| v15e | a source's exact contents go in with the frame that first shows it, as a read | 14/15 | 7.6 min, 9 consults: largest_csv 14 s (45 in v15d), calc_to_file 19 s; budget_sum failed (CSV opened in TextEdit, its right total refused four times by the read check), finder_sort_pngs 78 s and finder_backup 32 steps (the model's own Finder confusion) |
| v15f | figures an app holds exactly satisfy the read checks (Calculator's input too) | 15/15 | 5.0 min (median task 14 s), 2 consults; budget_sum 55 s with no read refusal (it waited on Numbers' CSV import), finder_backup 74 s |
| v15g | a loop runs the end check (at most twice a task) | 14/15 | 4.2 min (median task 14 s), 2 consults; the loop check ended preview_export_jpeg (12 s) and textedit_bold, which it wrongly judged complete (bold read off the screenshot) |
| v15h | document text marks bold and italic (from the fonts, through Accessibility) | 14/15 | 5.2 min, textedit_bold right; budget_sum failed at 99 s: Numbers had 74 restored "budget N" windows from earlier runs (force-quit leaves imports to be restored), and it gives Accessibility no cells, so no figures went with its reads |
| v15i | task apps' windows closed before the quit; named text files read from disk as exact sources | 15/15 | 5.6 min (median task 18 s), 1 consult; budget_sum 45 s with no refusal; textedit_plain 40 s and calc_to_file 31 s lost turns in TextEdit's Save dialog |
| v15j | opening TextEdit with no document gives a blank one (not the Open panel) | 15/15 | 4.2 min (median task 14 s), 4 consults: ties the fastest run and is the fastest at 15/15; textedit_plain 17 s (40 in v15i) |
| v15k | the blank TextEdit document actually made (cmd+n outside the strict key list) | 15/15 | **3.6 min (median task 10 s)**, 2 consults: the fastest run; textedit_plain 8 s, calc_to_file 16 s, textedit_bold 10 s; largest_csv 53 s the slowest |
| v15l | a file name other than the task's refused in a Save dialog | 15/15 | 4.0 min (median task 14 s), 1 consult; largest_csv 14 s, calc_to_file 14 s; budget_sum 41 s, textedit_plain 26 s the slowest |
| v15m | the harness makes a rich-text .txt save plain itself | 14/15 | 9.4 min: textedit_plain failed at 352 s (a full path typed into the Save name field opened Go to Folder; the file was saved as Use.txt, then every line took 3-5 s); the other 14 took 3.6 min (median 11 s) |
| v15n | a full path typed as a Save dialog's name is refused with the Go to Folder lines | 15/15 | 5.2 min (median task 14 s), 4 consults; textedit_plain 8 s; budget_sum 77 s: press "AC" pressed Subtract ("ac" is in "subtract") every time |
| v15o | short labels match whole words or initials (AC = All Clear) | 15/15 | 4.1 min (median task 10 s), 1 consult; budget_sum 46 s, calc_to_file 70 s the slowest |
| v15p | a folder path typed in a Save dialog without Go to Folder is refused | 15/15 | **3.5 min (median task 10 s)**, 2 consults: the fastest run; every task but budget_sum (65 s) under 15 s |
| v15q | a CSV opened by path goes to TextEdit (exact text, no Numbers import) unless the task names Numbers | 15/15 | **3.1 min (median task 13 s), 0 consults**: the fastest run; budget_sum 17 s (65 in v15p); every task under 20 s |
| v15r | after two one-line turns, ask for all sure lines in one reply | 15/15 | 5.7 min (median 12 s), 5 consults: finder_tag_red 74 s (the placeholder "click X Y" written as is, eight times, onto a Calendar window behind Finder), finder_backup 100 s (20 turns trying to remove a stray "notes 2.txt" it may not delete) |
| v15s | the X Y placeholder refused; a stray file it may not delete does not count | 14/15 | 5.0 min (median 13 s), 1 consult: finder_tag_red 9 s and finder_backup back to normal; textedit_bold failed (cmd+b at one turn's end and the next's start: both lines bold). Found after: since v15h the document text read back as a literal "{text}" (an f-string broken by the bold change), so v15h-v15s ran without it |

What v13 changed, and why it was faster:

- **Region crops.** With frames at 0.6 the read-in (0.41 s) was the gap's critical path,
  the settle (~0.3 s) running beside it. A change inside a quarter of the screen now goes
  in as that region (~150 image tokens, 0.16 s), its place given on the whole screen's
  0-1000 grid, with a whole frame every fifth time; about 40% of frames were crops. The
  wait for the read-in after the settle fell from ~0.22 s to ~0.07 s.
- **A shorter settle**, counted from the screen's last change (the stream stamps it)
  rather than from when the wait began: 0.31 s to 0.16 s.
- **Steering refusals.** The mistakes that recurred run after run are refused at the
  line with the way to do it, and such a refusal ends the turn without a thinking turn:
  Finder's paste against the task's word (move: cmd+alt+v; copy: cmd+v), a paste right
  after clicking a folder, figures typed off the screen before a read (and anything typed
  in a largest/total/count task), a .txt name in TextEdit's rich-text Save dialog, tab in
  TextEdit's Find bar, a format key right after typing, escape in Finder's tag editor.
  Consecutive file clicks in one turn in Finder join the selection; of elements with the
  same label the text field is clicked.
- **Fewer thinking turns**: a loop by shape needs three turns of it (two flagged menus,
  click "File" then click "Save"), and Kimi gives no figures of its own (it once
  "corrected" a right sum to a wrong one, which the agent saved).

The time per turn went from 2.6-3.2 s (v12) to 2.2-2.4 s; two runs in a row did all 15
tasks (5.9 and 5.2 min, against 14.6 min for v10d at the start of the day).

Asking for more lines a turn did what it asked (turns of four or more actions went from
18 to 49) and cost accuracy: blind runs through Finder's paste and rename dialogs failed
and repeated. Without the end check two wrong dones ended tasks (a bold on the wrong line,
"colour" replaced with nothing), so it is back, reading a 0.75 frame. The rest of v12's
fixes came from reading failures: a right-click menu was invisible to the element table
(no window has focus while it tracks; it hangs off the clicked list view), so `click
"Red"` hit the sidebar's Red tag 25 turns running; the Go to Folder sheet had not taken
focus when a path was typed, so the guard refused it; clicking TextEdit's bold checkbox
takes the typing focus. With the model choosing a different path each run, single runs
of 15 tasks move by two or three tasks and a minute or two without any change; the
time per turn is what the harness controls, and it is now about 3 s including the
model's own time, against 4.6 s in v10.

## The native mode

A session API on the server, backed by a resident chain in the engine.

```
POST /v1/computer/sessions                {model, system, tools}       -> {session}
POST /v1/computer/sessions/{id}/frames    {image, text?}               -> {tokens, prefill_ms}
POST /v1/computer/sessions/{id}/events    {role, text}                 (speech, tool results)
POST /v1/computer/sessions/{id}/decide    {max_tokens, stream: true}   -> tool call, streamed
DELETE /v1/computer/sessions/{id}/decide                               (abort it)
```

(or one WebSocket carrying the same messages, which suits a frame stream best).

What the engine needs, with where it would go (file references from a read of
the code; see the investigation notes in the session log):

1. **Prefill-only jobs with images.** The engine already completes a job with no
   output on its last prompt chunk (`Engine.cpp:2151`); the protocol allows that
   only for scoring requests (`Protocol.cpp:329-375`). Allow it for a session's
   frames. With no generation prompt, the replay point falls on the last whole
   page; padding each frame to a 32-token boundary puts the state exactly at its
   end.
2. **A resident session chain.** Nothing in the cache is pinned today; reclaim
   goes by recency (`Cache::phaseAfter`, `Cache.cpp:1306`). Keep the session's
   newest state and its KV out of reclaim, for example by feeding its chain into
   the wanted chains of queued requests (`setWantedChains`, `Cache.cpp:2761`).
3. **Frames at background priority.** A frame's prefill shares the GPU with any
   decode; the scheduler cuts prefill into ~500 ms units and owes decode half of
   each (`Scheduler.cpp:536-566, 838-847`). Frames go in at `background`
   priority and a decision at `foreground`, so a decision is never slowed by a
   frame behind it.
4. **Abort a decision.** `Engine::cancel` exists (`Engine.cpp:172`) but the server
   calls it only when a client disconnects. The session cancels its own
   decision when a frame shows that the plan is stale or the user speaks.
5. **Rebase instead of evict.** A recurrent state cannot forget tokens, so old
   frames cannot be dropped in place. When the session passes its budget, build
   the compact prompt (system, tools, notes, the last few frames) as a second
   chain at background priority and switch to it when it is ready; the visible
   cost is zero.
6. **Smaller frames.** A frame that changed in one region goes in as that crop
   with its position, not the whole screen: a dialog is a few hundred tokens,
   not 1,457.

On the client (the harness today, the Splash app later):

- a change-gated frame stream (a few frames per second at most, only when the
  screen changed), each frame posted as it is captured;
- decisions taken when the screen is still or the user spoke; each tool call
  executed as soon as it is complete;
- speech from splash-omni (Qwen3-ASR) appended as text events, with barge-in:
  the user speaking cancels the decision in flight;
- the safety guard and the large-model expert unchanged.

## Order of work

1. Client-side streaming (v7) measured live against v6 for accuracy and speed.
2. Engine: prefill-only jobs with images, background-priority frames, cancel by
   session. These alone give the 0.5 s decision without the client's
   one-token workaround.
3. Engine: the resident chain and rebasing; then region crops.
4. Speech events from splash-omni and barge-in.
