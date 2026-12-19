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

Needs: MiniSkydive's Python package in `dev/computer_use/.venv`
(`uv pip install -e ~/project/MiniSkydive` and `--no-deps silero-vad`), this branch's Splash
server on 8101 for the local model, Splash Omni on 8178 (speech in) and 8179 (speech out),
and an Inco key for the hosted models (the key drawer, `$INCO_API_KEY` or `~/.config/inco.env`).

On first launch macOS asks for Microphone, Accessibility and Screen Recording. The build is
signed ad hoc, so macOS asks again after each rebuild; a signing identity named
"Splash Skydive Dev" in the keychain, if there is one, is used instead and keeps the grants.

Logs: `~/Library/Logs/Splash-Skydive/brain.log`. Settings and the key:
`~/Library/Application Support/Splash-Skydive/`.

## Baseline

The version the user tested and accepted on 2026-12-19 is tagged `splash-skydive-baseline-1`
(app, `miniskydive/brain.py` and `cu` together), with MiniSkydive's package at its commit
`3c16619`. To go back to it:

    git checkout splash-skydive-baseline-1 -- dev/computer_use/splash-skydive dev/computer_use/miniskydive dev/computer_use/cu
    git -C ~/project/MiniSkydive checkout 3c16619
    ./dev/computer_use/splash-skydive/scripts/bundle.sh

A copy of the built app is kept at `~/project/splash-skydive-baseline-1/Splash Skydive.app`.
