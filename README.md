# 满格音浪大作战 — Auto-Play Plugin

A third-party plugin for [ZenlessZoneZero-OneDragon](https://github.com/OneDragon-Anyone/ZenlessZoneZero-OneDragon) that automatically plays the **满格音浪大作战** rhythm mini-game.

The plugin does not listen to audio. It reads the beat from the screen: every round a vertical beam of light sweeps across the discs from left to right, one disc at a time. The plugin tracks the beam, measures the step between discs, and presses Space on the last (**Rhythm**) disc at the extrapolated time.

## Features

- Screen-only recognition (no audio capture, no game memory access).
- Predicts the hit time by linear extrapolation from discs 1–6, then presses the key with millisecond-level timing.
- Runs until you stop it; pauses and resumes cleanly when the app is paused.

## Requirements

- ZenlessZoneZero-OneDragon with plugin support, Python 3.11+.
- Game resolution 1920x1080 (the plugin's screen areas are calibrated for 1080p).

## Installation

Copy the `rhythm_battle/` directory into the `plugins/` folder of your OneDragon installation, then refresh plugin registration (or restart the program). The app **满格音浪大作战** appears in the app list.

Alternatively, install it from the plugin market page once it is listed.

## Usage

1. Enter the rhythm mini-game in the game manually and stop on the screen with the row of discs.
2. Start the **满格音浪大作战** app in OneDragon.

The app is semi-automatic on purpose: it is not part of the default one-dragon group, so it will not start on its own.

## Configuration

Settings are stored in `config/<instance>/<group>/rhythm_battle.yml`:

| Key | Default | Description |
| --- | --- | --- |
| `press_key` | `space` | Key pressed on each hit. |
| `press_hold_ms` | `50` | How long the key stays down, in milliseconds. |
| `frame_interval_sec` | `0.01` | Idle time between two recognition rounds, in seconds. |
| `press_offset_ms` | `0` | Offset added to the predicted press time, in milliseconds. Positive presses later, negative presses earlier. Use this to fine-tune if the game reports Early / Late. |

## How it works

1. The screen is resized to 480x270 grayscale; the row of column brightness above the discs is sampled.
2. An exponential moving average (EMA) background is subtracted, so only the newly lit beam remains.
3. The centroid of the brightest segment is mapped to the nearest disc centre (discs 1–6 only).
4. A rising change of the disc index records the moment a disc lights up. After six steps the seventh hit time is extrapolated as `t0 + 6 * average step`.
5. A timer thread presses the configured key at the predicted time.

The screen areas (disc centres and the beam band) live in `rhythm_battle/screen_info/rhythm_battle.yml`, not in code, so they can be re-calibrated without touching the source.

## Risk

`automation`: the plugin simulates keyboard input. It does not read or send any network traffic, and it does not touch files outside the plugin data directory.

## License

[MIT](LICENSE)
