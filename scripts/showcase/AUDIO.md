# Engine sound for LibreCorsa recordings

The original recordings were silent. We replayed the saved steering and pedal commands through the LC26 physics. The game's audio engine used the resulting RPM, gear, throttle, wheel slip, suspension movement and road surface. This gives the sound of a replay. We cannot recover the exact sound that a live browser would have produced.

## What you hear

| Recording in the v0.5 archive | Sound source | Timing |
|---|---|---|
| `rise-a` through `rise-d` | The driver in that recording | Full run from reset |
| `fastest`, `pace-d` | Balanced (A), Early Brake (D), respectively | Full run including the approach to the timing line |
| `compare` | Balanced (A) | Frames 153–1152 at 25 Hz |
| `corner` | Attack (C) | Frames 1536–1711, then 2 seconds of silence during the hold |
| `futures`, `futures-d` | The actual car in the corresponding run | Six 64-frame windows starting at 1, 401, 801, 1201, 1601 and 2001. Playback at half speed with pitch preserved |
| `generated`, `generated-a`, `generated-d` | The left car on Arc Park (seed 0) | From reset to the stop, then 2 seconds of silence |
| `arc0-reference`, `arc1-reference` | The reference controller on each generated road | Normal speed. The video shows every second observation at 12.5 Hz |

Frame numbers start at zero. The second reference video ends at 95.20 seconds. Its final observation at that instant has no following video frame. We omit its 40 ms audio block. Each comparison plays only one engine. The predicted images do not generate sound.

## Method and checks

1. [Replay the controls](audio-physics.ts) from a 5 m/s start. The LC26 takes 20 physics steps of 2 ms per command. Policy logs attach the command to the resulting observation. Reference logs attach it to the preceding observation. No policy or planner makes new decisions here.
2. Compare longitudinal speed and yaw rate with every logged sample. Stop if either absolute error reaches 0.00001 m/s or 0.00001 rad/s, respectively. The original logs lack engine RPM and gear, so these checks validate motion only. Audio data never enters training, evaluation or lap timing.
3. [Render in Chrome](audio-render.ts) with the pinned game's `CarAudioEngine`, LC26 bank and `tv_pod` camera. A local page uses an offline Web Audio clock. It updates every 1,920 stereo samples at 48 kHz. The renderer checks each boundary and refuses to use a fallback engine. Gear changes come from the automatic gearbox. Events shorter than 40 ms can fall between observations.
4. [Cut and encode](audio.mjs) the recorded windows. Apply gain, short fades and AAC compression at 192 kb/s. Each JSON file lists the source log, original video and audio hashes, timing windows, lane and motion errors. Gear counts and maximum RPM cover the full source run. Audio bytes can vary with browser and codec versions.

### Approximate replay in v0.7

Near the end of Sprint, replaying the commands on macOS first exceeded the strict motion threshold at frame 2,439 (97.56 s). A second run on Linux also exceeded the threshold, at frame 2,459. We used `--approximate-audio` on macOS after inspecting the discrepancy. This separate check requires errors below 0.01 km/h and 0.01 degrees/s throughout the run. We chose those limits after the original check failed. The [audio report](../../evidence/speed/sprint/film.json) shows peak discrepancies of 0.0042 km/h and 0.0034 degrees/s, rounded up. The on-screen controls, camera, lap clocks and exact policy checks all use the original recording.

Higher Target also exceeded the strict threshold at frame 2,649 (105.96 s). The [sound replay](../../evidence/speed/higher-target/film.json) used the same separate check. Peak errors stayed below 0.00008 km/h and 0.001 degrees/s. The strict check remains the default for other clips. A timing error, a mismatched source or a larger motion error still stops the render.

## Sound for the 1:45.766 lap

The 1.12 GPU film uses the game’s sound engine with a separate physics replay. A replay from controls alone on the Mac exceeded the allowed yaw difference at frame 2,496. We stopped it. The published film uses `--recorded-pose`. This option works only with original game logs and strict checks.

For each 40 ms block the audio process runs 20 LC26 physics ticks with the recorded command. Before it applies any correction, it checks the resulting position, orientation, forward speed and turn rate against the log. It collects the sound inputs at that point. It then uses the recorded position, orientation, forward speed and turn rate to start the next block. Wheel, engine and tire state continue between blocks.

The [audio report](../../evidence/speed8/rise112/film.json) records 2,796 corrections between 2,798 frames. The largest errors before correction were below 0.000001 m in position, 0.000001 in quaternion distance, 0.00001 m/s in forward speed and 0.00001 rad/s in turn rate. This measures one block at a time. The audio process never writes to the original recording. The game timer and independent policy replay establish the lap result.

## Run locally

Use the [project setup](../../docs/ENVIRONMENT.md) and the pinned submodule. Install Node 24, project npm dependencies, FFmpeg with ffprobe, and Chrome. Set `CHROME` to the browser executable if it differs from the default macOS location. Run from the repository root. Use a fresh output path outside Git.

For a new 25 Hz video, supply the matching log and the full recording from reset. Use an array of `{state, info}` objects in `states.json` or one object per line in `states.jsonl`. The first row must be tick zero. The video must have one frame per row. The script checks duration. The operator must confirm that both files came from the same episode.

```sh
export TSX_TSCONFIG_PATH=packages/sim-runner/tsconfig.json
node --import tsx scripts/showcase/audio.mjs \
  --states ../episode/states.json --video ../episode/native-canvas.mp4 \
  --output ../mix/run.m4a
ffmpeg -n -i ../episode/native-canvas.mp4 -i ../mix/run.m4a \
  -map 0:v:0 -map 1:a:0 -c copy -movflags +faststart ../mix/run.mp4
```

For generated roads, add `--track ../roads/<track_id>`. This directory must contain `track_data.json` and `<track_id>.glb`. For the two reference films, use `observations.jsonl` with tick, action, speed and yaw rate.

The 15-film batch also needs the original private episode archive. The public MP4 files alone cannot reproduce the sound. The batch verifies the original movie and log hashes against the published evidence. Its run folders follow the [archive layout in the script](audio.mjs).

```sh
node --import tsx scripts/showcase/audio.mjs \
  --archive ../v0.5-movies --runs ../runs --output ../mix/archive
LC26_AUDIO=../mix/archive node --test scripts/showcase/audio.test.mjs
```

Omit `LC26_AUDIO` for the three timing tests alone. With it, the fourth test decodes all 15 files and checks the hashes, levels, silent tails, codec and durations.

## Sound credits

[LibreCorsa credits](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/CREDITS.md#L136) identify the LC26 source as the **F1 2026 Sound Pack**, Aston Martin 2026 bank. The archive and bank metadata do not name the author. [Upstream terms](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/README.md#L303) limit audio use to non-commercial, personal and educational uses. Individual assets retain their own licenses. Keep the bank and audio-only intermediates out of Git and release downloads. Use the rendered sound in the educational gameplay videos.
