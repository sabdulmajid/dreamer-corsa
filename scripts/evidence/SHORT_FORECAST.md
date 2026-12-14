# Spielberg collision diagnostic

Each of the three original LC26 runs ended in a collision after 1.36 simulated seconds. Each recording has 35 observations. The [declared test](../../docs/protocols/actual-game-v2.json) needs 65 for a full comparison. All 18 official windows remain unavailable.

This separate analysis shows what the frozen Dreamer decoder predicted just before each collision. We selected a shorter horizon after the test. Every attempt uses the same sequence, the original report seed and the original counter for the first window.

| Inclusive indices | Role |
| --- | --- |
| 0 | Restore the saved recurrent state |
| 1–16 | Observe the camera and motion, then show the reconstructions |
| 16–31 | Apply recorded actions inside Dreamer's dynamics model |
| 17–32 | Compare its predictions with the actual 64 × 64 camera inputs and a repeated frame 16 |

Each 16-step forecast spans 0.64 seconds. The display ends at 1.28 seconds, two steps before contact. The native drive videos show the collisions. These short forecasts do not test the official horizon.

The mean absolute error across the three diagnostic windows was 53.58 for Dreamer and 18.77 for repeating the last observation. Error measures the average absolute difference between RGB channel values on a 0–255 scale. Smaller values indicate a closer match.

## Run offline

Use the original saved test and trusted learner folders. Checkpoints contain Python pickle data. The command needs the project's Python environment, the [published selection](../../evidence/actual-game-v2/freeze.json) and a new output path. It uses CPU inference. It never starts the game, selects a checkpoint or updates the model.

```sh
PYTHONPATH=python python scripts/evidence/short_forecast.py \
  --run "$DC_SELECTED_RUN" --evaluation "$DC_TEST_OUTPUT" \
  --output "$HOME/spielberg-diagnostic.mp4"
PYTHONPATH=python python -m pytest -q scripts/evidence/test_short_forecast.py
```

The script checks the original control bytes, input hashes, forecast indices and target pixels. It repeats each forecast with future image, motion, reward and recurrent state arrays set to zero. It requires identical decoded pixels. The JSON report beside the video includes the source hashes and errors. The video plays at quarter speed. Each attempt contributes 32 frames.
