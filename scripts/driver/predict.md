# Compare Dreamer’s forecast with the game

Can the world model predict what the driver will see 1.28 seconds later? After [setting up the driver](README.md#first-drive), run this command from the project root.

```sh
make forecast
```

The LC26 drives 64 steps on RISE Short in headless Chrome. After the drive, Dreamer predicts the second half of the sequence. The terminal prints a new folder under `runs/`. Open **forecast.png** there.

## Read the image

Each column shows the same instant in three ways. The times are measured from the last camera frame Dreamer saw.

| Row | What it shows |
| --- | --- |
| Actual | The game camera and measured speed |
| Dreamer | The model’s decoded image and predicted speed |
| Repeat | The last observed image and speed, held constant |

Each 64 × 64 camera image is enlarged three times. The chart shows four instants, from 0.04 to 1.28 seconds ahead. The bottom line compares all 32 predicted images. A lower error means a closer match. A blurry prediction can miss a bend. Repeating the last frame can win when little changes in the scene.

**forecast.json** reports mean absolute errors for pixel values from 0 to 255, speed in km/h and turn rate in rad/s. For example, a predicted speed of 125 km/h against 110 km/h gives an absolute error of 15 km/h. The file includes the mean over 32 steps, the four displayed steps and the steering and pedal commands used for the forecast.

## What the model knows

Every sample pairs a camera image, speed and turn rate with the command issued **after** that observation. The [forecast code](predict.py) uses the [same window and decoder](../distill/fit_probe.py) as the research probe. It starts with fresh memory, even for a window in the middle of a lap.

- Observations 0–31 and their previous commands build Dreamer’s memory. The first previous command is zero.
- Commands 31–62 advance that memory for 32 steps without further sensor inputs. For example, command 31 predicts observation 32. Command 63 would predict a frame outside the window.
- Only the scoring and display code uses observations 32–63. The driver originally chose the commands while watching the game. This measures prediction **given those commands**. It does not test whether the model can choose the next 32 commands in advance.

The forecast runs after driving and has no effect on the lap. It uses the original Dreamer decoder in the [public weights](export_report.md). The [separate motion experiment](../../evidence/forecast8/README.md) compares additional speed and turn-rate estimates across many windows.

## Example from the start of RISE Short

![Game, Dreamer and the repeated observation for four prediction times](../../evidence/demo/forecast.png)

The [first 64 steps](../../evidence/demo/forecast-run.json) used the local 1.04 camera setting and seed 1. Over the 32 future frames, [Dreamer’s mean absolute speed error](../../evidence/demo/forecast.json) was 137.78 km/h. Holding the last speed fixed gave 24.68 km/h. The model predicted a much faster car than the game during the launch. This single example illustrates a failure. See the [longer comparison across five drives](../../evidence/forecast8/README.md) before drawing conclusions about other situations.

## Try a later section

```sh
make evaluate DRIVER_ARGS="--driver gain-1.08 --forecast-start 500 --steps 564"
```

The window begins 20 simulated seconds after reset. Step 531 is the final observed frame. Steps 532–563 are the targets. Omit `--steps 564` to continue the drive after this window. The runner saves the window start in `result.json`. If a collision ends the run too early, `forecast_complete` is false and the runner skips the chart.
