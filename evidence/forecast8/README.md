# What happens if the LC26 brakes less?

At the West Hill Hairpin, a lighter pedal sequence over 0.32 seconds left the LC26 **10.52 km/h faster** than the recorded car. Dreamer predicted a 7.49 km/h difference. By 1.28 seconds, it predicted the wrong direction.

We replayed the [1:47.380 RISE drive](../speed/README.md) with LibreCorsa’s original LC26 physics. We tested alternate pedal commands in a separate process. The [film](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/higher-target.mp4) shows the original drive only. These are short physics experiments. They do not change the lap time or the controller.

## Change one input

We picked four points on the same lap, 11.28, 46.00, 48.00 and 90.00 seconds after reset. The [replay](../../scripts/forecast8/branch.ts) started from reset each time to preserve gearbox, tyre and energy history. Each point had three continuations. One replayed the recording. The others shifted the signed pedal by −0.35 or +0.35 for eight decisions, bounded to [−1, 1]. Steering stayed fixed to the recorded commands. All continuations used the original pedals for the following 24 steps.

We checked speed and yaw rate against the original recording at every decision before the change and throughout the unmodified continuation. The largest discrepancies stayed below 0.00000009 m/s and 0.00000009 rad/s. No branch triggered an off-road or contact check.

**At 48.00 seconds, what happened when we reduced braking?** Three of the eight commands crossed zero into light throttle.

| Time after change | LC26 physics | Dreamer decoder | Original motion readout | Revised readout |
| --- | ---: | ---: | ---: | ---: |
| 0.32 s | +10.52 | +7.49 | +9.80 | +9.87 |
| 1.28 s | +9.26 | −0.32 | +14.81 | +15.14 |

Values are speed differences in km/h relative to each method’s unmodified continuation. The model columns average three matched random draws. [All eight comparisons](response.json)

## Did the predictions improve?

A **readout** is a small regression that estimates changes in speed and turn rate from recent motion, commands and Dreamer’s imagined state. The [original readout](../../scripts/limit/motion.py) feeds each prediction into the next step. The [revision](../../scripts/forecast8/response.py) adds terms for how throttle response varies with speed and how the pedal changed. Neither supplies inputs to the driving policy.

Across all eight pedal changes, we compared the predicted speed difference with the difference in the simulator. We calculated the absolute error before averaging over the three draws, eight changes and 32 steps. Lower is better.

| Forecast of the effect | Speed error (km/h) | Turn-rate error (rad/s) |
| --- | ---: | ---: |
| Assume no effect | 6.58 | 0.0454 |
| Dreamer decoder | 6.64 | 0.0509 |
| Original readout | **5.08** | 0.0525 |
| Revised readout | 5.87 | 0.0577 |

**Keep the current driver unchanged.** The original readout estimated the speed effect best. No method beat assuming zero change in turn rate. The model had access to the proposed controls, but no future sensor readings. Four selected moments on one circuit cannot establish reliability in other situations.

## Predict recorded drives

The first study used **210 non-overlapping clips** from five existing RISE recordings. Each clip starts with 32 observations from a reset memory. Each forecast uses the next 32 recorded commands without fresh camera images or motion. We discarded incomplete clips. The [Motion 01 prediction check](../distill/README.md#did-the-world-model-improve) and the [original readout results](../limit/README.md#experiment-2--predict-changes-in-motion) matched within 0.001.

| Mean speed error (km/h) | Clips | Hold last speed | Dreamer decoder | Original readout | Drift correction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Motion 01 | 39 | 15.22 | 51.08 | 3.79 | 4.96 |
| RISE baseline | 44 | 14.08 | 47.60 | 6.65 | 6.78 |
| RISE speed adjustment | 44 | 16.11 | 47.84 | 5.84 | 6.76 |
| Corner Exit | 44 | 15.33 | 47.66 | 5.96 | 6.43 |
| Sprint, failed attempt | 39 | 15.74 | 47.08 | 6.71 | 9.65 |

We tried [correcting accumulated error](../../scripts/forecast8/run.py) using the predicted motion and controls so far. This made average speed error worse on every recording. We kept the failed result.

**Forecast distance matters.** On the fastest drive, the original readout had 0.35 km/h speed error at 40 ms and 11.69 km/h at 1.28 s. Dreamer’s image error grew from 35.93 to 43.09 on a 0–255 scale. Repeating the latest frame gave 7.35 and 27.42. The readouts predict motion only. [Speed, turn rate and image errors for all 32 steps](results.json)

### Follow-up on pedal response

After reviewing those results, we tested the revised readout. Both fits used only [Motion 02–04](../pace/high-speed-data.json), with 114 complete clips and the same frozen world model. We compared feature choices within those recordings. Motion 01 and the fastest drive were repeat checks. The last three recordings were separate from the first comparison.

| Recording | Original speed error | Revised speed error | Original turn-rate error | Revised turn-rate error |
| --- | ---: | ---: | ---: | ---: |
| Motion 01 | 3.79 | 3.52 | 0.0515 | 0.0522 |
| RISE speed adjustment | 5.84 | 5.79 | 0.0629 | 0.0684 |
| Balanced | 7.24 | 4.90 | 0.0588 | 0.0584 |
| Late Brake, failed attempt | 7.51 | 5.85 | 0.0671 | 0.0694 |
| Attack, failed attempt | 7.05 | 4.94 | 0.0676 | 0.0708 |

Speed errors are in km/h and turn-rate errors in rad/s. The revision improved recorded speed estimates on all five drives but worsened turn-rate estimates on four. Its poorer result on alternate commands shows why forecasting a recording alone is insufficient for planning.

## Check the evidence

From the repository root, run `python3 scripts/forecast8/verify.py` with Python 3.11 or newer. This checks code hashes, recording identities, splits, forecast coverage, prior measurements and the branch summaries. It does not rerun the models. [Reproduction commands](../../scripts/forecast8/README.md) require the original private recordings and world checkpoint.

[How the driver works](../../docs/MODEL.md) · [RISE speed study](../speed/README.md) · [Earlier drivers and failures](../limit/README.md)
