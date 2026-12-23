# Does Dreamer help the car drive?

[Project and films](../README.md) · [Inside the model](MODEL.md) · [Training data](MODEL.md#what-the-driver-learned) · [Reproduce the comparison](../scripts/memory9/README.md)

A car can copy a fast driver without knowing what would happen if it braked later. We tested those abilities separately in LibreCorsa’s LC26. The clearest result came from [switching off the image for each network](#which-input-caused-the-missed-braking). The driver could miss every brake request even as its average pedal error improved.

## Can the driver use its memory?

Every 40 ms, the camera network reads the current bend and estimates a target speed. A second network, the **actor**, chooses steering and a single pedal command. We changed the information available to that actor.

| Driver | Information the actor can use |
| --- | --- |
| Road and motion only | The camera network’s estimates, current speed and turn rate |
| Dreamer reset each step | The same inputs plus Dreamer’s representation of the current observation |
| Dreamer with history | The same inputs plus Dreamer’s state carried across observations and past controls |

We kept the camera network and Dreamer’s world model fixed. We trained the actor and its input projection from the same examples for 9,500 updates per fit. Each version had three fits with matching random seeds. One fit with history reproduced all 98 inference arrays of the released baseline exactly. The reference uses the original 1.00 camera setting. The [1:45.766 filmed lap](../evidence/speed8/README.md) used a faster 1.12 setting.

**Replay** tests one decision at a time. All three drivers see the same observations from Motion 01, a separate RISE recording. We compare each command with the recorded command. A mistake cannot change the next camera image. We also replaced eight frames at a time with black images to test a 0.32 s loss of vision.

| Inputs | Steering error | Pedal error |
| --- | ---: | ---: |
| Road and motion only | 0.0747 | 0.7674 |
| Dreamer reset each step | 0.0745 | 0.7646 |
| Dreamer with history | 0.0749 | 0.7528 |

These are mean absolute errors over 2,510 commands, averaged across three fits. Steering and pedal each range from −1 to +1. For the pedal, negative means braking and positive means throttle. The small differences between history and reset changed direction in one of the three fits for each control. The full model has both visual history and past commands. This comparison cannot separate the two.

## What did the average miss?

**The drivers stopped braking when the image went black.** This follow-up came from inspecting the errors after the replay. In 39 short interruptions, the recorded controller asked for throttle on 270 decisions and braking on 42. Those 42 decisions came from just seven interruptions.

| Same 42 recorded braking decisions | Original image | Black image |
| --- | ---: | ---: |
| Camera’s target speed | 88.4–153.4 km/h | 226.5 km/h |
| Target below the car’s recorded speed | 42 of 42 | 0 of 42 |
| Brake requests per fitted driver | 41 or 42 | 0 |

Every fit requested at least 99.9% throttle on all 42 black-image braking decisions. Yet across all 312 affected frames the driver with history had **lower** average pedal error with black images (0.646) than with normal images (0.757). The average hid the braking failure. We kept the recorded speeds, turn rates and past actions. No car followed the replacement commands in this test.

After setup, run `make probe` to send a black image through the published camera network. It reports the camera’s target speed. The test runs without a car or a game session. [Replay scores and counts](../evidence/memory9/README.md) · [Camera test](../scripts/closed9/probe.py) · [Camera results](../evidence/closed9/probe.json)

### Which input caused the missed braking?

We ran a second replay with the same weights. At each decision, we combined the normal output of one network with the other network’s output from black frames. We then changed the road network’s two estimates separately. This was an exploratory test after we saw the missed brakes.

| Input replaced with its value from a black image | Brake requests out of 42 | Requests for at least 99% throttle |
| --- | ---: | ---: |
| None | 41–42 | 0 |
| Dreamer state only | 42 | 0 |
| Road estimates only | 0 | 42 |
| Both networks | 0 | 42 |
| Only the road network’s target speed | 4 | 35–36 |
| Only the road network’s bend estimate | 41–42 | 0 |

Ranges cover the nine fits. **Changing the target speed alone reproduced most of the missed brakes.** That input also changes the difference between target and measured speed. This test cannot separate the two effects. It also cannot establish the result on another road or with a different camera fault.

[All six cases](../evidence/memory9/swap.json) · [How we swapped the inputs](../scripts/memory9/README.md#test-the-two-image-inputs)

## What happened when each driver controlled the car?

In the [45 game runs](../evidence/closed9/README.md), the car’s motion and next camera image changed with each command. We switched off the separate road-edge guidance in all versions. The only history available to the recurrent driver came from its own drive.

| Driver | Clean RISE finishes | Clean finishes on four generated roads | Mean timed distance on all five roads |
| --- | ---: | ---: | ---: |
| Road and motion only | 3/3 | 0/12 | 26.239% |
| Dreamer reset each step | 3/3 | 0/12 | 26.239% |
| Dreamer with history | 3/3 | 0/12 | 26.240% |

**Memory gave a small timing advantage on RISE.** The driver with history averaged 1:48.464. Resetting Dreamer each step gave 1:48.609. The driver with history was faster in each of the three matched pairs by 0.078, 0.126 and 0.230 seconds. We only ran each fit once on RISE. These times cannot establish a repeatable speed advantage.

**Memory did not change the finish count.** All 36 attempts on the four generated roads ended in collisions after 6.20–10.06% of the timed lap. All three input sets averaged about 7.80% on those roads. The [earlier driver that finished all five](../evidence/guidance8/fast/README.md) could select road-edge guidance and used different speed settings. Comparing it with this experiment would change more than one variable.

We tested five familiar circuits in headless Chrome. The game checked the controls, clock, sectors and track limits. We kept compressed traces instead of video, so these runs serve as diagnostics. We made no new lap-record or unseen-circuit claim.

One reason memory might add little is the training objective. In each batch, [240 of 256 examples](../scripts/distill/fit_actor.py#L33-L41) taught corrections based on the road estimates and current motion. Only 16 directly copied the fast controller. A driver can learn the correction rule with no history.

## Can the model predict the effect of braking?

At one point on [West Hill](../evidence/forecast8/README.md), braking less made the car **9.26 km/h faster** after 1.28 seconds. Dreamer’s own motion output predicted **0.32 km/h slower**. We expanded that pilot to see how often forecasts help.

We took eight decision points from each of nine existing RISE drives, including three failed drives. At each point we replayed the original commands, then changed only the pedal by +0.35 or −0.35 for eight steps. We kept steering fixed and resumed the recorded commands. We measured the **speed difference from the unchanged replay** for 32 steps. The model saw the past 32 observations and the proposed commands.

Of 144 planned changes, four failed the replay check before the pedal changed. We kept 140 comparisons. On 33 of those, pedal limits left too little change for the primary test. The table uses the 107 active changes and gives each drive equal weight. Lower mean absolute error is better.

| Prediction method | Speed effect error |
| --- | ---: |
| Predict no change | 4.386 km/h |
| Dreamer’s own motion output | 4.995 km/h |
| Motion and commands only | 3.076 km/h |
| Same regression with Dreamer’s imagined state | 3.061 km/h |
| Revised regression with additional pedal and speed terms | 2.949 km/h |

Adding Dreamer features reduced error on all nine drives. The average improvement was **0.015 km/h (0.48%)**. The fitted regression [scales the Dreamer features by 0.005](../scripts/limit/motion.py#L71-L79), which limits their influence. The last row changes several inputs at once, so it cannot isolate the contribution of Dreamer.

**Would we use the forecasts to choose a braking point?** We kept the existing controller. At 1.28 s, the sign of the pedal change alone predicted faster versus slower correctly in 97 of 102 cases with a speed effect of at least 1 km/h. The regression with Dreamer got 79 right. Predicting no change gave the smallest mean turn-rate error. The test also holds steering fixed, so it cannot establish whether the driver could recover from a bad command.

[Protocol and all scores](../evidence/action9/README.md) · [Per-drive results](../evidence/action9/results.json) · [Score your predictions](../scripts/action9/score.py)

## What to test next

Repeat the same camera interruptions with the driver in control. Compare the frozen driver with one that detects a missing image and limits throttle until vision returns. Before testing, fix the interruption points and the limits. Count missed braking, false braking, collisions and clean finishes. Report clean lap times separately. A driver that always stops would miss no braking points and still fail the task.

## Try it

Run `make check` with Python 3.11 to check the public records. It does not need the game, a GPU or the original training data.

After [setting up the driver](../scripts/driver/README.md), run the matched policies locally. Each command runs all three drivers. It saves results and compressed telemetry in a new directory under `runs/`. It does not record video.

```sh
make compare
make compare DRIVER_ARGS="--road north --seed 368"
```

The first command uses RISE Short and fitting seed 367. The installer checks the [driver archive](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.9.0/memory-drivers-v1.zip) and each weight file. Fresh runs can differ across machines. Original training checkpoints, full camera histories and per-step logs stay private. The public results let you recompute the scores and run the fitted drivers. Retraining on the identical recordings requires the [archived inputs](../scripts/memory9/README.md#refit-from-the-archived-recordings).
