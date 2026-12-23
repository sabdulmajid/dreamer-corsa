# Does Dreamer’s memory help the driver copy a fast lap?

On a recorded lap, the average pedal error fell when the camera went black. **All nine policies requested nearly full throttle on all 42 affected commands where the teacher braked.** Access to Dreamer’s memory did not prevent this failure.

The teacher was a motion controller fitted to RISE. We trained three driver variants three times each on the same data. Each had to predict the teacher’s steering and pedal position at 2,510 points on a separate RISE recording. The recording fixes the car’s path. A driver cannot crash or recover in this test. The [driving experiment](../closed9/plan.json) lets each policy steer the car.

## What changed between drivers?

Every driver receives a 64 × 64 camera image, speed and yaw rate. A frozen camera network reads a strip of the image and estimates the bend and target speed. All three drivers use these estimates and the two motion measurements.

| Driver | Extra input to the actor | What it tests |
| --- | --- | --- |
| Road and motion (`road`) | None | What can the four shared measurements explain? |
| Current frame (`reset`) | Dreamer features from the current image and motion | Does a second view of the same instant help? |
| Recurrent (`full`) | Dreamer features from the current observation, earlier observations and previous commands | Does access to history help? |

The actor is the network that chooses the controls. Dreamer’s recurrent state-space model (RSSM) updates a hidden state as observations arrive. The current-frame driver resets this state and masks the previous command **on every step**. The road driver gets no RSSM features during fitting or evaluation. Its execution harness still computes the hidden state, so this comparison cannot measure a compute saving.

## Results on the recorded drive

Each error is the mean absolute difference from the requested teacher command. Both controls range from −1 to +1. Negative pedal means braking. An error of 0.05 could mean requesting 0.75 throttle when the teacher requested 0.80. Smaller errors are better.

| Driver | Steering, all clean frames | Pedal, all clean frames | Steering, matched clean → black | Pedal, matched clean → black |
| --- | ---: | ---: | ---: | ---: |
| Road and motion | 0.07474 | 0.76736 | 0.07474 → 0.11780 | 0.75796 → 0.58310 |
| Current frame | 0.07452 | 0.76458 | 0.07440 → 0.11936 | 0.75621 → 0.61320 |
| Recurrent | 0.07493 | 0.75283 | 0.07449 → 0.11884 | 0.75665 → 0.64611 |

With clean images, the recurrent driver averaged 0.00041 more steering error and 0.01175 less pedal error than the current-frame driver. Both differences changed sign across seeds. All nine fits had large pedal errors. Along the teacher’s trajectory, they requested braking on 1,107–1,180 of the 2,510 commands. The teacher braked on 352.

For the blackout test, we replaced all RGB pixels with black for the last eight commands of each complete 64-command block. Each interruption lasts 0.32 s at 25 Hz. We compared those same 312 commands with and without a camera image. The clean score for the entire recording includes the 14 commands after the last complete block. State continues across blocks. Speed and yaw stay available. The recurrent driver still receives the previous recorded command.

## What the average missed

We checked this **after** seeing the averages. The teacher requested throttle on 270 of the 312 affected commands, coasted on none and braked on 42. Those 42 commands occurred in seven of the 39 interruption windows. We counted a negative signed pedal as braking, zero as coasting, and a positive pedal as throttle. A request of +0.99 or more means near-full throttle.

| Driver | Braked with clean images, of 42 | Braked with black images, of 42 | Near-full throttle on black images, of 42 | Near-full throttle on the other 270 black images |
| --- | ---: | ---: | ---: | ---: |
| Road and motion | 42 | 0 | 42 | 125–157 |
| Current frame | 41–42 | 0 | 42 | 115–150 |
| Recurrent | 42 | 0 | 42 | 115–155 |

Ranges show the lowest and highest counts across fitting seeds. The **smallest** blackout pedal request at a teacher braking point was +0.99949. Applying more throttle can reduce average error on this sample while missing every braking event.

A [camera check](../closed9/probe.json) found that a black image produced an estimated target speed of 226.5 km/h. That exceeded the actual speed at all 42 braking points. Clean images produced targets below the actual speed at all 42. This replay measured requests. We did not execute these blackout commands in the game.

In a second exploratory test, we changed only the camera’s target speed estimate to its value on black frames. Each fit braked on just 4 of 42 decisions. Changing only the bend estimate left 41–42 brake requests. The target speed also changes the calculated speed error. [Compare all six inputs](../../docs/STUDIES.md#which-input-caused-the-missed-braking) · [Inspect the measurements](swap.json)

## How we kept the comparison fair

- **Same training data.** Seven slower demonstrations and recovery runs supplied 44,202 examples. [Motion 02–04](../pace/high-speed-data.json) added 7,439 examples. Motion 01 supplied only the replay for this experiment. Earlier research already used it as a probe. The four recordings share the same circuit and similar trajectories.
- **Same training budget.** We froze the [adapted world model and original 1.00 camera](../limit/d-training.json). We refit the actor and the projection that maps road and motion inputs into the actor. Each fit used 9,500 updates. Matched runs shared the starting actor, projection initialization, sampled rows, perturbations and targets. The recurrent fit at seed 367 reproduced all 98 inference arrays of the released 1.00 policy exactly.
- **Same learning task.** Each batch used 16 recorded commands and 240 [feedback targets](../../scripts/pace/fit_pace_actor.py). Of those 240, 180 used perturbed speed and yaw inputs. The feedback rule depends on the same measurements available to the road driver. This training objective can favor a driver that ignores history.
- **Same replay.** At time *t*, the recurrent driver receives the recorded request from *t − 1*. It never receives the target at *t*. We used one fixed sampling seed for the hidden state. Comparing the recurrent and current-frame fits tests past observations and past actions together. It cannot separate their effects.

The [plan](plan.json) fixed the three fitting seeds and comparisons before scoring. These seeds measure fitting variability on one recording. They do not give three independent circuits or three independent drives.

[Run the drivers and audit the results](../../scripts/memory9/README.md) · [All nine scores and hashes](replay.json) · [Error sums by block](blocks.csv)
