# Can a racing driver use memory when the camera fails?

[Project](../README.md) · [Four-page report](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.0.0/Dreamer-Corsa-study.pdf) · [Watch the replay](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.0.0/camera-faults.mp4) · [All results](../evidence/robust10/README.md) · [Run it](../scripts/robust10/README.md)

**The simple fallback finished more often.** On RISE Short, Memory repair finished **17 of 30** fault runs and Simple fallback finished **22 of 30**. Each driver controlled the car in the game. It had to complete the lap without leaving the track or hitting a wall.

We tested the same three driving policies on ten fault schedules. In **17** pairs both finished. Simple fallback finished **5** additional trials. There were **no** memory-only finishes. Neither finished the other **8**. On the 17 pairs where both finished, Memory repair was 98 ms faster at the median. It was faster in 13 of those 17 pairs. Lap time only counts when both drivers finish.

| Driver | Clean | 80 ms | 160 ms | 320 ms | 640 ms | 1.28 s | All with faults |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 3/3 | 4/6 | 3/6 | 0/6 | 3/6 | 0/6 | **10/30** |
| Simple fallback | 3/3 | 6/6 | 6/6 | 4/6 | 5/6 | 1/6 | **22/30** |
| Basic repair | 3/3 | 6/6 | 6/6 | 3/6 | 2/6 | 0/6 | **17/30** |
| Memory repair | 3/3 | 6/6 | 6/6 | 4/6 | 1/6 | 0/6 | **17/30** |

Memory repair finished all 12 attempts with 80 or 160 ms interruptions. It finished only one of the 12 with 640 ms or 1.28 s interruptions. We also changed where the interruptions began, so these results cannot identify an exact time limit.

Giving the predictor access to Dreamer’s state did not change the finish count. Both repairs finished 16 of the same tests. Each also finished one that the other failed. The repair networks had the same training examples, targets and training budget. These repeated runs cover one familiar layout. They cannot establish a benefit on unseen roads.

## What happened in the film?

[Case 7, fit 367](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.0.0/camera-faults.mp4) was the first test in case order where exactly one of the two main drivers finished. At 19.08 s, a black band hid part of the road for 0.64 s. When the image returned, Memory repair was travelling at 144.3 km/h and Simple fallback at 143.1 km/h. Memory repair left the track after 16.578% of the timed lap. The fallback finished in 1:49.326. Speed alone does not explain this difference.

We replayed the commands and checked the car's motion against each recorded run. The large views show the road. The insets recreate the 64 × 64 inputs. The sound follows the fallback car. [Replay checks and source](../scripts/robust10/film/README.md)

## What went wrong during a frozen image?

In [case 9, fit 367](../evidence/robust10/events.csv), the camera froze for 1.28 s. The detector flagged all 32 frames for both drivers. The car had already experienced a blackout earlier in the lap.

| Driver | Entry speed | Exit speed | Mean throttle during freeze | Outcome |
| --- | ---: | ---: | ---: | --- |
| Simple fallback | 150.9 km/h | 135.2 km/h | 0.0% | Valid lap |
| Memory repair | 152.0 km/h | 175.1 km/h | 99.9% | Off track |

The memory driver went off track about 2.9 s after the image returned. The two cars took different paths. This example shows that correct detection can still lead to a poor command. It cannot tell us what would have happened if we had changed only the throttle.

## What do the four drivers do?

Every 40 milliseconds, the driver receives a 64 × 64 camera image, speed and turn rate. A road network estimates the bend and a target speed. Dreamer’s recurrent state-space model (RSSM) keeps a summary of the images, motion and commands so far. The driving policy uses both networks to choose steering and one pedal command. Positive values request throttle. Negative values request braking.

The [earlier input test](STUDIES.md#which-input-caused-the-missed-braking) exposed a specific failure. On a black frame the road network asked for **226.5 km/h**. Even when Dreamer saw a clear view, the combined driver could accelerate into a bend. We tested four responses.

| Driver | Response to an alert |
| --- | --- |
| **Original** | Pass the damaged image through both networks. Ignore the alert. |
| **Simple fallback** | Reuse the last usable frame. Cut positive throttle to zero. Keep steering and braking available. |
| **Basic repair** | Predict how the road estimates will change. Start with the last usable bend, target speed, speed and turn rate. |
| **Memory repair** | Make the same kind of prediction with 512 additional values from Dreamer's state at the last usable frame. |

All four keep the original recurrent driving policy. **Memory repair versus Basic repair** tests the value of giving the predictor direct access to Dreamer’s history. **Memory repair versus Simple fallback** tests the entire response, including permission to accelerate. That comparison alone cannot isolate the effect of memory.

Both repairs hold the last usable image for Dreamer. At the first alert, they predict 32 pairs of changes in bend and target speed. They use the next pair every 40 ms until the camera recovers. They still read current motion and feed back the command they actually sent. They do not reconstruct the pixels or search over future steering commands. After 32 consecutive alerts, they hold the last estimate and cut positive throttle.

## How did we train it?

We used the existing [Motion 02–04 recordings](../evidence/pace/high-speed-data.json). A controller fitted to RISE drove these three laps. The [earlier imitation study](../evidence/memory9/README.md) supplied three trained driving policies. Each uses the same world model and road network. We kept those weights and the three policies fixed.

1. Run the frozen road network on the clean images. Take each possible starting frame that has 32 more decisions in that recording. This leaves **7,343 starts from 7,439 decisions**. Overlapping examples share images.
2. For each future step, subtract the current road estimate from the future estimate. These differences are the training targets. A forecast never crosses the end of a lap.
3. Train two small neural networks with the same starting weights, sampled batches and loss. Each has two hidden layers with 96 units each. Basic repair sets the 512 memory inputs to zero. Memory repair scales the recurrent values before using them.
4. Fit each network once with AdamW for 3,000 updates of 128 examples. Use the same two networks for all three driving policies. A second training run on the same machine reproduced the exact weight file.

This is supervised learning. The target is what the road network would have reported with a working camera. Its errors can carry over to the prediction. The training did not optimize lap time. [Training records](../evidence/robust10/training.json) · [Training code](../scripts/robust10/fit.py) · [Architecture](MODEL.md)

## How did the test work?

We [published the rules](https://github.com/sabdulmajid/dreamer-corsa/commit/7e01cc47f3e945d3cdecdbe4025699fabf6ed54f) and [fixed the weights and source](../evidence/robust10/freeze.json) before scoring. Each policy had one clean control and ten fault schedules. Each schedule specified four different faults of equal length.

- A **black frame** removes the whole view.
- A **stuck frame** repeats the last view before the interruption.
- **Blur** averages a strip 13 pixels wide.
- A **black band** covers rows 16 through 31 of the 64-pixel image.

We chose the times using an earlier development drive. The game applies faults at fixed decision numbers. If a driver takes a different line, a later fault can occur at a different point on the road. A car can also leave the track before reaching every fault.

The [detector](../scripts/robust10/sensor.py) checks the pixels for an exact repeat, eight completely black rows in sequence, or low horizontal detail. The detail threshold is a mean absolute second difference below eight intensity levels. The driver gets no schedule, fault type, clean image during the outage, map, position, clock or instructor commands.

On WATcloud, Chrome rendered the game on RTX 3090 GPUs. JAX ran the policy on CPU. The game advanced 20 physics ticks per command and waited for the driver. A valid finish required the game’s lap result, no off-track time and no wall contact. All four responses used the same LC26 setup and the original 1.00 speed setting. The earlier filmed 1:45.766 used a different driver configuration.

## Could the driver still brake?

In a separate replay of **Motion 01**, we blacked out eight frames at the end of each complete block of 64. We held the car's motion and previous commands to the original recording. That lets us ask how a driver would respond to identical inputs. Its answers never move the car in this test.

Of 312 affected commands in 39 windows, the recorded controller asked for braking 42 times across seven windows. A miss means the driver coasted or accelerated on one of those 42. An extra brake means it braked on one of the other 270.

| Response | Misses per fit | Miss rate | Extra brakes across three fits | Extra brake rate |
| --- | ---: | ---: | ---: | ---: |
| Original | 42 / 42 | 100% | 205 / 810 | 25.3% |
| Simple fallback | 7 / 42 | 16.7% | 440 / 810 | 54.3% |
| Basic repair | 5 / 42 | 11.9% | 320 / 810 | 39.5% |
| Memory repair | 1 / 42 | 2.4% | 335 / 810 | 41.4% |

All three fits had the same miss count within each response. They saw the same 42 braking decisions. Counting them three times does not create 126 independent examples. With clear images on those same rows the original driver missed zero brakes and requested 368 extra brakes across the fits. These are disagreements with the recorded controller. Some braking may be useful even when the controller did something else.

The fallback prevents positive throttle during a detected outage. It can still coast when the controller requested braking. Memory repair missed fewer brake requests than Basic repair but applied 15 more extra brakes. The live test above measures what happened once those choices could change the next image.

## Did it meet the targets?

The [test plan](../evidence/robust10/plan.json) made valid finishes the deciding measure. The targets below give extra context. A lower time is faster. Both time comparisons use paired valid laps. The median hides the cost of failures. Over all 30 starts, the fallback covered an average of 94.1% of the timed lap on the road. Memory repair covered 69.2%.

| Memory repair | Target | Measured | Met |
| --- | ---: | ---: | ---: |
| Valid finishes with faults | At least 27/30 | 17/30 | No |
| Missed brakes on replay | Under 5% | 2.38% | Yes |
| Median clean time change | Under +1% | 0.00% | Yes |
| Median time change on valid fault runs | Under +3% | +0.03% | Yes |

## How closely did the paired drives match?

The policies had the same setup and schedule. In 11 pairs the cars had already issued different commands before the first camera fault. We cannot identify the cause from the saved states. In a check added after scoring, we kept only the **19 pairs with identical histories** through the first fault onset. The fallback still led **13 to 9**. The small time difference on common finishes is descriptive. We cannot attribute it to memory alone.

## What remains uncertain?

The schedules came from a previous drive on the training circuit. The same images and commands can identify a bend even when the policy receives no map. The three fits share a world model, a road network and the repair networks. We did not treat the 30 pairs as independent circuits or estimate a population win rate. The detector only saw scripted failures.

The next controlled test would give both repairs the same throttle limit as the fallback. We would keep all weights fixed and choose new schedules before testing. That would tell us whether the road estimates improve the drive when acceleration is held to the same rule.

[Inspect all pairs, speeds and detector counts](../evidence/robust10/README.md) · [Reproduce the comparison](../scripts/robust10/README.md)
