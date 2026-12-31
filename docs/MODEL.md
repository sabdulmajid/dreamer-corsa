# How the LC26 driver works

[Project overview](../README.md)

[Run the original driver](../scripts/driver/README.md), [reproduce its training](../scripts/distill/fit.md) or [explore the experiments](HISTORY.md). [Download its 1:45.766 lap (MP4)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.8.1/rise-1.12-gpu.mp4).

**The LC26 learns to drive by imitation using a world model and a separate view of the road.** The world model learns what can happen after a command. The driving policy learns which command to send. LibreCorsa runs the physics and decides whether the car finishes a valid lap.

At the West Hill Hairpin, the driver has to brake before the tightest part of the bend. A single image shows the road ahead. Earlier images and steering commands give context about how the car got there. We tested [how memory changes the drive](STUDIES.md) and [whether it can replace missing road information](ROBUSTNESS.md). [Download the lap featuring West Hill (MP4)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/higher-target.mp4).

The [latest driver](../scripts/policy13/README.md) adds a racing-line estimate and combines the commands of two policies that share the same memory. It [completed three laps under 1:43](../evidence/policy13/README.md).

## One driving decision

The diagram follows the original RISE driver. See [how the two policies work together](../scripts/policy13/README.md#what-reaches-the-driver) for the changes in the latest release.

```mermaid
flowchart TD
    G[LibreCorsa LC26] --> I[64 × 64 RGB image]
    G --> M[Forward speed and turn rate]
    I --> E[Dreamer encoder]
    M --> E
    E --> W[Recurrent world model]
    P[Previous state and command] --> W
    I --> C[Road perception]
    C --> T[Bend and target speed]
    T --> F[Combine road estimates and motion]
    M --> F
    W --> A[Driving policy]
    F --> A
    A --> U[Steering and signed pedal]
    U -->|20 physics ticks| G
```

1. **Observe.** The [game interface](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/src/lib/research/bridge.ts#L45-L83) resizes the entire 1280 × 720 onboard view to 64 × 64 RGB pixels. It also sends forward speed in metres per second and yaw rate in radians per second. Yaw rate measures how quickly the car turns.
2. **Update memory.** Dreamer encodes the full image and motion. Its recurrent state-space model (RSSM) carries information forward using the previous state and command. It combines that history with the new observation. The resulting **latent state** is a compact description of the scene and motion. Our version has 512 recurrent values and 32 four-way choices represented by 128 entries, for 640 values in total.
3. **Read the road.** On RISE, a [second camera network](#how-the-road-network-reads-a-bend) processes rows 12–35 of the same image. It reads this 64 × 24 strip in both orientations, corrects the mirrored turn direction and averages the estimates. It predicts a signed bend and a target speed.
4. **Choose controls.** A learned transformation converts six inputs into 640 values. The inputs are a constant, bend, turn rate, speed error, target speed and measured speed. The code adds this vector to the normalized Dreamer state. The [actor](../python/corsa_learning/policy.py#L41-L63), the network that chooses controls, takes the mean of its action distribution. A pedal value of −0.75 requests 75% braking. A value of +0.75 requests 75% throttle.
5. **Drive.** LibreCorsa holds the request for 20 physics ticks of 2 ms. The next update uses the command actually sent. The simulator waits for Python. We get 25 decisions per simulated second. Real-time driving would require the full loop to finish each decision within 40 ms.

The actor receives no coordinates, map, track identifier, lap clock, distance, future image or teacher command. Visual landmarks and action history can still reveal where the car is.

## How the road network reads a bend

The same bend can call for more throttle on one lap and braking on another. The camera estimates a target speed from the road ahead. The policy compares it with the speed on the instrument panel.

The **convolutional neural network (CNN)** looks for the same pattern in many places. Its first layer slides each learned filter across the 64 × 24 strip in overlapping patches of 5 × 5 pixels. A filter sensitive to the change from grey asphalt to green grass could detect that boundary on either side of the road. The next two layers combine nearby responses over a wider area.

Each of the [three layers](../python/corsa_learning/visual_actor.py#L14-L34) halves the width and height. The resulting 8 × 3 grid holds 24 values per position. Two dense layers, with 64 and 16 units, combine those 576 values to predict [how sharply to turn and what speed to aim for](../scripts/distill/fit_camera.py#L89-L119).

We show the network [the strip and its reflection](../python/corsa_learning/visual_actor.py#L37-L43). A right bend becomes a left bend in the mirror, but the target speed should stay the same. This example uses illustrative values.

```python
# The first output is 100 times curvature in inverse metres, positive to the right.
# The second is target speed in m/s minus 20.
bend, speed_delta = 1.2, 8.0
mirror_bend, mirror_delta = -0.8, 10.0

# Turn the mirrored bend back before averaging. Speed has no direction here.
curvature = (bend - mirror_bend) / 2 / 100       # 0.01 per metre, a 100 m radius
target_speed = 20 + (speed_delta + mirror_delta) / 2  # 29 m/s
```

If the speedometer reads 32 m/s, the car is 3 m/s above the target. The [policy input](../python/corsa_learning/visual_actor.py#L46-L59) includes the speed error (−3 m/s) alongside the bend estimate and the car’s motion. A learned projection converts those inputs into 640 values and adds them to Dreamer’s normalized state. The policy chooses how much to brake or accelerate.

You can test the mirror calculation with a black image. Its reflection is identical, so the two bend estimates cancel exactly. The speed estimates survive the average. With the original 1.00 speed setting, the network [returned 226.5 km/h](../evidence/closed9/probe.json) on a blank image. Run `make probe` after [setup](../README.md#run-the-driver) to reproduce this result or [see how it affected braking](STUDIES.md#which-input-caused-the-missed-braking) on a recorded lap.

The [later racing-line network](../scripts/line12/README.md#what-changed) adds four more outputs. It estimates the car’s current offset from the instructor’s path and the position of that path 8, 16 and 32 metres ahead.

## Where Dreamer predicts the future

[DreamerV3](https://www.nature.com/articles/s41586-025-08744-2) is a reinforcement learning algorithm. Its **world model** predicts later states. Its **actor** chooses actions. Its **critic** estimates future reward to help train the actor. Here the initial reward adds on-road progress and subtracts 10 on terminal failure. [Reward code](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/src/lib/research/bridge.ts#L119-L158)

Consider a brake command. Before seeing the next image, the RSSM can predict a distribution over possible next states. This is the **prior**. After seeing the image, it can estimate the state with that new evidence. This is the **posterior**. Training encourages these distributions to agree while retaining enough detail to reconstruct the observations.

| When | What the code does |
| --- | --- |
| [Initial Dreamer training](../vendor/dreamerv3/dreamerv3/agent.py#L156-L215) | The actor and critic learn from imagined sequences of 15 steps, or 0.60 s of simulation time. Future states can stay in numerical form. |
| [World model fine-tuning](../scripts/distill/fit_world.py#L53-L67) | Recorded actions and observations train the encoder, the [RSSM’s state predictions](../vendor/dreamerv3/dreamerv3/rssm.py#L75-L133) and the decoder that reconstructs images and motion. |
| [Driving](../vendor/dreamerv3/dreamerv3/agent.py#L115-L135) | The RSSM updates its state with the latest observation. The actor uses that state and the road estimates to choose one command. It does not simulate and rank alternative manoeuvres. |
| [Forecast test](../scripts/distill/fit_probe.py#L44-L56) | After 32 observed steps, Dreamer imagines 32 more states using recorded commands and no new observations. The decoder produces 1.28 s of images and motion for comparison with what happened. |

The forecast uses a recorded sequence of commands. It cannot show what would have happened if the driver had braked earlier. [Download the predicted and actual footage (MP4)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/forecast.mp4).

## What the driver learned

This section covers the original driver. The [later policy training set](../scripts/policy13/README.md#where-the-training-targets-came-from) reuses some of the same laps. The two example counts overlap.

All RISE data came from the built-in LC26 on RISE Motordrome Short. A transition pairs the current observation and command with the next observation. Each sequence stops at the episode boundary. The full [data inventory](../evidence/showcase/README.md#training-data) identifies the runs and their uses.

| Recordings | Examples | Use |
| --- | ---: | --- |
| [Seven reference and recovery runs](../evidence/actual-game-v2/datasets.json) | 44,202 | Normal driving, steering disturbances and recovery toward the road center |
| [Three fast laps, Motion 02–04](../evidence/pace/high-speed-data.json) | 7,439 | High-speed dynamics, speed and bend labels, and control examples |
| **RISE camera training total** | **51,641** | **Ten recordings of one circuit** |
| [Arc Park and Switchback](../evidence/transfer/README.md#what-changed) | 5,363 | Separate road-edge estimator for the generated circuits |

### From the motion controller to the visual driver

1. **Learn from replay.** We started with fresh Dreamer weights. Three initial updates and 1,000 updates from replay trained the first world model, actor and critic. The replay used two clean reference laps. [Initial training](RUN_GAME.md#3-fit-the-first-candidate)
2. **Build a teacher.** The [motion controller](RISE_PACE.md#motion-training) estimates distance and heading from speed and turn rate. It follows a smoothed sequence of commands fitted to RISE and corrects deviations. It can memorize this circuit. Its best lap was [1:32.820](../evidence/pace/README.md).
3. **Adapt the world model.** We used Motion 02–04 for 156 updates in 32-step sequences. We kept the actor, critic and reward predictor fixed during this stage. We reserved Motion 01 for prediction tests on the same circuit.
4. **Teach the camera.** For the RISE baseline, we trained the camera for 11,500 updates. [Offline labeling](../scripts/distill/fit_camera.py#L38-L62) used median teacher speed by distance, road geometry and limits on acceleration, cornering and braking. The network learned to estimate the targets from pixels.
5. **Teach the controls.** With the world model and camera fixed, we trained the actor and the transformation that combines its inputs for 9,500 updates. Each [batch of 256](../scripts/distill/fit_actor.py#L33-L72) contained 16 teacher commands and 240 targets from [steering and speed correction rules](../scripts/pace/fit_pace_actor.py#L31-L62). For 180 of these, we varied the actor’s speed and turn rate inputs. The recorded history stayed intact.

This is **supervised distillation**. We transferred aspects of a track-specific controller to a driver that must estimate the road from images. The final training loss measured control errors. It did not minimize lap time directly.

## Which driver appears in each film?

The following settings share the same trained world model and actor. The names in parentheses match the recordings.

| Setting | What changed | Measured result |
| --- | --- | --- |
| RISE baseline (*Early Brake*) | Camera targets include an 11 m braking margin during training. | [1:48.464 on RISE](../evidence/limit/README.md) |
| RISE speed adjustment (*Higher Target*) | Scale the difference from 72 km/h by 1.04. A 252 km/h target becomes 259.2. Lower targets below 72 decrease slightly. No further training. | [1:47.380 on RISE](../evidence/speed/README.md) |
| Road-edge guidance (*Road Edges*) | Replace the camera estimator with [road boundaries in three image rows](../scripts/transfer6/camera.py), a fitted bend estimate and a speed rule bounded to 75.6–115.2 km/h. | [North Loop and South Loop](../evidence/transfer/README.md) both finished cleanly. Peak speed was about 107 km/h. |
| RISE 1.08 | Multiply the difference from 72 km/h by 1.08. A 252 km/h target becomes 266.4. | [1:46.518 on RISE](../evidence/speed8/README.md) on the RTX 3090. |
| RISE 1.12 | Use 1.12 instead of 1.08 in the same calculation. | [1:45.766 on the GPU](../evidence/speed8/README.md). [Off track after Turn 13](../evidence/speed8/README.md#why-keep-the-112-failure) in the Mac recording. |
| Faster road-edge guidance | Start the speed rule 2 m/s higher. Keep the original limits. | [5.254–6.322 seconds saved](../evidence/matrix8/pace/README.md) on the four known roads. |
| Automatic camera selection | Measure how well the pixels match pavement between green shoulders. Choose the original road-edge method or the 1.04 camera. | [Five clean development runs](../evidence/guidance8/README.md). Each kept its initial choice for the whole drive. |

The [faster automatic setting](../evidence/guidance8/fast/README.md) keeps the same selection rule. It combines the 1.08 camera with faster road-edge guidance. The two automatic configurations each finished all five familiar roads. No trial changed the camera method within a drive.

The [original visual student](../evidence/distill/README.md) took 2:10.354. Changes to the training targets, policy and speed calibration reduced that time across several revisions. On the GPU, moving from 1.04 to 1.08 saved 0.862 s. Moving from 1.08 to 1.12 saved a further 0.752 s without retraining. The [three original settings](../evidence/matrix8/README.md) each failed on at least one circuit. The two original test layouts each had one fixed start and shared the training roads’ appearance.

## How accurate were the predictions?

On [39 clips from Motion 01](../evidence/distill/README.md#did-the-world-model-improve), every method had the same prediction horizon. Lower mean absolute error is better.

| Method | Speed error in km/h | Pixel error on a 0–255 scale |
| --- | ---: | ---: |
| Repeat the last observation | 15.22 | 21.26 |
| Before high-speed adaptation | 124.34 | 37.67 |
| After high-speed adaptation | 51.08 | 39.36 |

Fine-tuning reduced speed error and increased image error. Repeating the last observation won both comparisons. These results measure prediction quality on one circuit. We tested the effect of memory on the [driver’s commands and lap outcomes](STUDIES.md) separately.

### Could the model tell the driver to brake less?

We replayed the same approach in the game and changed the pedal for eight decisions. The [braking study](../evidence/forecast8/README.md) compares the speed change in the game with the change Dreamer predicted. At West Hill, lighter braking left the LC26 9.26 km/h faster at 1.28 s. Dreamer predicted 0.32 km/h slower. Across eight changes, the average error in the predicted speed effect was 6.64 km/h. Predicting zero effect gave 6.58 km/h. We kept these forecasts out of control decisions.

You can [run a prediction check](../scripts/driver/predict.md) from fresh game frames. The model sees 32 observations, then predicts 32 more from the commands alone. A command sequence from a recorded drive answers a different question from changing the pedal in the simulator.

A [second study](../evidence/action9/README.md) compared 107 active pedal changes across nine recorded drives. Adding Dreamer’s imagined state to a motion regression reduced average speed-change error from 3.076 to 3.061 km/h. Dreamer’s own decoder had an error of 4.995 km/h. These models forecast the effect of proposed commands. The driver still selects one action at a time.

### What if the camera goes black?

The two networks read the same image. A [replay test](../evidence/memory9/README.md) let us change their inputs independently. With a black image, the road network estimates a straight road and a target of 226.5 km/h. On 42 recorded braking decisions, the drivers requested nearly full throttle even when Dreamer still received a clear image. The [input tests](STUDIES.md#what-did-the-average-miss) show why we need to measure missed braking separately from average error.

### How can the driver handle a damaged view?

We kept the world model, road network and three fitted driving policies fixed. A detector checks the incoming pixels. The **Simple fallback** holds the last usable image and cuts positive throttle while the detector raises an alert.

We trained two networks to estimate what the road network would have seen over the next 32 steps. **Basic repair** uses the last usable bend, target speed, car speed and turn rate. **Memory repair** also receives the 512 recurrent values from Dreamer at that step. Both supply estimates to the existing driving policy. The car can still accelerate, steer and brake.

The [camera fault study](ROBUSTNESS.md) explains how we formed the targets and scored the 132 simulator runs. [Download the comparison film (MP4)](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v1.0.0/camera-faults.mp4) to see how one bend went wrong.

### Would more pixels help?

The [camera resolution study](../evidence/resolution/README.md) asked a different question. On a reserved 1.4 km section, 64 × 64 gave the lowest target-speed error. Larger images helped some steering measures. That test used recorded frames. It did not establish the best resolution for racing.

Dreamer combines information across time through its recurrent state. The separate road network sees one frame at a time. A moving road boundary can reveal how fast a bend is approaching. If a narrow marking disappears in every resized frame, a decoder can only estimate what was there.

## Research and reproduction

[DreamerV3](https://danijar.com/project/dreamerv3/) describes learning from imagined futures. [Wayve’s MILE](https://arxiv.org/abs/2210.07729) studies learning a world model and an imitation policy together for urban driving. Our training stages and simulator differ. Our tests cover a single car on closed circuits.

- [Check the public records](../README.md#check-the-results) without a GPU.
- [Collect fresh laps and train a driver](../scripts/distill/fit.md). Use `--pace early-brake` for the RISE baseline. The default reproduces the earlier training recipe. [Speed calibration](../evidence/speed/README.md#reproduce-and-inspect) checks the archived weights and will reject a fresh fit.
- [Inspect previous studies](HISTORY.md), including failures and earlier driver versions. The public repository includes source, manifests and summary results. The [inference package](../scripts/driver/export_report.md) includes the encoder, dynamics, decoder, camera and actor. The full training checkpoints and original per-step recordings remain private.
