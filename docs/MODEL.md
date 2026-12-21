# How the LC26 driver works

[Project overview](../README.md) · [Watch the fastest lap](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/higher-target.mp4) · [Training instructions](../scripts/distill/fit.md) · [Experiments](HISTORY.md)

**The LC26 learns to drive by imitation using a world model and a separate view of the road.** The world model learns what can happen after a command. The driving policy learns which command to send. LibreCorsa runs the physics and decides whether the car finishes a valid lap.

At the [West Hill Hairpin](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.7.0/higher-target.mp4), the driver has to brake before the tightest part of the bend. A single image shows the road ahead. Earlier images and steering commands give context about how the car got there. The policy receives both kinds of information. We have yet to measure how much each contributes to the lap time.

## One driving decision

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
3. **Read the road.** On RISE, a [second camera network](../python/corsa_learning/visual_actor.py#L24-L59) processes rows 12–35 of the same image. It reads this 64 × 24 strip in both orientations, corrects the mirrored turn direction and averages the estimates. It predicts a signed bend and a target speed.
4. **Choose controls.** A learned transformation converts six inputs into 640 values. The inputs are a constant, bend, turn rate, speed error, target speed and measured speed. The code adds this vector to the normalized Dreamer state. The [actor](../python/corsa_learning/policy.py#L41-L63), the network that chooses controls, takes the mean of its action distribution. A pedal value of −0.75 requests 75% braking. A value of +0.75 requests 75% throttle.
5. **Drive.** LibreCorsa holds the request for 20 physics ticks of 2 ms. The next update uses the command actually sent. The simulator waits for Python. We get 25 decisions per simulated second. Real-time driving would require the full loop to finish each decision within 40 ms.

The actor receives no coordinates, map, track identifier, lap clock, distance, future image or teacher command. Visual landmarks and action history can still reveal where the car is.

## Where Dreamer predicts the future

[DreamerV3](https://www.nature.com/articles/s41586-025-08744-2) is a reinforcement learning algorithm. Its **world model** predicts later states. Its **actor** chooses actions. Its **critic** estimates future reward to help train the actor. Here the initial reward adds on-road progress and subtracts 10 on terminal failure. [Reward code](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/src/lib/research/bridge.ts#L119-L158)

Consider a brake command. Before seeing the next image, the RSSM can predict a distribution over possible next states. This is the **prior**. After seeing the image, it can estimate the state with that new evidence. This is the **posterior**. Training encourages these distributions to agree while retaining enough detail to reconstruct the observations.

| When | What the code does |
| --- | --- |
| [Initial Dreamer training](../vendor/dreamerv3/dreamerv3/agent.py#L156-L215) | The actor and critic learn from imagined sequences of 15 steps, or 0.60 s of simulation time. Future states can stay in numerical form. |
| [World model fine-tuning](../scripts/distill/fit_world.py#L53-L67) | Recorded actions and observations train the encoder, the [RSSM’s state predictions](../vendor/dreamerv3/dreamerv3/rssm.py#L75-L133) and the decoder that reconstructs images and motion. |
| [Driving](../vendor/dreamerv3/dreamerv3/agent.py#L115-L135) | The RSSM updates its state with the latest observation. The actor uses that state and the road estimates to choose one command. It does not simulate and rank alternative manoeuvres. |
| [Forecast test](../scripts/distill/fit_probe.py#L44-L56) | After 32 observed steps, Dreamer imagines 32 more states using recorded commands and no new observations. The decoder produces 1.28 s of images and motion for comparison with what happened. |

The [predicted and actual footage](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.6.0/forecast.mp4) tests a recorded action sequence. It cannot show what would have happened if the driver had braked earlier.

## What the driver learned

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

The three settings share the same trained world model and actor. The names in parentheses match the recordings.

| Setting | What changed | Measured result |
| --- | --- | --- |
| RISE baseline (*Early Brake*) | Camera targets include an 11 m braking margin during training. | [1:48.464 on RISE](../evidence/limit/README.md) |
| RISE speed adjustment (*Higher Target*) | Scale the difference from 72 km/h by 1.04. A 252 km/h target becomes 259.2. Lower targets below 72 decrease slightly. No further training. | [1:47.380 on RISE](../evidence/speed/README.md) |
| Road-edge guidance (*Road Edges*) | Replace the camera estimator with [road boundaries in three image rows](../scripts/transfer6/camera.py), a fitted bend estimate and a speed rule bounded to 75.6–115.2 km/h. | [North Loop and South Loop](../evidence/transfer/README.md) both finished cleanly. Peak speed was about 107 km/h. |

The [original visual student](../evidence/distill/README.md) took 2:10.354. The 17.6% reduction spans several revisions. The last speed adjustment saved 1.084 s. The two new layouts each had one fixed start and shared the training roads’ appearance. The fastest RISE setting has yet to run on them.

## How accurate were the predictions?

On [39 clips from Motion 01](../evidence/distill/README.md#did-the-world-model-improve), every method had the same prediction horizon. Lower mean absolute error is better.

| Method | Speed error in km/h | Pixel error on a 0–255 scale |
| --- | ---: | ---: |
| Repeat the last observation | 15.22 | 21.26 |
| Before high-speed adaptation | 124.34 | 37.67 |
| After high-speed adaptation | 51.08 | 39.36 |

Fine-tuning reduced speed error and increased image error. Repeating the last observation won both comparisons. These results measure prediction quality on one circuit. They leave open how much the learned state improves driving.

The [camera resolution study](../evidence/resolution/README.md) asked a different question. On a reserved 1.4 km section, 64 × 64 gave the lowest target-speed error. Larger images helped some steering measures. That test used recorded frames. It did not establish the best resolution for racing.

Dreamer combines information across time through its recurrent state. The separate road network sees one frame at a time. A moving road boundary can reveal how fast a bend is approaching. If a narrow marking disappears in every resized frame, a decoder can only estimate what was there.

## Research and reproduction

[DreamerV3](https://danijar.com/project/dreamerv3/) describes learning from imagined futures. [Wayve’s MILE](https://arxiv.org/abs/2210.07729) studies learning a world model and an imitation policy together for urban driving. Our training stages and simulator differ. Our tests cover a single car on closed circuits.

- [Check the public records](../README.md#check-the-results) without a GPU.
- [Collect fresh laps and train a driver](../scripts/distill/fit.md). Use `--pace early-brake` for the RISE baseline. The default reproduces the earlier training recipe. [Speed calibration](../evidence/speed/README.md#reproduce-and-inspect) checks the archived weights and will reject a fresh fit.
- [Inspect previous studies](HISTORY.md), including failures and earlier driver versions. The public repository includes source, manifests and summary results. The original weights, recordings of each step and training archives remain private.
