# Can a world model learn to drive a new circuit?

The [v0.4 study](../evidence/distill/README.md) tested a different question. It measured whether training on faster laps of one circuit helped on two new venues. Both drivers failed to finish both venues. The proposal below would vary the number of training venues.

The [first LC26 experiment](../evidence/actual-game-v2/README.md) answers two different questions. The driver can finish its training circuit. It failed at the first bend on another circuit. The next useful experiment is to change the **diversity of training situations** while holding the number of recorded actions fixed. This is a proposal. It has no measured transfer result yet.

## What runs where

Use the browser as the engine. The desktop launcher serves the same game. Chromium can render the built-in scene without a display. The [game bridge](../scripts/compute/game_bridge.mjs) sends the actor’s controls into the normal drive session. The [Python environment](../python/corsa_env/game.py) checks track, car, clock and camera. The [evaluator](../python/corsa_learning/evaluate.py) asks the actor for a new command after each physics interval. A video file alone cannot supply the next image after a different steering choice.

Keep Chromium, the local web server and Python on one machine. On WATcloud, submit the [build and verification jobs](../scripts/compute/README.md) before collection. The CPU builds the game. A worker with a GPU checks WebGL and JAX, then records episodes or fits the model. Transfer completed episode files and small checkpoints between stages. A Mac can evaluate a saved checkpoint while another job trains. Queue time does not require an idle GPU or a browser session on a login node.

At the measured probe rates of 16.5 collection steps/s and 5.1 full-video steps/s, 44,202 actions would take about 45 minutes to collect once. A 7,000-step video would take about 23 minutes. These estimates exclude startup, queues and model updates. Run a fresh rendering and memory probe on any new cluster. Killarney and WatGPU have no measured result here. Recheck the account, scheduler, GPU allocation, local browser libraries and storage paths there before scaling.

## Separate the tests

1. **Control on familiar roads.** Preserve the current RISE run as a regression check. Record valid laps, failures and sector times. Score speed only for valid laps. Driving slowly to avoid contact is a trade-off. A stopped car cannot win.
2. **Transfer to different road geometry.** Treat Spielberg as exposed from now on. Group every layout of a venue together. RISE Short and Grand Prix share geometry. They cannot be independent train and test venues. Before adding other venues, verify each official asset, record its hash and confirm its original camera and physics. The [v0.4 profile](../scripts/distill/venues.md) added Sachsenring Short and Okayama Piper to the tested circuits. Count both venues as exposed in any follow-up. Reserve fresh venues before changing the models.
3. **Predictive accuracy.** Test forecasts on identical saved action sequences. Report reconstruction error, 40 ms through 1.28 s forecast error and a repeated-frame baseline. Compare performance on straights and corners. Hold out complete episodes. Adjacent frames from a single lap are too similar to form separate train and validation examples.
4. **Does memory help?** Compare a camera and motion policy, a recurrent Dreamer policy and the combined policy. Use the same demonstrations, control targets and action budget. Train each architecture separately. Removing a network input after training can detect sensitivity but cannot measure how a properly trained smaller model would drive.

## Proposed experiment and handoffs

| Owner | Work | Acceptance check |
| --- | --- | --- |
| Simulation | Add explicit profiles for independently named venues. Pin all layouts and hashes before any learned test. Keep the LC26, camera, weather and aids fixed. | A separate reviewer checks assets, reset, frame identity and physics time. Training code rejects reserved IDs. |
| Data | Compare RISE alone with three training venues at a fixed budget. Collect clean and perturbed driving. Balance by speed, turn direction, curvature, braking and recovery. | Every row maps an image to its executed action and next image. Mark forced inputs. Confirm learner tensors exclude map, pose, time in lap, track ID and teacher outputs. |
| Learning | Run a small common batch through every model. Fit each architecture with the same action budget and three training seeds. Select by validation completion, then progress and only then lap time. | Restore each checkpoint independently. Match the action convention and elapsed time. Record imitation, world-model and reinforcement updates separately. |
| Evaluation | Reserve a validation venue and two previously unused test venues. Declare the native start and any additional start conditions before testing. | Freeze model, app, data and protocol. Count all attempts. Report each venue and seed separately, including early terminations. Preserve raw video and controls. |
| Review | Replay the weights on saved observations and check every game sector, tick count and frame. | Publish each result with a continuous video, forecast comparison, model identity and failure classification. |

A small pilot can use one seed and one validation venue before the full comparison. Predeclare the final test only after the pilot works. Do not use the test venue to choose the next model. Track shortages, missing assets and unsupported builds should reduce the claimed scope explicitly.

## Data choices

Start with the [recorded RISE format](RUN_GAME.md). It supplies synchronized steering, signed pedal, camera frames, motion and terminal outcomes. Keep failed and recovery sequences for dynamics. Exclude forced disturbances from imitation targets unless a new valid target was computed at that pose. Separate files for privileged labels let the evaluator check progress without giving the driver a map.

For example, if a disturbance steers right while the recovery teacher recommends left, the world model must see right as the executed action. An imitation target can be left. Swapping them would teach the wrong physical transition.

For an external-data study, [NVIDIA Physical AI Autonomous Vehicles](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles) is a possible source of road-driving sequences subject to its access and usage terms. Keep it outside the game dataset. Check input calibration, timestamps and the target definition before comparing trajectories. The current project uses no external driving dataset.

## Which model to test next?

| Candidate | What it tests | Minimum additional work |
| --- | --- | --- |
| [DreamerV3](https://github.com/danijar/dreamerv3) | Whether useful latent dynamics and a camera-assisted actor transfer between circuits | Keep the verified bridge. Improve reconstruction on validation data and test more diverse training episodes. The current model began from fresh weights. |
| [DINOv2](https://github.com/facebookresearch/dinov2) | Whether pretrained image features help with road appearance | Freeze the image encoder and cache features from synchronized frames. Train a small action head or a recurrent dynamics model. If using larger images, give a from-scratch baseline the same resolution. |
| [TD-MPC2](https://arxiv.org/abs/2310.16828) | Whether planning over short candidate action sequences improves corner entry | Adapt observations, reward, termination and action limits. Measure planning latency. The original implicit world model has no image decoder, so compare control and progress first. |
| [NVIDIA Alpamayo R1 10B](https://huggingface.co/nvidia/Alpamayo-R1-10B) | Whether a pretrained road planner predicts useful racing trajectories | Add synchronized wide, telephoto and side views plus vehicle motion history. The published interface returns 64 future waypoints at 10 Hz. Fit a separate controller that tracks waypoints in the LC26. |

For Alpamayo, first benchmark trajectory error on held-out game clips. Convert to a common vehicle coordinate system and compare predicted positions at fixed times. The present single T-cam and 25 Hz control loop cannot directly supply the expected multi-camera sequence or consume a waypoint plan. New synchronized capture at the required times is preferable to copying the same frame into four views. Then evaluate closed-loop control on validation circuits. Only fine-tune after measuring where the frozen planner fails. An accurate offline trajectory does not guarantee a valid lap once the model changes its own future observations.
