# Actual LibreCorsa integration

## RISE time trial

The [speed study](../evidence/pace/README.md) tests faster visual actors and a separate motion driver in the same game. See [how they train](RISE_PACE.md).

## Earlier camera experiment (v0.2.0)

The [camera-assisted Dreamer driver](VISUAL_ACTOR.md) completed two verified LC26 laps on RISE Motordrome Short. LibreCorsa timed **268.160 s** on the Mac and **268.162 s** on a WATcloud RTX 3090. The same frozen driver hit the barrier in three attempts on Spielberg Inner. See the [recordings, audits and forecast errors](../evidence/actual-game-v2/README.md).

The game runs in Chromium. [The fork](https://github.com/sabdulmajid/librecorsa/tree/910669354127b71c3905c8cae0d31aefb695532a) adds an opt-in [research bridge](https://github.com/sabdulmajid/librecorsa/blob/910669354127b71c3905c8cae0d31aefb695532a/src/lib/research/bridge.ts). The [Python environment](../python/corsa_env/game.py) steps the game and reads its camera and motion. [The policy](../python/corsa_learning/policy.py) supplies each steering and pedal command.

## Initial content and architecture

Start with the bundled LC26 Prototype and RISE Motordrome short layout. These assets are present in a normal upstream checkout. The desktop launcher serves the same browser game; it does not supply a second physics engine.

Use the original `LibreCorsaSimulator` and `DriveSession`, including their scene builder, vehicle rig, materials, lighting, camera, post-processing, physics surfaces, and game lap timing. Add an opt-in research interface to the original game. The interface sets analog controls and advances a declared number of fixed physics ticks. It must not replace the game scene or move the car along a saved route.

Keep simulation time independent of Python inference latency. Stop the wall-clock loop while research control is active. Disable unintended player input, autopilot, automatic recovery, public leaderboard submission, and usage reporting in research mode. Permit a labeled teacher only during demonstration collection.

## Ownership and gates

| Owner | Deliverable | Acceptance evidence |
| --- | --- | --- |
| Game integration | Original app with reset, action, fixed-step, camera, and state interface | Built-in car and track visibly render; controls move the physical car; time and reset checks pass |
| Learning and compute | Dataset collector, Dreamer training, frozen evaluation | Actual-game frames and executed controls align; teacher stays outside observations; learned actor supplies all evaluation actions |
| Independent audit | Asset identity, control provenance, valid full laps | Original assets and source hashes; game timing plus ordered route checks; no hidden teacher, teleport, or recovery |
| Project integration | Public source, videos, prediction comparison, reproduction | Fresh setup works; continuous game video agrees with saved observations and metrics; public links and hashes pass |

## Data and evaluation

Collect fresh demonstrations and recovery experience in the actual app. Keep RGB, executed actions, speed, yaw rate, rewards, and episode flags in the learner dataset. Keep route, world pose, teacher decisions, and asset identifiers in evaluator records outside model inputs. Label forced disturbances and exclude them from imitation targets while keeping their actions in recurrent history.

Keep demonstration learning, world-model learning, and actor learning separately counted. Do not present a behavior-cloned actor as a pure reinforcement-learning result. Do not assume the earlier Liana checkpoint transfers to the LC26, its camera, or the RISE circuit.

Freeze the model before each declared evaluation. A full-lap claim requires every control, an uninterrupted video, the game's lap result, route progress, departure/contact records, and a declared time limit. Keep all attempts. A completed trained-circuit lap and an unseen-circuit result are separate claims. RISE short and Grand Prix layouts share most of their geometry; they cannot establish transfer to a completely unseen venue.

## What the model learns

LibreCorsa remains the physical simulator. Dreamer's world model is a separate learned model. It compresses the camera image and recent motion into a recurrent state. From that state and an action, it learns to predict the next state, reward, and whether the episode will continue. Its decoder turns a predicted state into an image for inspection.

The actor chooses steering and a signed pedal command from the recurrent state. A positive pedal value applies throttle; a negative value applies the brake. During normal Dreamer updates, the actor and critic learn from short futures inside the learned model. The actor does not ask the native route planner for controls during evaluation.

The initial practical baseline uses demonstrations to reduce the amount of blind exploration. First, normal Dreamer updates learn from recorded native-game transitions. Then a separate behavior-cloning stage fits only the actor to the recorded reference actions, using frozen world-model features. This is **Dreamer with demonstration and imitation assistance**. Native Dreamer updates and imitation updates have separate counters. Later online reinforcement learning would be another declared stage, not an implied property of this baseline.

```mermaid
flowchart LR
    G[Original LibreCorsa game] -->|RGB, motion, reward| D[TRAIN episode dataset]
    P[Native reference planner] -->|Collection controls only| G
    D --> W[Dreamer world model and actor training]
    W --> F[Frozen checkpoint]
    F -->|Steering and pedal| E[Original game evaluation]
    E --> V[Continuous native video and lap proof]
    E --> A[Saved actual observations and actions]
    F --> Q[Predicted future images]
    A --> Q
```

The first full training candidate uses the upstream `size1m` configuration, 64 × 64 images, batches of eight 64-step sequences, and a 15-step imagination horizon. These are starting settings, not a claim that the model is optimal. Two clean RISE laps first check complete data coverage. Repeating the same native reset does not produce new start positions, even if the seed changes. Declared steering disturbances then supply recovery examples when needed. Their forced actions stay in world-model history but are excluded from imitation targets.

For unseen-venue evaluation, reserve the built-in Spielberg Inner course. Its official assets are fetched with the hash-checking [asset helper](../scripts/assets/README.md). Its isolated app branch permits evaluation and blocks reference collection. Freeze the checkpoint before this test. A failed test remains a result; it must not be relabeled as successful transfer or silently used to choose another checkpoint.

The prediction display observes an initial part of a recorded episode, then predicts later images using the actions recorded in that same episode. Compare its pixel error with a simple baseline that repeats the last observed image. A plausible video alone does not show accurate prediction. This display is a diagnostic of the learned model; the driver does not search over these video clips at run time.

## Compute and recording

Use a CPU job to install and build the static game export. Serve the exported `out/` directory with the loopback server in `scripts/compute/game_static_server.py`; `next start` does not serve this export. Check the actual `/play` HTML and car/track assets before allocating a GPU.

The GPU job runs Chromium for the original WebGL renderer and JAX for Dreamer. Each Python action advances exactly 40 ms of simulation time, regardless of inference latency. Collection saves 64 × 64 observations. Evaluation additionally records every original 1280 × 720 canvas frame at 25 frames per simulated second. Hardware rendering, CUDA, original asset loading, and a small train/reload/control cycle must pass before a longer run.

Native video is recorded during actor execution. The evidence viewer accepts an annotation only when its source video, state trace, frame index, checkpoint, and episode record agree. It keeps the original recording available. The native lap time excludes the out lap; episode time includes it.

## Current evidence

The original-game bridge is implemented. The first integration checks used fork commit `01b8062a8b6348764b4994b88f5424a0497c1728`. The current training pin is `910669354127b71c3905c8cae0d31aefb695532a`; it additionally waits for the original physical sky and its blue-noise resource before capture and fixes the research cloud seed at zero. The actual LC26 body and RISE scene load through the normal game renderer. The controlled browser smoke verified High graphics at 1280 × 720, no fallback geometry, no physics advance during 600 ms of idle time, exact 20 × 2 ms steps per action, and repeatable physical state after reset.

The model camera is the game's original `tv_pod` T-cam. The learner receives a declared whole-frame bilinear resize to 64 × 64; the full-resolution recording keeps the original aspect ratio. The racing line is off. React HUD and map overlays do not enter the canvas image.

An independent A/B test verified that asking the teacher for a suggestion does not change player physics or steering/TC/ABS state. The same held action then produces the same physical result with and without that query. A negative control detected the old hidden-state mutation.

A native reference controller completed a valid 222.992-second game lap, plus its out-lap. Independent review checked all 5,812 actions and 116,240 physics ticks. This reference check used the original cockpit camera; the final T-cam profile separately passed the control/reset smoke. Neither result is learned driving evidence.

See the [integration checks](../evidence/actual-game-integration/README.md) for the initial reference laps. The [learned-drive records](../evidence/actual-game-v2/README.md) cover the original scene, fresh RISE training, policy replay and the separate Spielberg test.
