# Environment contract

**Historical scope:** this document describes the simplified `sim` backend from `v0.1.0`. The original-game `game` backend uses the [actual-game contract](ACTUAL_GAME.md) and the fork's [research interface](https://github.com/sabdulmajid/librecorsa/blob/01b8062a8b6348764b4994b88f5424a0497c1728/docs/research-bridge.md). It does not use the separate sensor renderer below.

The simulator supplies a physical world. Dreamer learns a model of that world from camera observations and actions. Its learned model is separate from the simulator's physics engine.

The browser and desktop application use the same TypeScript simulator. The desktop launcher does not provide a different native physics engine. This project calls the physics core in Node and uses headless Chromium for camera images. Training runs independently in Python on a GPU.

```mermaid
flowchart LR
  subgraph Worker[Remote GPU allocation]
    Physics[Node physics on CPU] -->|Exact car pose| Camera[Chromium camera on GPU]
    Camera -->|RGB image| Env[Python environment adapter]
    Physics -->|Speed and yaw rate| Env
    Env -->|Current observation| Actor[Dreamer recurrent model and actor]
    Actor -->|Steering and pedal| Physics
    Env -->|Transition| Replay[Replay buffer]
    Actor -->|Action| Replay
    Replay --> Learner[Dreamer optimizer on GPU]
    Learner -->|Updated parameters| Actor
  end
  Env -->|Saved episode| Evidence[Evaluation files and videos]
  Evidence --> Viewer[Recorded browser viewer]
```

The simulator, camera, and learner stay on the same worker for the first runs. This avoids sending every training frame across the internet. GPU availability does not make the TypeScript physics run on the GPU. The browser renderer and JAX learner are the GPU workloads. Public playback uses saved files and does not require an active worker.

## Timing and control

- Physics step: 0.002 seconds, or 500 Hz.
- Action step: 20 physics steps, or 0.04 seconds, at 25 Hz.
- Action: float32 `[steering, signed_pedal]`, each in `[-1, 1]`.
- Positive steering means right. Positive pedal means throttle. Negative pedal means brake.
- Vehicle: upstream Liana physics. Automatic gearbox and clutch. Fixed `semi_pro` assistance: ABS, no traction control.
- Rolling start: 5 m/s by default. The starting speed must be recorded in every experiment.
- No wall-clock time, graphics frame rate, or network delay advances the physics.

These are direct physics ticks. They are not calls to the normal app's catch-up loop, which can clamp elapsed time.

## Observation

The policy receives a 64 × 64 RGB image and two values: speed in m/s and yaw rate in rad/s. Dreamer's native interface also includes reward and episode flags.

The policy does not receive track identity, global pose, lap progress, centerline, curvature, or teacher controls. Those values may be present in evaluator records. They must stay outside the observation encoder.

The sensor camera uses authoritative pose. It has no racing line, HUD, camera smoothing, or post-processing. The spectator camera is a separate output. A high-resolution spectator image is not the policy input.

## Process boundary

Each physics process owns one environment because the upstream track module has global state. The JSON-lines protocol uses one reply per request. Standard output contains protocol data only. Diagnostics use standard error.

Requests have `id`, `method`, and `params`. Implemented methods are `reset`, `step`, and `close`. A successful step returns state, reward, `terminated`, `truncated`, and evaluator information. Poses use position `[x,y,z]` and quaternion `[x,y,z,w]`. The renderer receives a path relative to `assets/tracks`, for example `oval_train_001/track.glb`.

The renderer binds only to loopback. It serves declared track assets and returns raw RGB. It must not expose local files outside its asset root.

## Episode boundaries

A reset creates a new car and track environment. It must not restore only the visible pose of an old car. That would leave hidden tyre or drivetrain state behind.

At reset, reward is zero and `is_first` is true. Task success or failure sets `is_terminal`. A time limit sets `is_last` but not `is_terminal`. The final observation remains in the sequence before the next reset.

Reward belongs to the action that leads to the returned observation. Upstream Dreamer manages its previous action. The adapter must not shift actions twice.

## Lap validity

A full lap requires a full route length, ordered route progress, and no disqualifying track departure or collision. Progress uses the projected route distance and checks physical displacement. It cannot award credit for a teleport or a non-finite state.

Lap time uses simulation time. Every evaluation records termination reason, progress, off-track time, and validity. A high reward is not evidence of a valid lap. Automatic recovery is disabled. The privileged built-in reference driver is explicitly labelled and excluded from learned-policy evidence.
