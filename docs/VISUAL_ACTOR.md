# How the camera-assisted Dreamer driver works

Can a recurrent driver learn to steer a built-in LC26 from the game camera? The baseline and the visual actor share the same RISE-trained DreamerV3 world model. Both operate at 25 decisions per simulated second. Each produces two numbers. Steering controls direction. The sign of the pedal selects throttle or brake.

The visual actor adds a short path from the camera to the actor. Engineers call this a skip connection. The purpose is to retain precise road features that a small stochastic state might lose. The actor still uses the recurrent state. The comparison also changes the training data and imitation method. It cannot isolate the benefit of this one connection.

## What happens in one step

1. LibreCorsa renders its original 1280 × 720 canvas. The bridge resizes the entire canvas to 64 × 64. The LC26 and circuit use the same F1 2026 car physics and scene as the game.
2. Dreamer encodes the image, speed and yaw rate. Its recurrent state-space model (RSSM) combines that observation with the previous state and the previously executed action. The state has 512 deterministic values and 32 samples from four categories each.
3. A small convolutional network reads rows 12 through 35 of the same 64 × 64 image. It estimates how sharply to turn toward the road center and how much to reduce speed. It averages a normal and horizontally flipped view after correcting the turn sign. Both estimates can be wrong.
4. A learned projection combines these estimates and the measured motion with the normalized 640-value Dreamer state. The upstream Gaussian actor, `model.pol`, converts the combined vector into steering and pedal means. These are the only driving commands. It sends the selected action back to the recurrent state.
5. The game holds both commands through 20 physics ticks. Its own lap timer and track rules determine the result.

```mermaid
flowchart LR
    A[LC26 T-cam] --> B[64 × 64 RGB]
    B --> C[Dreamer encoder and RSSM]
    D[Speed and yaw rate] --> C
    B --> E[Learned camera estimates]
    D --> F[Learned projection]
    E --> F
    C --> G[Combined actor input]
    F --> G
    G --> H[Dreamer mean actor]
    H --> I[Steering and signed pedal]
    I --> J[LibreCorsa physics]
    I -->|Next step| C
    C -->|After the drive| K[Action-conditioned forecast]
```

No circuit ID, coordinates, lap position, map, racing line, future frame or teacher output enters the deployed actor. The selected action uses a sampled latent state and the actor distribution's mean. Simulation pauses between steps. Recorded footage plays at simulated speed.

## What we teach offline

The RISE demonstrations come from two teachers. The first uses the in-game route planner. The second follows a point near the road center. It uses the pose and map only during collection and offline labeling. The original teacher demonstrates a path near both track edges. The centerline teacher demonstrates a slower route with more space on either side.

| Dataset | Actions | Use |
| --- | ---: | --- |
| Two clean planner laps | 11,624 | Native Dreamer replay and first baseline imitation |
| Two planner laps with brief steering disturbances | 11,624 | Off-center views for the visual estimator and actor |
| One road-center lap | 6,982 | Centered views and ordinary steering |
| Two road-center laps with lateral target pulses | 13,972 | Displaced views and return to center |
| Total | 44,202 | Seven demonstrations of one course |

The image estimator trains on 18,606 observations from the middle two rows. The visual actor trains on 32,578 observations from the last three rows. The first three native updates use a separate 623-observation bootstrap. The next 1,000 native updates use replay with the clean planner laps. Actor fitting starts from that 1,003-update checkpoint, before the baseline's separate imitation stage.

For every training observation we ask what the road-center teacher would have requested **at the recorded pose**. It can give a different command from the one that produced the next frame. For example, during an imposed right turn the new target may already call for left steering. This is counterfactual labeling. The world model receives only the actual action history. The trained actor never imitates a forced disturbance. The [joint sequence candidate](SEQUENCE_IMITATION.md) excludes those rows entirely from its imitation loss.

The camera estimator trains for 4,000 updates with extra samples from slower corners. The visual actor trains for 4,000 separate imitation updates. It fits the actor mean and the new projection. The other native model parameters stay fixed. These are assisted learning runs. They do not establish that unassisted reinforcement learning can finish the course.

## Reproduce the visual branch

Follow [Run the game](RUN_GAME.md) through `runs/worldmodel` in step 3. Use all four datasets from step 2. Keep the same game URL, Python environment and pinned app. If you trained on another machine, copy the full `runs/worldmodel` directory and the three datasets below to this checkout. The actor fit and evaluation use JAX on the CPU here. Chromium still uses hardware graphics. Use a new output directory for each attempt.

```sh
python -m corsa_learning.fit_camera --dataset runs/recovery --dataset runs/center \
  --output runs/camera --updates 4000 --seed 367
python -m corsa_learning.fit_visual_actor --source-run runs/worldmodel \
  --dataset runs/recovery --dataset runs/center --dataset runs/center-recovery \
  --camera runs/camera --logdir runs/visual --platform cpu --updates 4000 --seed 367
python -m corsa_learning.evaluate --backend game --tracks rwanda_official_short \
  --platform cpu --checkpoint runs/visual/ckpt --logdir runs/visual-rise \
  --episodes 1 --seed 0 --max-episode-steps 9000 --initial-speed-mps 5 \
  --action-readout mean --predictions --prediction-start-steps 0,400,800,1200,1600,2000
python scripts/evidence/annotate_game.py runs/visual-rise/episode-000
python scripts/evidence/game_forecasts.py runs/visual-rise/episode-000 \
  --output runs/visual-rise-futures.mp4
```

Open `runs/visual-rise/episode-000/annotated-native-canvas.mp4` to see the game recording with timing, controls and camera input. The separate forecast video requires at least one complete prediction window. Keep `runs/visual-rise/evaluation.json` for the [frozen test procedure](HELDOUT_EVALUATION.txt).

The exported checkpoint includes the new projection and camera network inside the hashed agent file. It supports evaluation only. Use the project evaluator to load the visual path. An upstream-only evaluation would omit that path. The software checks that the run record and the checkpoint agree. Only open trusted checkpoints because they contain Python pickle data.

For the first visual fit, the frozen camera-training source was `3be1856`. The actor fit and first evaluation used `afd13dc`. Record the exact source and runtime for replications. Different GPUs, browser versions, numeric precision and stochastic posterior draws can change the trajectory.

## Interpret the evidence

A reference lap checks the simulator. A trained RISE lap checks driving on the same course. Only the reserved Spielberg test measures performance on a separate venue. Predictions use the recorded actions from each drive, with 32 observed and 32 predicted images per complete window after the saved recurrent context. They measure open-loop forecast error. The agent does not search those videos for the best control.
