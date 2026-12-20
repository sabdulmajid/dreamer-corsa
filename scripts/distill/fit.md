# Distill a fast LC26 driver into DreamerV3

The motion teacher knows RISE in detail. The student has to predict a control from the current camera image, speed, yaw rate and Dreamer's recurrent state. It receives no lap clock, circuit ID, map, position, stored speed profile or teacher command during a drive.

## Train on new recordings

Follow [setup and data collection](../../docs/RUN_GAME.md) through step 2. In step 3 run only the bootstrap and offline commands. This creates `runs/worldmodel`. Keep the original game server available. Use Python 3.11 in the same environment, from the project root. Load only trusted local checkpoints.

```sh
export PYTHONPATH=python:.
export PATH="$PWD/node_modules/node/bin:$PATH"
bash scripts/pace/collect_fast.sh runs/fast
python scripts/distill/fit_fresh.py --runs runs/fast --source-run runs/worldmodel \
  --dataset runs/clean --dataset runs/recovery \
  --dataset runs/center --dataset runs/center-recovery \
  --logdir runs/distill
python -m corsa_learning.evaluate --backend game --tracks rwanda_official_short \
  --checkpoint runs/distill/student/ckpt --logdir runs/distill-rise \
  --platform cpu --episodes 1 --seed 1 --max-episode-steps 9000 \
  --initial-speed-mps 5 --action-readout mean --predictions \
  --prediction-start-steps 0,400,800,1200,1600,2000
```

Use a new output folder each time. For an initial pipeline check, add `--smoke` to the fit command and change its output folder. This reduces camera and actor fitting to four updates each. It does not produce the reported driver.

The fit command rechecks four new recordings with independent policy replay, clock, frame and control checks. It rebuilds the arrays from those recordings. Each stage runs in a separate process using a snapshot of the newly verified manifest. Direct invocation of the individual fitting scripts requires the [archived data identities](../../evidence/pace/high-speed-data.json). A fresh fit has different provenance and needs its own evaluation. The original frozen test protocol cannot certify new inputs.

## Train the faster profiles

To repeat the [v0.5 pace comparison](../../evidence/limit/README.md), add `--pace balanced`, `--pace late-brake` or `--pace attack` to the fit command. Save each fit and its evaluation in a separate directory. Use the same four verified motion runs and reference sets. The extra `--pace early-brake` option is the follow-up after two failed drives. The options change the training targets and numbers of updates. With no pace option, the commands above still use v0.4 settings. Before a full run, use both `--smoke` and the pace option.

For the [second speed experiment](../../evidence/speed/plan.json), use `--pace corner-exit` or `--pace sprint`. Corner Exit keeps Early Brake’s camera settings and changes the actor’s response to speed errors and bends. The measured experiment reused the Early Brake camera weights. A fresh fit rebuilds the camera and can differ. Sprint changes both the camera targets and actor feedback. Each profile makes 11,500 camera updates and 9,500 actor updates. The legacy IDs `a`, `b`, `c` and `d` remain available for archived scripts.

## What changed in v0.4

1. **World model.** On the recorded experiment, runs 02–04 supplied 7,439 transitions. The [dynamics fit](fit_world.py) made two passes in chunks of 32 observations, one lap per batch lane. Each image follows the command that led to it. The three model components that changed were the encoder, the recurrent state-space model and the decoder. The 156 supervised updates are separate from 1,003 earlier native Dreamer updates. The critic, reward head and reinforcement learning optimizer stayed fixed.
2. **Camera.** The [camera fit](fit_camera.py) used 51,641 images. It combined the fast runs with 44,202 slower reference and recovery examples. During training only, track distance aligned teacher speeds with other images. The target used 84% of the median teacher speed at that location, with a 66 m/s ceiling and limits for turning, braking and acceleration. Teacher steering, speed and yaw provided a curvature label. Slower examples used a road-center target. A small convolutional network learned to estimate both signals from an image crop over 9,500 updates.
3. **Actor.** The [control fit](fit_actor.py) trained Dreamer's mean action and a learned projection into its input for 8,500 updates. Each batch contained 16 direct teacher commands and 240 steering and pedal targets computed from camera estimates. Of the 240, 180 used modified speed and yaw values to teach feedback. Only observed commands entered the recurrent history. This is supervised distillation with engineered targets.
4. **Forecast check.** [The probe](fit_probe.py) reserved run 01, which uses the same track. It used all 39 complete, disjoint 64-frame windows. Each window supplied 32 observed frames and 32 future recorded commands. The model predicted the next 32 frames and motion values without future observations. The decoder's motion outputs use a signed logarithm. We invert it before calculating errors in physical units. The same three sampling seeds were used before and after training.
5. **Action sensitivity.** [The additional check](fit_check.py) runs the same windows on all four laps. It compares the recorded commands with commands rotated between windows. It keeps each command sequence intact. This measures whether the predictions respond to different controls. The true result of executing different controls would require new simulator runs. The full fit writes `runs/distill/generalization.json`. The smoke check skips this stage.

See `runs/distill/probe.json` for forecast errors and `runs/distill-rise/episode-000/native-canvas.mp4` for a new driving video. The forecast check can detect poor predictions on a different run of RISE. It cannot establish transfer to different road geometry. For that, reserve entire venues before selecting the driver. Keep failed attempts and report contact, departures and distance alongside any clean lap times.
