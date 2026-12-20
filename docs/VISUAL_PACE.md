# Faster visual actor on RISE

The first visual driver learned a 20 m/s cruise target. More training on that target would still teach it to lift near 72 km/h. The new driver learns different speeds on different parts of the course.

## What changed

The original seven RISE demonstrations supply 44,202 images with matching actions. The highest speed in that dataset was 93.2 km/h. The later [high-speed motion recordings](../evidence/pace/future-data.json) were separate. During **training only**, the pinned centerline and recorded pose supply two labels for each image.

- The target speed considers the tightness of the next turns, the distance available to brake, a braking margin, and the acceleration after each turn. The targets repeat across the start line. A higher ceiling permits more speed on straights. It does not force the car to reach that speed.
- The steering target uses the direction of a point ahead on the road center. At higher target speeds it looks farther ahead. The camera network estimates this curvature and the target speed from a crop of the original 64 × 64 image.

The actor then learns how to respond to the camera estimates, current speed and yaw rate, and the state from DreamerV3. Yaw rate measures how fast the car rotates. Three quarters of the training pairs vary speed and yaw to teach responses to overspeed, late braking and turning errors. The recurrent state uses the previous actions that the game actually executed. These alternative motion inputs are only for training the actor. They cannot replace observations of how the car actually behaves at high speed.

The native world model stays fixed at 1,003 updates. This is supervised training with engineered speed and steering targets. The policy receives no track coordinates, timing, route, steering reference or forced control at evaluation. Its steering and pedal come from Dreamer’s trained mean actor. The browser has no extra speed limiter. The true test is a new drive under the normal physics.

## Reproduce

Use the original RISE environment from [the game instructions](RUN_GAME.md). Complete the four collection commands and stop the first training sequence after the offline world model. The commands below use Python 3.11 with the CPU JAX setup.

```sh
export PYTHONPATH=python
python scripts/pace/fit_pace_camera.py \
  --dataset runs/clean --dataset runs/recovery --dataset runs/center --dataset runs/center-recovery \
  --output runs/camera35 --updates 7500
python scripts/pace/fit_pace_actor.py --source-run runs/worldmodel \
  --dataset runs/clean --dataset runs/recovery --dataset runs/center --dataset runs/center-recovery \
  --camera runs/camera35 --logdir runs/actor35 --updates 6000 --platform cpu
python -m corsa_learning.evaluate --backend game --tracks rwanda_official_short \
  --platform cuda --checkpoint runs/actor35/ckpt --logdir runs/eval35 --episodes 1 --seed 1 \
  --max-episode-steps 9000 --initial-speed-mps 5 --action-readout mean --predictions \
  --prediction-start-steps 0,400,800,1200,1600,2000
python scripts/pace/check_feedback.py --run runs/actor35 \
  --episode runs/eval35/episode-000 --output runs/feedback35.json
```

For a local CPU evaluation, replace `--platform cuda` with `--platform cpu`. The published evaluations use a WATcloud RTX 3090.

The second candidate uses the same data and seed. Change the camera output to `runs/camera55` and supply `--updates 10000 --max-speed-mps 55 --lateral-accel-mps2 13 --brake-mps2 8 --reserve-m 14 --acceleration-mps2 8.5`. Point the actor at that camera, train for 8,000 updates and use fresh output folders. Several settings change together. The comparison cannot isolate the effect of changing the speed ceiling.

## Feedback check

The last command replays each mean decision on the CPU with the original image, motion and Dreamer state. For an RTX recording small differences arise from GPU and batched CPU arithmetic. The script rejects a maximum error above 0.01 on either control. Use the independent exact GPU replay to establish the original commands.

For each recorded state, the check then changes the speed input by −2 or +2 m/s. More braking or less throttle should reduce the signed pedal at the higher speed. A separate comparison adds −0.1 or +0.1 rad/s to the rightward yaw input. A smaller steering command at higher rightward yaw indicates damping. These measurements isolate the direct response to each input. They do not measure performance over an alternate lap.
