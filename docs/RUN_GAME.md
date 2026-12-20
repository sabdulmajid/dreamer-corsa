# Train and test with the original LibreCorsa app

Use this guide for the built-in LC26 and RISE Motordrome Short. The browser runs the game, including its normal vehicle physics, camera and WebGL graphics. The desktop launcher also serves this game. Headless Chromium makes it possible to control the game and record its canvas on a GPU server without a monitor.

Use `--backend game` for training and evaluation. The historical `sim` backend runs the simplified experiment. The two have separate datasets and weights.

**For the newer speed study**, start with [the training guide](RISE_PACE.md). It links back here for common setup and data collection.

**To reproduce the v0.2.0 camera-assisted driver**, complete steps 1 and 2, then run the first two commands in step 3. Continue with [the visual actor](VISUAL_ACTOR.md#reproduce-the-visual-branch). The last command in step 3 and the evaluation in step 4 test the earlier baseline.

## 1. Check the camera and clock

Use Git, Node.js 24 with npm, Chrome and Python 3.11. Start in a new checkout. The project lock file installs a local Node binary. Install dependencies inside the game checkout. Next.js can reject links to a different checkout.

```sh
git clone --recurse-submodules https://github.com/sabdulmajid/dreamer-corsa.git
cd dreamer-corsa
npm ci
export PATH="$PWD/node_modules/node/bin:$PATH"
npm --prefix vendor/librecorsa ci
NEXT_PUBLIC_HOSTED_CONTENT=0 NEXT_PUBLIC_ONLINE_API='' NEXT_TELEMETRY_DISABLED=1 \
  npm --prefix vendor/librecorsa run dev -- --hostname 127.0.0.1 --port 3015
```

Keep the server running. Open a second terminal in the project root. Use an installed Chromium executable. The example uses macOS. On Linux, set `CORSA_CHROME_PATH` to the executable on that host.

The Python modules load from `PYTHONPATH`. Keep this terminal open for the commands below. The requirements select CPU JAX on macOS and CUDA 12 JAX on Linux. For a fixed package set, replace `python/requirements.txt` with [the Apple Silicon lock](../python/requirements-macos-arm64.lock) or [the Linux x86-64 CUDA lock](../python/requirements-linux-cuda12.lock).

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r python/requirements.txt
export PYTHONPATH=python
export CORSA_CHROME_PATH='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
export CORSA_GAME_URL='http://127.0.0.1:3015/play?sim=main&lc26engine=rigid&track=rwanda_official_short&research=1'
python scripts/compute/game_smoke.py --out runs/check --steps 50
```

Inspect `runs/check/frame-00000.png` and `runs/check/native-canvas.mp4`. Expect the green LC26 halo, front wheels, RISE pit straight and sky. This short check uses constant throttle. It measures software behavior only. Use `--require-nvidia` on a CUDA worker. The training environment stops if the car, track, graphics profile, sky or physics clock differs from the declared configuration.

## 2. Collect the data

Use the bundled RISE course to generate all training data. The baseline needs only `runs/clean`. The visual actor uses all four datasets. Generate each dataset once. Use new output directories for additional attempts.

```sh
python -m corsa_learning.collect_game --game-url "$CORSA_GAME_URL" \
  --episodes 2 --seed 1000 --logdir runs/clean
python -m corsa_learning.collect_game --game-url "$CORSA_GAME_URL" \
  --episodes 2 --seed 1302 --steering-perturbation .06 --perturbation-steps 6 \
  --perturbation-interval 72 --perturbation-warmup 85 --logdir runs/recovery
python -m corsa_learning.collect_game --game-url "$CORSA_GAME_URL" \
  --controller centerline --episodes 1 --seed 2000 --max-episode-steps 9000 \
  --logdir runs/center
python -m corsa_learning.collect_game --game-url "$CORSA_GAME_URL" \
  --controller centerline --episodes 2 --seed 2100 --lateral-target-pulse-m 1.5 \
  --lateral-pulse-steps 60 --lateral-pulse-interval 125 --lateral-pulse-warmup 250 \
  --logdir runs/center-recovery
```

The first controller can use the game's route planner. The centerline controller can use RISE road geometry and car pose. Both are privileged teachers. The centerline pulse requests an offset in meters. Measure the actual displacement separately. Every episode starts from the game's fixed start. Two identical clean laps add little variety.

The original clean and recovery jobs had wall-clock limits of 1,200 and 1,800 seconds respectively. These examples use the default of no wall-clock limit so slower hosts can finish. The 9,000-action limit still applies. The [dataset records](../evidence/actual-game-v2/datasets.json) identify the original runs. New manifests can differ with runtime settings and source revisions.

Each directory has a manifest, compressed arrays and separate state records. Import the data with the validator to check the source hashes, timing, reset, real frames, motion, actions, exclusions and termination. It uses no browser.

```python
from corsa_env.game import GameEnv
from corsa_learning.demonstrations import dataset_episodes

for meta, episode in dataset_episodes('runs/clean', GameEnv().obs_space):
    print(meta['track_id'], meta['steps'], meta['valid_reference_lap'])
    print(episode['image'].shape, episode['action'].shape)
```

For 5,812 actions there are 5,813 observations. The first action moves the car from image 0 to image 1. The last row has no control target. Each action holds steering and a signed pedal for 20 physics ticks of 2 ms. Positive pedal applies throttle. Negative pedal applies brakes. Forced actions stay in the history that trains the dynamics model. The imitation loss excludes them. Never join the end of one lap to another reset. Keep all failed attempts in the records.

## 3. Fit the first candidate

The baseline uses fresh DreamerV3 weights and the two clean demonstrations. The commands below use CUDA. For a local CPU run, replace each `--platform cuda` in steps 3 and 4 with `--platform cpu`. Chromium still needs working WebGL graphics.

For remote execution, the game server, Chromium and Python must share the worker during collection, bootstrap and evaluation. The loopback URL points to that worker. Follow the [WATcloud job setup](../scripts/compute/README.md) for an allocated GPU. If you collect locally, copy the complete dataset directories to the worker at the same relative paths. Copy the full learner directory when moving between training stages. It includes configuration, replay and checkpoint files.

```sh
python -m corsa_learning.train --backend game --tracks rwanda_official_short \
  --platform cuda --model size1m --batch-size 8 --batch-length 64 \
  --steps 1600 --max-updates 3 --train-ratio 32 --max-episode-steps 9000 \
  --logdir runs/bootstrap
python -m corsa_learning.offline --source-run runs/bootstrap --dataset runs/clean \
  --platform cuda --updates 1000 --logdir runs/worldmodel
python -m corsa_learning.behavior_clone --source-run runs/worldmodel --dataset runs/clean \
  --platform cuda --updates 1000 --batch-size 256 --learning-rate .0003 --logdir runs/learner
```

The bootstrap creates the learner and verifies that updates work. Offline training replays real game observations and executed actions. Dreamer learns recurrent dynamics and trains an actor on imagined futures. Behavior cloning then fits that actor to reference actions with frozen world-model weights. Keep the update counts separate. A low training loss cannot show that a car completes a lap.

Two additional candidates use the original LC26 and camera. The [visual actor](VISUAL_ACTOR.md) adds continuous camera features to the recurrent state. The [joint training stage](SEQUENCE_IMITATION.md) tunes the encoder, world model and original actor together. Each guide specifies its starting checkpoint and data.

## 4. Drive and inspect the result

```sh
python -m corsa_learning.evaluate --backend game --tracks rwanda_official_short \
  --platform cuda --checkpoint runs/learner/ckpt --logdir runs/rise \
  --episodes 1 --seed 0 --max-episode-steps 9000 --initial-speed-mps 5 \
  --action-readout mean --predictions --prediction-start-steps 0,400,800,1200,1600,2000
python scripts/evidence/annotate_game.py runs/rise/episode-000
python scripts/evidence/game_forecasts.py runs/rise/episode-000 --output runs/rise-futures.mp4
```

The driver sees the resized game canvas, speed, yaw rate and its own action history. The actor selects its mean steering and pedal. The recurrent model still samples its internal state. Hardware latency changes the time to record the run. It cannot advance the car between actions.

Use `runs/rise/evaluation.json` for all attempts and `runs/rise/episode-000/native-canvas.mp4` for the unannotated game recording. The video includes the approach to the start line. A valid lap needs the game's finish event, three agreeing sector times and zero recorded departure or contact. Report the timed lap separately from total simulation time. An early failure can leave every forecast window unavailable. In that case the forecast command reports an error and creates no comparison video.

The comparison uses the first 32 observed frames after the recurrent context and predicts 32 future frames at 25 Hz. The forecast uses the recorded future actions. The last-observed-frame baseline repeats one image. A smaller mean absolute pixel error is better. These predictions diagnose the world model after the drive. They do not show the actor comparing alternative trajectories in real time.

Select the model on RISE. Then follow [the frozen Spielberg procedure](HELDOUT_EVALUATION.txt) to test an unseen venue. Publish all three outcomes, including failures. A RISE short-to-long transfer would share geometry and cannot answer the same question.

## Watch a new local drive

Use a trusted local checkpoint after the [visual training stage](VISUAL_ACTOR.md#reproduce-the-visual-branch). The public videos need no checkpoint. To drive a new lap, keep the environment from step 1 active and stop the earlier development server for this checkout. The launcher manages its own server.

```sh
python scripts/compute/drive_local.py --checkpoint runs/visual/ckpt --show
```

The command opens an isolated Chrome window. It loads the original LC26 on RISE, runs the frozen actor on the CPU and saves the recording. The browser needs hardware graphics. The live label shows speed and simulation time outside the game canvas. The policy cannot see the label. A first compile can take a minute. The window closes when the drive ends. Prediction export can continue after the last frame.

Omit `--show` for headless capture. Add `--steps 25` for a one-second software check. Each invocation uses a fresh directory in `runs/` and prints its location. The original recording is in `evaluation/episode-000/native-canvas.mp4` under that directory. A fresh simulation can differ from a recording even with the same random seed. The measured lap and transfer tests used the headless evaluator directly.
