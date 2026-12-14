# Dreamer learner

For the built-in LC26 and original LibreCorsa circuits, use the [game training guide](../docs/RUN_GAME.md). It covers data collection, validation, training, camera recording and evaluation. The original app requires `--backend game`.

## Earlier simplified experiment

The `--backend sim` examples below use the generated courses and simplified graphics of v0.1.0.

This adapter trains the pinned native DreamerV3 model from pixels and two car measurements. It is not a pretrained racer. Dreamer learns a recurrent world model and trains its actor on imagined futures. At execution, the actor samples an action from the observed history. It does not run an online action search.

Use Python 3.11 in an isolated environment. Run these commands from the repository root after cloning with `--recurse-submodules`. The committed track pack is ready to use. Generate and validate additional tracks only when you need them. The source pin and MIT license are in `vendor/dreamerv3`.

```sh
npm ci
npm run build:renderer
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r python/requirements.txt
```

The requirements select CUDA 12 JAX on Linux and CPU JAX on macOS. Fully resolved Python3.11 snapshots are available as `python/requirements-macos-arm64.lock` (Apple Silicon, CPU JAX) and `python/requirements-linux-cuda12.lock` (Linux x86_64, CUDA JAX). Use the matching lock in place of `requirements.txt` to reproduce its package versions. The Linux snapshot passed native Dreamer and real camera checks on an RTX3090 with NVIDIA driver580.178.04. It still requires a compatible host driver and Chromium system libraries. Set `PYTHONPATH=python` for the module commands below. On macOS, use `--platform cpu` for JAX. The camera can still render on the Apple GPU.

```sh
PYTHONPATH=python python -m pytest tests/learning -q
PYTHONPATH=python python -m corsa_learning.train --backend mock --model debug --platform cpu --steps 128 --max-updates 3 --logdir runs/mock-smoke
```

Check the earlier simplified environment on macOS or another CPU JAX host.

```sh
PYTHONPATH=python python -m corsa_learning.train --backend sim --model debug --platform cpu --tracks oval_train_001 --random-start --steps 128 --max-updates 3 --logdir runs/sim-cpu-smoke
```

Use the CUDA platform on a configured Linux GPU host:

```sh
PYTHONPATH=python python -m corsa_learning.train --backend sim --model debug --platform cuda --tracks oval_train_001 --random-start --steps 128 --max-updates 3 --logdir runs/sim-smoke
```

The mock check only tests the training software. The debug model has very few parameters. Neither check establishes driving skill. Both save a real Dreamer checkpoint and a JSON summary. A fresh run also saves `initial-ckpt` for an untrained baseline with the same initialization. `--resume` restores model, optimizer, replay, and step count from the same run. A resumed simulator starts a new episode; it does not restore a half-complete physics episode. `--steps` and `--max-updates` are total run limits, including restored counts. Resume requires matching model and environment arguments. Metrics include elapsed loop time and the run's starting step for throughput checks.

To continue in a new directory, copy the complete learner directory first. Replay data is stored in `replay/*.npz`, separate from the checkpoint files. A checkpoint-only copy supports evaluation but cannot restore the training replay.

Random-start training mixes the base seed and episode index with NumPy `SeedSequence`. This prevents adjacent simulator seeds from selecting almost identical track positions. Checkpoints preserve the next reset index; a resumed run starts a new physics episode with the next seed. The early10k pilot used adjacent raw seeds and had narrow start coverage. Its recorded transitions remain valid replay data, but they do not show broad track exploration. Legacy single-environment checkpoints recover the next index from episode and resume records. Source-history segments identify the old method and the corrected method. Fixed-start evaluation keeps its original seed schedule.

After the small checks, profile a real pilot:

```sh
PYTHONPATH=python python -m corsa_learning.train --backend sim --model size1m --platform cuda --tracks oval_train_001 --random-start --steps 10000 --train-ratio 32 --logdir runs/oval-pilot
PYTHONPATH=python python -m corsa_learning.evaluate --backend sim --platform cuda --checkpoint runs/oval-pilot/ckpt --tracks oval_train_001 --episodes 3 --predictions --logdir runs/oval-eval
```

The policy receives `image: uint8[64,64,3]` and `proprio: float32[2]` (speed in m/s, yaw rate in rad/s), plus native Dreamer reward and episode flags. It receives no map or teacher action. Actions are `[steer, signed_pedal]` in `[-1,1]`. One action advances exactly 40 ms. Each observation comes from the resulting authoritative state. Training can randomize the start position. Evaluation uses the fixed start, with the recorded rolling initial speed (default 5 m/s). The teacher is disabled. The agent has no separate speed cap.

The renderer can start automatically or use `--renderer-url`. An observation must have the same physics `tick` and `step_id` as its image. Camera and transport failures stop the run. `is_terminal` is false at a time limit and true at a genuine terminal event. Privileged diagnostics stay outside the policy observation.

Evaluation writes each actual trajectory, requested actions, simulator states, return, lap count, latency, and checkpoint hash. It resolves one checkpoint path and loads and hashes that exact checkpoint. Video frames are the real sensor pixels, enlarged with nearest-neighbor scaling. The policy still samples in upstream `mode='eval'`; the manifest states this. Each episode uses an explicit policy random-number counter schedule, independent of the training counter. The policy seed and counter are recorded, so paired checkpoint comparisons use the same random inputs. Physics waits for each action, so latency does not silently change simulator time.

The default `--action-readout sample` keeps native action sampling. An explicit `--action-readout mean` uses the actor distribution's mean after the same native recurrent observation update. The selected mean is then fed into the next recurrent transition. The posterior latent state still samples. Report the two readouts separately; a mean-action result is not a sampled-policy result. The caption and evaluation metadata record the readout.

Sampled trajectory arrays contain the raw Gaussian proposals, which can exceed the control bounds. Both the environment and the native recurrent model clip each component to `[-1,1]`. The next observation's `states.json` record contains the bounded control in `state.requested_action`. Mean-readout arrays already contain bounded controls. Do not call raw sampled values exact executed controls.

The prediction video comes from native `Agent.report`. It first observes half of one contiguous recorded sequence, then predicts the second half using the **same recorded future actions**. It does not see future images. It compares actual pixels with decoded model predictions at their native resolution. The report gives the exact observation and action indices. A 64-step report has 32 observed steps and 32 predicted steps (1.28 seconds at 25 Hz). The visualization is a diagnostic, not proof of control skill.

Demonstration-assisted experiments have a separate data path. The collector uses a labelled privileged centerline controller on TRAIN tracks only. It saves actual camera frames, car measurements, executed actions, rewards, and episode flags. Map data and controller diagnostics stay in hashed sidecar files. These laps demonstrate the controller and simulator; they are not learned driving results.

```sh
PYTHONPATH=python python -m corsa_learning.collect --logdir runs/reference-data --tracks oval_train_001 --episodes 5 --seed 1000
PYTHONPATH=python python -m corsa_learning.offline --source-run runs/oval-pilot --dataset runs/reference-data --logdir runs/oval-demo-stage --platform cuda --updates 1000
PYTHONPATH=python python -m corsa_learning.evaluate --backend sim --platform cuda --checkpoint runs/oval-demo-stage/ckpt --tracks oval_train_001 --episodes 3 --predictions --logdir runs/oval-demo-eval
```

The offline command copies the complete source learner into a new directory. It validates dataset hashes, TRAIN labels, time indices, and action alignment. It computes recurrent replay entries with the demonstrated action that produced each next image. It then performs normal Dreamer updates on the combined replay. This updates the world model, actor, and critic. It does not add a behavior-cloning loss or feed reference actions into evaluation. Native replay first consumes its queue of newly imported sequences, then samples stored sequences uniformly. This is not a fixed demonstration sampling ratio.

Imported demonstrations and offline updates have separate counts. They do not increase the online environment-step counter. Source history, reset counters, and the original learner remain intact. Use `train --resume` on the new learner to continue online, with the original model/environment arguments and a larger total `--steps` limit. The demonstration label remains in later run and evaluation records. A successful software check does not establish that this procedure will improve driving.

An optional behavior-cloning stage trains only the actor on frozen Dreamer recurrent features. Behavior cloning means fitting the reference controller's recorded actions. This is a different training objective from ordinary Dreamer reinforcement learning (RL). Each target action follows its current image and complete preceding action history. Final zero actions are excluded because they were never executed. The world model, critic, native optimizer state, replay, and reset counters stay unchanged. Each invocation starts a fresh separate Adam optimizer from the source actor weights. The cumulative `behavior_cloning_updates` counter records all BC stages.

```sh
PYTHONPATH=python python -m corsa_learning.behavior_clone --source-run runs/oval-demo-stage --dataset runs/reference-data --logdir runs/oval-bc-stage --platform cuda --updates 1000 --batch-size 256 --learning-rate 0.0003
PYTHONPATH=python python -m corsa_learning.evaluate --checkpoint runs/oval-bc-stage/ckpt --logdir runs/oval-bc-mean-eval --platform cuda --tracks oval_train_001 --episodes 3 --predictions --action-readout mean
```

Use a stopped source learner. The command copies it before training. It checks frozen parameter and replay hashes, then writes an ordinary evaluation-compatible checkpoint. Report this result as a behavior-cloned actor using a Dreamer world model. Compare both sampled and mean readouts against the corresponding source-checkpoint readout. The native RL update count does not include BC updates. A later online RL resume retains the saved native optimizer moments; treat it as a separate experiment. Reference laps close to the centerline provide little evidence about recovery after a large driving error.

Recovery collection can add small, declared steering pulses to move the car away from the centerline. The reference controller then supplies recovery controls. For example:

```sh
PYTHONPATH=python python -m corsa_learning.collect --logdir runs/recovery-data --tracks oval_train_001 --episodes 10 --seed 1000 --steering-perturbation 0.25 --perturbation-steps 12 --perturbation-interval 125 --perturbation-warmup 25
```

This schedule applies a 12-decision pulse every 125 decisions, starting after 25 decisions. Pulse signs alternate. The manifest records the amplitude and starting-sign rule. Every executed action stays in the trajectory and recurrent history. Forced pulse actions are excluded from BC targets; only unforced reference controls are copied. The importer verifies this exclusion mask against the separate state records. This is labelled privileged recovery data, not learned driving. Ordinary world-model replay, when used, still includes all actual actions and resulting observations.

Use fixed track/seed lists for comparisons. Keep test tracks out of training and selection. Checkpoint selection uses validation tracks. Report full-lap success, return, failures, and latency on all attempts. A lap-success Wilson interval is included; a few episodes give a wide interval. A later experiment should use paired seeds and several independent training seeds before it makes a generalization claim.
