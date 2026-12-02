# Dreamer learner

This adapter trains the pinned native DreamerV3 model from pixels and two car measurements. It is not a pretrained racer. Dreamer learns a recurrent world model and trains its actor on imagined futures. At execution, the actor samples an action from the observed history. It does not run an online action search.

Use Python 3.11 in an isolated environment. Install `python/requirements.txt`. Linux selects the CUDA 12 JAX wheel. Set `PYTHONPATH=python` for commands from the repository root. Build the renderer and generate track assets first. The source pin and MIT license are in `vendor/dreamerv3`.

```sh
PYTHONPATH=python python -m pytest tests/learning -q
PYTHONPATH=python python -m corsa_learning.train --backend mock --model debug --platform cpu --steps 128 --max-updates 3 --logdir runs/mock-smoke
PYTHONPATH=python python -m corsa_learning.train --backend sim --model debug --platform cuda --tracks oval_train_001 --random-start --steps 128 --max-updates 3 --logdir runs/sim-smoke
```

The mock check only tests the training software. The debug model has very few parameters. Neither check establishes driving skill. Both save a real Dreamer checkpoint and a JSON summary. A fresh run also saves `initial-ckpt` for an untrained baseline with the same initialization. `--resume` restores model, optimizer, replay, and step count from the same run. A resumed simulator starts a new episode; it does not restore a half-complete physics episode. `--steps` and `--max-updates` are total run limits, including restored counts. Resume requires matching model and environment arguments. Metrics include elapsed loop time and the run's starting step for throughput checks.

After the small checks, profile a real pilot:

```sh
PYTHONPATH=python python -m corsa_learning.train --backend sim --model size1m --platform cuda --tracks oval_train_001 --random-start --steps 10000 --train-ratio 32 --logdir runs/oval-pilot
PYTHONPATH=python python -m corsa_learning.evaluate --backend sim --platform cuda --checkpoint runs/oval-pilot/ckpt --tracks oval_train_001 --episodes 3 --predictions --logdir runs/oval-eval
```

The policy receives `image: uint8[64,64,3]` and `proprio: float32[2]` (speed in m/s, yaw rate in rad/s), plus native Dreamer reward and episode flags. It receives no map or teacher action. Actions are `[steer, signed_pedal]` in `[-1,1]`. One action advances exactly 40 ms. Each observation comes from the resulting authoritative state. Training can randomize the start position. Evaluation uses the fixed start, with the recorded rolling initial speed (default 5 m/s). The teacher is disabled. The agent has no separate speed cap.

The renderer can start automatically or use `--renderer-url`. An observation must have the same physics `tick` and `step_id` as its image. Camera and transport failures stop the run. `is_terminal` is false at a time limit and true at a genuine terminal event. Privileged diagnostics stay outside the policy observation.

Evaluation writes each actual trajectory, requested actions, simulator states, return, lap count, latency, and checkpoint hash. It resolves one checkpoint path and loads and hashes that exact checkpoint. Video frames are the real sensor pixels, enlarged with nearest-neighbor scaling. The policy still samples in upstream `mode='eval'`; the manifest states this. Each episode uses an explicit policy random-number counter schedule, independent of the training counter. The policy seed and counter are recorded, so paired checkpoint comparisons use the same random inputs. Physics waits for each action, so latency does not silently change simulator time.

The prediction video comes from native `Agent.report`. It first observes half of one contiguous recorded sequence, then predicts the second half using the **same recorded future actions**. It does not see future images. It compares actual pixels with decoded model predictions at their native resolution. The report gives the exact observation and action indices. A 64-step report has 32 observed steps and 32 predicted steps (1.28 seconds at 25 Hz). The visualization is a diagnostic, not proof of control skill.

Use fixed track/seed lists for comparisons. Keep test tracks out of training and selection. Checkpoint selection uses validation tracks. Report full-lap success, return, failures, and latency on all attempts. A lap-success Wilson interval is included; a few episodes give a wide interval. A later experiment should use paired seeds and several independent training seeds before it makes a generalization claim.
