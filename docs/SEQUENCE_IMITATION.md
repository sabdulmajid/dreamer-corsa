# Joint sequence imitation

This optional command trains Dreamer's recurrent representation and actor together from validated actual-game RISE demonstrations. It is intended for a driver that fits isolated reference actions but loses control when its own actions change the next camera image. It does not establish better driving until a separate closed-loop RISE evaluation passes.

The command leaves the baseline training programs unchanged. It accepts a stopped native learner and writes a separate learner directory. It never starts a browser, steps a simulator, calls a teacher, or reads Spielberg data. It uses only the existing RGB image, speed, yaw rate, recorded actions, rewards, and episode flags. Privileged reference state stays in the dataset validation sidecars.

## Method

The native Dreamer encoder, recurrent state model, decoder, reward head, continuation head, and Gaussian actor receive gradients. The critic, slow critic, normalizers, native optimizer moments, native counters, replay files, and environment reset counters remain fixed.

The loss contains the pinned Dreamer world-model losses with their original scales. It adds native actor negative log likelihood, steering-mean squared error with weight 10, and pedal-mean squared error with weight 1. This is supervised joint training. It performs no new native Dreamer imagination policy/value update. Native RL counts therefore stay unchanged.

Each actor target gets weight `1 + 4 * min(abs(steer) / 0.1, 1)`. Two optional multipliers can give more weight to braking and slow turns. The braking condition is a negative pedal target. The slow-turn condition is observed speed below 16 m/s and absolute steering target at least 0.05. These conditions use no track position. Their default multipliers are 1. Any larger values must be recorded as a candidate setting, not a measured optimum.

Each batch lane reads a complete episode in contiguous chunks. Observation `t` is conditioned on the actual executed action `t-1`, including a chunk boundary. The recurrent state carries all earlier history. Gradients stop at each chunk boundary. That carried state was computed before the preceding parameter update. The next episode starts at its recorded reset. Padding has zero loss weight.

Forced recovery actions remain in the model's history. They are excluded from imitation. Terminal observations train the world model but have no actor target. Failed complete episodes remain eligible. The loader validates every requested dataset and rejects duplicate manifests, incomplete attempts, non-native data, held-out data, and an insufficient whole-episode size limit.

Each update draws a new stochastic posterior seed. There is no frozen feature cache. An optional mirror is chosen for the whole episode in each batch lane. It flips image width and negates yaw rate, target steering, and prior executed steering. Speed and pedal stay unchanged. This is a declared augmentation assumption; it is not a claim that all scene or vehicle details are symmetric.

The optimizer is separate Adam for the world-model and actor groups. Each group clips its gradient norm at 1. The default learning rates are `1e-5` and `3e-4`. Native optimizer moments remain unchanged even though model parameters change. A later online RL stage needs a separate decision about those moments.

## Command

Use one clean centerline dataset and the dataset with two complete centerline pulse episodes for the first proposed candidate. Keep the native racing-line datasets separate from this stage's imitation targets. Earlier source training remains fully recorded.

```sh
PYTHONPATH=python python -m corsa_learning.sequence_clone \
  --source-run /path/to/stopped-native-learner \
  --dataset /path/to/clean-centerline \
  --dataset /path/to/two-pulse-centerline \
  --logdir /path/to/new-joint-learner \
  --platform cuda --updates 1000 --batch-size 4 --sequence-length 64 \
  --world-learning-rate 1e-5 --actor-learning-rate 3e-4 \
  --mirror-probability 0.5 --brake-row-weight 3 --slow-turn-row-weight 2 \
  --seed 1302
```

The weights 3 and 2 in this example are proposed candidate settings. Freeze them before the run. Repeat `--dataset` for each complete, validated RISE dataset. The output directory must not exist. The command copies the full source learner and records all imported manifest digests in freeze-compatible source-history segments.

Use the existing evaluator with `--action-readout mean` on RISE to test the output. The ordinary checkpoint loader refreshes the native policy parameters. Do not evaluate a live in-memory policy cache from this command. No learned Spielberg test is permitted before the separate frozen-test protocol is complete.

## Acceptance and records

`summary.json` must have `status: complete`, the requested `joint_updates`, unchanged native `updates`, and `new_updates: 0`. `behavior_cloning_updates` includes all earlier imitation updates plus this stage. `joint_supervised_updates` reports the cumulative joint subset separately. Each dataset appears under a source-history segment's `import.dataset_manifest_sha256`.

The source learner, copied replay, reset state, and frozen parameter hashes must match before and after. Metrics must be finite. The six selected parameter-group hashes show which values changed. JAX device memory counters are recorded when available. They exclude browser and other processes. CPU devices can report no allocator counters.

`sequence_metrics.jsonl` records each update, chunk positions, mirror flags, losses, gradient norms, and elapsed time. `sequence_optimizer.pkl` retains the separate optimizer, sampler, and recurrent state for audit. It does not enable automatic resume. An interrupted run saves its last accepted parameters and an explicit incomplete result. It must not be treated as a completed candidate.

The local tests use a tiny native Dreamer model and labelled fixture arrays. They check action-to-observation alignment, mirror transforms, forced-action masking, gradients into the encoder and recurrent model, frozen-state preservation, and normal checkpoint restore. A separate read-only check validates the real clean centerline dataset. These are software checks, not learned driving results or GPU throughput estimates.
