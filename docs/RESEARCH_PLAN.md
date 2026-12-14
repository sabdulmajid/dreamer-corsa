# Research and execution plan

This is the original plan for the historical generated-track experiment. For the built-in LC26, start with the [measured results](../evidence/actual-game-v2/README.md) and the [next transfer study](TRANSFER_STUDY.md).

The main question is: can a camera-based Dreamer driver complete a circuit whose geometry was excluded from training?

The visible result pairs a saved drive with actual Dreamer predictions. It also reports lap validity and time. This is a simulation study of visual control and generalization. It does not establish real-road autonomy.

## Why this design

DreamerV3 learns a recurrent latent state, which is a compact internal representation of recent observations and actions. It learns dynamics, reward, and continuation predictions. It trains an actor using trajectories imagined in that learned state. The actor controls the car at evaluation time.

The standard actor does not search many candidate videos on every control step. For the prediction comparison, the model first observes a recorded context, then predicts under the same future actions that produced the real continuation. This gives a meaningful comparison between predicted and actual images.

A pretrained road-driving model is not a drop-in replacement. Camera calibration, action or trajectory formats, vehicle dynamics, training domain, and required history can differ. Dreamer is the first method because its native learning loop fits the simulator and does not depend on an inaccessible driving dataset or checkpoint. The initial model is trained from scratch. The word “pretrained” must not be used for it.

## Data source and processing

The core dataset comes from online interaction with original generated circuits. Text definitions create closed roads using the existing LibreCorsa conversion tools. No manually downloaded track mod or external driving dataset is needed.

Each track has a stable ID, family, parent geometry hash, split, generator version, seed, source files, length, asset license, and file hashes. Validate closure, usable width, collider coverage, finite geometry, and route continuity before training. Reject a failed track rather than silently using flat fallback ground.

Keep derived variants of one base geometry in the same split. Mirroring, scaling, or recoloring does not create an independent test geometry. The first pack contains simple oval layouts for integration. It cannot support a claim about broad circuit generalization. Add mixed straights and turns before the main study.

Store synchronized observations, requested controls, rewards, flags, and exact step identity in replay. Store privileged pose, route measurements, and teacher labels in a separate evaluator channel. Do not use the app's approximate spectator replay as the training truth.

Keep failure episodes. Reject corrupt sequences, duplicate retries, broken action alignment, and unmarked resets. Do not remove difficult episodes merely because they lower performance. Save manifests and summary metrics with every run. Large replay buffers stay outside Git.

## Workstreams and handoffs

| Owner | Owns | Required result | Handoff |
| --- | --- | --- | --- |
| Simulator and data | Track generator, exact-step bridge, lap scorer | Deterministic reset and actions; physical full lap from labelled reference driver; invalid-lap rejection | Versioned track pack and protocol |
| Learning and evaluation | Native Dreamer adapter, train/evaluate commands, model predictions | Real optimizer updates, checkpoint restore, learned-only evaluation, correct action-conditioned prediction | Checkpoint, machine-readable episodes, prediction arrays |
| Compute and operations | Isolated environment, SLURM jobs, hardware checks, run ledger | Actual GPU update and camera render; throughput measurement; resumable bounded run | Job identity, configuration, logs, artifacts |
| Integration and release | Contract review, recorded viewer, GitHub evidence | Public reproduction path, honest lap table, videos, hashes, independent checks | Tagged source and artifact manifest |

Each owner has a scoped goal with explicit acceptance checks. Owners coordinate interface changes before implementation. A child reviewer can test a completed handoff while the owner handles integration. Review assignments must use independent evidence, not just restate the owner's report.

## Execution gates

1. **Integrity.** Generate an original track. Verify road colliders, full reset, exact time, action signs, repeatable camera output, episode boundaries, and invalid progress handling.
2. **Learning path.** Run native Dreamer optimizer updates. Save and reload the checkpoint. Use actual simulator frames. Export genuine decoder predictions. A synthetic update test is labelled separately.
3. **Remote pilot.** Prove GPU JAX execution and hardware WebGL in an allocation. Measure environment steps/s, optimizer updates/s, memory, and reset cost. Use these measurements to size the run.
4. **Easy driving.** Train on a simple circuit. Evaluate from fixed starts without teacher controls. Require visible progress over random behavior and valid full laps. Diagnose reward, image alignment, controls, and exploration if learning fails.
5. **Geometry transfer.** Train on a declared training pack. Select checkpoints using validation only. Freeze the model before final test. Report familiar-family new geometries separately from new-family transfer.
6. **Release.** Publish source, configurations, compatible checkpoint, fixed evaluation episodes, MP4 evidence, predicted-versus-actual output, metrics, and file hashes. Verify links and playback from the public repository.

The easy-track gate is 8 valid completions out of 10 fixed evaluation episodes before broad training. This is a target, not a measured result. An incomplete gate remains visible in the report.

## Remote compute

WATcloud is the first execution provider. Provider-specific account values and private paths stay outside public source. SLURM scripts request the required GPU, CPUs, RAM, storage, and wall time together. Heavy work runs inside an allocation. Dependency caches, replay, and checkpoints use project storage rather than a small home quota.

The simulator, camera renderer, and learner can share one GPU node for the first pilot. Record whether rendering and training share a GPU. Do not assume free GPU memory means a job can start: CPU, RAM, partition, and scheduler policy also matter.

The initial discovery envelope is 24 aggregate GPU-hours across providers. Expansion to a total of 72 requires passed integrity checks, measured throughput, a learned easy-track driver, and a recorded run plan. At most two GPU jobs run concurrently. Paid cloud capacity is outside this envelope.

If a queue delays the pilot, continue CPU integrity work, artifact preparation, and dependency setup. Use an eligible alternative provider only with verified access. Never weaken SSH host verification to resolve a queue or connection issue.

## Experiments and interpretation

Primary metrics are valid completion rate, valid lap time, fraction of route completed, off-track duration, and collisions. A lap-time table includes failed episodes; it does not compare only the fastest successes.

Prediction metrics use fixed observation context and the same saved future actions. Report pixel error over several horizons alongside the actual images. A low pixel error can result from mostly static sky or road. It does not establish good driving. Control and prediction quality are separate results.

Baselines are random controls, a small camera imitation policy if collected data supports it, and a labelled privileged reference controller. The reference sees track information that the camera policy does not. It is not a fair same-information learning baseline.

Useful ablations change one factor at a time: geometry diversity, random training start positions, observation history, model size, or image size. Use the same track split and declared interaction budget. Report multiple training seeds before a statistical generalization claim.

External driving datasets and large pretrained models are later studies. Their value must be shown against the simulator-only baseline. A domain adaptation study must specify the pretrained data, observation adapter, control adapter, and extra compute. It must not call simulator performance evidence of safe real-world driving.
