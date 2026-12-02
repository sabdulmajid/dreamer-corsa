# Results and reproduction

**Scope: these are the `v0.1.0` simplified physics-core results.** They use LibreCorsa vehicle dynamics, generated circuits, and a separate renderer with a box-shaped spectator car. They are not results from the normal LibreCorsa game or its built-in vehicle meshes and circuits. The [actual-game integration](ACTUAL_GAME.md) requires new training and evaluation. No actual-game learned lap is verified yet.

Dreamer Corsa is a small visual-control experiment. It asks whether a learned recurrent model can support driving on circuit geometry excluded from training. The successful driver uses a DreamerV3 world model and an actor fitted to reference actions. The simulator remains the authoritative environment; Dreamer's model predicts inside a learned latent state.

## What worked

The frozen checkpoint completed all twelve fixed-start training and validation laps. The reference controller was disabled in every learned evaluation. All laps passed 16 ordered checkpoints with no recorded off-track time or wall contact.

| Readout | Training oval | Validation oval |
| --- | --- | --- |
| Mean actions | 65.68, 65.56, 65.52 s | 59.84, 59.96, 60.20 s |
| Sampled actions | 96.04, 95.52, 96.88 s | 87.68, 88.00, 89.36 s |

Mean readout uses the actor distribution's mean. The recurrent posterior still samples. Each episode records its random-number schedule. A fresh CPU/Metal reproduction can differ slightly from CUDA; no cross-platform bitwise guarantee is claimed. Lap timing resolves the end of each 40 ms action.

## How the model learned

The model started from random parameters. No pretrained driving checkpoint or external driving dataset was used. Its input is a 64 × 64 front-camera image, speed, and yaw rate. One decision advances 20 physics ticks: 40 ms at 500 Hz. The policy acts at 25 Hz.

1. **Online Dreamer:** 50,000 observations on `oval_train_001` produced 3,089 native updates. The first 10,000 observations had correlated reset seeds. That fault was corrected before the remaining 40,000 observations. Earlier transitions remained valid off-policy replay. Fixed-start train and validation evaluation still failed every lap.
2. **Demonstration replay:** ten privileged reference laps supplied 15,170 executed controls. Another 1,000 ordinary Dreamer updates trained the world model, actor, and critic on combined replay. The cumulative native count became 4,089. Driving got worse in the fixed evaluation. Reconstruction improvement did not imply control improvement.
3. **Actor imitation:** with the world model frozen, 1,000 BC updates fitted reference actions. Mean-action progress improved to 67–70 m, but every evaluation still left the road. The reference data contained almost no recovery steering.
4. **Recovery imitation:** ten new TRAIN-only reference episodes contained declared steering disturbances. Their 15,211 executed controls included 1,440 forced disturbance actions. Those actions remained in recurrent history but were excluded from imitation targets. The remaining 13,771 controls taught recovery. Another 1,000 actor-only updates produced the successful checkpoint. The world model, critic, native optimizer state, replay, and native counters stayed unchanged in both BC stages.

The final model has **4,089 native updates and 2,000 BC updates**. Its native online observation counter is 50,000. Demonstration transitions and BC updates are counted separately. There was no online training after the final BC stage.

The privileged controller uses the centerline and true pose only during dataset collection. Its labels, state sidecars, and disturbance masks remain separate from model inputs. Evaluation loads the learned checkpoint and disables the reference controller. The actor supplies every control.

## Data and filtering

All tracks are original generated assets committed under `assets/tracks`. Generation does not require licensed circuit downloads or hosted car meshes. The training oval has a 494.32 m route. The separate validation oval has a different straight-to-turn ratio and a 457.80 m route. The final rounded rectangle is 617.74 m long.

The collector saves native RGB/proprioception arrays, actions, rewards, and episode flags in compressed NPZ files. Privileged simulator states and controller diagnostics are separate JSON sidecars. The dataset manifest identifies the controller, track split, source hashes, and valid-reference-lap results. Training rejects non-TRAIN datasets and mismatched hashes or action histories.

Failed online experience stays in replay. Forced recovery disturbances are excluded only from the BC target loss. Their actual controls and resulting images stay in sequence so the recurrent model receives the correct history. Final zero-action placeholders are also excluded from BC targets.

The portable checkpoint contains model state, configuration, source history, and a packaging manifest. It excludes training replay. Model bytes remain unchanged; only private log-directory metadata is replaced with a relative path. It supports evaluation, not full training resumption.

## Final test protocol

Before any final test outcome, checkpoint `29a834e245abcbd85dde6af23bda4fc3ceb75689f2f408148c836cdad0f0e445` was frozen. Mean actions were selected as primary from validation; sampled actions are secondary. Each readout received three fixed-start episodes on `rect_test_1001`, with seeds 0, 100000, and 200000, a 5 m/s rolling start, and a 3,000-action limit. There was no training, test-based tuning, or selection of retries. All six outcomes are retained in the [final test record](../evidence/release-v1/final-test-rectangle.json).

| Final rectangle readout | Valid laps | Outcome |
| --- | --- | --- |
| Mean, primary | 3/3 | 81.00, 81.52, 81.16 s; all 16 checkpoints |
| Sampled, secondary | 0/3 | All timed out at 120 s; 598.50, 616.02, 593.15 m progress |

All six attempts had zero recorded off-track time and wall contact. The sampled policy was too slow to finish within the fixed horizon. These failures remain failures; the horizon was not extended. Independent review checked 15,092 executed controls, 15,098 video frames, and all 30 final-test prediction windows. The source learner's 280 files remained unchanged.

The validation oval was used during development and is not a final unbiased test. All tracks are flat, dry, simple left-turn circuits with the same visual style. Results do not establish transfer to public-road driving, weather, traffic, right turns, other vehicles, or real cars.

## Prediction evidence

Each prediction window first observes 32 frames, then predicts 32 future frames under the same recorded future actions. This is a 1.28-second open-loop prediction. Future images do not enter the prediction. A mutation check confirmed that changing future images leaves predicted images unchanged.

On the twelve successful oval runs, all 48 windows had worse mean absolute pixel error than repeating the last observed image. Mean errors were 3.923 for Dreamer and 0.837 for persistence on a 0–255 pixel scale. These simple scenes and short windows make persistence strong. The videos are useful model diagnostics, not a demonstrated forecasting advantage. The deployed actor does not perform an online search over rendered futures.

The final rectangle test had the same limitation: none of its 30 windows beat persistence on mean absolute pixel error. Mean errors across those windows were 3.958 for Dreamer and 0.972 for persistence.

## Reproduce a drive

Use the setup in [the learner guide](../python/README.md), including Git submodules, the locked Python environment, npm dependencies, Chrome/Chromium, and the renderer build. Download the [release checkpoint](https://github.com/sabdulmajid/dreamer-corsa/releases/download/v0.1.0/checkpoint-recovery-bc-2000.tar.gz), then extract it into `runs/` without changing its internal files. The archive's packaging manifest specifies its directory and SHA256 hashes. Point `--checkpoint` at its `ckpt` directory:

```sh
PYTHONPATH=python python -m corsa_learning.evaluate \
  --backend sim --platform cpu \
  --checkpoint runs/checkpoint-recovery-bc-2000/ckpt \
  --tracks oval_train_001 --episodes 1 --action-readout mean \
  --predictions --prediction-start-steps 0,200,400,600 \
  --logdir runs/reproduced-lap
```

Use `--platform cuda` on a verified Linux GPU environment. A local CPU can evaluate this small model; the browser can still use hardware graphics. Evaluation waits for each action, so slow wall-clock inference does not alter simulator time. The saved video plays at simulation speed.

Use [the viewer commands](../packages/viewer/README.md) to render saved poses, package all attempts, and serve the recorded site. The continuous camera video uses the actual saved observations. The spectator video uses those observations plus saved authoritative poses. It does not rerun physics or change outcomes.

## Compute and verification

Training and remote evaluation ran through WATcloud SLURM on an RTX 3090. Later jobs reserved a 6 GiB GPU share. The browser GPU process was checked against the assigned device. Frozen source snapshots and hash guards protected prior learners. Bounded jobs preserved all attempts and stopped before each new experimental decision.

Before the final rectangle test, conservative aggregate GPU allocation was 1.0533 hours, including failed setup jobs. This is allocated elapsed time, not a claim about full-GPU utilization. Engineering and review time were longer.

The final test added 610 allocated seconds. Total conservative GPU allocation for all reported jobs was **1.2228 hours**. No GPU job remains running for this release.

Independent review checked all twelve successful oval laps, 23,256 executed-action/state pairs, continuous video timing, 48 prediction windows, checkpoint bytes, and recovery masks. The project also passed a fresh public-checkout integration test. Exact records and limits accompany the release artifacts.

## What this enables next

This result provides a working experiment, not proof that a world model is necessary for this driving task. A useful next comparison would train a direct image-based BC policy and a Dreamer-feature BC policy on the same reference/recovery data. Use the same control interface, compute accounting, multiple training seeds, and track families excluded from selection. Measure full-lap success and recovery after controlled errors. This separates the value of learned recurrent features from the value of demonstration coverage.

Prediction research needs more demanding data than these short, visually simple windows. Add turns, appearance changes, and longer prediction horizons. Keep persistence and simple motion baselines. Evaluate action-conditioned predictions separately from driving success; the present results show why those two scores must not be combined into one claim.
