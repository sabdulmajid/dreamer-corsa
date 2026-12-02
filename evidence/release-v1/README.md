# Learned-driving evidence

The final checkpoint uses DreamerV3 recurrent features and an actor trained with behavior cloning. Its digest is `29a834e245abcbd85dde6af23bda4fc3ceb75689f2f408148c836cdad0f0e445`.

The [final recovery-stage record](training-recovery-bc-2000.json) reports all twelve successful training and validation laps, both action readouts, exact training counts, dataset masks, and prediction baselines. The [portable checkpoint check](reproduction.json) independently reproduced a training lap on CPU/Metal.

Earlier failures are retained:

| Stage | Evidence |
| --- | --- |
| Initial 10k pilot; correlated reset starts | [Record](training-10000.json) |
| Corrected 50k online training | [Record](training-50000.json) |
| Extra ordinary Dreamer updates with reference replay | [Record](training-demo-1000.json) |
| First actor imitation stage; no recovery examples | [Record](training-bc-1000.json) |
| Second actor imitation stage; recovery examples | [Record](training-recovery-bc-2000.json) |

The [dataset archive manifest](dataset-archives-manifest.json) records the two TRAIN-only datasets. Full model and data archives, MP4 videos, and the portable viewer accompany the release. [Methods and reproduction](../../docs/RESULTS.md) explain their use and limits.

The animated preview is a continuous, reduced-frame-rate copy of validation episode 0. It shows 59.84 simulated seconds of driving plus the initial frame. Its source MP4 preserves all 1,497 frames at 25 fps. No driving segments are omitted or joined. Behavior-cloning counts and mean-action readout are visible in the overlay.

The prediction videos are model diagnostics. The model did not beat the last-frame baseline on the recorded oval windows. A valid lap does not imply a useful video forecast or public-road capability.
