# Original-game integration evidence

These checks use LibreCorsa's built-in LC26 Prototype and RISE Motordrome. They verify the game and training data. They do not measure a learned driver.

![Original LC26 T-cam on the RTX 3090 at physics tick zero](verified-rtx3090-lc26.png)

The [current renderer check](fidelity-check-91066935.json) records the first three frames on an RTX 3090. Fork commit `91066935` waits for the sky assets before it captures the first 1280 × 720 image. The preview above is the original first PNG. Its SHA-256 digest starts with `71550746`.

The [RISE recovery checks](rise-recovery-validation.json) cover two complete reference laps on the same app version. The planner recorded 223.014 s and 223.016 s. The validator checked each frame, 11,624 actions and both sets of sector times. The dataset retains 960 forced steering actions for the dynamics model and excludes them from imitation. The collection log records uncommitted files. Both the collector and adapter hashes match the recorded commit.

## Earlier integration checks

[Previous T-cam image](actual-lc26-tcam.png)

- [Controlled browser smoke](controlled-game-smoke.json): actual meshes, High graphics, native physics ticks, stopped clock between actions, reset repeatability, and teacher isolation. Its source is fork commit `01b8062a8b6348764b4994b88f5424a0497c1728`.
- [Independent teacher isolation](teacher-isolation.json): three A/B cases, all 20 physics ticks per action, and a negative control. Planner recommendations leave player-control dynamics unchanged.
- [Independent reference trace audit](reference-trace-audit.json): 5,812 native reference actions; a valid 222.992-second lap plus out-lap; zero recorded departure or contact. The reference used the original cockpit camera before the T-cam observation profile was selected. It is not Dreamer evidence.
- [Asset manifest](asset-manifest.json): exact original model hashes and an independent built-in test venue. The optional hosted assets remain at their upstream source and are not redistributed here.

The original source checkout is preserved. The project uses a pinned fork as its submodule. The old `v0.1.0` experiment used separate simplified graphics and cannot establish success in this game.
