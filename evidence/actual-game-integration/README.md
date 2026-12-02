# Original-game integration evidence

This checks the actual LibreCorsa app with its built-in LC26 Prototype and RISE Motordrome. It is integration evidence, not a learned driver result.

![Original LC26 T-cam through the real game renderer](actual-lc26-tcam.png)

- [Controlled browser smoke](controlled-game-smoke.json): actual meshes, High graphics, native physics ticks, stopped clock between actions, reset repeatability, and teacher isolation. Its source is fork commit `01b8062a8b6348764b4994b88f5424a0497c1728`.
- [Independent teacher isolation](teacher-isolation.json): three A/B cases, all 20 physics ticks per action, and a negative control. Planner recommendations leave player-control dynamics unchanged.
- [Independent reference trace audit](reference-trace-audit.json): 5,812 native reference actions; a valid 222.992-second lap plus out-lap; zero recorded departure or contact. The reference used the original cockpit camera before the T-cam observation profile was selected. It is not Dreamer evidence.
- [Asset manifest](asset-manifest.json): exact original model hashes and an independent built-in test venue. The optional hosted assets remain at their upstream source and are not redistributed here.

The original source checkout is preserved. The project uses a pinned fork as its submodule. The old `v0.1.0` experiment used separate simplified graphics and cannot establish success in this game.
