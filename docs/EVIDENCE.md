# Evidence rules

Every public driving result must identify the source commit, simulator commit, track hash and split, checkpoint hash, policy seed, control profile, observation profile, and simulation time.

Distinguish these evidence classes:

| Class | What it establishes |
| --- | --- |
| Synthetic optimizer test | Dreamer can update and save parameters on test input |
| Renderer smoke test | Camera images agree with supplied simulator state |
| Reference-controller lap | The track, physics, and lap scorer can support a lap |
| Untrained-policy episode | A baseline from random or initial parameters |
| Learned-policy episode | A restored trained Dreamer actor supplied every driving action |
| Held-out learned-policy episode | The learned-policy test used geometry excluded from training and checkpoint selection |

A successful class does not imply success in another class. In particular, the built-in driver cannot stand in for a failed Dreamer actor. Evaluation must disable the reference controller. Lap records must include a controller identity and validity result.

Use continuous video for a full-lap claim. Show track, checkpoint, simulation timer, and final lap result. Editing together successful fragments does not show a full lap. Presentation rendering may replay saved authoritative poses. Label it as a recorded replay. It must not change the controls or lap outcome.

Predicted images must come from Dreamer's decoder. Label context, reconstruction, predicted future, and actual future separately. Record the conditioning actions and prediction origin. A future camera render from known simulator poses is not a learned prediction.

Release assets include a machine-readable manifest with SHA256 hashes, episode metadata, scalar metrics, videos, prediction arrays, and a compatible checkpoint. Keep large replay buffers, private compute paths, credentials, and private conversations out of public files.

The README must state the current result. If a lap fails, report the failure. If geometry transfer fails, publish the trained-track result with that limit. Do not claim that an engineering target was measured.
