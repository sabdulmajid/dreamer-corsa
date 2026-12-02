# Actual LibreCorsa integration

## Required result

Run a learned Dreamer driver in the original LibreCorsa game with a built-in car and circuit. Show a continuous full-lap recording from the original game renderer, the measured lap time, the actual model camera input, and separately labeled predicted versus actual futures. Publish the source changes and reproducible evidence on GitHub.

The old generated-track experiment does not meet this requirement. A new car mesh placed in its simplified renderer would not meet it either.

## Initial content and architecture

Start with the bundled LC26 Prototype and RISE Motordrome short layout. These assets are present in a normal upstream checkout. The desktop launcher serves the same browser game; it does not supply a second physics engine.

Use the original `LibreCorsaSimulator` and `DriveSession`, including their scene builder, vehicle rig, materials, lighting, camera, post-processing, physics surfaces, and game lap timing. Add an opt-in research interface to the original game. The interface sets analog controls and advances a declared number of fixed physics ticks. It must not replace the game scene or move the car along a saved route.

Keep simulation time independent of Python inference latency. Stop the wall-clock loop while research control is active. Disable unintended player input, autopilot, automatic recovery, public leaderboard submission, and usage reporting in research mode. Permit a labeled teacher only during demonstration collection.

## Ownership and gates

| Owner | Deliverable | Acceptance evidence |
| --- | --- | --- |
| Game integration | Original app with reset, action, fixed-step, camera, and state interface | Built-in car and track visibly render; controls move the physical car; time and reset checks pass |
| Learning and compute | Dataset collector, Dreamer training, frozen evaluation | Actual-game frames and executed controls align; teacher stays outside observations; learned actor supplies all evaluation actions |
| Independent audit | Asset identity, control provenance, valid full laps | Original assets and source hashes; game timing plus ordered route checks; no hidden teacher, teleport, or recovery |
| Project integration | Public source, videos, prediction comparison, reproduction | Fresh setup works; continuous game video agrees with saved observations and metrics; public links and hashes pass |

## Data and evaluation

Collect fresh demonstrations and recovery experience in the actual app. Keep RGB, executed actions, speed, yaw rate, rewards, and episode flags in the learner dataset. Keep route, world pose, teacher decisions, and asset identifiers in evaluator records outside model inputs. Label forced disturbances and exclude them from imitation targets while keeping their actions in recurrent history.

Keep demonstration learning, world-model learning, and actor learning separately counted. Do not present a behavior-cloned actor as a pure reinforcement-learning result. Do not assume the earlier Liana checkpoint transfers to the LC26, its camera, or the RISE circuit.

Freeze the model before each declared evaluation. A full-lap claim requires every control, an uninterrupted video, the game's lap result, route progress, departure/contact records, and a declared time limit. Keep all attempts. A completed trained-circuit lap and an unseen-circuit result are separate claims. RISE short and Grand Prix layouts share most of their geometry; they cannot establish transfer to a completely unseen venue.

## Current evidence

The original-game bridge is implemented and pinned to fork commit `01b8062a8b6348764b4994b88f5424a0497c1728`. The actual LC26 body and RISE scene load through the normal game renderer. The controlled browser smoke verified High graphics at 1280 × 720, no fallback geometry, no physics advance during 600 ms of idle time, exact 20 × 2 ms steps per action, and repeatable physical state after reset.

The model camera is the game's original `tv_pod` T-cam. The learner receives a declared whole-frame bilinear resize to 64 × 64; the full-resolution recording keeps the original aspect ratio. The racing line is off. React HUD and map overlays do not enter the canvas image.

An independent A/B test verified that asking the teacher for a suggestion does not change player physics or steering/TC/ABS state. The same held action then produces the same physical result with and without that query. A negative control detected the old hidden-state mutation.

A native reference controller completed a valid 222.992-second game lap, plus its out-lap. Independent review checked all 5,812 actions and 116,240 physics ticks. This reference check used the original cockpit camera; the final T-cam profile separately passed the control/reset smoke. Neither result is learned driving evidence.

See the [integration evidence](../evidence/actual-game-integration/README.md). Fresh actual-game learning is in progress. **No actual-game learned full lap has been verified yet.** The `v0.1.0` videos remain clearly labeled earlier experiments.
