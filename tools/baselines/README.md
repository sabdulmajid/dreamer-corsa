# Privileged external controller check

This check proves that ordinary external actions can complete a strict valid lap at 25 Hz. It uses a simple controller with access to the true pose and track centerline. It is **not Dreamer, a trained policy, or a vision-only baseline**.

The controller selects a target ahead on the centerline. It converts the target to vehicle coordinates, calculates a steering angle, and uses proportional speed control with an 8 m/s target. Its complete parameters are in `centerline.ts` and each output summary. This method is called pure pursuit. It uses no racing line, upstream autopilot output, or learner parameters. The centerline and projected track distance are privileged inputs unavailable to the Dreamer policy.

The runner sends `[steer, signed_pedal]` through the normal JSON-lines server. It resets with `mode:"agent"`. The existing Episode code disables the upstream autopilot in that mode. Each requested action runs twenty 2 ms physics ticks. The runner does not change physics, assistance, track limits, reward, or lap validity rules. It is restricted to `oval_train_001`, the training track. It rejects other track IDs, including the excluded test rectangle.

## Run and verify

Run from the project root after `npm ci`. No camera, Python environment, or GPU is required.

```sh
TSX_TSCONFIG_PATH=packages/sim-runner/tsconfig.json \
  ./node_modules/node/bin/node --disable-warning=THREE_CJS_DEPRECATED \
  --import tsx tools/baselines/run-centerline.ts \
  --out runs/privileged-centerline/reference-001

TSX_TSCONFIG_PATH=packages/sim-runner/tsconfig.json \
  ./node_modules/node/bin/node --disable-warning=THREE_CJS_DEPRECATED \
  --import tsx tools/baselines/verify-centerline.ts \
  runs/privileged-centerline/reference-001
```

Use a new output directory for each run. The runner refuses to overwrite an existing directory. `--seed` defaults to 42. The rolling start is 5 m/s and the start position is fixed. The run ends after one strict valid lap or a failure. A failure saves its trajectory and summary, then returns an error.

The first measured trial completed one strict valid lap in **60.68 simulated seconds**, using **1,517 external actions**. All 16 ordered checkpoints were reached. Off-track time and wall contact time were zero. The largest observed absolute centerline offset was **0.394 m**. This establishes that the normal control path can drive this training oval. It does not establish learned control, camera sufficiency, or unseen-track performance.

## Evidence and limits

Outputs are named `privileged-centerline-summary.json`, `privileged-centerline-trajectory.jsonl`, and `privileged-centerline-verification.json`. There is no `evaluation.json`. Every trajectory row has `evidence_class:"privileged_reference_controller"`, `privileged:true`, and `learned_driver:false`. The simulator's nested `controller_kind:"external_agent"` identifies its input path only. It does not mean that a learned model supplied the action.

The trajectory includes the reset, each requested action, its action index, resulting authoritative state, reward, termination flags, scorer fields, and privileged target diagnostic. The summary records source revisions and file hashes, track hash, controller parameters, all checkpoint events, timing, road departure, and contact status. Runtime outputs stay outside Git. Inspect `project_has_uncommitted_changes` before citing a recorded run.

The verifier checks the saved hash, labels, consecutive actions, tick count, action echo, all checkpoints, lap result, and zero off-track/contact time. It then starts a new Episode in agent mode and replays only the saved actions. It does not run either controller during replay. It requires exact reproduced state, reward, and scorer fields after JSON serialization in the current runtime. JSON converts negative zero to zero. This is a measured local replay check, not a guarantee of bitwise equality on other platforms.

This utility produces numeric action-path evidence. It does not render a continuous video. A public visual full-lap claim must also follow the project's video evidence rules. Do not present this controller or its saved trajectory as learned driving footage.
