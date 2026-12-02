/** Verify the reference record and replay only its recorded external actions. */
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { Episode } from '../../packages/sim-runner/episode.ts';

assert(process.argv[2], 'Usage: verify-centerline.ts REFERENCE_OUTPUT_DIRECTORY');
const directory = resolve(process.argv[2]);
const summary = JSON.parse(readFileSync(resolve(directory, 'privileged-centerline-summary.json'), 'utf8'));
const bytes = readFileSync(resolve(directory, 'privileged-centerline-trajectory.jsonl'));
assert.equal(createHash('sha256').update(bytes).digest('hex'), summary.trajectory_sha256);
const rows = bytes.toString('utf8').trim().split('\n').map(line => JSON.parse(line));
// The external bridge is JSON. Normalize -0 to 0 exactly as that transport does.
const wire = <T>(value: T): T => JSON.parse(JSON.stringify(value));
assert.equal(summary.evidence_class, 'privileged_reference_controller');
assert.equal(summary.learned_driver, false);
assert.equal(summary.privileged, true);
assert.equal(summary.upstream_autopilot_enabled, false);
assert.equal(summary.track_id, 'oval_train_001');
assert.equal(summary.track_split, 'train');
assert.equal(summary.action_hz, 25);
assert.equal(summary.requested_action_count, rows.length - 1);
assert.equal(rows[0].kind, 'reset');
assert.equal(rows[0].result.state.tick, 0);
const episode = new Episode();
const resetInfo = rows[0].result.info;
const reset = episode.reset({ track_id: summary.track_id, seed: summary.seed, mode: 'agent',
  max_steps: resetInfo.max_steps, initial_speed_mps: resetInfo.initial_speed_mps, random_start: false });
assert.deepEqual(wire(reset.state), rows[0].result.state);
const checkpoints: number[] = [];
let previousCheckpoint = 0;
for (let i = 1; i < rows.length; i++) {
  const row = rows[i];
  assert.equal(row.evidence_class, 'privileged_reference_controller');
  assert.equal(row.learned_driver, false);
  assert.equal(row.privileged, true);
  assert.equal(row.kind, 'transition');
  assert.equal(row.action_step_id, i - 1);
  assert.equal(row.result.info.mode, 'agent');
  assert.equal(row.result.info.controller_kind, 'external_agent');
  assert.equal(row.result.state.step_id, i);
  assert.equal(row.result.state.tick, 20 * i);
  assert.equal(row.result.state.sim_time, 20 * i * 0.002);
  assert.equal(row.result.info.off_track_time_s, 0);
  assert.equal(row.result.info.wall_contact_time_s, 0);
  assert.equal(row.result.info.lap_valid, true);
  assert.equal(row.requested_action.length, 2);
  assert(row.requested_action.every((x: number) => Number.isFinite(x) && Math.abs(x) <= 1));
  assert.deepEqual(row.result.state.requested_action, row.requested_action);
  assert.equal(row.result.terminated, i === rows.length - 1);
  assert.equal(row.result.truncated, false);
  // This replay reads no target points and never invokes either reference controller.
  const replayed = episode.step(row.requested_action);
  assert.deepEqual(wire(replayed.state), row.result.state);
  assert.deepEqual(wire(replayed.info), row.result.info);
  assert.equal(wire(replayed.reward), row.result.reward);
  for (let n = previousCheckpoint + 1; n <= row.result.info.completed_checkpoints; n++) checkpoints.push(n);
  previousCheckpoint = row.result.info.completed_checkpoints;
}
assert.deepEqual(checkpoints, Array.from({ length: 16 }, (_, i) => i + 1));
assert.deepEqual(summary.checkpoints.map((x: { checkpoint: number }) => x.checkpoint), checkpoints);
const final = rows.at(-1).result;
assert.equal(final.info.termination_reason, 'lap_complete');
assert.equal(final.info.lap_count, 1);
assert.equal(summary.valid_lap, true);
assert.deepEqual(summary.final_info, final.info);
const report = { evidence_class: 'privileged_reference_controller', learned_driver: false, privileged: true,
  passed: true, trajectory_hash_verified: true, recorded_action_replay_exact: true,
  replay_invokes_controller: false, mode: 'agent', upstream_autopilot_enabled: false,
  actions: rows.length - 1, checkpoints, simulated_seconds: final.state.sim_time,
  comparison: 'exact JSON wire values; JSON normalizes negative zero',
  off_track_time_s: final.info.off_track_time_s, wall_contact_time_s: final.info.wall_contact_time_s,
  scope: 'Exact replay observed in this runtime; cross-platform bitwise equality is not claimed.' };
writeFileSync(resolve(directory, 'privileged-centerline-verification.json'), JSON.stringify(report, null, 2) + '\n');
console.log(JSON.stringify(report, null, 2));
