import assert from 'node:assert/strict';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { Episode, ROOT } from '../../packages/sim-runner/episode.ts';

const results: Record<string, unknown> = { kind: 'physics_pipeline_check', learned_driver: false, checks: [] };
const checks = results.checks as string[];
const episode = new Episode();

episode.reset({ seed: 17, track_id: 'oval_train_001', max_steps: 100 });
let state = episode.step([0, 0.6]);
assert.equal(state.state.tick, 20);
assert.equal(state.state.sim_time, 0.04);
assert.equal(state.info.mode, 'agent');
assert.equal(state.info.controller_kind, 'external_agent');
assert.equal(state.info.track_glb_path, 'oval_train_001/track.glb');
checks.push('One action is exactly 20 physics ticks and 40 ms; agent mode is explicit.');

const run = () => {
  episode.reset({ seed: 17, track_id: 'oval_train_001', max_steps: 100 });
  let sample = episode.step([0, 0.6]);
  for (let i = 1; i < 25; i++) sample = episode.step([0.02, 0.6]);
  return sample;
};
const a = run();
const b = run();
assert.deepEqual(a.state.position, b.state.position);
assert.deepEqual(a.state.quaternion, b.state.quaternion);
assert.equal(a.state.speed_mps, b.state.speed_mps);
assert.equal(a.info.valid_progress_m, b.info.valid_progress_m);
checks.push('Identical reset and action prefixes reproduce identical selected numeric state in this runtime.');

episode.reset({ seed: 2, initial_speed_mps: 10 });
let braking = episode.step([0, -1]);
for (let i = 1; i < 20; i++) braking = episode.step([0, -1]);
assert.ok(braking.state.speed_mps < 8, `Braking speed: ${braking.state.speed_mps}`);
episode.reset({ seed: 2, initial_speed_mps: 10 });
let steering = episode.step([0.2, 0]);
for (let i = 1; i < 10; i++) steering = episode.step([0.2, 0]);
assert.ok(steering.state.yaw_rate > 0, `Right yaw sign: ${steering.state.yaw_rate}`);
assert.throws(() => episode.step([Number.NaN, 0]));
checks.push('Brake reduces speed; positive steering causes positive right yaw; non-finite controls are rejected.');

episode.reset({ seed: 2, max_steps: 2 });
episode.step([0, 0]);
const limit = episode.step([0, 0]);
assert.equal(limit.truncated, true);
assert.equal(limit.terminated, false);
assert.throws(() => episode.step([0, 0]));
checks.push('Time-limit truncation differs from terminal failure; ended episodes require reset.');

episode.reset({ seed: 2, initial_speed_mps: 15 });
let departed = episode.step([1, 0]);
for (let i = 1; i < 500 && !departed.terminated && !departed.truncated; i++) departed = episode.step([1, 0]);
assert.equal(departed.terminated, true);
assert.ok(['off_track', 'collision'].includes(departed.info.termination_reason!));
assert.equal(departed.info.lap_valid, false);
assert.equal(departed.info.lap_count, 0);
assert.ok(departed.info.off_track_time_s > 0);
checks.push('An actual steering departure produces failure, an invalid lap, and no completed lap.');

const beforeTeleport = episode.reset({ seed: 2 });
// Deliberately corrupt hidden test state. No teleport method exists in the external protocol.
const testCar = (episode as unknown as { car: { teleportToDistance(s: number, speed: number, lateral: number): void } }).car;
testCar.teleportToDistance(beforeTeleport.info.track_length_m / 4, 5, 0);
const shortcut = episode.step([0, 0]);
assert.equal(shortcut.terminated, true);
assert.equal(shortcut.info.termination_reason, 'invalid_progress');
assert.equal(shortcut.info.lap_valid, false);
assert.equal(shortcut.info.lap_count, 0);
assert.equal(shortcut.info.completed_checkpoints, 0);
assert.ok(shortcut.reward < 0);
checks.push('A hidden-state teleport is rejected as invalid progress and earns no checkpoints or lap.');

const laps = [];
for (const track of ['oval_train_001', 'rect_test_1001']) {
  const started = performance.now();
  let result = episode.reset({ track_id: track, seed: 42, mode: 'teacher', max_steps: 6000 });
  while (!result.terminated && !result.truncated) result = episode.step([0, 0]);
  const summary = { ...result.info, learned_driver: false, steps: result.state.step_id,
    simulated_seconds: result.state.sim_time, wall_seconds: (performance.now() - started) / 1000 };
  laps.push(summary);
  assert.equal(result.info.termination_reason, 'lap_complete', JSON.stringify(summary));
  assert.equal(result.info.lap_count, 1);
  assert.equal(result.info.lap_valid, true);
  assert.equal(result.info.completed_checkpoints, 16);
  assert.equal(result.info.off_track_time_s, 0);
  const validationPath = resolve(ROOT, 'assets/tracks', track, 'validation.json');
  const validation = JSON.parse(readFileSync(validationPath, 'utf8'));
  validation.physics_validation = { controller: 'librecorsa_builtin_reference', learned_driver: false,
    complete_laps: 1, lap_valid: true, checkpoint_count: 16, simulated_seconds: result.state.sim_time,
    off_track_time_s: 0, wall_contact_time_s: result.info.wall_contact_time_s };
  writeFileSync(validationPath, JSON.stringify(validation, null, 2) + '\n');
}
checks.push('The privileged built-in reference driver completes valid laps on both original track shapes.');
results.reference_laps = laps;
results.passed = true;
mkdirSync(resolve(ROOT, 'work/verification'), { recursive: true });
writeFileSync(resolve(ROOT, 'work/verification/sim-smoke.json'), JSON.stringify(results, null, 2) + '\n');
console.log(JSON.stringify(results, null, 2));
