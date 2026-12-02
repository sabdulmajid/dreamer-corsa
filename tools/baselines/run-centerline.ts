/** Check the ordinary external control path with a privileged reference driver. */
import assert from 'node:assert/strict';
import { spawn, execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { once } from 'node:events';
import { getActiveTrackData, setActiveTrack } from '../../vendor/librecorsa/src/lib/track-data';
import { control, PROFILE } from './centerline.ts';
import type { Episode } from '../../packages/sim-runner/episode.ts';

type Result = ReturnType<Episode['reset']> & { id: number; ok: boolean; error?: unknown };
const args = process.argv.slice(2);
const option = (name: string, fallback: string) => {
  const i = args.indexOf(`--${name}`);
  if (i < 0) return fallback;
  assert(args[i + 1] && !args[i + 1].startsWith('--'), `Missing --${name} value`);
  return args[i + 1];
};
const root = resolve(import.meta.dirname, '../..');
const trackId = option('track', 'oval_train_001');
assert.equal(trackId, 'oval_train_001', 'This diagnostic is restricted to the training oval');
const seed = Number(option('seed', '42'));
assert(Number.isSafeInteger(seed), 'seed must be an integer');
const out = resolve(root, option('out', `runs/privileged-centerline/${Date.now()}`));
mkdirSync(dirname(out), { recursive: true });
mkdirSync(out, { recursive: false });
const trackRoot = resolve(root, 'assets/tracks', trackId);
const manifest = JSON.parse(readFileSync(resolve(trackRoot, 'manifest.json'), 'utf8'));
assert.equal(manifest.split, 'train');
const raw = JSON.parse(readFileSync(resolve(trackRoot, 'track_data.json'), 'utf8'));
setActiveTrack(trackId, raw);
const track = getActiveTrackData(1200);
const source = (file: string) => createHash('sha256').update(readFileSync(resolve(root, file))).digest('hex');
const provenance = {
  project_commit: execFileSync('git', ['rev-parse', 'HEAD'], { cwd: root, encoding: 'utf8' }).trim(),
  project_has_uncommitted_changes: Boolean(execFileSync('git', ['status', '--porcelain'], { cwd: root, encoding: 'utf8' }).trim()),
  simulator_commit: execFileSync('git', ['rev-parse', 'HEAD'], { cwd: resolve(root, 'vendor/librecorsa'), encoding: 'utf8' }).trim(),
  controller_sha256: source('tools/baselines/centerline.ts'),
  runner_sha256: source('tools/baselines/run-centerline.ts'),
  episode_sha256: source('packages/sim-runner/episode.ts'),
  track_source_hash: manifest.source_hash,
  track_glb_sha256: source(`assets/tracks/${trackId}/track.glb`),
  node: process.version,
};
const child = spawn(process.execPath, ['--disable-warning=THREE_CJS_DEPRECATED', '--import', 'tsx', 'packages/sim-runner/server.ts'], {
  cwd: root, env: { ...process.env, TSX_TSCONFIG_PATH: 'packages/sim-runner/tsconfig.json' }, stdio: ['pipe', 'pipe', 'inherit'],
});
const exited = once(child, 'exit');
const input = createInterface({ input: child.stdout });
const replies = input[Symbol.asyncIterator]();
let requestId = 0;
const timeout = setTimeout(() => child.kill(), 60_000);
async function rpc(method: string, params: Record<string, unknown> = {}) {
  const id = ++requestId;
  child.stdin.write(JSON.stringify({ id, method, params }) + '\n');
  const reply = await replies.next();
  assert(!reply.done, 'Simulator exited before replying');
  const result = JSON.parse(reply.value) as Result;
  assert.equal(result.id, id);
  assert.equal(result.ok, true, JSON.stringify(result.error));
  return result;
}

const identity = { evidence_class: 'privileged_reference_controller', controller: PROFILE.controller, learned_driver: false, privileged: true };
const rows: unknown[] = [];
const checkpoints: { checkpoint: number; step_id: number; tick: number; sim_time: number; progress_m: number }[] = [];
let maxLateral = 0;
let totalReward = 0;
const started = performance.now();
try {
  let result = await rpc('reset', { track_id: trackId, seed, mode: 'agent', max_steps: 5000, initial_speed_mps: 5, random_start: false });
  rows.push({ ...identity, kind: 'reset', result });
  assert.equal(result.info.mode, 'agent');
  assert.equal(result.info.controller_kind, 'external_agent');
  while (!result.terminated && !result.truncated) {
    const before = result;
    const command = control(track, before.state, before.info.track_s_m);
    result = await rpc('step', { action: command.action });
    assert.equal(result.info.mode, 'agent');
    assert.equal(result.info.controller_kind, 'external_agent');
    assert.equal(result.state.tick - before.state.tick, 20);
    assert.deepEqual(result.state.requested_action, command.action);
    assert.equal(result.info.action_clipped, false);
    totalReward += result.reward;
    maxLateral = Math.max(maxLateral, Math.abs(result.info.lateral_offset_m));
    for (let n = before.info.completed_checkpoints + 1; n <= result.info.completed_checkpoints; n++) {
      checkpoints.push({ checkpoint: n, step_id: result.state.step_id, tick: result.state.tick, sim_time: result.state.sim_time, progress_m: result.info.route_progress_m });
    }
    rows.push({ ...identity, kind: 'transition', action_step_id: before.state.step_id,
      requested_action: command.action, privileged_control_diagnostic: command.diagnostic, result });
  }
  const validLap = result.terminated && !result.truncated && result.info.termination_reason === 'lap_complete'
    && result.info.lap_count === 1 && result.info.lap_valid && result.info.completed_checkpoints === 16
    && result.info.off_track_time_s === 0 && result.info.wall_contact_time_s === 0;
  const trajectory = rows.map(row => JSON.stringify(row)).join('\n') + '\n';
  writeFileSync(resolve(out, 'privileged-centerline-trajectory.jsonl'), trajectory);
  const summary = { ...identity, purpose: 'Verify the ordinary external action path; not learned driving evidence',
    provenance, profile: PROFILE, track_id: trackId, track_split: manifest.split, seed,
    simulation_mode: 'agent', upstream_autopilot_enabled: false,
    action_hz: 25, physics_hz: 500, requested_action_count: result.state.step_id,
    valid_lap: validLap, simulated_seconds: result.state.sim_time, wall_seconds: (performance.now() - started) / 1000,
    max_abs_lateral_offset_m: maxLateral, return: totalReward, checkpoints, final_info: result.info,
    trajectory_sha256: createHash('sha256').update(trajectory).digest('hex') };
  writeFileSync(resolve(out, 'privileged-centerline-summary.json'), JSON.stringify(summary, null, 2) + '\n');
  console.log(JSON.stringify(summary, null, 2));
  assert.deepEqual(checkpoints.map(x => x.checkpoint), Array.from({ length: 16 }, (_, i) => i + 1));
  assert(validLap, 'Privileged external controller did not complete a strict valid lap');
  await rpc('close');
  assert.equal((await exited)[0], 0);
} finally {
  clearTimeout(timeout);
  if (child.exitCode === null) child.kill();
  input.close();
}
