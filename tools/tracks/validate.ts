/** Check a generated track with the privileged reference controller. Not a learned-policy result. */
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { Episode, ROOT } from '../../packages/sim-runner/episode.ts';

const trackId = process.argv[2];
assert(trackId, 'Usage: node --import tsx tools/tracks/validate.ts TRACK_ID');
const episode = new Episode();
let result = episode.reset({ track_id: trackId, seed: 42, mode: 'teacher', max_steps: 12000 });
while (!result.terminated && !result.truncated) result = episode.step([0, 0]);
assert.equal(result.info.termination_reason, 'lap_complete');
assert.equal(result.info.lap_count, 1);
assert.equal(result.info.lap_valid, true);
assert.equal(result.info.completed_checkpoints, 16);
assert.equal(result.info.off_track_time_s, 0);
const validationPath = resolve(ROOT, 'assets/tracks', trackId, 'validation.json');
const validation = JSON.parse(readFileSync(validationPath, 'utf8'));
validation.physics_validation = {
  controller: 'librecorsa_builtin_reference', learned_driver: false,
  complete_laps: 1, lap_valid: true, checkpoint_count: 16,
  simulated_seconds: result.state.sim_time,
  off_track_time_s: result.info.off_track_time_s,
  wall_contact_time_s: result.info.wall_contact_time_s,
};
writeFileSync(validationPath, JSON.stringify(validation, null, 2) + '\n');
console.log(JSON.stringify({ track_id: trackId, ...validation.physics_validation }));
