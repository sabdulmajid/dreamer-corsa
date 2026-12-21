// Replay the full history from reset. Only the signed pedal changes for 8 steps.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';

const contents = readFileSync(process.argv[2]);
const sha = createHash('sha256').update(contents).digest('hex');
const proof = JSON.parse(readFileSync('evidence/speed/higher-target/audit.json','utf8'));
assert.equal(sha, proof.episodes[0].files_sha256['states.json']);
const rows = JSON.parse(contents.toString('utf8'));
process.chdir('vendor/librecorsa');
const {newCar, step} = await import('../pace/physics');
const origins = [282, 1150, 1200, 2250];
const horizon = 32, pulse = 8;

function branch(origin: number, offset: number) {
  const {car, env} = newCar({seed: rows[0].info.seed});
  car.setOvertakingRules('straight-mode-2026');
  let maxSpeed = 0, maxYaw = 0;
  const commands: number[][] = [], motion: number[][] = [];
  for (let i = 0; i <= origin + horizon; i++) {
    const {state, info} = rows[i];
    assert.equal(state.tick, i * 20);
    assert.equal(info.track_id, 'rwanda_official_short');
    assert.equal(info.ai_autopilot, false);
    assert.equal(info.teacher_enabled, false);
    if (i <= origin || offset === 0) {
      maxSpeed = Math.max(maxSpeed, Math.abs(state.speed_mps - car.vxMs));
      maxYaw = Math.max(maxYaw, Math.abs(state.yaw_rate - car.yawRateRadS));
      assert.ok(maxSpeed < 1e-5 && maxYaw < 1e-5, 'Replay diverged at ' + i);
    }
    if (i > origin) motion.push([car.vxMs, car.yawRateRadS]);
    if (i === origin + horizon) break;
    // The resulting game state stores the preceding command.
    const [steer, recorded] = rows[i + 1].state.requested_action;
    const pedal = i >= origin && i < origin + pulse
      ? Math.fround(Math.max(-1, Math.min(1, recorded + offset))) : recorded;
    if (i >= origin) commands.push([steer, pedal]);
    const {failed} = step(car, env, steer, pedal);
    assert.equal(failed, null, 'Invalid physics branch at ' + i);
  }
  return {origin, offset, commands, motion, maxSpeed, maxYaw};
}

const results = [];
for (const origin of origins) {
  for (const offset of [0, -0.35, 0.35]) results.push(branch(origin, offset));
}
console.log(JSON.stringify({sha, horizon, pulse, results}));
