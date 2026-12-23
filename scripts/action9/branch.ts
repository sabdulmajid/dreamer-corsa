// Replay one complete prefix for every control and alternative to preserve tyre,
// energy, gearbox and assist state. Never use the game as the model predictor.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';

const [name, statePath] = process.argv.slice(2);
const plan = JSON.parse(readFileSync('scripts/action9/protocol.json', 'utf8'));
const audit = JSON.parse(readFileSync(
  'evidence/' + plan.audits_under_evidence[name] + '/audit.json', 'utf8'));
assert.equal(audit.executed_app_commit, plan.game_commit);
assert.equal(audit.episodes.length, 1);
const episode = audit.episodes[0];
const bytes = readFileSync(statePath);
const digest = createHash('sha256').update(bytes).digest('hex');
assert.equal(digest, episode.files_sha256['states.json']);
const rows = JSON.parse(bytes.toString());
assert.equal(rows.length, episode.actions + 1);
const seed = rows[0].info.seed;
process.chdir('vendor/librecorsa');
const {newCar, step} = await import('../pace/physics');
const horizon = plan.future_steps;

function branch(origin: number, offset: number) {
  const {car, env} = newCar({seed});
  car.setOvertakingRules('straight-mode-2026');
  const commands: number[][] = [], motion: number[][] = [];
  let errorSpeed = 0, errorYaw = 0;
  for (let j = 0; j < horizon; j++) {
    const [steer, pedal] = rows[origin + j + 1].state.requested_action;
    const change = j < plan.pulse_steps ? offset : 0;
    commands.push([steer, Math.fround(Math.min(1, Math.max(-1, pedal + change)))]);
  }
  let failure: {step:number, reason:string} | null = null;
  for (let i = 0; i <= origin + horizon; i++) {
    const {state, info} = rows[i];
    assert.equal(state.tick, i * 20);
    assert.equal(info.track_id, plan.track);
    assert.equal(info.ai_autopilot, false);
    assert.equal(info.teacher_enabled, false);
    if (i <= origin || !offset) {
      errorSpeed = Math.max(errorSpeed, Math.abs(state.speed_mps - car.vxMs));
      errorYaw = Math.max(errorYaw, Math.abs(state.yaw_rate - car.yawRateRadS));
      if (errorSpeed > 1e-5 || errorYaw > 1e-5) {
        return {origin, offset, errorSpeed, errorYaw, commands, motion:[], failure:null,
          rejectedAt:i};
      }
    }
    if (i > origin) motion.push([car.vxMs, car.yawRateRadS]);
    if (i === origin + horizon) break;
    const [steer, pedal] = i < origin ? rows[i+1].state.requested_action : commands[i-origin];
    const {failed} = step(car, env, steer, pedal);
    if (failed) {
      assert.ok(i >= origin, 'Invalid history before intervention');
      failure = {step:i-origin+1, reason:failed};
      break;
    }
  }
  return {origin, offset, errorSpeed, errorYaw, commands, motion, failure, rejectedAt:null};
}

const results = [];
for (let k = 0; k < 8; k++) {
  const origin = Math.floor((2*k+1)*episode.actions/16);
  for (const offset of [0, ...plan.offsets]) results.push(branch(origin, offset));
}
console.log(JSON.stringify({name, seed, digest, results}));
