import assert from 'node:assert/strict';
import {test} from 'node:test';
import {replay} from './replay.ts';

// Public smoke fixture. No recordings, browser, weights or driver required.
const root = process.cwd();
process.chdir('vendor/librecorsa');
const {newCar, step} = await import('../../scripts/pace/physics.ts').finally(() => process.chdir(root));
const {car, env} = newCar({seed: 0});
car.setOvertakingRules('straight-mode-2026');
const commands = Array.from({length: 63}, () => [Math.fround(0.05), Math.fround(0.92)]);
const motion = [[car.vxMs, car.yawRateRadS]];
for (const [steer, pedal] of commands) {
  assert.equal(step(car, env, steer, pedal).failed, null);
  motion.push([car.vxMs, car.yawRateRadS]);
}

const input = (overrides = {}) =>
  Buffer.from(JSON.stringify({seed: 0, commands, motion, origins: [31], ...overrides}));

test('the first prediction follows the first candidate command', async () => {
  const result = await replay(input());
  assert.equal(result.max_speed_error_mps, 0);
  assert.equal(result.max_yaw_error_rad_s, 0);
  const branches = result.cases[0].branches;
  assert.deepEqual(branches.map(b => b.name), ['reference', 'brake', 'throttle', 'left', 'right']);
  const [reference, brake, throttle, left, right] = branches;
  assert.deepEqual(reference.motion, motion.slice(32));
  assert.deepEqual(reference.commands, commands.slice(31));
  for (const branch of branches) {
    assert.deepEqual(branch.commands.slice(8), commands.slice(39));
    assert.equal(branch.motion.length, branch.failure ? branch.failure.step - 1 : 32);
  }
  assert.equal(brake.commands[7][1], Math.fround(commands[31][1] - 0.35));
  assert.equal(throttle.commands[7][1], 1);
  assert(left.motion[0][1] < reference.motion[0][1]);
  assert(right.motion[0][1] > reference.motion[0][1]);
  assert.deepEqual(right.failure, {step: 32, reason: 'offtrack'});
});

test('reject invalid windows before physics replay', async () => {
  for (const origins of [[], [30], [32], [31, 31], [31.5]]) {
    await assert.rejects(replay(input({origins})), /origins/);
  }
  await assert.rejects(replay(input({motion: motion.slice(1)})), /reset/);
  await assert.rejects(replay(input({commands: [[0, -1.01], ...commands.slice(1)]})), /finite/);
});

test('reject drift in both history and unchanged continuation', async () => {
  for (const i of [31, 63]) {
    const changed = structuredClone(motion);
    changed[i][1] += 0.001;
    await assert.rejects(replay(input({motion: changed})), /Replay mismatch/);
  }
});
