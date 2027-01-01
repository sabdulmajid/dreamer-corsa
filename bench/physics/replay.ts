// Offline label generation only. Each alternative replays from reset to retain
// hidden tyre, transmission, energy and assistance state at the decision.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';

type Pair = [number, number];
type Recording = {seed: number, commands: Pair[], motion: Pair[], origins: number[]};
const horizon = 32;
const pulse = 8;
const shifts = [
  ['reference', 0, 0],
  ['brake', 0, -0.35],
  ['throttle', 0, 0.35],
  ['left', -0.10, 0],
  ['right', 0.10, 0],
] as const;

function pair(x: unknown): x is Pair {
  return Array.isArray(x) && x.length === 2 && x.every(Number.isFinite);
}

function validate({seed, commands, motion, origins}: Recording) {
  assert(Number.isSafeInteger(seed), 'Expected integer seed');
  assert(Array.isArray(commands) && commands.every(c => pair(c) && c.every(v => Math.abs(v) <= 1)),
    'Expected finite [steering, pedal] commands in [-1, 1]');
  assert(Array.isArray(motion) && motion.length === commands.length + 1 && motion.every(pair),
    'Expected [m/s, rad/s] at reset and after each command');
  assert(Array.isArray(origins) && origins.length > 0 && new Set(origins).size === origins.length &&
    origins.every(i => Number.isInteger(i) && i >= 31 && i + horizon <= commands.length),
    'Expected unique origins with 32 observations and 32 future commands');
}

// The car receives float32 controls. Apply the shift to that issued value,
// even when a JSON writer serialized a command with extra precision.
const shifted = (x: number, delta: number) =>
  Math.fround(Math.max(-1, Math.min(1, Math.fround(x) + delta)));
const digest = (bytes: Buffer) => createHash('sha256').update(bytes).digest('hex');

export async function replay(bytes: Buffer) {
  const recording: Recording = JSON.parse(bytes.toString());
  validate(recording);
  const {seed, commands, motion: observed, origins} = recording;
  const app = 'vendor/librecorsa';
  const git = (...args: string[]) => execFileSync('git', ['-C', app, ...args], {encoding: 'utf8'}).trim();
  const game_commit = git('rev-parse', 'HEAD');
  assert.equal(game_commit, '910669354127b71c3905c8cae0d31aefb695532a', 'Check LibreCorsa pin');
  assert.equal(git('status', '--porcelain', '--untracked-files=no'), '', 'Modified LibreCorsa checkout');
  // The game resolves track assets relative to its own root at import time.
  const root = process.cwd();
  process.chdir(app);
  const {newCar, step, track} = await import('../../scripts/pace/physics.ts')
    .finally(() => process.chdir(root));
  let maxSpeed = 0, maxYaw = 0;

  const cases = origins.map(origin => {
    const branches = shifts.map(([name, steer, pedal]) => {
      const {car, env} = newCar({seed});
      car.setOvertakingRules('straight-mode-2026');
      const proposed = commands.slice(origin, origin + horizon).map(([s, p], j): Pair =>
        [shifted(s, j < pulse ? steer : 0), shifted(p, j < pulse ? pedal : 0)]);
      const motion: Pair[] = [];
      let failure: {step: number, reason: string} | null = null;
      for (let i = 0; i <= origin + horizon; i++) {
        const reading: Pair = [car.vxMs, car.yawRateRadS];
        assert(pair(reading), `Nonfinite motion at observation ${i}`);
        if (i <= origin || name === 'reference') {
          maxSpeed = Math.max(maxSpeed, Math.abs(reading[0] - observed[i][0]));
          maxYaw = Math.max(maxYaw, Math.abs(reading[1] - observed[i][1]));
          assert(maxSpeed <= 1e-5 && maxYaw <= 1e-5,
            `Replay mismatch at observation ${i}: ${maxSpeed} m/s, ${maxYaw} rad/s`);
        }
        if (i > origin) motion.push(reading);
        if (i === origin + horizon) break;
        const [s, p] = i < origin ? commands[i] : proposed[i - origin];
        const {failed} = step(car, env, s, p);
        if (failed) {
          assert(i >= origin, `Invalid prefix at observation ${i + 1}: ${failed}`);
          failure = {step: i - origin + 1, reason: failed};
          break;
        }
      }
      return {name, commands: proposed, motion, failure};
    });
    return {origin, branches};
  });
  return {
    seed, sha256: digest(bytes), game_commit, track: track.id,
    track_sha256: digest(readFileSync(`${app}/public/tracks/${track.id}/track_data.json`)),
    mesh_sha256: digest(readFileSync(`${app}/public${track.meshUrl}`)),
    physics_sha256: digest(readFileSync('scripts/pace/physics.ts')),
    max_speed_error_mps: maxSpeed, max_yaw_error_rad_s: maxYaw, cases,
  };
}

if (import.meta.main) {
  assert.equal(process.argv.length, 3, 'Usage: replay.ts recording.json');
  console.log(JSON.stringify(await replay(readFileSync(process.argv[2]))));
}
