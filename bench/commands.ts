// Rebuild a short command program from the public Motion 04 fit.
// Never run this profile inside a forecast adapter.
import {readFileSync} from 'node:fs';
import {driver} from '../scripts/pace/motion.mjs';

const act = driver(JSON.parse(readFileSync(process.argv[2], 'utf8')));
process.chdir('vendor/librecorsa');
const {newCar, step} = await import('../scripts/pace/physics.ts');
const seed = 0;
const {car, env} = newCar({seed});
car.setOvertakingRules('straight-mode-2026');
const commands: number[][] = [];
for (let i = 0; i < 724; ++i) {
  const {action} = act(car.vxMs, car.yawRateRadS);
  const {failed} = step(car, env, action[0], action[1]);
  if (failed) throw Error(`Motion 04 failed at step ${i + 1}: ${failed}`);
  commands.push(action);
}
console.log(JSON.stringify({seed, commands}));
