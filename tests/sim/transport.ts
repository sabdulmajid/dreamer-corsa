import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { once } from 'node:events';
import { ROOT } from '../../packages/sim-runner/episode.ts';

const child = spawn(process.execPath, ['--disable-warning=THREE_CJS_DEPRECATED', '--import', 'tsx', 'packages/sim-runner/server.ts'], {
  cwd: ROOT, env: { ...process.env, TSX_TSCONFIG_PATH: 'packages/sim-runner/tsconfig.json' },
  stdio: ['pipe', 'pipe', 'inherit'],
});
const exit = once(child, 'exit');
const lines = createInterface({ input: child.stdout });
const replies = lines[Symbol.asyncIterator]();
const timer = setTimeout(() => { child.kill(); throw new Error('Transport test timed out'); }, 30_000);
const send = async (request: unknown) => {
  child.stdin.write(JSON.stringify(request) + '\n');
  const reply = await replies.next();
  assert.equal(reply.done, false, 'Server ended before reply');
  return JSON.parse(reply.value!);
};

try {
  for (const payload of [null, [], 'bad', { id: 1, method: 'reset', params: [] }]) {
    assert.equal((await send(payload)).ok, false);
  }
  const reset = await send({ id: 1, method: 'reset', params: { seed: 8, max_steps: 5 } });
  assert.equal(reset.ok, true);
  assert.equal(reset.state.tick, 0);
  const request = { id: 2, method: 'step', params: { action: [0, 0.3] } };
  const first = await send(request);
  assert.equal(first.ok, true);
  assert.equal(first.state.tick, 20);
  assert.deepEqual(await send(request), first, 'An identical retry must return the saved reply');
  assert.equal((await send({ ...request, params: { action: [0, 1] } })).ok, false);
  assert.equal((await send({ id: 1, method: 'reset' })).ok, false, 'An old request must not reset state');
  assert.equal((await send({ id: 3, method: 'step', params: { action: [0] } })).ok, false);
  const second = await send({ id: 4, method: 'step', params: { action: [0, 0] } });
  assert.equal(second.state.tick, 40, 'Rejected requests must not advance physics');
  assert.equal(second.state.episode_id, reset.state.episode_id);
  assert.equal((await send({ id: 5, method: 'close' })).closed, true);
  assert.equal((await exit)[0], 0);
  console.log(JSON.stringify({ passed: true, checks: ['invalid inputs leave process alive', 'identical retry is idempotent', 'stale and changed requests rejected', 'only valid action advances physics', 'close replies then exits'] }));
} finally {
  clearTimeout(timer);
  if (child.exitCode === null) child.kill();
  lines.close();
}
