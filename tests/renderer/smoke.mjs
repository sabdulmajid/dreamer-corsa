import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';

const port = process.argv[2];
assert(port, 'Usage: node tests/renderer/smoke.mjs RENDERER_PORT [OUTPUT_DIRECTORY]');
const output = process.argv[3] ?? 'runs/renderer-smoke';
const sim = spawn(process.execPath, ['--import', 'tsx', 'packages/sim-runner/server.ts'], {
  env: { ...process.env, TSX_TSCONFIG_PATH: 'packages/sim-runner/tsconfig.json' },
  stdio: ['pipe', 'pipe', 'inherit'],
});
const lines = createInterface({ input: sim.stdout })[Symbol.asyncIterator]();
let id = 0;
async function rpc(method, params = {}) {
  sim.stdin.write(JSON.stringify({ id: ++id, method, params }) + '\n');
  const { value, done } = await lines.next();
  assert(!done, 'Simulator exited before response');
  const reply = JSON.parse(value);
  assert.equal(reply.id, id);
  assert(reply.ok, JSON.stringify(reply.error));
  return reply;
}
async function renderApi(endpoint, data) {
  const response = await fetch(`http://127.0.0.1:${port}/${endpoint}`, {
    method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(data),
  });
  const result = await response.json();
  assert(result.ok, JSON.stringify(result));
  return result;
}
function decode(result) {
  const pixels = Buffer.from(result.rgb_base64, 'base64');
  assert.equal(pixels.length, result.width * result.height * 3);
  assert(new Set(pixels).size > 16, 'Camera image has insufficient color variation');
  return pixels;
}
async function saveFrame(name, frame) {
  await writeFile(path.join(output, name + '.ppm'), Buffer.concat([
    Buffer.from(`P6\n${frame.width} ${frame.height}\n255\n`), decode(frame),
  ]));
}
try {
  const first = await rpc('reset', { track_id: 'oval_train_001', seed: 1 });
  const track = first.info.track_glb_path.replace(/^assets\/tracks\//, '');
  await mkdir(output, { recursive: true });
  await renderApi('reset', { env_id: 'smoke', track_glb_path: track });
  const a = await renderApi('render', { env_id: 'smoke', state: first.state });
  const b = await renderApi('render', { env_id: 'smoke', state: first.state });
  assert.deepEqual(decode(a), decode(b), 'Identical state must produce identical pixels');
  assert.equal(a.tick, first.state.tick);
  assert.equal(a.width, 64);
  assert.equal(a.height, 64);
  await saveFrame('sensor-start', a);
  let moved;
  for (let i = 0; i < 30; i++) moved = await rpc('step', { action: [0, 0.2] });
  const c = await renderApi('render', { env_id: 'smoke', state: moved.state });
  assert.notDeepEqual(decode(a), decode(c), 'Moving car must change the camera image');
  await saveFrame('sensor-moved', c);
  await renderApi('reset', { env_id: 'spectator', track_glb_path: track, width: 640, height: 360, fov: 70 });
  const spectator = await renderApi('render', { env_id: 'spectator', state: moved.state, view: 'spectator' });
  await saveFrame('spectator', spectator);
  await writeFile(path.join(output, 'evidence.json'), JSON.stringify({
    kind: 'renderer_smoke_not_learned_driver', first: first.state, moved: moved.state,
    repeat_pixels_equal: true, motion_changes_pixels: true, track,
  }, null, 2) + '\n');
  console.log(JSON.stringify({ ok: true, output, tick: moved.state.tick, sim_time: moved.state.sim_time }));
} finally {
  await renderApi('close', { env_id: 'smoke' }).catch(() => {});
  await renderApi('close', { env_id: 'spectator' }).catch(() => {});
  sim.kill('SIGTERM');
}
