"""Separate privileged controller process. Its state never enters model inputs."""
import hashlib
import numpy as np
from corsa_env import ROOT
from corsa_env.transport import JsonProcess, node_binary

POLICY_SOURCE = 'privileged_reference_controller'
CONTROLLER_PATH = 'tools/baselines/centerline.ts'

# Import the tested controller itself; do not copy or reimplement its formula.
HELPER_SOURCE = r'''
import { createInterface } from 'node:readline';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { format } from 'node:util';
console.log = (...args) => process.stderr.write(format(...args) + '\n');
const controllerPath = './tools/baselines/centerline.ts';
const hash = () => createHash('sha256').update(readFileSync(controllerPath)).digest('hex');
const controllerHash = hash();
const { control, PROFILE } = await import(controllerPath);
if (hash() !== controllerHash) throw new Error('Controller changed while loading');
const { getActiveTrackData, setActiveTrack } = await import('./vendor/librecorsa/src/lib/track-data.ts');
let track = null;
let trackId = null;
const input = createInterface({ input: process.stdin, crlfDelay: Infinity });
for await (const line of input) {
  let request = {};
  let close = false;
  let response;
  try {
    request = JSON.parse(line);
    const params = request.params ?? {};
    if (request.method === 'profile') {
      response = { profile: PROFILE, controller_sha256: controllerHash };
    } else if (request.method === 'load_track') {
      trackId = params.track_id;
      if (typeof trackId !== 'string' || !/^[a-z0-9_]+$/.test(trackId)) throw new Error('Invalid track_id');
      const base = `./assets/tracks/${trackId}`;
      const manifest = JSON.parse(readFileSync(`${base}/manifest.json`, 'utf8'));
      if (manifest.track_id !== trackId || manifest.split !== 'train') throw new Error('Only TRAIN tracks are allowed');
      setActiveTrack(trackId, JSON.parse(readFileSync(`${base}/track_data.json`, 'utf8')));
      track = getActiveTrackData(1200);
      response = { track_id: trackId, track_split: 'train' };
    } else if (request.method === 'control') {
      if (!track || params.track_id !== trackId) throw new Error('Load the matching TRAIN track first');
      response = control(track, params.state, params.track_distance_m);
    } else if (request.method === 'close') {
      response = { closed: true }; close = true;
    } else throw new Error('Unknown reference-controller method');
    response = { id: request.id, ok: true, ...response };
  } catch (error) {
    response = { id: request.id ?? null, ok: false, error: { code: 'REFERENCE_ERROR', message: String(error) } };
  }
  process.stdout.write(JSON.stringify(response) + '\n');
  if (close) { input.close(); process.stdin.destroy(); break; }
}
'''


def bounded_float32(action):
    action = np.asarray(action, np.float32)
    if action.shape != (2,) or not np.isfinite(action).all():
        raise ValueError('Reference control must contain two finite numbers')
    if np.any(np.abs(action) > 1):
        raise ValueError('Reference controller returned an out-of-range action')
    return action.copy()


class PrivilegedReference:
    def __init__(self, root=ROOT):
        self.child = JsonProcess([
            node_binary(root), '--import', 'tsx', '--input-type=module',
            '-e', HELPER_SOURCE], root, timeout=15,
            env={'TSX_TSCONFIG_PATH': 'packages/sim-runner/tsconfig.json'})
        try:
            reply = self.child.request('profile')
            self.profile = reply['profile']
            self.controller_sha256 = reply['controller_sha256']
            expected = hashlib.sha256((root / CONTROLLER_PATH).read_bytes()).hexdigest()
            if self.controller_sha256 != expected:
                raise RuntimeError('Loaded controller hash does not match its source')
            if self.profile.get('learned_driver') is not False or self.profile.get('privileged') is not True:
                raise RuntimeError('Reference profile must explicitly declare privileged non-learned control')
        except BaseException:
            self.child.close()
            raise
        self.track_id = None

    def control(self, state, info):
        if info['track_split'] != 'train':
            raise ValueError('Reference collection is restricted to TRAIN tracks')
        if self.track_id != info['track_id']:
            self.child.request('load_track', track_id=info['track_id'])
            self.track_id = info['track_id']
        reply = self.child.request('control', track_id=self.track_id,
            state=state, track_distance_m=info['track_s_m'])
        return bounded_float32(reply['action']), reply['diagnostic']

    def close(self):
        self.child.close()
