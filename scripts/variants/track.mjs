import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { basename, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export const root = fileURLToPath(new URL('../../', import.meta.url));
export const game = join(root, 'vendor/librecorsa');
export const hash = bytes => createHash('sha256').update(bytes).digest('hex');

export function trainingTrack(folder) {
  const source = resolve(folder);
  const id = basename(source);
  assert.match(id, /^dc_arc_[0-9a-f]{16}$/);
  const manifest = JSON.parse(readFileSync(join(source, 'manifest.json')));
  assert.equal(manifest.track_id, id);
  assert.equal(manifest.split, 'train', 'Reference checks restricted to training circuits');
  assert.equal(manifest.librecorsa_commit, '910669354127b71c3905c8cae0d31aefb695532a');
  assert.equal(execFileSync('git', ['rev-parse', 'HEAD'], {cwd: game, encoding: 'utf8'}).trim(), manifest.librecorsa_commit);
  assert.equal(execFileSync('git', ['status','--porcelain','--untracked-files=no'], {cwd: game, encoding: 'utf8'}), '');
  const read = file => {
    const bytes = readFileSync(join(source,file));
    assert.equal(hash(bytes), manifest.files[file], file);
    return bytes;
  };
  const layout = JSON.parse(read('source/layout.json'));
  const sides = [4,5,6,4,5,6,4,5][layout.seed % 10];
  assert.ok(Number.isSafeInteger(layout.seed) && layout.seed >= 0 && sides);
  assert.equal(layout.family, 'arc' + sides);
  assert.equal(layout.split, manifest.split);
  assert.equal(layout.parent_id, manifest.parent_id);
  const raw = JSON.parse(read('track_data.json'));
  assert.equal(raw.metadata.id,id);
  assert.equal(raw.metadata.mesh.url, '/tracks/' + id + '/' + id + '.glb');
  assert.equal(raw.metadata.lengthMeters,manifest.game_length_m);
  const model = read(id+'.glb');
  return {id, manifest, raw, model, path:join(source,id+'.glb')};
}

