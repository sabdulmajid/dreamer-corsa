#!/usr/bin/env node
// Download only the three audited official assets. Hosted binaries stay outside Git.
import { createReadStream, createWriteStream, constants } from 'node:fs';
import * as fs from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { dirname, join, resolve } from 'node:path';
import { Readable, Transform } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { parseArgs } from 'node:util';

const assets = [
  { path: 'tracks/spielberg_inner/track_data.json', bytes: 85856,
    sha256: 'ceef64e2f4e431223e5827453b3f6bc4e02a39983f0836500e15c62b8c947b76' },
  { path: 'tracks/spielberg/spielberg.shared.1502e47b.glb', bytes: 27079444,
    sha256: '9fbd960f93d449698da11cb5762529cdfe722e9c12cab5cefa78ccf83f4b3065' },
  { path: 'tracks/spielberg_inner/spielberg_inner.layout.1502e47b.glb', bytes: 1877256,
    sha256: 'd7fcb32c72a8c6f7b7431755a509eafbf541a5128f8d2449da3bee0375338395' },
];
const usage = 'Usage: node scripts/assets/fetch-spielberg.mjs --public-dir /path/to/app/public [--cache-public-dir /path/to/cached/public]';

async function optionalStat(path) {
  try { return await fs.lstat(path); }
  catch (error) { if (error.code === 'ENOENT') return null; throw error; }
}

async function checkParents(root, relative, create = false) {
  let path = root;
  for (const part of relative.split('/').slice(0, -1)) {
    path = join(path, part);
    if (create) await fs.mkdir(path).catch(error => { if (error.code !== 'EEXIST') throw error; });
    const stat = await optionalStat(path);
    if (stat && (!stat.isDirectory() || stat.isSymbolicLink())) throw new Error(`Not a real directory: ${path}`);
  }
}

async function verify(path, asset) {
  const stat = await optionalStat(path);
  if (!stat) return false;
  if (!stat.isFile() || stat.isSymbolicLink()) throw new Error(`Refusing a non-regular file: ${path}`);
  if (stat.size !== asset.bytes) throw new Error(`Size mismatch; preserved ${path} (expected ${asset.bytes}, found ${stat.size})`);
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(path)) hash.update(chunk);
  if (hash.digest('hex') !== asset.sha256) throw new Error(`SHA-256 mismatch; preserved ${path}`);
  return true;
}

async function download(asset, temporary) {
  const url = `https://librecorsa.org/${asset.path}`;
  const response = await fetch(url, { headers: { 'User-Agent': 'Mozilla/5.0' },
    redirect: 'error', signal: AbortSignal.timeout(120000) });
  if (!response.ok || !response.body) throw new Error(`Official asset request failed: HTTP ${response.status} ${url}`);
  let bytes = 0;
  const limit = new Transform({ transform(chunk, encoding, callback) {
    bytes += chunk.length;
    callback(bytes > asset.bytes ? new Error(`Official asset exceeds its pinned size: ${url}`) : null, chunk);
  } });
  await pipeline(Readable.fromWeb(response.body), limit, createWriteStream(temporary, { flags: 'wx', mode: 0o644 }));
}

async function main() {
  const { values } = parseArgs({ options: { 'public-dir': { type: 'string' }, 'cache-public-dir': { type: 'string' }, help: { type: 'boolean' } } });
  if (values.help) { console.log(usage); return; }
  if (!values['public-dir']) throw new Error(usage);
  const root = resolve(values['public-dir']);
  const cache = values['cache-public-dir'] ? resolve(values['cache-public-dir']) : null;
  for (const path of [root, cache].filter(Boolean)) {
    const stat = await optionalStat(path);
    if (!stat?.isDirectory() || stat.isSymbolicLink()) throw new Error(`Expected an existing real public directory: ${path}`);
  }
  // Reject any conflicting destination before downloading or placing another file.
  const existing = new Set();
  for (const asset of assets) {
    await checkParents(root, asset.path);
    if (await verify(join(root, asset.path), asset)) existing.add(asset.path);
  }
  for (const asset of assets) {
    const destination = join(root, asset.path);
    if (existing.has(asset.path)) { console.log(`Verified; skipped ${asset.path}`); continue; }
    let source = null;
    if (cache) {
      await checkParents(cache, asset.path);
      const candidate = join(cache, asset.path);
      if (await verify(candidate, asset)) source = candidate;
    }
    await checkParents(root, asset.path, true);
    const temporaryDir = await fs.mkdtemp(join(dirname(destination), '.spielberg-'));
    const temporary = join(temporaryDir, 'verified-download');
    try {
      if (source) await fs.copyFile(source, temporary, constants.COPYFILE_EXCL);
      else await download(asset, temporary);
      if (!await verify(temporary, asset)) throw new Error(`Missing downloaded asset: ${asset.path}`);
      // A same-filesystem hard link publishes the complete verified file atomically and never replaces a name.
      try { await fs.link(temporary, destination); }
      catch (error) {
        if (error.code !== 'EEXIST') throw error;
        if (!await verify(destination, asset)) throw new Error(`Destination changed during placement: ${destination}`);
      }
      console.log(`Verified; installed ${asset.path} (${source ? 'local cache' : 'official host'})`);
    } finally { await fs.rm(temporaryDir, { recursive: true, force: true }); }
  }
}

main().catch(error => { console.error(error.message); process.exitCode = 1; });
