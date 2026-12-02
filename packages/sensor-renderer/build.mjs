import { build } from 'esbuild';
import { mkdir, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
const here = path.dirname(fileURLToPath(import.meta.url));
await mkdir(path.join(here, 'dist'), { recursive: true });
await build({ entryPoints: [path.join(here, 'render-entry.js')], bundle: true, format: 'esm', platform: 'browser', outfile: path.join(here, 'dist', 'render.js'), sourcemap: true });
await writeFile(path.join(here, 'dist', 'index.html'), '<!doctype html><html><head><meta charset="utf-8"><title>DreamerCorsa sensor renderer</title></head><body style="margin:0"><script type="module" src="/render.js"></script></body></html>');
console.log('Sensor renderer built.');
