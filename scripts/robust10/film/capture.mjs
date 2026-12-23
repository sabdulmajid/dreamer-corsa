/** Render recorded controls in LibreCorsa. The original game code is bundled unchanged. */
import assert from 'node:assert/strict';
import {execFileSync, spawn} from 'node:child_process';
import {once} from 'node:events';
import {closeSync, openSync, readFileSync, writeFileSync, writeSync} from 'node:fs';
import {join, resolve} from 'node:path';
import {build} from 'esbuild';
import {chromium} from 'playwright-core';
import {game, root, hash} from '../../variants/track.mjs';
import {capture, encode} from '../../showcase/audio.mjs';

const [mode, log, prefix, startArg, endArg, lane] = process.argv.slice(2);
const start = Number(startArg), end = Number(endArg);
assert.ok(Number.isInteger(start) && Number.isInteger(end) && start > 0 && end > start);
const plan = JSON.parse(readFileSync(join(root, 'evidence/robust10/plan.json')));
const git = (...args) => execFileSync('git', args, {cwd:game, encoding:'utf8'}).trim();
assert.equal(git('rev-parse', 'HEAD'), plan.game_commit);
assert.equal(git('status', '--porcelain', '--untracked-files=no'), '');
const data = readFileSync(join(game, 'public/tracks', plan.track, 'track_data.json'));
assert.equal(hash(data), plan.track_sha256);
// The small session host expects the directory name in the metadata.
const track = JSON.parse(data);
track.metadata.id = plan.track;

async function bundle() {
  const options = {bundle:true, write:false, format:'esm', platform:'browser', target:'esnext'};
  const [main, worker] = await Promise.all([
    build({...options, entryPoints:[join(root, 'scripts/variants/session.ts')],
      tsconfig:join(game, 'tsconfig.json'),
      define:{'process.env':'{}', 'process.env.NODE_ENV':'"production"',
              'process.env.NEXT_PUBLIC_HOSTED_CONTENT':'"0"', 'process.env.NEXT_PUBLIC_ONLINE_API':'""'}}),
    build({...options, entryPoints:[join(game, 'src/lib/render/car-lod-worker.ts')]}),
  ]);
  return {
    '/run.js':Buffer.from(main.outputFiles[0].contents),
    '/car-lod-worker.ts':Buffer.from(worker.outputFiles[0].contents),
  };
}

async function render() {
  const files = await bundle();
  const index = '<style>*{margin:0}#game{width:100vw;height:100vh}</style>' +
    '<div id="game"></div><script type="module" src="/run.js"></script>';
  const origin = 'http://127.0.0.1:32959';
  const browser = await chromium.launch({
    executablePath:process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    args: process.platform === 'darwin' ? ['--enable-gpu','--use-angle=metal'] : ['--enable-gpu']
  });
  try {
    const page = await browser.newPage({viewport:{width:1280,height:720},deviceScaleFactor:1,serviceWorkers:'block'});
    const errors = [];
    page.on('pageerror', e => {errors.push(e.message); console.error(e.stack)});
    await page.route('**/*', async route => {
      const url = new URL(route.request().url());
      const path = url.pathname;
      if (url.origin !== origin || route.request().method() !== 'GET' || path.startsWith('/api/'))
        return route.abort();
      if (path === '/play') return route.fulfill({body:index, contentType:'text/html'});
      if (files[path]) return route.fulfill({body:files[path], contentType:'text/javascript'});
      if (path === '/generated.json') return route.fulfill({json:track});
      const asset = resolve(game, 'public', '.'+path);
      if (!asset.startsWith(join(game, 'public')+'/')) return route.abort();
      try { return await route.fulfill({path:asset}); }
      catch (e) {
        if (e.code !== 'ENOENT') throw e;
        return route.fulfill({status:404,body:''});
      }
    });
    await page.goto(origin+'/play?sim=main&lc26engine=rigid&track='+plan.track+'&research=1');
    await page.waitForFunction(() => window.__librecorsaResearch?.ready, null, {timeout:90000});
    const rows = readFileSync(log,'utf8').trimEnd().split('\n').map(x => JSON.parse(x).state);
    assert.ok(rows.length >= end);
    const ff = spawn('ffmpeg',['-n','-v','error','-framerate','25','-f','image2pipe',
      '-vcodec','png','-i','pipe:0','-vf','scale=608:342:flags=lanczos','-pix_fmt','yuv420p',
      '-threads','3','-c:v','libx264','-crf','14','-preset','veryfast',prefix+'.mp4'],
      {stdio:['pipe','ignore','inherit']});
    const exit = once(ff,'close');
    const sensor = openSync(prefix+'.rgb', 'wx');
    let count = 0;
    try {
      await page.exposeFunction('emitRecord', async (step, png, rgb) => {
        assert.equal(step, start+count++);
        assert.ok(png.startsWith('data:image/png;base64,'));
        const raw = Buffer.from(rgb,'base64');
        assert.equal(raw.length,64*64*3);
        writeSync(sensor,raw);
        if (!ff.stdin.write(Buffer.from(png.split(',')[1],'base64'))) await once(ff.stdin,'drain');
      });
      const result = await page.evaluate(async ({rows, start, plan}) => {
        const api = window.__librecorsaResearch;
        const max = {speed_mps:0, yaw_rad_s:0, position_m:0, quaternion:0};
        const norm = (a,b,sign=1) => Math.hypot(...a.map((x,k) => x-sign*b[k]));
        let renderer;
        for (const [i, s] of rows.entries()) {
          const r = i ? api.step(s.requested_action) : api.reset({
            mode:'agent', seed:plan.environment_seed, initial_speed_mps:5, max_steps:plan.max_steps
          });
          const a = r.state, f = r.info.fidelity;
          renderer = f.webgl_renderer;
          if (a.tick !== i*20 || a.step_id !== i || s.tick !== a.tick || r.info.teacher_enabled ||
              r.info.ai_autopilot || r.info.track_id !== plan.track || r.info.camera !== 'tv_pod' ||
              !f.original_car_mesh_loaded || !f.original_track_mesh_loaded || f.racing_line_visible ||
              f.canvas_width !== 1280 || f.canvas_height !== 720 || f.configured_graphics.quality !== 'high')
            throw Error('Wrong game or clock at '+i);
          max.speed_mps = Math.max(max.speed_mps, Math.abs(a.speed_mps - s.speed_mps));
          max.yaw_rad_s = Math.max(max.yaw_rad_s, Math.abs(a.yaw_rate - s.yaw_rate));
          max.position_m = Math.max(max.position_m, norm(a.position,s.position));
          max.quaternion = Math.max(max.quaternion, Math.min(norm(a.quaternion,s.quaternion),
                                                           norm(a.quaternion,s.quaternion,-1)));
          if (!Object.values(max).every(x => Number.isFinite(x) && x < 1e-5))
            throw Error('Motion mismatch at step '+i+' '+JSON.stringify(max));
          if (i < start) continue;
          const image = api.capture();
          if (image.step_id !== i || image.tick !== a.tick || r.image.tick !== a.tick)
            throw Error('Frame clock mismatch');
          await window.emitRecord(i, image.png_data_url, r.image.rgb_base64);
        }
        return {max, renderer};
      }, {rows:rows.slice(0,end),start,plan});
      assert.equal(count, end-start);
      assert.deepEqual(errors, []);
      writeFileSync(prefix+'.json', JSON.stringify({...result, frames:count, start, end,
        bundle_sha256:hash(files['/run.js']),worker_sha256:hash(files['/car-lod-worker.ts'])},null,2)+'\n',
        {flag:'wx'});
    } finally {
      closeSync(sensor);
      ff.stdin.end();
      await exit;
    }
    assert.equal(ff.exitCode,0);
  } finally {
    await browser.close();
  }
}

if (mode === 'video') await render();
else if (mode === 'sound') {
  assert.ok(['memory', 'fallback'].includes(lane));
  const engine = await capture(resolve(log), undefined, false, true);
  encode(engine, prefix+'.mp4', prefix+'.m4a', {lane,windows:[{start,frames:end-start}]});
} else throw Error('Expected video or sound');
