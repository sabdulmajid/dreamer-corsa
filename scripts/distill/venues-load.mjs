// Reset only. No policy input, image, game pose or control leaves the page.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { chromium } from 'playwright-core';

const manifest = JSON.parse(await readFile(new URL('./venues.json', import.meta.url)));
const port = Number(process.argv[2] ?? 32923);
assert.ok(Number.isInteger(port) && port >= 1 && port <= 65535);
const origin = 'http://127.0.0.1:' + port;

for (const [id, track] of Object.entries(manifest.tracks)) {
  const browser = await chromium.launch({
    executablePath: process.env.CORSA_CHROME_PATH,
    args: process.env.CORSA_CHROME_ARGS ? JSON.parse(process.env.CORSA_CHROME_ARGS)
      : process.platform === 'darwin' ? ['--enable-gpu','--use-angle=metal'] : ['--enable-gpu'],
  });
  try {
    const page = await browser.newPage({
      viewport: {width: 1280, height: 720}, deviceScaleFactor: 1, serviceWorkers: 'block',
    });
    const assets = new Map(), errors = [], reporting = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('request', request => {
      if (/\/api\/(live|laps|usage)/.test(request.url())) reporting.push(request.url());
    });
    page.on('response', response => {
      const url = new URL(response.url());
      const name = 'public' + url.pathname;
      if (url.origin === origin && track.assets.includes(name)) assets.set(name, response);
    });
    const timeout = 180000;
    await page.goto(origin + '/play?sim=main&lc26engine=rigid&track=' + id + '&research=1',
                    {waitUntil:'domcontentloaded',timeout});
    await page.waitForFunction(() => window.__librecorsaResearch?.ready, null, {timeout});
    const reset = await page.evaluate(() => {
      const api = window.__librecorsaResearch;
      if (api.active) throw Error('Dirty initial state');
      let rejected = false;
      try { api.reset({mode:'native_reference'}); }
      catch (e) { rejected = String(e).includes('Native reference mode is disabled'); }
      if (!rejected || api.active) throw Error('Native reference guard failed before reset');
      const {info, state} = api.reset({mode:'agent',seed:0,max_steps:1,initial_speed_mps:5});
      const f = info.fidelity;
      return {
        id:info.track_id, profile:info.track_profile, length_m:info.track_length_m,
        ticks:info.native_physics_ticks, step:state.step_id, tick:state.tick,
        car:info.vehicle, camera:info.camera, graphics:f.effective_graphics_plan.quality,
        meshes:f.original_car_mesh_loaded && f.original_track_mesh_loaded && !f.procedural_fallback_visible,
        loaded:f.actual_track_id, gpu:f.webgl_renderer, sky:f.sky?.physical_sky_showing,
        teacher_blocked:rejected && !info.teacher_enabled && !info.ai_autopilot && !info.teacher_recommendations_allowed,
      };
    });
    assert.equal(reset.id,id);
    assert.equal(reset.loaded,id);
    assert.equal(reset.length_m,track.length_m);
    assert.deepEqual(reset.profile, {
      venue_id:track.venue_id, layout_id:id, split:'test', native_reference_allowed:false,
    });
    assert.deepEqual([reset.ticks,reset.step,reset.tick],[0,0,0]);
    assert.deepEqual([reset.car,reset.camera,reset.graphics],['lc26','tv_pod','high']);
    assert.deepEqual([reset.meshes,reset.sky,reset.teacher_blocked],[true,true,true]);
    assert.doesNotMatch(reset.gpu,/swiftshader|llvmpipe|software/i);
    for (const name of track.assets) {
      const response = assets.get(name);
      assert.equal(response?.status(),200,name);
      // Large game meshes exceed Chromium's inspector buffer. Verify an independent
      // GET from the same local URL as well as the actual loader response status.
      const copy = await page.request.get(response.url(), {maxRedirects:0});
      assert.equal(copy.status(),200,name);
      const sha = createHash('sha256').update(await copy.body()).digest('hex');
      await copy.dispose();
      assert.equal(sha,manifest.files_sha256[name],name);
    }
    assert.deepEqual(reporting,[]);
    assert.deepEqual(errors,[]);
    console.log(JSON.stringify({id, verified_assets:assets.size, length_m:reset.length_m,
      native_physics_ticks:reset.ticks, teacher_blocked:reset.teacher_blocked,
      original_meshes:reset.meshes, camera:reset.camera, sky:reset.sky, graphics:reset.graphics}));
  } finally {
    await browser.close();
  }
}
