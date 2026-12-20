/** Serve the pinned game and one generated training route inside an isolated Chrome page. */
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {join, resolve} from 'node:path';
import {build} from 'esbuild';
import {chromium} from 'playwright-core';
import {game, root, hash, trainingTrack} from './track.mjs';

export async function runSession(folder, reference, run) {
  assert.equal(typeof reference,'boolean');
  const {id, manifest, raw, model} = trainingTrack(folder);
  const bridge = join(game,'src/lib/research/bridge.ts');
  let source = readFileSync(bridge,'utf8');
  if (!reference) {
    const assign = "mode = params.mode ?? 'agent';";
    assert.equal(source.split(assign).length,2);
    source = source.replace(assign, "if(params.mode !== 'agent') throw Error('Teacher disabled'); "+assign);
  }
  const guard = "hooks.trackId !== 'rwanda_official_short'";
  assert.equal(source.split(guard).length,2);
  const bundle = await build({
    entryPoints:[join(root,'scripts/variants/session.ts')], bundle:true, write:false,
    tsconfig:join(game,'tsconfig.json'), format:'esm', platform:'browser', target:'esnext',
    define:{'process.env':'{}','process.env.NODE_ENV':'"production"','process.env.NEXT_PUBLIC_HOSTED_CONTENT':'"0"',
            'process.env.NEXT_PUBLIC_ONLINE_API':'""'},
    plugins:[{name:'training-circuit', setup(builder) {
      builder.onLoad({filter:/research\/bridge\.ts$/}, ({path})=>{
        assert.equal(path,bridge);
        return {contents:source.replace(guard, 'hooks.trackId !== '+JSON.stringify(id))
          .replace('Initial profile requires bundled LC26 and RISE Short','Expected LC26 on this generated training track'),loader:'ts'};
      });
    }}],
  });
  const bundleBytes = bundle.outputFiles[0].contents;
  const worker = await build({entryPoints:[join(game,'src/lib/render/car-lod-worker.ts')],
    bundle:true, write:false, format:'esm', platform:'browser', target:'esnext'});
  const workerBytes = worker.outputFiles[0].contents;
  const index = '<style>*{margin:0}#game{width:100vw;height:100vh}</style><div id="game"></div><script type="module" src="/run.js"></script>';
  const browser = await chromium.launch({executablePath:process.env.CORSA_CHROME_PATH,
    args:process.platform==='darwin'?['--enable-gpu','--use-angle=metal']:['--enable-gpu']});
  try {
    const page = await browser.newPage({viewport:{width:1280,height:720},deviceScaleFactor:1,serviceWorkers:'block'});
    const origin = 'http://127.0.0.1:32959';
    let meshRequested = false;
    const errors = [], blocked = [];
    page.on('pageerror',e=>{errors.push(e.message); console.error(e.stack)});
    page.on('console',m=>{if(m.type()==='error') console.error(m.text().slice(0,250))});
    // Serve only in memory. No network request leaves the page.
    await page.route('**/*',async route=>{
      const url = new URL(route.request().url()), path = url.pathname;
      if (url.origin!==origin || path.startsWith('/api/') || route.request().method()!=='GET') {
        blocked.push(path);
        return route.abort();
      }
      if(path==='/play') return route.fulfill({body:index,contentType:'text/html'});
      if(path==='/run.js') return route.fulfill({body:Buffer.from(bundleBytes),contentType:'text/javascript'});
      if(path==='/car-lod-worker.ts') return route.fulfill({body:Buffer.from(workerBytes),contentType:'text/javascript'});
      if(path==='/generated.json') return route.fulfill({json:raw});
      if(path===raw.metadata.mesh.url) {
        meshRequested=true;
        return route.fulfill({body:model,contentType:'model/gltf-binary'});
      }
      const asset = resolve(game,'public','.'+path);
      if(asset.startsWith(join(game,'public')+'/') && !path.startsWith('/tracks/')) {
        try {return await route.fulfill({path:asset});}
        catch (e) { if(e.code!=='ENOENT') throw e; }
      }
      errors.push('Missing local asset '+path);
      return route.fulfill({status:404,body:''});
    });
    await page.goto(origin+'/play?sim=main&lc26engine=rigid&track='+id+'&research=1');
    if(errors.length) throw Error(errors[0]);
    await page.waitForFunction(()=>window.__librecorsaResearch?.ready,null,{timeout:90000});
    await run({id, manifest, model, page, bundleBytes, workerBytes});
    assert.ok(meshRequested,'Missing generated track mesh');
    assert.deepEqual(errors,[]);
    assert.deepEqual(blocked,[]);
  } finally {
    await browser.close();
  }
}
