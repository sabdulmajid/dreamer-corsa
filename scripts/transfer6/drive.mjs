/** Evaluation only. The archived training launcher keeps its train-only guard. */
import {createInterface} from 'node:readline';
import {execFileSync} from 'node:child_process';
import {basename} from 'node:path';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {join, resolve} from 'node:path';
import {build} from 'esbuild';
import {chromium} from 'playwright-core';
import {game, root, hash} from '../variants/track.mjs';

async function runSession(folder, run) {
  const id = basename(folder);
  assert.match(id, /^dc_arc_[0-9a-f]{16}$/);
  const manifest = JSON.parse(readFileSync(join(folder,'manifest.json')));
  assert.equal(manifest.track_id, id);
  assert.equal(manifest.librecorsa_commit,'910669354127b71c3905c8cae0d31aefb695532a');
  const git = (...args)=>execFileSync('git',args,{cwd:game, encoding:'utf8'}).trim();
  assert.equal(git('rev-parse','HEAD'),manifest.librecorsa_commit);
  assert.equal(git('status','--porcelain','--untracked-files=no'),'');
  const read = file => {
    const bytes = readFileSync(join(folder,file));
    assert.equal(hash(bytes),manifest.files[file]);
    return bytes;
  };
  const raw = JSON.parse(read('track_data.json'));
  const model = read(id+'.glb');
  assert.equal(raw.metadata.id,id);
  assert.equal(raw.metadata.mesh.url,'/tracks/'+id+'/'+id+'.glb');
  assert.equal(raw.metadata.lengthMeters,manifest.game_length_m);

  const bridge = join(game,'src/lib/research/bridge.ts');
  let source = readFileSync(bridge,'utf8');
  const assign = "mode = params.mode ?? 'agent';";
  assert.equal(source.split(assign).length,2);
  source = source.replace(assign,"if(params.mode !== 'agent') throw Error('Teacher disabled'); "+assign);
  // Same untouched native canvas as the PNG capture. WebCodecs avoids a PNG round trip.
  const capture = 'capture() { return { episode_id:';
  assert.equal(source.split(capture).length,2);
  source = source.replace(capture, 'videoCanvas: () => hooks.capture(), '+capture);
  const guard = "hooks.trackId !== 'rwanda_official_short'";
  assert.equal(source.split(guard).length,2);
  const bundle = await build({
    entryPoints:[join(root,'scripts/variants/session.ts')], bundle:true, write:false,
    tsconfig:join(game,'tsconfig.json'), format:'esm', platform:'browser', target:'esnext',
    define:{'process.env':'{}','process.env.NODE_ENV':'"production"','process.env.NEXT_PUBLIC_HOSTED_CONTENT':'"0"',
            'process.env.NEXT_PUBLIC_ONLINE_API':'""'},
    plugins:[{name:'transfer-circuit', setup(builder) {
      builder.onLoad({filter:/research\/bridge\.ts$/}, ({path})=>{
        assert.equal(path,bridge);
        return {contents:source.replace(guard, 'hooks.trackId !== '+JSON.stringify(id))
          .replace('Initial profile requires bundled LC26 and RISE Short','Expected LC26 on this generated track'),loader:'ts'};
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
const [track,mode]=process.argv.slice(2);
assert.ok(['smoke','pilot','test'].includes(mode));
await runSession(track, async ({id,manifest,page,bundleBytes,workerBytes})=>{
  assert.equal(manifest.split,mode==='test'?'test':'train');
  const reset = await page.evaluate(async mode=>{
    const api = window.__librecorsaResearch;
    if (api.active) throw Error('Nonempty session');
    let refused=false;
    try { api.reset({mode:'native_reference'}); }
    catch (e) { refused=e.message==='Teacher disabled'; }
    if (!refused || api.active) throw Error('Reference guard failed');
    const r=api.reset({mode:'agent',seed:1,initial_speed_mps:5,max_steps:mode==='smoke'?25:6500});
    if (r.state.tick!==0 || r.info.teacher_enabled || r.info.ai_autopilot) throw Error('Wrong reset');
    window.packets=[];
    if (mode!=='pilot') {
      const config={codec:'avc1.42E01F',width:1280,height:720,framerate:25,
        bitrate:3600000,latencyMode:'realtime',avc:{format:'annexb'}};
      if (!(await VideoEncoder.isConfigSupported(config)).supported) throw Error('H264 unavailable');
      window.encoder=new VideoEncoder({
        output:packet=>{
          const data=new Uint8Array(packet.byteLength);
          packet.copyTo(data);
          let binary='';
          for(let i=0;i<data.length;i+=8192) binary+=String.fromCharCode(...data.subarray(i,i+8192));
          window.packets.push([packet.timestamp,btoa(binary)]);
        },
        error:e=>{throw e}
      });
      window.encoder.configure(config);
    }
    return {id:r.info.track_id,refused};
  },mode);
  assert.equal(reset.id,id);
  const announce = x=>process.stdout.write(JSON.stringify(x)+'\n');
  announce({track_id:id,teacher_blocked:reset.refused,manifest,
    bundle_sha256:hash(bundleBytes),worker_sha256:hash(workerBytes)});
  const commands=createInterface({input:process.stdin,terminal:false});
  const iterator=commands[Symbol.asyncIterator]();
  let action=null;
  try {
    while (true) {
      const row=await page.evaluate(async action=>{
        const api=window.__librecorsaResearch;
        const r=action===null ? api.state() : api.step(action);
        if (r.info.teacher_enabled || r.info.ai_autopilot || r.info.teacher_recommendations_allowed ||
            r.image.tick!==r.state.tick) throw Error('Wrong frame or mode');
        if (window.encoder) {
          const i=r.state.step_id;
          const frame=new VideoFrame(api.videoCanvas(),{timestamp:i*40000,duration:40000});
          window.encoder.encode(frame,{keyFrame:i%50===0});
          frame.close();
          if (r.terminated || r.truncated) {
            await window.encoder.flush();
            window.encoder.close();
          }
        }
        return {...r,reward:0,packets:window.packets.splice(0)};
      },action);
      announce(row);
      if (row.terminated || row.truncated) break;
      const input=await iterator.next();
      if (input.done) throw Error('Missing policy command');
      action=JSON.parse(input.value);
      assert.ok(Array.isArray(action) && action.length===2 &&
                action.every(x=>Number.isFinite(x) && Math.abs(x)<=1));
    }
  } finally {commands.close();}
});
