/** Native browser side. Use one isolated page for one exposed training parent. */
import assert from 'node:assert/strict';
import {createInterface} from 'node:readline';
import {runSession} from './launch.mjs';
import {hash} from './track.mjs';

const [track, mode] = process.argv.slice(2);
assert.ok(track && ['preflight','drive'].includes(mode));
await runSession(track,false,async ({id,manifest,page,bundleBytes,workerBytes})=>{
  const reset = await page.evaluate(()=>{
    const api=window.__librecorsaResearch;
    if(api.active) throw Error('Nonempty session');
    let refused=false;
    try { api.reset({mode:'native_reference'}); }
    catch (e) { refused=e.message==='Teacher disabled'; }
    if (!refused || api.active) throw Error('Reference guard failed');
    const r=api.reset({mode:'agent',seed:1,initial_speed_mps:5,max_steps:3000});
    if (r.state.tick!==0 || r.info.teacher_enabled || r.info.ai_autopilot) throw Error('Unexpected start');
    return {id:r.info.track_id,refused};
  });
  assert.equal(reset.id,id);
  const announce = x=>process.stdout.write(JSON.stringify(x)+'\n');
  announce({track_id:id,teacher_blocked:reset.refused,manifest,
    bundle_sha256:hash(bundleBytes),worker_sha256:hash(workerBytes)});
  const commands = createInterface({input:process.stdin,terminal:false});
  const iterator=commands[Symbol.asyncIterator]();
  let action=null;
  try {
    while (true) {
      const row=await page.evaluate(action=>{
        const api=window.__librecorsaResearch;
        const r=action===null ? api.state() : api.step(action);
        const capture=api.capture();
        if (r.info.teacher_enabled || r.info.ai_autopilot || r.info.teacher_recommendations_allowed ||
            capture.tick!==r.state.tick || r.image.tick!==r.state.tick) throw Error('Wrong frame or mode');
        // The development study supplies zero reward, even after contact.
        return {...r,reward:0,png:capture.png_data_url.split(',')[1]};
      },action);
      announce(row);
      if (mode==='preflight' || row.terminated || row.truncated) break;
      const input=await iterator.next();
      if (input.done) throw Error('Missing policy command');
      action=JSON.parse(input.value);
      assert.ok(Array.isArray(action) && action.length===2 &&
                action.every(x=>Number.isFinite(x) && Math.abs(x)<=1));
    }
  } finally { commands.close(); }
});
