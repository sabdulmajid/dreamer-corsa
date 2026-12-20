/** Local, training-only LC26 reference collection on generated geometry. */
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {readFile, mkdir, appendFile, writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {hash} from './track.mjs';
import {runSession} from './launch.mjs';

const [folder, output, limit='25'] = process.argv.slice(2);
const steps = Number(limit);
assert.ok(folder && output && Number.isInteger(steps) && steps >= 1 && steps <= 6500,
  'Usage: node scripts/variants/collect.mjs TRACK_DIR NEW_OUTPUT_DIR [STEPS]');
await mkdir(output);
await runSession(folder,true,async ({id,manifest,model,page,bundleBytes,workerBytes})=>{
  const start = await page.evaluate(steps=>{
    const api=window.__librecorsaResearch;
    const {info,state}=api.reset({mode:'native_reference',seed:0,initial_speed_mps:5,max_steps:steps});
    const f=info.fidelity;
    return {id:info.track_id,vehicle:info.vehicle,camera:info.camera,seed:info.seed,
      teacher_enabled:info.teacher_enabled,tick:state.tick,renderer:info.renderer,
      model:f.original_track_mesh_loaded && f.original_car_mesh_loaded && !f.procedural_fallback_visible,
      sky:f.sky.physical_sky_showing, quality:f.effective_graphics_plan.quality,
      length:info.track_length_m,gpu:f.webgl_renderer};
  },steps);
  assert.ok(start.model && start.sky && start.teacher_enabled);
  assert.deepEqual([start.id,start.vehicle,start.camera,start.tick,start.quality,start.length],
    [id,'lc26','tv_pod',0,'high',manifest.game_length_m]);
  assert.doesNotMatch(start.gpu,/swiftshader|llvmpipe|software/i);
  const snapshot=async name=>{
    const image=await page.evaluate(()=>window.__librecorsaResearch.capture().png_data_url);
    await writeFile(join(output,name+'.png'),Buffer.from(image.split(',')[1],'base64'),{flag:'wx'});
  };
  await snapshot('start');
  let count=0,end;
  const video = join(output,'reference.mp4');
  const label = 'LC26   /   Reference driver     +     Generated '+manifest.family+'   /   Seed '+manifest.seed;
  const movie = spawn('ffmpeg',['-nostdin','-v','error','-f','image2pipe','-framerate','25/2','-vcodec','png',
    '-i','pipe:0','-vf',`scale=960:540,pad=960:594:0:54:0x101820,drawtext=font='Arial Bold':text='${label}':fontsize=19:fontcolor=white:x=18:y=17`,
    '-pix_fmt','yuv420p','-c:v','libx264','-crf','21','-preset','veryfast','-threads','2',
    '-movflags','+faststart',video],{stdio:['pipe','ignore','inherit']});
  const done = once(movie,'exit');
  const rows=join(output,'observations.jsonl');
  try {
    while (count < steps) {
      const batch = await page.evaluate(limit=>{
        const api=window.__librecorsaResearch;
        const samples=[],captures=[];
        let result=api.state();
        const observe = r=>({tick:r.state.tick,rgb:r.image.rgb_base64,
          speed_mps:r.state.speed_mps,yaw_rad_s:r.state.yaw_rate});
        for(let i=0;i<limit;i++) {
          if(result.state.step_id%2===0) captures.push(api.capture().png_data_url.split(',')[1]);
          const suggestion=api.teacher_action();
          if(!suggestion.privileged || suggestion.tick!==result.state.tick) throw Error('Reference mismatch');
          samples.push({...observe(result),action:suggestion.action});
          result=api.step(suggestion.action);
          const info=result.info;
          if(info.native_physics_ticks!==result.state.tick || info.ai_autopilot || info.requested_action_held_for_ticks!==20 ||
             info.native_physics_time_ms!==2*result.state.tick || !info.teacher_enabled ||
             !info.applied_controls_per_tick.every((v,j)=>v.tick===suggestion.tick+j+1 &&
                v.requested_action.every((a,k)=>a===suggestion.action[k]) &&
                [v.steer,v.throttle,v.brake].every(Number.isFinite))) throw Error('Control mismatch');
          if(result.terminated || result.truncated) {
            samples.push({...observe(result),action:null});
            break;
          }
        }
        const info=result.info;
        return {samples,captures,end:{reason:info.termination_reason,ticks:info.native_physics_ticks,
          valid_progress_m:info.valid_progress_m,off_track_s:info.off_track_time_s,contact_s:info.wall_contact_time_s}};
      },Math.min(25,steps-count));
      for (const png of batch.captures) {
        if (!movie.stdin.write(Buffer.from(png,'base64'))) await once(movie.stdin,'drain');
      }
      for(const row of batch.samples) {
        assert.equal(row.tick,count*20);
        assert.equal(Buffer.from(row.rgb,'base64').length,64*64*3);
        if(row.action) count++;
      }
      await appendFile(rows,batch.samples.map(s=>JSON.stringify(s)+'\n').join(''));
      end=batch.end;
      if(count%500===0) console.log(count+' transitions, '+end.valid_progress_m.toFixed(1)+' m from reset');
      if(end.reason) break;
    }
  } finally {
    movie.stdin.end();
    const [code] = await done;
    assert.equal(code,0,'ffmpeg failed');
  }
  await snapshot('end');
  assert.equal(count*20,end.ticks);
  const summary={...start,split:manifest.split,parent_id:manifest.parent_id,
    learned_policy:false,controller:'native_reference',librecorsa_commit:manifest.librecorsa_commit,
    track_sha256:manifest.files['track_data.json'],mesh_sha256:hash(model),
    bundle_sha256:hash(bundleBytes),worker_sha256:hash(workerBytes),
    source_frames:'Every second native image, starting at reset. Video at 12.5 fps and simulator speed.',
    video_sha256:hash(await readFile(video)),video_frames:Math.ceil(count/2),
    simulation_seconds:end.ticks*.002,transitions:count,observations_sha256:hash(await readFile(rows)),...end};
  await writeFile(join(output,'summary.json'),JSON.stringify(summary,null,2)+'\n',{flag:'wx'});
  console.log(JSON.stringify(summary));
});
