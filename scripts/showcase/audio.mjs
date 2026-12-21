import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs';
import {dirname, join, resolve} from 'node:path';
import {parseArgs} from 'node:util';
import {fileURLToPath} from 'node:url';
import {buildSync} from 'esbuild';
import {chromium} from 'playwright-core';

const root = fileURLToPath(new URL('../../', import.meta.url));
const vendor = join(root,'vendor/librecorsa');
const sha = path => createHash('sha256').update(readFileSync(path)).digest('hex');
const read = path => JSON.parse(readFileSync(path,'utf8'));
const rate = 48000, block = rate/25;
const chrome = process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

async function render(frames) {
  const bundle = buildSync({entryPoints:[join(root,'scripts/showcase/audio-render.ts')],
    write:false,bundle:true,tsconfig:join(vendor,'tsconfig.json'),platform:'browser',
    define:{'process.env':'{}','process.env.NODE_ENV':'"production"','process.env.NEXT_PUBLIC_BASE_PATH':'""'}}).outputFiles[0].text;
  const browser = await chromium.launch({executablePath:chrome,headless:true});
  try {
    const page = await browser.newPage({serviceWorkers:'block'});
    page.on('pageerror',err=>console.error(err.message));
    const origin = 'http://127.0.0.1:31339';
    await page.route('**/*', route => {
      const url = new URL(route.request().url());
      if(url.origin!==origin) return route.abort();
      if(url.pathname==='/') return route.fulfill({contentType:'text/html',body:'<!doctype html>'});
      if(!/^\/cars\/f12026\/audio\/[\w.-]+\.(ogg|json)$/.test(url.pathname)) return route.abort();
      return route.fulfill({path:join(vendor,'public',url.pathname)});
    });
    const bytes = [];
    await page.exposeFunction('emitAudioChunk', s=>{bytes.push(Buffer.from(s,'base64'));});
    await page.goto(origin);
    await page.addScriptTag({content:bundle});
    const peak = await page.evaluate(rows=>window.renderRun(rows), frames);
    const pcm = Buffer.concat(bytes);
    assert.equal(pcm.length,frames.length*block*8);
    return {pcm,peak};
  } finally {
    await browser.close();
  }
}

export async function capture(states,track,approximateAudio=false,recordedPose=false) {
  const {replay} = await import('./audio-physics.ts');
  const previous = process.cwd();
  process.chdir(vendor);
  let result;
  try { result = replay(states,track,approximateAudio,recordedPose); }
  finally {process.chdir(previous);}
  console.log(result.report);
  return {report:result.report,...await render(result.frames)};
}

function duration(path) {
  return Number(execFileSync('ffprobe',['-v','error','-show_entries','stream=duration',
    '-of','csv=p=0', '-select_streams',path.endsWith('.m4a')?'a:0':'v:0',path],{encoding:'utf8'}).trim());
}

// Inputs count 25 Hz observations, including reset and the terminal observation.
// Video of a reference can omit its final observation at a 12.5 Hz cadence.
export function timeline(report, samples, windows) {
  const count = report.reference ? Math.min(report.frames, samples/block) : report.frames;
  windows ??= [{start:0,frames:count}];
  assert.ok(windows.length>0 && Number.isInteger(samples) && samples>0);
  let total = 0;
  for(const {start,frames,speed=1} of windows) {
    assert.ok(Number.isInteger(start) && start>=0 && Number.isInteger(frames) && frames>0 &&
      start+frames<=report.frames && [0.5,1].includes(speed),'Invalid source window');
    total+=frames*block/speed;
  }
  assert.ok(!report.reference || Math.abs(samples-report.frames*block)<=block, 'Reference timing mismatch');
  assert.ok(samples===total || samples-total===2*rate, 'Audio coverage mismatch '+samples+' / '+total);
  return {windows,total};
}

export function encode(run, video, output, {lane='single',windows}={}) {
  const seconds=duration(video);
  const samples=Math.round(seconds*rate);
  assert.ok(output.endsWith('.m4a') && samples>0);
  assert.ok(!existsSync(output) && !existsSync(output.slice(0,-4)+'.json'),'Output exists '+output);
  mkdirSync(dirname(output),{recursive:true});
  const {windows:cuts,total}=timeline(run.report,samples,windows);
  const parts=[];
  for(const {start,frames,speed=1} of cuts) {
    const input=run.pcm.subarray(start*block*8,(start+frames)*block*8);
    const length=frames*block/speed;
    const fade=Math.min(length/2,rate*(cuts.length>1?0.045:0.10));
    const filters=['volume='+(0.65/run.peak),...(speed===1?[]:['atempo='+speed]),
      'apad','atrim=end_sample='+length,'afade=t=in:ns='+Math.round(fade/2),
      'afade=t=out:ss='+(length-fade)+':ns='+fade];
    parts.push(execFileSync('ffmpeg',['-v','error','-f','f32le','-ar','48000','-ac','2','-i','pipe:0',
      '-af',filters.join(','),'-f','f32le','pipe:1'],{input,maxBuffer:128*1024*1024}));
  }
  const pcm=Buffer.concat(parts,samples*8);
  execFileSync('ffmpeg',['-n','-v','error','-f','f32le','-ar','48000','-ac','2','-i','pipe:0',
    '-c:a','aac','-b:a','192k','-movflags','+faststart',output],{input:pcm});
  assert.ok(Math.abs(duration(output)-seconds)<.0001,'Duration mismatch');
  const metadata={...run.report,video_sha256:sha(video),audio_sha256:sha(output),
    duration_s:seconds,lane,windows:cuts,silent_tail_s:(samples-total)/rate};
  writeFileSync(output.slice(0,-4)+'.json', JSON.stringify(metadata,null,2)+'\n');
  console.log('Rendered',output);
}

async function archive(source,output,runs) {
  const evidence = path => read(join(root,'evidence',path+'.json'));
  const files = evidence('limit/videos').files;
  async function group(log,track,expected,jobs) {
    const states = resolve(runs,log);
    assert.equal(sha(states),expected);
    const run = await capture(states,track && resolve(runs,'variants',track));
    for(const [name,design] of jobs) {
      const video=join(source,name+'.mp4');
      assert.equal(sha(video),files[name+'.mp4'].sha256);
      encode(run,video,join(output,name+'.m4a'),design);
    }
  }
  for (const id of ['a','d','c','b']) {
    const jobs=[['rise-'+id]];
    if(id==='a'||id==='d'){
      jobs.push([id==='a'?'fastest':'pace-d']);
      const data=evidence(id==='a'?'limit/futures':'limit/d/futures-d');
      jobs.push([id==='a'?'futures':'futures-d',{lane:'actual',
        windows:data.windows.filter(w=>w.available).map(w=>({start:w.start+1,
          frames:w.end_exclusive-w.start-1,speed:data.playback_speed}))}]);
    }
    if(id==='a'){
      const data=evidence('limit/compare');
      jobs.push(['compare',{lane:'A',windows:[{start:data.sources[1].start_frame,frames:data.frames}]}]);
    }
    if(id==='c'){
      const data=evidence('limit/corner');
      jobs.push(['corner',{lane:'C',windows:[{start:data.runs.C.start.frame,
        frames:data.frames-data.fps*data.c_held_seconds}]}]);
    }
    await group('pace5-cluster/pace5-'+id+'/run/train-evaluation/episode-000/states.json',null,
      evidence('limit/'+id+'/audit').episodes[0].files_sha256['states.json'],jobs);
  }
  const arc = n=>evidence('variants/generated-reference-'+n);
  for(const [suffix,dir,model] of [['','variants','student'],['-a','pace5-variants','pace-a'],
    ['-d','pace5-d-variants','pace-d']]){
    const meta=evidence('variants/generated-'+model+'-0-audit');
    await group(dir+'/'+model+'-0/states.jsonl',arc(0).id,meta.state_log_sha256,
      [['generated'+suffix,{lane:'seed 0'}]]);
  }
  for(const n of [0,1]){
    await group('variants/full-0'+(2+n)+'/observations.jsonl',arc(n).id,arc(n).observations_sha256,
      [['arc'+n+'-reference']]);
  }
}

if (process.argv[1]===fileURLToPath(import.meta.url)) {
  const {values:v}=parseArgs({options:{
    ...Object.fromEntries(['states','track','video','output','archive','runs']
      .map(name=>[name,{type:'string'}])),
    'approximate-audio': {type:'boolean',default:false},
    'recorded-pose': {type:'boolean',default:false}
  }});
  if(!v.output || (v.archive ? !v.runs : !v.states || !v.video)) {
    throw Error('Use --states LOG --video MP4 [--track DIR] --output FILE.m4a or --archive MP4_DIR --runs RUN_DIR --output DIR');
  }
  if (v['recorded-pose'] && (v.archive || v['approximate-audio']))
    throw Error('Use recorded poses only for a single strict replay');
  if(v.archive) await archive(resolve(v.archive),resolve(v.output),resolve(v.runs));
  else encode(await capture(resolve(v.states),v.track&&resolve(v.track),v['approximate-audio'],
                            v['recorded-pose']),resolve(v.video),resolve(v.output));
}
