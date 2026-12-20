import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import {test} from 'node:test';
import {timeline} from './audio.mjs';

const step = 1920;
const second = 48000;

test('retain the terminal state for full runs but skip the unused reference frame',()=>{
  assert.equal(timeline({frames:2941},2941*step).total,2941*step);
  assert.equal(timeline({frames:2381,reference:true},2380*step).windows[0].frames,2380);
  assert.throws(()=>timeline({frames:2381},2380*step));
  assert.throws(()=>timeline({frames:2381,reference:true},2379*step));
});

test('use the exact corner approach and fade to silence for a held frame',()=>{
  const cut = [{start:1536,frames:176}];
  const result = timeline({frames:1712},226*step,cut);
  assert.equal(226*step-result.total,2*second);
  assert.throws(()=>timeline({frames:1711},226*step,cut));
  assert.throws(()=>timeline({frames:1712},225*step,cut));
});

test('the forecast plays six windows at half speed',()=>{
  const cuts = Array.from({length:6},(_,i)=>({start:1+i*400,frames:64,speed:0.5}));
  assert.equal(timeline({frames:2866},768*step,cuts).total/second,30.72);
  assert.throws(()=>timeline({frames:2866},768*step,[{start:-1,frames:768}]));
  assert.throws(()=>timeline({frames:2866},768*step,[{start:0,frames:256,speed:1/3}]));
});

const directory=process.env.LC26_AUDIO;
test('check the 15 private renders against release hashes and decode every sample',{skip:!directory},()=>{
  const read = path => JSON.parse(readFileSync(path,'utf8'));
  const films = read(new URL('../../evidence/limit/videos.json',import.meta.url)).files;
  assert.equal(Object.keys(films).length,15);
  for(const [name,original] of Object.entries(films)) {
    const stem = join(directory,name.slice(0,-4));
    const report = read(stem+'.json');
    const path = stem+'.m4a';
    assert.equal(report.audio_sha256,createHash('sha256').update(readFileSync(path)).digest('hex'));
    assert.equal(report.video_sha256,original.sha256);
    assert.ok(report.max_speed_error_mps<1e-5 && report.max_yaw_error_rad_s<1e-5);
    const samples = Math.round(report.duration_s*second);
    const {total} = timeline(report,samples,report.windows);
    assert.equal(total+report.silent_tail_s*second,samples);
    const [stream] = JSON.parse(execFileSync('ffprobe',['-v','error','-show_streams','-of','json',path])).streams;
    assert.equal(stream.codec_name,'aac');
    assert.equal(stream.channels,2);
    assert.equal(Number(stream.sample_rate),second);
    assert.equal(Number(stream.duration),report.duration_s);
    const decoded=execFileSync('ffmpeg',['-v','error','-i',path,'-ac','1','-f','f32le','pipe:1'],
      {maxBuffer:64*1024*1024});
    // The AAC decoder can return padding from the last compressed block.
    assert.ok(decoded.length>=samples*4 && decoded.length<(samples+1024)*4);
    let peak=0, quiet=0;
    for(let i=0;i<samples;i++) {
      const sample=Math.abs(decoded.readFloatLE(4*i));
      if(i<total) peak=Math.max(peak,sample);
      if(i>total+1024) quiet=Math.max(quiet,sample);
    }
    assert.ok(peak>0.025 && peak<1 && quiet<1e-4,name);
  }
});
