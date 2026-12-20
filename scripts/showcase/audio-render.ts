// Bundled only for the isolated, offline browser page in audio.mjs.
import { CarAudioEngine } from '../../vendor/librecorsa/src/lib/sim/CarAudio';
import { carById } from '../../vendor/librecorsa/src/lib/cars/car-registry';

import type {TelemetryData} from '../../vendor/librecorsa/src/types/f1';

declare global {
  interface Window {
    emitAudioChunk(encoded:string):Promise<void>;
    renderRun(frames:TelemetryData[]):Promise<number>;
  }
}

const rate = 48000;
const block = rate / 25;

window.renderRun = async (frames) => {
  // Make the game's noise sources repeatable. Physics runs in another process.
  let seed = 26;
  Math.random = () => ((seed = (Math.imul(1664525,seed)+1013904223)>>>0) / 4294967296);
  const raw = new OfflineAudioContext(2, frames.length * block, rate);
  // Chrome suspends at each frame boundary so the game can update its graph.
  // CarAudioEngine skips inputs when a live context is paused. Keep its clock
  // and audio nodes native, but expose this offline update as a live frame.
  const ctx = new Proxy(raw, {get(target, key) {
    if (key === 'state') return 'running';
    const value = Reflect.get(target,key,target);
    return typeof value === 'function' ? value.bind(target) : value;
  }});
  const audio = new CarAudioEngine() as any;
  audio.setCar(carById('lc26').sound);
  audio.setCameraMode('tv_pod');
  // Reuse the pinned engine's initialization without opening a loudspeaker.
  audio.buildGraph(ctx);
  audio.ctx = ctx;
  await audio.loadEngineSounds(ctx);
  if (!audio.usingLc26Sounds) throw Error('LC26 sound bank unavailable');
  audio.update(frames[0],1/25);
  const stop = (i:number) => raw.suspend((i*block + 0.5)/rate);
  let next = stop(1);
  const result = raw.startRendering();
  for(let i=1;i<frames.length;i++){
    await next;
    const sample = Math.round(raw.currentTime*rate);
    if(sample !== i*block) throw Error('Clock mismatch '+sample+' expected '+i*block);
    audio.update(frames[i],1/25);
    if(i+1 < frames.length) next = stop(i+1);
    await raw.resume();
  }
  const out = await result;
  const left = out.getChannelData(0), right = out.getChannelData(1);
  let peak=0;
  for(let i=0;i<out.length;i+=32768) {
    const data = new Float32Array(2*Math.min(out.length-i,32768));
    for(let j=0;j<data.length/2;j++){
      data[j*2] = left[i+j];
      data[j*2+1] = right[i+j];
      peak=Math.max(peak,Math.abs(left[i+j]),Math.abs(right[i+j]));
    }
    const bytes = new Uint8Array(data.buffer);
    let binary = '';
    for(let j=0;j<bytes.length;j+=16384) binary += String.fromCharCode(...bytes.subarray(j,j+16384));
    await window.emitAudioChunk(btoa(binary));
  }
  if (!(peak>0.001 && Number.isFinite(peak))) throw Error('Invalid audio levels');
  return peak;
};
