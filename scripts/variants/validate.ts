/** Geometry and original LC26 physics check using privileged suggestions on training tracks only. */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { trainingTrack } from './track.mjs';
import { getActiveTrackData, setActiveTrack } from '../../vendor/librecorsa/src/lib/track-data';
import { loadGlbGeometry } from '../../vendor/librecorsa/scripts/lib/glb-geometry';
import { trackColliders } from '../../vendor/librecorsa/src/lib/sim/track-colliders';
import { createGroundHit } from '../../vendor/librecorsa/src/lib/sim/f12026-car/TrackColliderQuery';
import { createLc26Sim } from '../../vendor/librecorsa/src/lib/sim/f12026-car/Lc26Sim';
import { TrackEnvironment } from '../../vendor/librecorsa/src/lib/sim/track-environment';
import { DEFAULT_SESSION_CONDITIONS } from '../../vendor/librecorsa/src/lib/sim/weather';
import { FULL_REALISM } from '../../vendor/librecorsa/src/lib/sim/sim-realism';
import { DEFAULT_CHASSIS_SETUP } from '../../vendor/librecorsa/src/lib/sim/car-setup';
import { clampChassisToCarSheet } from '../../vendor/librecorsa/src/lib/sim/setup-sheet';

const {id,raw,path,manifest} = trainingTrack(process.argv[2]);
setActiveTrack(id,raw);
const track = getActiveTrackData(1200);
const root = loadGlbGeometry(path);
const {ground} = trackColliders(root);
assert.ok(ground);
const hit = createGroundHit();
let probes = 0;
for (const sample of track.samples) {
  for (const d of [-4,0,4]) {
    const p = sample.position.clone().addScaledVector(sample.binormal,d);
    assert.ok(ground.query(p.x,p.z,p.y+2,hit) && hit.surface==='road', 'No road at ' + sample.s);
    probes++;
  }
}
const env = new TrackEnvironment(track);
env.setConditions({...DEFAULT_SESSION_CONDITIONS,seed:0,timeScale:0});
env.setSimRealism(FULL_REALISM);
const car = createLc26Sim(track,root);
Object.assign(car,{aiAutopilot:false,assistPreset:'semi_pro',gamepadAssistEnabled:false,
  autoGearbox:true,autoOvertake:false,autoClutch:true,aeroPreset:'balanced'});
car.resetToStartGrid(false);
car.setTyreSetup(car.getTyreSetup());
car.applyChassisSetup?.(clampChassisToCarSheet('lc26', DEFAULT_CHASSIS_SETUP));
car.aiSelfRecovery=false;
car.aiSpeedCapMs=25;
car.aiPaceScale=.6;
car.researchResetToFlyingStart(5);
car.disableAutoRecovery=true;
env.update(0,[car]);
car.setEnergySession?.(false);
car.step(0,{});
const initial = car.telemetry.lapCount;
const observed = process.argv[3] ? readFileSync(join(process.argv[3],'observations.jsonl'),'utf8')
  .trimEnd().split('\n').map(line=>{const {tick,action,speed_mps,yaw_rad_s}=JSON.parse(line);
    return {tick,action,speed_mps,yaw_rad_s}}) : null;
let maxSpeedDiff = 0, maxYawDiff = 0, maxActionDiff = 0;
const length = track.totalLengthM;
let previous = car.sMeters, distance = 0;
const braking = new Set<number>();
const initialS = car.sMeters;
// For the reference diagram only. Group commands by 10 m of road.
const diagram = process.argv[4] === '--brakes';
if (diagram) assert.ok(observed);
for (let step=0;step<6500;step++) {
  const [steer,pedal] = car.researchActionSuggestion(.04);
  if (observed) {
    assert.ok(step<observed.length-1, 'Missing action');
    const m = observed[step];
    if (diagram && m.action[1] <= -.05 && distance >= length - initialS)
      braking.add(Math.floor(car.sMeters/10));
    assert.equal(m.tick,step*20);
    maxSpeedDiff=Math.max(maxSpeedDiff,Math.abs(car.vxMs-m.speed_mps));
    maxYawDiff=Math.max(maxYawDiff,Math.abs(car.yawRateRadS-m.yaw_rad_s));
    maxActionDiff=Math.max(maxActionDiff,Math.abs(steer-m.action[0]),Math.abs(pedal-m.action[1]));
  }
  const inputs = {analogSteer:steer, throttle:Math.max(0,pedal), brake:Math.max(0,-pedal),
    steerRim:false, kbSteer:0, steerLeft:0, steerRight:0, manualOverride:false,
    overtake:false, toggleXMode:false, shiftUp:false, shiftDown:false, neutral:false, clutchBound:false};
  for (let j=0;j<20;j++) {
    env.update(.002,[car]);
    car.step(.002,inputs);
    const t = car.telemetry;
    const ds = (car.sMeters-previous+1.5*length)%length - length/2;
    assert.ok(ds>=0 && ds<.5 && !t.offTrack && !t.f12026?.wallContact && !car.aiAutopilot &&
      Math.abs(car.lateralOffsetM)<track.getSampleAtDistance(car.sMeters).width/2, 'Invalid progress at ' + car.sMeters);
    distance += ds;
    previous = car.sMeters;
  }
  if (distance>=length && car.telemetry.lapCount>initial) break;
}
assert.ok(distance>=length && car.telemetry.lapCount>initial && car.telemetry.lastLapValid);
if (observed) {
  const last = observed.at(-1);
  assert.equal(last.action,null);
  assert.equal(last.tick,car.researchPhysicsTicks);
  assert.equal(last.tick,20*(observed.length-1));
  maxSpeedDiff=Math.max(maxSpeedDiff,Math.abs(car.vxMs-last.speed_mps));
  maxYawDiff=Math.max(maxYawDiff,Math.abs(car.yawRateRadS-last.yaw_rad_s));
  assert.ok(Math.max(maxSpeedDiff,maxYawDiff,maxActionDiff)<1e-5,
    'Reference replay differs: '+JSON.stringify({maxSpeedDiff,maxYawDiff,maxActionDiff}));
}
console.log(JSON.stringify({track_id:id,split:manifest.split,controller:'privileged_reference',
  engine:'LC26 physics only',learned_policy:false,game_length_m:length,
  replay:observed ? {count:observed.length-1,maxSpeedDiff,maxYawDiff,maxActionDiff}:undefined,
  brake_bins_10m:diagram ? Array.from(braking) : undefined,
  road_probes:probes,ticks:car.researchPhysicsTicks,reference_valid:true}));
