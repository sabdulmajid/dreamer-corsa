/** Offline supervision only. Reconstruct the car pose on the two public TRAIN runs. */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { trainingTrack } from '../variants/track.mjs';
import { getActiveTrackData, setActiveTrack } from '../../vendor/librecorsa/src/lib/track-data';
import { loadGlbGeometry } from '../../vendor/librecorsa/scripts/lib/glb-geometry';
import { createLc26Sim } from '../../vendor/librecorsa/src/lib/sim/f12026-car/Lc26Sim';
import { TrackEnvironment } from '../../vendor/librecorsa/src/lib/sim/track-environment';
import { DEFAULT_SESSION_CONDITIONS } from '../../vendor/librecorsa/src/lib/sim/weather';
import { FULL_REALISM } from '../../vendor/librecorsa/src/lib/sim/sim-realism';
import { DEFAULT_CHASSIS_SETUP } from '../../vendor/librecorsa/src/lib/sim/car-setup';
import { clampChassisToCarSheet } from '../../vendor/librecorsa/src/lib/sim/setup-sheet';

const {id,raw,path,manifest} = trainingTrack(process.argv[2]);
assert.ok(manifest.split==='train' && [0,1].includes(manifest.seed));
setActiveTrack(id,raw);
const track = getActiveTrackData(1200);
const env = new TrackEnvironment(track);
env.setConditions({...DEFAULT_SESSION_CONDITIONS,seed:0,timeScale:0});
env.setSimRealism(FULL_REALISM);
const car = createLc26Sim(track,loadGlbGeometry(path));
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

const labels = [];
for (const line of readFileSync(join(process.argv[3],'observations.jsonl'),'utf8').trimEnd().split('\n')) {
  const {tick,action,speed_mps,yaw_rad_s}=JSON.parse(line);
  assert.equal(tick,car.researchPhysicsTicks);
  assert.ok(Math.max(Math.abs(car.vxMs-speed_mps), Math.abs(car.yawRateRadS-yaw_rad_s)) < 1e-5);
  if (action===null) break;
  const [steer,pedal] = car.researchActionSuggestion(.04);
  assert.ok(Math.max(Math.abs(steer-action[0]), Math.abs(pedal-action[1])) < 1e-5);
  // Pure pursuit with an 18 m preview. Car-local X points left.
  const target = track.getSampleAtDistance((car.sMeters+18)%track.totalLengthM);
  const p = target.position.clone().sub(car.worldPosition).applyQuaternion(car.worldQuaternion.clone().invert());
  labels.push(-200*p.x / (p.x*p.x+p.z*p.z));
  const input={analogSteer:steer,throttle:Math.max(0,pedal),brake:Math.max(0,-pedal),
    steerRim:false,kbSteer:0,steerLeft:0,steerRight:0,manualOverride:false,
    overtake:false,toggleXMode:false,shiftUp:false,shiftDown:false,neutral:false,clutchBound:false};
  for (let j=0;j<20;j++) {
    env.update(.002,[car]);
    car.step(.002,input);
  }
}
assert.ok(car.telemetry.lastLapValid && labels.length*20===car.researchPhysicsTicks);
console.log(JSON.stringify(labels));
