/** Full throttle on an independent straight. Physics diagnostic only, never a lap or a policy run. */
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { basename, join, resolve } from 'node:path';
import { carById, carOvertakingRules } from '../../vendor/librecorsa/src/lib/cars/car-registry';
import { getActiveTrackData, setActiveTrack } from '../../vendor/librecorsa/src/lib/track-data';
import { loadGlbGeometry } from '../../vendor/librecorsa/scripts/lib/glb-geometry';
import { createLc26Sim } from '../../vendor/librecorsa/src/lib/sim/f12026-car/Lc26Sim';
import { TrackEnvironment } from '../../vendor/librecorsa/src/lib/sim/track-environment';
import { DEFAULT_SESSION_CONDITIONS } from '../../vendor/librecorsa/src/lib/sim/weather';
import { FULL_REALISM } from '../../vendor/librecorsa/src/lib/sim/sim-realism';
import { DEFAULT_CHASSIS_SETUP } from '../../vendor/librecorsa/src/lib/sim/car-setup';
import { clampChassisToCarSheet } from '../../vendor/librecorsa/src/lib/sim/setup-sheet';

const folder = resolve(process.argv[2]), id = basename(folder);
const manifest = JSON.parse(readFileSync(join(folder,'manifest.json'),'utf8'));
assert.match(id,/^dc_arc_[a-f0-9]{16}$/);
assert.equal(id,manifest.track_id);
assert.equal(manifest.split,'bench');
assert.equal(manifest.family,'bench');
for (const name of ['source/layout.json', 'track_data.json', id+'.glb']) {
  const sha = createHash('sha256').update(readFileSync(join(folder,name))).digest('hex');
  assert.equal(sha,manifest.files[name]);
}
const spec = JSON.parse(readFileSync(join(folder,'source/layout.json'),'utf8'));
assert.deepEqual(spec.segments[0],['str',6000]);
assert.deepEqual(spec.segments.at(-1),['str',350]);
// Vary only this private fixture's air-density setting in memory. The file
// hash below always identifies the unmodified synthetic road.
const road = JSON.parse(readFileSync(join(folder,'track_data.json'),'utf8'));
assert.equal(road.metadata.baseAltitudeM,0);
const altitude = process.argv.includes('--rise-altitude') ? 1328 : 0;
road.metadata.baseAltitudeM = altitude;
setActiveTrack(id,road);
const track = getActiveTrackData(1200);
const root = loadGlbGeometry(join(folder,id+'.glb'));
const env = new TrackEnvironment(track);
env.setConditions({...DEFAULT_SESSION_CONDITIONS,seed:1,timeScale:0});
env.setSimRealism(FULL_REALISM);
const car = createLc26Sim(track,root);
const rules = carOvertakingRules(carById('lc26'));
assert.equal(rules,'straight-mode-2026');
car.setOvertakingRules(rules);
Object.assign(car,{aiAutopilot:false,assistPreset:'semi_pro',gamepadAssistEnabled:false,
  autoGearbox:true,autoOvertake:false,autoClutch:true,aeroPreset:'balanced'});
car.resetToStartGrid(false);
car.setTyreSetup(car.getTyreSetup());
car.applyChassisSetup?.(clampChassisToCarSheet('lc26', DEFAULT_CHASSIS_SETUP));
car.aiSelfRecovery=false;
// A flying start on this constructed oval sits inside a curve. Initialise the
// bench once at the centre of the straight, 180 m before the line. No lap timer.
car.teleportToDistance(track.totalLengthM-180,5,0);
car.disableAutoRecovery=true;
env.update(0,[car]);
car.setEnergySession?.(false);
car.step(0,{});
const inputs = {analogSteer:0, throttle:1, brake:0, steerRim:false, kbSteer:0,
    steerLeft:false, steerRight:false, manualOverride:false, overtake:false,
    toggleXMode:false, shiftUp:false, shiftDown:false, neutral:false, clutchBound:false};
const length = track.totalLengthM;
const runup = length-car.sMeters;
assert.ok(runup>0 && runup<340);
function reading(m:number) {
  return {m:+m.toFixed(2),seconds:car.researchPhysicsTicks*.002, speed_kmh:+(3.6*car.vxMs).toFixed(3),
    gear:car.telemetry.gear, rpm:Math.round(car.telemetry.rpm), battery_kj:Math.round(car.ersEnergyJ/1000)};
}
let previous = car.sMeters, distance = 0, maxOffset = 0, maxSteer = 0;
let lastOffset = car.lateralOffsetM;
const requestDRS = process.argv.includes('--low-drag');
let openTicks=0;
let peak = reading(0);
const milestones = [peak], marks=[200,400,600,800,1000,1500,2000,3000,4000,5000,6000];
for(let i=1; i<=75000 && marks.length; ++i) {
  // Fixture feedback only. It holds the car near the centre of this straight.
  // The learned driver never receives this offset.
  if ((i-1)%20===0) {
    const offset = car.lateralOffsetM;
    inputs.analogSteer = Math.max(-.04, Math.min(.04, -.009*offset - .013*(offset-lastOffset)/.04));
    lastOffset = offset;
    maxSteer = Math.max(Math.abs(inputs.analogSteer),maxSteer);
  }
  // Optional second measurement. The stock research bridge cannot press
  // this button. Ask the original game only when it reports eligibility.
  inputs.toggleXMode = requestDRS && (i-1)%20===0 && !!car.vehicle.telemetry.drsAvailable &&
    car.activeAeroMode !== 'X_MODE';
  env.update(.002,[car]);
  car.step(.002,inputs);
  if (car.activeAeroMode==='X_MODE') openTicks++;
  const ds = (car.sMeters-previous+1.5*length)%length - length/2;
  distance += ds; previous = car.sMeters;
  maxOffset=Math.max(maxOffset,Math.abs(car.lateralOffsetM));
  assert.ok(ds>=0 && ds<.5 && !car.telemetry.offTrack && !car.telemetry.f12026?.wallContact &&
    !car.aiAutopilot && maxOffset<6,'Invalid at '+JSON.stringify(reading(distance))+' offset '+maxOffset);
  if (3.6*car.vxMs>peak.speed_kmh+.0005) peak=reading(distance);
  if (distance>=marks[0]) { milestones.push(reading(distance)); marks.shift(); }
}
assert.equal(marks.length,0);
console.log(JSON.stringify({kind:'LC26 straight-line physics check', track_id:id, split:manifest.split,
  base_altitude_m:altitude, overtaking_rules:rules, librecorsa_commit:manifest.librecorsa_commit, mesh_sha256:manifest.files[id+'.glb'],
  road_sha256:manifest.files['track_data.json'], policy:false, timed_lap:false, throttle_request:1,
  start:'centre of straight, 180 m before line, 5 m/s', steering:'bench-only centre feedback', max_abs_requested_steer:maxSteer, brake:0, auto_gearbox:true, auto_clutch:true, aero:'balanced', automatic_overtake:false,
  requested_low_drag_when_available:requestDRS, low_drag_seconds:openTicks*.002,
  full_realism:true, timestep_s:.002, max_abs_lateral_m:maxOffset, peak,milestones},null,2));
