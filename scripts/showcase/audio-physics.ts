// Recreate LC26 telemetry from the commands in an archived episode.
// This module never runs a policy, requests teacher actions or changes an episode.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { basename, join } from 'node:path';
import type { TelemetryData } from '../../vendor/librecorsa/src/types/f1';
import { getActiveTrackData, setActiveTrack } from '../../vendor/librecorsa/src/lib/track-data';
import { loadGlbGeometry, loadTrackGeometry } from '../../vendor/librecorsa/scripts/lib/glb-geometry';
import { createLc26Sim } from '../../vendor/librecorsa/src/lib/sim/f12026-car/Lc26Sim';
import { TrackEnvironment } from '../../vendor/librecorsa/src/lib/sim/track-environment';
import { DEFAULT_SESSION_CONDITIONS } from '../../vendor/librecorsa/src/lib/sim/weather';
import { FULL_REALISM } from '../../vendor/librecorsa/src/lib/sim/sim-realism';
import { DEFAULT_CHASSIS_SETUP } from '../../vendor/librecorsa/src/lib/sim/car-setup';
import { clampChassisToCarSheet } from '../../vendor/librecorsa/src/lib/sim/setup-sheet';

const fields = ('rpm gear speedKmh throttle brake turboBoostBar engineStalled iceOff ' +
  'driveshaftRadS driveshaftTorqueNm mgukPowerKw mguRpm wheelSurfaces wheelLoadsN surface ' +
  'wheelSlipRatios wheelSlipAnglesDeg tireSlipRatio trackDistanceM suspensionVelocityMs ' +
  'brakeTempsC tireDirtyLevel').split(' ');

function soundInputs(t:TelemetryData) {
  const source = t as unknown as Record<string,unknown>;
  const obj = Object.fromEntries(fields.map(k => {
    const value = source[k];
    return [k, ArrayBuffer.isView(value) ? Array.from(value as unknown as ArrayLike<number>) : value];
  }));
  obj.liveTuner = {tcCutFraction:t.liveTuner?.tcCutFraction, brakeBiasPct:t.liveTuner?.brakeBiasPct};
  obj.f12026 = {tcActive:t.f12026?.tcActive, carId:t.f12026?.carId};
  for (const k of ['rpm','gear','speedKmh','throttle','brake']) assert.ok(Number.isFinite(obj[k]), k);
  return structuredClone(obj);
}

export function replay(path:string, dir?:string, approximateAudio=false, recordedPose=false) {
  assert.ok(!(recordedPose && approximateAudio), 'Recorded poses require strict motion checks');
  const raw = readFileSync(path,'utf8');
  const source_sha256 = createHash('sha256').update(raw).digest('hex');
  const rows = path.endsWith('.jsonl') ? raw.trimEnd().split('\n').map(line=>JSON.parse(line)) : JSON.parse(raw);
  assert.ok(rows.length > 1);
  const reference = !rows[0].state;
  assert.ok(!(recordedPose && reference), 'Recorded poses require LC26 game states');
  if(!reference) assert.equal(rows[0].info.vehicle,'lc26');
  if (dir) setActiveTrack(basename(dir), JSON.parse(readFileSync(join(dir,'track_data.json'),'utf8')));
  const track = getActiveTrackData(1200);
  assert.equal(track.id, dir ? basename(dir) : 'rwanda_official_short');
  const root = dir ? loadGlbGeometry(join(dir,track.id+'.glb')) : loadTrackGeometry(track);
  const env = new TrackEnvironment(track);
  env.setConditions({...DEFAULT_SESSION_CONDITIONS, seed:reference?0:rows[0].info.seed, timeScale:0});
  env.setSimRealism(FULL_REALISM);
  const car = createLc26Sim(track,root);
  if (!reference) car.setOvertakingRules('straight-mode-2026');
  Object.assign(car,{aiAutopilot:false,assistPreset:'semi_pro',gamepadAssistEnabled:false,
    autoGearbox:true,autoOvertake:false,autoClutch:true,aeroPreset:'balanced'});
  car.resetToStartGrid(false);
  car.setTyreSetup(car.getTyreSetup());
  car.applyChassisSetup?.(clampChassisToCarSheet('lc26', DEFAULT_CHASSIS_SETUP));
  car.aiSelfRecovery=false;
  car.aiSpeedCapMs=reference?25:120;
  car.aiPaceScale=reference?0.6:1;
  car.researchResetToFlyingStart(5);
  car.disableAutoRecovery=true;
  env.update(0,[car]);
  car.setEnergySession?.(false);
  car.step(0,{});

  const frames = [];
  let firstDrift: number | null = null;
  let maxSpeed = 0, maxYaw = 0, shifts = 0, maxRpm = 0;
  let maxPosition = 0, maxQuaternion = 0, corrections = 0;
  for (let i=0; i<rows.length; i++) {
    const s = reference ? rows[i] : rows[i].state;
    if (!reference) {
      assert.equal(rows[i].info.track_id,track.id);
      assert.equal(rows[i].info.teacher_enabled,false);
      assert.equal(rows[i].info.ai_autopilot,false);
    }
    assert.equal(s.tick,i*20);
    maxSpeed = Math.max(maxSpeed, Math.abs(car.vxMs-s.speed_mps));
    maxYaw = Math.max(maxYaw, Math.abs(car.yawRateRadS-(reference?s.yaw_rad_s:s.yaw_rate)));
    const strict = maxSpeed < 1e-5 && maxYaw < 1e-5;
    if (!strict && firstDrift === null) firstDrift = i;
    // Explicit opt-in for audio only. Compare in km/h and degrees per second.
    const close = maxSpeed*3.6 < 0.01 && maxYaw*180/Math.PI < 0.01;
    assert.ok(strict || (approximateAudio && close),
              'Motion diverged at '+i+' speed '+maxSpeed+' yaw '+maxYaw);
    const t = soundInputs(car.telemetry);
    if (recordedPose) {
      // Check the end of each 20-tick block BEFORE using the next recorded pose.
      const v = car.vehicle;
      const position = v.position.clone().fromArray(s.position);
      const q = v.quaternion.clone().fromArray(s.quaternion);
      maxPosition = Math.max(maxPosition, position.distanceTo(car.worldPosition));
      const sign = q.dot(v.quaternion) < 0 ? -1 : 1;
      maxQuaternion = Math.max(maxQuaternion, Math.hypot(...v.quaternion.toArray().map(
        (x, k) => x - sign * s.quaternion[k])));
      assert.ok(maxPosition < 1e-6 && maxQuaternion < 1e-6, 'Recorded pose differs at '+i);
      if (i > 0 && i < rows.length - 1) {
        // Preserve the offset between the recorded chassis and the rigid body's center of mass.
        position.sub(car.worldPosition);
        v.position.add(position);
        v.quaternion.copy(q);
        const axis = position.set(0,0,1).applyQuaternion(q);
        v.velocity.addScaledVector(axis, s.speed_mps - v.velocity.dot(axis));
        axis.set(0,1,0).applyQuaternion(q);
        v.angularVelocity.addScaledVector(axis, -s.yaw_rate - v.angularVelocity.dot(axis));
        corrections++;
      }
    }
    if (i && t.gear!==frames[i-1].gear) shifts++;
    maxRpm = Math.max(maxRpm,car.telemetry.rpm);
    frames.push(t);
    if (i===rows.length-1) break;
    // Policy logs store the command on the result. Reference logs use the preceding row.
    const [steer,pedal] = reference ? s.action : rows[i+1].state.requested_action;
    assert.ok([steer,pedal].every(Number.isFinite));
    const inputs={analogSteer:steer, throttle:Math.max(0,pedal), brake:Math.max(0,-pedal),
      steerRim:false,kbSteer:0,steerLeft:0,steerRight:0,manualOverride:false,overtake:false,
      toggleXMode:false,shiftUp:false,shiftDown:false,neutral:false,clutchBound:false};
    for(let j=0;j<20;j++){env.update(.002,[car]); car.step(.002,inputs);}
  }
  return {frames, report:{source_sha256, track:track.id, reference, frames:frames.length,
    ...(recordedPose ? {recorded_pose:true, corrections, max_position_error_m:maxPosition,
      max_quaternion_delta:maxQuaternion} : {}),
    ...(firstDrift === null ? {} : {approximate_audio:true, first_drift_frame:firstDrift}),
    max_speed_error_mps:maxSpeed, max_yaw_error_rad_s:maxYaw, gear_changes:shifts, max_rpm:maxRpm}};
}
