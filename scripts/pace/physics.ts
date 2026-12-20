// For training and fast screening only. All reported laps must run again in DriveSession.
import {getActiveTrackData} from '../../vendor/librecorsa/src/lib/track-data';
import {loadTrackGeometry} from '../../vendor/librecorsa/scripts/lib/glb-geometry';
import {createLc26Sim} from '../../vendor/librecorsa/src/lib/sim/f12026-car/Lc26Sim';
import {aiTrackFor,sampleGrid} from '../../vendor/librecorsa/src/lib/sim/ai/ai-track';
import {aiLineOffsetM} from '../../vendor/librecorsa/src/lib/sim/speed-profile';
import {makeDrivePlan} from '../../vendor/librecorsa/src/lib/sim/ai/drive-plan';
import {carLimitsFor} from '../../vendor/librecorsa/src/lib/sim/ai/ggv';
import {TrackEnvironment} from '../../vendor/librecorsa/src/lib/sim/track-environment';
import {DEFAULT_SESSION_CONDITIONS} from '../../vendor/librecorsa/src/lib/sim/weather';
import {DEFAULT_CHASSIS_SETUP} from '../../vendor/librecorsa/src/lib/sim/car-setup';
import {clampChassisToCarSheet} from '../../vendor/librecorsa/src/lib/sim/setup-sheet';
import {FULL_REALISM} from '../../vendor/librecorsa/src/lib/sim/sim-realism';
const track = getActiveTrackData(1200);
const root = loadTrackGeometry(track);
const grid = aiTrackFor(track);
const L=track.totalLengthM;
if (track.id !== "rwanda_official_short" || L !== 5340) throw Error('Expected RISE Short');
export {track,L,newCar};
function newCar(params: {seed?:number, cap?:number, pace?:number, grip?:number, line?:number}) {
 const env = new TrackEnvironment(track);
 env.setConditions({...DEFAULT_SESSION_CONDITIONS,seed:params.seed??0,timeScale:0});
 env.setSimRealism(FULL_REALISM);
 const car=createLc26Sim(track,root);
 Object.assign(car,{aiAutopilot:false,assistPreset:'semi_pro',gamepadAssistEnabled:false,autoGearbox:true,autoOvertake:false,autoClutch:true,aeroPreset:'balanced'});
 car.resetToStartGrid(false);
 car.setTyreSetup(car.getTyreSetup());
 car.applyChassisSetup?.(clampChassisToCarSheet('lc26',DEFAULT_CHASSIS_SETUP));
 car.aiSelfRecovery=false;
 car.aiSpeedCapMs=params.cap??120;
 car.aiPaceScale=params.pace??1;
 car.researchResetToFlyingStart(5);
 car.disableAutoRecovery=true;
 env.update(0,[car]); car.setEnergySession?.(false); car.step(0,{});
 if(params.grip) {
   const offsets = Float64Array.from({length:grid.n},(_,i)=>aiLineOffsetM(track.getSampleAtDistance(i*grid.ds),'f1')*(params.line??1));
   car.aiPlan=makeDrivePlan(grid,offsets,carLimitsFor('lc26',params.grip));
 }
 return {car,env};
}

export function step(car,env,steer,pedal) {
  steer=Math.fround(steer); pedal=Math.fround(pedal);
  const inps={analogSteer:steer, throttle:Math.max(0,pedal), brake:Math.max(0,-pedal),
          steerRim:false, kbSteer:0, padSteer:undefined, steerLeft:0, steerRight:0,
          manualOverride:false, overtake:false, toggleXMode:false, shiftUp:false, shiftDown:false,
          neutral:false, selectGear:undefined, clutch:undefined, clutchBound:false};
  let last=car.sMeters,dist=0,failed=null,clear=1e6;
  for(let j=0;j<20;j++){
    const before=car.worldPosition.clone();
    env.update(.002,[car]); car.step(.002,inps);
    const t=car.telemetry;
    let ds=car.sMeters-last; if(ds<-L/2)ds+=L;if(ds>L/2)ds-=L;last=car.sMeters; dist+=ds;
    if(Math.abs(ds)>before.distanceTo(car.worldPosition)*1.5+.03)failed??='invalid_progress';
    const margin=track.getSampleAtDistance(last).width/2-Math.abs(car.lateralOffsetM);
    if(t.offTrack||margin<0)failed??='offtrack';
    if(t.f12026?.wallContact||(t.f12026?.wallImpact?.speedMs??0)>1)failed??='contact';
    clear=Math.min(clear,margin);
  }
  return {dist,failed,clear};
}
