import {readFileSync,writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {newCar,step,L} from './physics';
import {fit} from './regression.mjs';
import {driver} from './motion.mjs';

const digest = x => createHash('sha256').update(JSON.stringify(x)).digest('hex');
function simulate(expert, act, seed) {
  const {car,env}=newCar(expert ?? {cap:25,pace:.6,seed});
  const initial=car.telemetry.lapCount;
  let distance=0, clearance=100, peak=0, actions=0, failure=null;
  const examples=[];
  for(;actions<4000;actions++) {
    const speed=car.vxMs, yaw=car.yawRateRadS;
    // Optional training curriculum. This scales the planner's targets only.
    // Actual tyres, assists, energy settings and engine stay unchanged.
    if (expert?.front) {
      const s=car.sMeters;
      const section=[1100,1500,2540,3550,4100,4470,4730,5341].findIndex(end=>s<end);
      const budget=[expert.front,...(expert.corner ?? [1.055,1.07,1.10,1.14,1.095,1.13,1.10])][section];
      if (!(budget>0 && budget<2)) throw Error('Invalid training target');
      car.aiSkill=100;
      car.aiPaceScale=Math.sqrt(budget/expert.grip);
    }
    const action=expert ? car.researchActionSuggestion(.04).map(Math.fround) : act(speed,yaw).action;
    if(expert) examples.push([speed,yaw,...action]);
    const {dist,clear,failed}=step(car,env,...action);
    distance+=dist;
    clearance=Math.min(clearance,clear);
    peak=Math.max(peak,speed);
    if (failed || speed < 0) { failure=failed ?? 'reversed'; break; }
    if (car.telemetry.lapCount>initial && distance>L) break;
  }
  const ms=(!failure && distance>L && car.telemetry.lastLapValid) ? car.telemetry.lastLapTimeMs : null;
  return {examples,screen:{ms,failure,peakKmh:peak*3.6,distance,clearance,actions:actions+1}};
}

// Evaluation of one trained driver in the training physics. Remove feedback
// without changing the learned fit or using any simulator position information.
function diagnostic(model) {
  const profile=driver(model);
  const open=(v,r)=>{
    const {distance}=profile(v,r);
    const hi=model.weights.findIndex(w=>w[0]>distance);
    const i=hi<0 ? model.weights.length-2 : Math.max(0,hi-1);
    const a=model.weights[i], b=model.weights[i+1];
    const t=Math.max(0, Math.min(1, (distance-a[0])/(b[0]-a[0])));
    return {action:[3,4].map(j=>Math.fround(a[j]+t*(b[j]-a[j])))};
  };
  return {hash:digest(model),normal:simulate(null,driver(model),0).screen,
    odometerOnly:simulate(null,open,0).screen};
}

const job=JSON.parse(readFileSync(process.argv[2],'utf8'));
const dir=process.argv[3];
const base={speed:.25,look:.4,cross:.6,turn:.35};
for (const file of job.checkpoints??[]) {
  console.log(JSON.stringify(diagnostic(JSON.parse(readFileSync(file,'utf8')))));
}
for (const expert of job.experts??[]) {
  const {examples,screen}=simulate(expert,null,0);
  console.log(JSON.stringify({expert,screen}));
  if (!screen.ms) continue;
  for(const trial of job.trials) {
    const model={...fit(examples,{...base,...trial}),expert,trainingHash:digest(examples)};
    const hash=digest(model);
    const result=simulate(null,driver(model),0).screen;
    console.log(JSON.stringify({expert,trial,screen:result,hash}));
    if (result.ms) writeFileSync(dir+'/'+hash+'.json', JSON.stringify(model),{flag:'wx'});
  }
}
