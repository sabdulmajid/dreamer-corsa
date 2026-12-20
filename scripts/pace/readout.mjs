import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {createInterface} from 'node:readline';
import {driver} from './motion.mjs';

const bytes=readFileSync(process.argv[2]);
const policy=driver(JSON.parse(bytes));
console.log(JSON.stringify({sha256:createHash('sha256').update(bytes).digest('hex')}));
for await (const line of createInterface({input:process.stdin})) {
  const {id,method,params}=JSON.parse(line);
  if(method!=='act' || Object.keys(params).sort().join(',')!=='speed,yaw') throw Error('Unexpected sensor');
  console.log(JSON.stringify({id,ok:true,...policy(params.speed,params.yaw)}));
}
