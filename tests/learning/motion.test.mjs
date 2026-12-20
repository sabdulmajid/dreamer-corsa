import test from 'node:test';
import assert from 'node:assert/strict';
import {driver} from '../../scripts/pace/motion.mjs';
import {fit} from '../../scripts/pace/regression.mjs';

const data=Array.from({length:31},(_,i)=>[30,0,0,i===10?-.9:.5]);
const gain={speed:.25,turn:.35,cross:.6,look:.4,lambda:.1};
const model=fit(data,gain);
test('regularized regression smooths changes and solves the normal equations',()=>{
  for(const [i,row] of model.weights.entries()) {
    const a=row[4], prev=model.weights[i-1]?.[4]??a, next=model.weights[i+1]?.[4]??a;
    assert.ok(Math.abs(a+.1*(2*a-next-prev)-data[i][3]) < 1e-12);
  }
  assert.ok(model.weights[10][4]>-.9 && model.weights[10][4]<0);
  assert.throws(()=>fit(data.map(x=>[...x,10]),gain));
});
test('live speed and yaw change the command at a fixed starting point',()=>{
  assert.ok(driver(model)(36,0).action[1]<0);
  assert.equal(driver(model)(25,0).action[1],1);
  assert.ok(driver(model)(30,.2).action[0]<0);
  assert.throws(()=>driver(model)(NaN,0));
});
test('the recurrent phase advances with measured speed only',()=>{
  const moving=driver(model), stopped=driver(model);
  for(let i=0;i<10;i++) {moving(30,0); stopped(0,0);}
  const a=moving(30,0);
  assert.equal(stopped(0,0).distance,0);
  assert.ok(Math.abs(a.distance-12)<1e-10 && a.action[1]<0);
});
