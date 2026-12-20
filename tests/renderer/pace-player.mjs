// Smoke test the exported, entirely local player in Chromium on desktop and mobile.
import assert from 'node:assert/strict';
import path from 'node:path';
import {readFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {chromium} from 'playwright-core';

const road = JSON.parse(await readFile(new URL('../../vendor/librecorsa/public/tracks/rwanda_official_short/track_data.json',import.meta.url)));
const browser=await chromium.launch({headless:true,executablePath:process.env.CORSA_CHROME_PATH});
try {
  const ctx=await browser.newContext({offline:true,viewport:{width:1180,height:850}});
  const page=await ctx.newPage(),errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  await page.goto(pathToFileURL(path.resolve(process.argv[2])).href);
  const ready=async()=>page.waitForFunction(()=>{
    const x=document.querySelector('video');
    return x.readyState>=2&&!x.seeking&&x.currentTime>0;
  },undefined,{timeout:15000});
  await ready();
  const buttons=page.locator('nav button');
  const n=await buttons.count();
  assert.ok(n>=2);
  const dist=async()=>+(await page.locator('#progress').inputValue());
  for(let i=0;i<n;i++){
    if(i) {
      const before=await dist();
      await buttons.nth(i).click();
      await ready();
      assert.ok(Math.abs((await dist())-before)<=5);
    }
    const shortcut=page.locator('#review button').nth(1);
    const start=(await shortcut.innerText()).split(' → ')[0];
    const marker=start==='Start'?0:road.turns.find(t=>'T'+t.number===start).sApprox;
    await shortcut.click();await ready();
    // Each shortcut seeks three seconds before its own start marker.
    assert.ok(await dist()>=Math.max(0,marker-300)&&await dist()<=marker+5);
    await page.selectOption('#turn','2');
    await ready();
    const x=await dist();
    assert.ok(x>1050&&x<1325);
    await page.selectOption('#rate','.5');
    assert.equal(await page.locator('video').evaluate(v=>v.playbackRate),.5);
    await page.locator('video').evaluate(async v=>{await v.play();v.pause()});
    if(!i && process.argv[3])await page.screenshot({path:process.argv[3],fullPage:true});
    await page.click('#finish');await ready();assert.ok(await dist()>4800);
    await page.click('#start');await ready();assert.ok(await dist()<5);
    await page.selectOption('#turn','13');await ready();
  }
  for(const width of [360,320,768,1180]){
    await page.setViewportSize({width,height:850});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
  }
  assert.deepEqual(errors,[]);
  console.log(JSON.stringify({drivers:n,offline:true,seeking:true,widths:[320,360,768,1180]}));
} finally {await browser.close()}
