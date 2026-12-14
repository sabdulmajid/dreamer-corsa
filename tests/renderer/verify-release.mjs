// Open the real recordings with all network access disabled.
import { chromium } from 'playwright-core';
import assert from 'node:assert/strict';
import { pathToFileURL } from 'node:url';
import { join, resolve } from 'node:path';

const folder = resolve(process.argv[2]);
const browser = await chromium.launch({ headless: true, executablePath: process.env.CORSA_CHROME_PATH });
try {
  const page = await browser.newPage({ offline: true, viewport: { width: 1400, height: 940 } });
  const errors = [], clips = new Set();
  page.on('pageerror', error => errors.push(error.message));
  page.setDefaultTimeout(12000);
  await page.goto(pathToFileURL(join(folder, 'Watch.html')).href);
  const video = page.locator('#video');
  const ready = () => page.waitForFunction(() => document.querySelector('#video').readyState >= 2);
  await ready();
  assert.equal(await page.locator('#result').innerText(), '4:28.160');
  if (process.argv[3]) await page.screenshot({ path: process.argv[3], fullPage: true });
  const drivers = page.locator('aside button');
  assert.ok(await drivers.count() >= 6);
  for (const button of await drivers.all()) {
    await button.click();
    if (await page.locator('#horizon').isVisible()) {
      await page.locator('#horizon').press('Home');
      assert.equal(await page.locator('#ahead').innerText(), '0.04 s');
      await page.locator('#horizon').press('End');
      assert.equal(await page.locator('#ahead').innerText(), '1.28 s');
    }
    for (const option of await page.locator('#modes button').all()) {
      await option.click();
      await ready();
      const file = await video.evaluate(async clip => {
        clip.muted = true;
        await clip.play();
        await new Promise(resolve => clip.addEventListener('timeupdate', resolve, { once: true }));
        clip.pause();
        if (!(clip.currentTime > 0 && clip.videoWidth >= 1280)) throw new Error(clip.src);
        return clip.src;
      });
      clips.add(file);
      const jumps = page.locator('#jump button');
      if (await jumps.count()) {
        await jumps.last().click();
        await ready();
        await video.evaluate(clip => clip.pause());
        assert.ok(await video.evaluate(clip => clip.currentTime < clip.duration));
      }
    }
  }
  for (const width of [390, 768, 1024, 1440]) {
    await page.setViewportSize({ width, height: 840 });
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  }
  assert.deepEqual(errors, []);
  console.log(JSON.stringify({ offline: true, drives: await drivers.count(), distinctVideos: clips.size }));
} finally {
  await browser.close();
}
