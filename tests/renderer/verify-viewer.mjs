// Verify the packaged, offline viewer with its real files. The game stays closed.
import { chromium } from 'playwright-core';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { createHash } from 'node:crypto';

const folder = resolve(process.argv[2]);
const site = join(folder, 'index.html');
const manifest = JSON.parse(await readFile(join(folder, 'manifest.json'), 'utf8'));
assert.equal(createHash('sha256').update(await readFile(site)).digest('hex'), manifest.files['index.html'].sha256);
const browser = await chromium.launch({ headless: true, executablePath: process.env.CORSA_CHROME_PATH });
try {
  const page = await browser.newPage({ offline: true });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.setDefaultTimeout(15000);
  await page.goto(pathToFileURL(site).href);
  await page.locator('#viewer').waitFor({ state: 'visible' });
  assert.equal(await page.locator('#interpretation').textContent(), manifest.interpretation);
  for (const [i, row] of manifest.episodes.entries()) {
    await page.selectOption('#episode', String(i));
    await page.waitForFunction(() => document.querySelector('#drive').readyState > 0);
    assert.equal(await page.locator('#completion').textContent(), row.result.valid_lap ? 'Valid lap' : 'Incomplete');
    const motion = await page.locator('#drive').evaluate(async clip => {
      clip.muted = true;
      await clip.play();
      const start = clip.currentTime;
      await new Promise(resolve => clip.addEventListener('timeupdate', resolve, { once: true }));
      clip.pause();
      return { width: clip.videoWidth, seconds: clip.duration, current: clip.currentTime, start };
    });
    assert.ok(motion.current > motion.start);
    if (manifest.backend === 'game') {
      assert.equal(motion.width, 1520);
      assert.ok(Math.abs(motion.seconds - (row.result.steps + 1) / 25) < .002);
    }
    for (const [j, item] of (row.prediction_windows || []).entries()) {
      await page.selectOption('#window', String(j));
      assert.equal(await page.locator('#prediction').isVisible(), item.available);
      if (item.available) {
        await page.waitForFunction(() => document.querySelector('#prediction').readyState > 0);
        assert.ok(await page.locator('#prediction').evaluate(video => video.duration > 0));
      }
    }
    console.log(JSON.stringify({ episode: i, offline: true, ...motion }));
  }
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}
