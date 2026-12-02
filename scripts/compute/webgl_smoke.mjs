// Validate headless Linux WebGL on the assigned GPU. Software renderers fail.
import { chromium } from 'playwright-core';
import { writeFile } from 'node:fs/promises';
import { verifyGpuAssignment } from './verify_gpu_assignment.mjs';
const outputIndex = process.argv.indexOf('--out');
if (outputIndex < 0 || !process.argv[outputIndex + 1] || process.argv[outputIndex + 1].startsWith('--')) {
  throw new Error('--out requires an output path');
}
const output = process.argv[outputIndex + 1];
const attempts = [];
const variants = [
  ['--enable-gpu', '--use-angle=vulkan', '--enable-features=Vulkan', '--disable-vulkan-surface'],
  ['--enable-gpu', '--use-gl=angle', '--use-angle=gl', '--ozone-platform=headless'],
];
let accepted = false;
for (const args of variants) {
  let browser;
  try {
    browser = await chromium.launch({ headless: true, executablePath: process.env.CORSA_CHROME_PATH, args });
    const page = await browser.newPage({ viewport: { width: 64, height: 64 } });
    await page.setContent('<canvas width="64" height="64"></canvas>');
    const result = await page.evaluate(() => {
      const canvas = document.querySelector('canvas');
      const gl = canvas.getContext('webgl2', { preserveDrawingBuffer: true });
      if (!gl) throw new Error('No WebGL2 context');
      const ext = gl.getExtension('WEBGL_debug_renderer_info');
      const renderer = ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
      const vendor = ext ? gl.getParameter(ext.UNMASKED_VENDOR_WEBGL) : gl.getParameter(gl.VENDOR);
      const pixels = new Uint8Array(64 * 64 * 4);
      const checksums = [];
      const started = performance.now();
      for (let frame = 0; frame < 100; frame++) {
        gl.clearColor(frame / 99, 0.25, 0.75, 1);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.readPixels(0, 0, 64, 64, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
        if (Math.abs(pixels[0] - Math.round(frame / 99 * 255)) > 1) throw new Error('Incorrect rendered pixel');
        checksums.push(pixels.reduce((sum, value) => sum + value, 0));
      }
      const rgb = new Uint8Array(64 * 64 * 3);
      for (let pixel = 0; pixel < 64 * 64; pixel++) rgb.set(pixels.subarray(pixel * 4, pixel * 4 + 3), pixel * 3);
      return { renderer, vendor, checksums, frames: 100, milliseconds: performance.now() - started, webglVersion: gl.getParameter(gl.VERSION), finalRgb: Array.from(rgb) };
    });
    const frame = Buffer.from(result.finalRgb);
    delete result.finalRgb;
    const hardware = /NVIDIA/i.test(result.renderer) && !/swiftshader|llvmpipe|software/i.test(result.renderer);
    attempts.push({ args, ...result, hardware });
    if (!hardware) throw new Error(`Software or unverified renderer: ${result.renderer}`);
    attempts.at(-1).deviceAssignmentVerified = await verifyGpuAssignment(browser, output + '.device-private.json');
    // The sensor uses raw pixels. Headless Vulkan need not expose a compositor surface.
    const imageOutput = output.endsWith('.json') ? output.slice(0, -5) + '.ppm' : output + '.ppm';
    await writeFile(imageOutput, Buffer.concat([Buffer.from('P6\n64 64\n255\n'), frame]));
    accepted = true;
    process.stdout.write(JSON.stringify(attempts.at(-1)) + '\n');
    break;
  } catch (error) {
    attempts.push({ args, error: String(error) });
  } finally {
    await browser?.close();
  }
}
await writeFile(output, JSON.stringify({ accepted, attempts }, null, 2) + '\n');
if (!accepted) throw new Error('No hardware WebGL configuration passed. See the JSON diagnostic.');
