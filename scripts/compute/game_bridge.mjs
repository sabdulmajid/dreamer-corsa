#!/usr/bin/env node
// JSON-lines control of the actual LibreCorsa app. No substitute scene or physics.
import readline from 'node:readline';
import { chromium } from 'playwright-core';
import { verifyGpuAssignment } from './verify_gpu_assignment.mjs';
import path from 'node:path';
import { writeFile } from 'node:fs/promises';

const urlIndex = process.argv.indexOf('--url');
if (urlIndex < 0 || !process.argv[urlIndex + 1]) throw new Error('--url is required');
const appUrl = new URL(process.argv[urlIndex + 1]);
if (!['http:', 'https:'].includes(appUrl.protocol) || !['localhost', '127.0.0.1', '[::1]'].includes(appUrl.hostname)) {
  throw new Error('The research app must use a loopback URL');
}
if (appUrl.searchParams.get('research') !== '1') throw new Error('The explicit research=1 route is required');
const timeout = Number(process.env.DC_GAME_TIMEOUT_MS || 180000);
if (!Number.isFinite(timeout) || timeout <= 0) throw new Error('Invalid browser timeout');
const args = process.env.CORSA_CHROME_ARGS ? JSON.parse(process.env.CORSA_CHROME_ARGS)
  : process.platform === 'darwin' ? ['--enable-gpu', '--use-angle=metal'] : ['--enable-gpu'];
const headless = process.env.CORSA_SHOW_GAME !== '1';
const browser = await chromium.launch({ headless, args,
  ...(process.env.CORSA_CHROME_PATH ? { executablePath: process.env.CORSA_CHROME_PATH } : {}) });
const browserOptions = { viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1,
  serviceWorkers: 'block' };
const page = await browser.newPage(browserOptions);
page.setDefaultTimeout(timeout);
page.on('pageerror', error => process.stderr.write(`Actual app error: ${error.message}\n`));
page.on('console', message => {
  if (['warning', 'error'].includes(message.type())) {
    process.stderr.write(`Actual app console ${message.type()}: ${message.text()}\n`);
  }
});
let closed = false;
const close = async () => { if (!closed) { closed = true; await browser.close(); } };
process.on('SIGTERM', () => { void close().finally(() => process.exit(0)); });
process.on('SIGINT', () => { void close().finally(() => process.exit(0)); });
try {
  await page.goto(appUrl.href, { waitUntil: 'domcontentloaded', timeout });
  await page.waitForFunction(() => window.__librecorsaResearch?.ready === true, null, { timeout });
  const version = await page.evaluate(() => window.__librecorsaResearch.version);
  if (version !== 1) throw new Error(`Unsupported actual-app bridge version ${version}`);
  if (!headless) {
    // Show the original WebGL surface. Keep menus and the spectator label out
    // of the actor's input. The bridge samples the canvas, never the page.
    await page.addStyleTag({ content: `
      body * { visibility: hidden !important }
      body canvas, #corsa-live { visibility: visible !important }
      #corsa-live { position: fixed; left: 18px; top: 16px; z-index: 2147483647;
        background: #08111fef; color: white; padding: 10px 16px; border-radius: 5px;
        font: 600 16px system-ui; font-variant-numeric: tabular-nums;
        border-left: 5px solid #ceff41; pointer-events: none }
    ` });
    await page.evaluate(() => {
      const label = document.createElement('output');
      label.id = 'corsa-live';
      label.textContent = 'LibreCorsa   ·   Preparing LC26';
      document.body.append(label);
    });
  }
  if (process.env.DC_RUN_DIR) {
    await writeFile(path.join(process.env.DC_RUN_DIR, `game-browser-${process.pid}.runtime.json`),
      JSON.stringify({ app_url: appUrl.href, headless, browser_options: browserOptions }, null, 2) + '\n');
  }
  if (process.env.DC_GAME_VERIFY_GPU === '1') {
    if (!process.env.DC_RUN_DIR) throw new Error('GPU assignment verification needs DC_RUN_DIR');
    await verifyGpuAssignment(browser, path.join(process.env.DC_RUN_DIR,
      `game-browser-${process.pid}.device-private.json`));
  }
  process.stdout.write(`${JSON.stringify({ type: 'ready', backend: 'actual_librecorsa_app', version,
    browser_options: browserOptions })}\n`);
  const lines = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
  for await (const line of lines) {
    let request;
    try {
      request = JSON.parse(line);
      if (!Number.isSafeInteger(request.id)) throw new Error('Request id must be an integer');
      const { method, params = {} } = request;
      if (method === 'close') {
        await close();
        process.stdout.write(`${JSON.stringify({ id: request.id, ok: true })}\n`);
        break;
      }
      if (!['reset', 'step', 'teacher_action', 'capture', 'state'].includes(method)) throw new Error('Unsupported method');
      const result = await page.evaluate(({ method, params, show }) => {
        const api = window.__librecorsaResearch;
        if (!api || !api.ready) throw new Error('Actual app is not ready');
        if (method !== 'reset' && method !== 'step') return api[method]();
        const data = method === 'reset' ? api.reset(params) : api.step(params.action);
        if (show) {
          const { state, info } = data;
          const label = document.getElementById('corsa-live');
          const clock = info.native_last_lap_ms || info.native_current_lap_ms || 0;
          const lap = info.native_out_lap ? 'Out lap' : 'Lap ' + (clock / 1000).toFixed(3) + ' s';
          const driver = info.teacher_enabled ? 'Reference' : 'External driver';
          if (label) label.textContent = [driver, 'LC26', (state.speed_mps * 3.6).toFixed(1) + ' km/h',
            'Sim ' + state.sim_time.toFixed(2) + ' s', lap, info.termination_reason].filter(Boolean).join('   ·   ');
        }
        return data;
      }, { method, params, show: !headless });
      if (!headless && method === 'step' && result.state.step_id === 5 && process.env.DC_RUN_DIR) {
        await page.screenshot({ path: path.join(process.env.DC_RUN_DIR, `live-preview-${process.pid}.png`) });
      }
      process.stdout.write(`${JSON.stringify({ id: request.id, ok: true, ...result })}\n`);
    } catch (error) {
      process.stdout.write(`${JSON.stringify({ id: request?.id ?? null, ok: false,
        error: error instanceof Error ? error.message : String(error) })}\n`);
    }
  }
} finally { await close(); }
