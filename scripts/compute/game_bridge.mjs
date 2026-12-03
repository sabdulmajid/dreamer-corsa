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
const browser = await chromium.launch({ headless: true, args,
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
  if (process.env.DC_RUN_DIR) {
    await writeFile(path.join(process.env.DC_RUN_DIR, `game-browser-${process.pid}.runtime.json`),
      JSON.stringify({ app_url: appUrl.href, headless: true, browser_options: browserOptions }, null, 2) + '\n');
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
      const result = await page.evaluate(({ method, params }) => {
        const api = window.__librecorsaResearch;
        if (!api || !api.ready) throw new Error('Actual app is not ready');
        if (method === 'reset') return api.reset(params);
        if (method === 'step') return api.step(params.action);
        return api[method]();
      }, { method, params });
      process.stdout.write(`${JSON.stringify({ id: request.id, ok: true, ...result })}\n`);
    } catch (error) {
      process.stdout.write(`${JSON.stringify({ id: request?.id ?? null, ok: false,
        error: error instanceof Error ? error.message : String(error) })}\n`);
    }
  }
} finally { await close(); }
