import assert from 'node:assert/strict';
import { copyFile, mkdir } from 'node:fs/promises';
import { join } from 'node:path';
import { build, preview } from 'vite';
import { assertWebGPU, observeWebGPU } from '../../../../config/webgpu-browser.mjs';

async function exercise(page, model) {
  const state = page.locator('#state'), events = page.locator('#events'), canvas = page.locator('canvas');
  async function ready(mode) {
    await page.waitForFunction(mode => {
      const current = document.querySelector('#state').textContent;
      return current === mode || current.startsWith('error');
    }, mode);
    assert.equal(await state.textContent(), mode);
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  }
  async function tapCenter() {
    const { x, y, width, height } = await canvas.boundingBox();
    await page.mouse.click(x + width / 2, y + height / 2);
  }

  const file = page.locator('#file');
  await file.setInputFiles({ name: 'invalid.glb', mimeType: 'model/gltf-binary', buffer: Buffer.from('bad') });
  await page.waitForFunction(() => document.querySelector('#state').textContent.startsWith('error'));
  await file.setInputFiles(model);
  await ready('model');
  await tapCenter();
  assert.equal(await events.textContent(), '0 ');
  const before = await canvas.screenshot();
  const { x, y, width, height } = await canvas.boundingBox();
  await page.mouse.down();
  await page.mouse.move(x + width * 0.63, y + height * 0.63, { steps: 4 });
  await page.mouse.up();
  await ready('model');
  assert.equal(await events.textContent(), '0 ', 'Dragging must not select');
  const rotated = await canvas.screenshot();
  assert.ok(!rotated.equals(before), 'Orbit must change the rendered image');
  await page.mouse.wheel(0, -350);
  await ready('model');
  assert.ok(!rotated.equals(await canvas.screenshot()), 'Zoom must change the rendered image');
  await page.setViewportSize({ width: 320, height: 700 });
  await ready('model');
  await tapCenter();
  await canvas.click({ position: { x: 2, y: 2 } });
  assert.equal(await events.textContent(), '0 0 miss ');

  await page.setViewportSize({ width: 850, height: 600 });
  await page.locator('#play').click();
  await ready('game');
  const start = await canvas.screenshot();
  async function play(key, outcome) {
    await page.keyboard.down(key);
    try {
      await page.waitForFunction(outcome => window.readRound().status === outcome ||
        document.querySelector('#state').textContent.startsWith('error'), outcome);
    } finally { await page.keyboard.up(key); }
    await ready('game');
    assert.equal(await page.evaluate(() => window.readRound().status), outcome);
  }
  await play('d', 'won');
  assert.equal(await events.textContent(), '1 2 ');
  assert.ok(!start.equals(await canvas.screenshot()), 'Winning must move the avatar and orbs');
  await page.locator('#reset').click();
  assert.equal(await page.evaluate(() => window.readRound().score), 0);
  await play('s', 'lost');
  assert.equal(await events.textContent(), '');

  await file.setInputFiles(model);
  await ready('model');
  await tapCenter();
  assert.equal(await events.textContent(), '0 ', 'Reopening has exactly one tap listener');
  await page.locator('#stop').click();
  await ready('stopped');
  await tapCenter();
  assert.equal(await events.textContent(), '', 'Disposal detaches input');
}

// Copy the same small set of public examples a consumer would use. Keep this
// build isolated from the first-frame app and its preview server.
export async function runAgentBrowserChecks({ browser, consumerRoot, projectRoot, software }) {
  const root = join(consumerRoot, 'agent-browser');
  const kit = join(consumerRoot, 'node_modules/@realityfork/terra/dist/agent-kit/docs/agent/code');
  await mkdir(root, { recursive: true });
  await copyFile(new URL('./agent-browser.html', import.meta.url), join(root, 'index.html'));
  for (const name of ['inspect-model.ts', 'pickup-game.ts', 'rigid-group.ts']) {
    await copyFile(join(kit, name), join(root, name));
  }
  const config = { root, configFile: false, publicDir: false, logLevel: 'error', build: { target: 'es2022' } };
  await build(config);
  const server = await preview({ ...config, preview: { host: '127.0.0.1', port: 0 } });
  try {
    const page = await browser.newPage({ viewport: { width: 850, height: 600 }, deviceScaleFactor: 2 });
    try {
      const errors = [];
      page.on('pageerror', error => errors.push(error.message));
      await observeWebGPU(page);
      await page.goto(server.resolvedUrls.local[0]);
      await exercise(page, join(projectRoot, 'tests/fixtures/public/terra-test.glb'));
      await assertWebGPU(page, software);
      assert.deepEqual(errors, []);
      console.log('PASS installed examples: GLB retry, orbit, zoom, picking, pickups, restart, fall and teardown');
    } finally { await page.close(); }
  } finally { await server.close(); }
}
