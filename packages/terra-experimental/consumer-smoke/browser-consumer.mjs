import assert from 'node:assert/strict';
import { copyFile, mkdir } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { chromium } from 'playwright-core';
import { assertWebGPU, observeWebGPU, webgpuBrowserOptions } from '../../../config/webgpu-browser.mjs';
import { build, preview } from 'vite';
import { checkRendererFixtures } from '../../../scripts/check-renderer.mjs';
import { runAgentBrowserChecks } from './fixtures/agent-browser.mjs';

const example = 'examples/first-frame';
const loopback = { host: '127.0.0.1', port: 0 };
const waitOptions = { timeout: 125000 };

async function checkPixels(page) {
  const shot = await page.locator('canvas').screenshot();
  const levels = await page.evaluate(async encoded => {
    const png = await (await fetch('data:image/png;base64,' + encoded)).blob();
    const image = await createImageBitmap(png);
    const canvas = new OffscreenCanvas(64, 64);
    const ctx = canvas.getContext('2d');
    ctx.drawImage(image, 0, 0, 64, 64);
    image.close();
    const pixels = ctx.getImageData(0, 0, 64, 64).data;
    const histogram = new Uint32Array(256);
    for (let i = 0; i < pixels.length; i += 4) {
      histogram[Math.round((pixels[i] + pixels[i + 1] + pixels[i + 2]) / 3)]++;
    }
    return Array.from(histogram.keys()).filter(value => histogram[value] >= 3);
  }, shot.toString('base64'));
  assert.ok(levels.at(-1) - levels[0] > 16, 'Canvas must contain visible geometry');
  return shot;
}

async function waitScene(page, state) {
  await page.waitForFunction(state => [state, 'error'].includes(document.querySelector('#status')?.dataset.state), state);
  assert.equal(await page.locator('#status').getAttribute('data-state'), state, await page.locator('#status').textContent());
}

async function checkScenes(page, url, projectRoot, software) {
  await observeWebGPU(page, { keepDevice: true });
  await page.goto(url);
  await waitScene(page, 'cube');
  const adapter = await assertWebGPU(page, software);
  console.log('WebGPU adapter', JSON.stringify(adapter));
  const cube = await checkPixels(page);
  await page.locator('#asset').setInputFiles(join(projectRoot, 'tests/fixtures/public/terra-test.glb'));
  await waitScene(page, 'glb');
  assert.ok(!cube.equals(await checkPixels(page)), 'GLB must change the rendered image');
  await page.setViewportSize({ width: 800, height: 600 });
  await checkPixels(page);
  await page.locator('#stop').click();
  await waitScene(page, 'stopped');
  await page.locator('#restart').click();
  await waitScene(page, 'cube');
  await page.evaluate(() => window.terraTestDevice.destroy());
  await page.waitForFunction(() => document.querySelector('#status')?.dataset.state === 'error');
  await page.locator('#restart').click();
  await waitScene(page, 'cube');
  await checkPixels(page);
  await assertWebGPU(page, software);
  console.log('PASS installed consumer: first frame, GLB, resize, disposal and recovery after device loss');
}

async function checkRepeatedLoads(page, projectRoot, software) {
  const file = join(projectRoot, 'tests/fixtures/public/terra-test.glb');
  const cdp = await page.context().newCDPSession(page);
  const samples = [];
  try {
    for (let cycle = 0; cycle <= 24; cycle++) {
      if (cycle % 6 === 0) {
        await cdp.send('HeapProfiler.collectGarbage');
        samples.push({ cycle, jsHeapBytes: (await cdp.send('Runtime.getHeapUsage')).usedSize });
      }
      if (cycle === 24) break;
      await page.locator('#asset').setInputFiles(file);
      await waitScene(page, 'glb');
      await page.evaluate(() => new Promise(resolve => {
        let count = 0;
        function frame() { if (++count === 120) resolve(); else requestAnimationFrame(frame); }
        requestAnimationFrame(frame);
      }));
      await page.locator('#restart').click();
      await waitScene(page, 'cube');
    }
    await checkPixels(page);
    await assertWebGPU(page, software);
    console.log('PASS 24 GLB/cube replacements, 2880 animation frames. JS heap after GC:', JSON.stringify(samples));
  } finally { await cdp.detach(); }
}

export async function runBrowserConsumer({ consumerRoot, projectRoot, bundledCode, demo, software, soak, channel }) {
  const entry = join(consumerRoot, example, 'index.html');
  await mkdir(dirname(entry), { recursive: true });
  for (const file of ['index.html', 'main.ts']) {
    await copyFile(join(projectRoot, example, file), join(dirname(entry), file));
  }
  const recipes = join(consumerRoot, 'docs/agent/code');
  await mkdir(recipes, { recursive: true });
  await copyFile(join(bundledCode, 'first-frame.ts'), join(recipes, 'first-frame.ts'));
  const config = { configFile: false, root: consumerRoot, publicDir: false, logLevel: 'error',
    build: { target: 'es2022', rollupOptions: { input: entry } } };
  await build(config);
  const server = await preview({ ...config, preview: loopback });
  try {
    const url = new URL(example + '/index.html', server.resolvedUrls.local[0]).href;
    if (demo) {
      console.log('Terra · First frame  ' + url);
      await new Promise(resolve => {
        function stop() {
          process.off('SIGINT', stop);
          process.off('SIGTERM', stop);
          resolve();
        }
        process.once('SIGINT', stop);
        process.once('SIGTERM', stop);
      });
      return;
    }
    const browser = await chromium.launch(webgpuBrowserOptions({ software, channel }));
    try {
      console.log('Browser', browser.version());
      const page = await browser.newPage({ viewport: { width: 1100, height: 760 } });
      const errors = [];
      page.on('pageerror', error => errors.push(error.message));
      await checkScenes(page, url, projectRoot, software);
      if (soak) await checkRepeatedLoads(page, projectRoot, software);
      assert.deepEqual(errors, []);
      await page.close();
      await runAgentBrowserChecks({ browser, consumerRoot, projectRoot, software });
      await checkRendererFixtures(browser, software);
    } finally { await browser.close(); }
  } finally { await server.close(); }
}
