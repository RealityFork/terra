import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { chromium } from 'playwright-core';
import { assertWebGPU, observeWebGPU, webgpuBrowserOptions } from '../config/webgpu-browser.mjs';
import { checkInputs, observeMedia } from './check-gallery-inputs.mjs';
import { checkCatalog, checkDiscovery, checkGameTicks, checkNavigation, checkTouch } from './check-gallery-interactions.mjs';
import { createServer, preview } from 'vite';

const capture = process.argv.includes('--capture');
const software = process.argv.includes('--software');
assert.ok(!(capture && software), 'Capture previews on hardware WebGPU');
const configFile = 'config/vite.gallery.config.ts';
const kit = new URL('../packages/terra-experimental/dist/agent-kit/api.json', import.meta.url);
const { symbols } = JSON.parse(await readFile(kit, 'utf8'));
const publicNames = new Set(symbols.map(item => item.name + (item.member ? '.' + item.member : '')));
const local = { host: '127.0.0.1', port: 0 };
const server = capture ? await createServer({ configFile, server: { ...local, hmr: false, watch: { ignored: ['**/previews/**'] } } })
  : await preview({ configFile, base: '/terra/', preview: local });
let browser;
try {
  if (capture) await server.listen();
  const url = server.resolvedUrls.local[0];
  const errors = [];
  browser = await chromium.launch(webgpuBrowserOptions({ software }));
  const viewport = software ? { width: 800, height: 600 } : { width: 1640, height: 1180 };
  const page = await browser.newPage({ viewport, reducedMotion: 'reduce' });
  if (software) page.setDefaultTimeout(125000);
  page.on('pageerror', error => errors.push(error.message));
  page.on('console', event => { if (event.type() === 'error') errors.push(event.text()); });
  page.on('response', response => {
    const resource = new URL(response.url());
    if (resource.origin === new URL(url).origin && response.status() >= 400) {
      errors.push(response.status() + ' ' + resource.pathname);
    }
  });
  await observeWebGPU(page, { keepDevice: true });
  if (!capture) await observeMedia(page);
  const initialAssets = [];
  function recordAsset(request) {
    const { pathname } = new URL(request.url());
    if (/\.(?:glb|gltf|bin|indices|mp3)$/i.test(pathname)) initialAssets.push(pathname);
  }
  page.on('request', recordAsset);
  await page.goto(url);
  page.off('request', recordAsset);
  assert.deepEqual(initialAssets, [], 'Catalog must not preload scene models or audio');
  const allCards = await page.locator('.cards a').count();
  const links = await page.locator('.cards a').evaluateAll(all => all.map(a => a.hash.slice(1)));
  assert.equal(new Set(links).size, allCards);
  assert.equal(allCards, 41);
  assert.equal(await page.locator('.card .scope').count(), 0);
  const core = await page.locator('.card[data-player="core"] a').evaluateAll(all => all.map(a => a.hash.slice(1)));
  assert.deepEqual(core, ['solar', 'caldera', 'spiral', 'cascade', 'wave', 'island', 'pulse', 'drift', 'bloom', 'studio']);
  const canvas = page.locator('canvas');
  async function ready() {
    await page.waitForFunction(() => document.querySelector('#player').open &&
      document.querySelector('#message').textContent !== 'Preparing scene…');
    assert.equal(await page.locator('#message').textContent(), '', errors.join('\n') || 'No live WebGPU frame');
    assert.equal(await canvas.isVisible(), true);
  }
  assert.equal(links[0], 'fourier');
  assert.equal(await page.textContent('#title'), 'Fourier Resonance');
  assert.equal(await page.getAttribute('.feature .primary', 'href'), '#fourier');
  assert.ok(await page.locator('#card-fourier').isHidden());
  assert.equal(await page.locator('.card:visible').first().getAttribute('id'), 'card-solar');
  await page.click('#source');
  await page.locator('#copy:enabled').waitFor();
  assert.equal(await page.textContent('#files select option:checked'), 'fourier/main.ts');
  await page.keyboard.press('Escape');
  await page.click('.feature .primary');
  await page.waitForURL('**/#fourier');
  await page.frameLocator('#exhibit').locator('#status[data-state=ready]').waitFor({ state: 'attached' });
  assert.equal(await page.textContent('#position'), '1 / ' + allCards);
  await page.click('#next-scene');
  await ready();
  console.log('WebGPU adapter', await assertWebGPU(page, software));
  for (const [i, id] of core.entries()) {
    if (i && links[links.indexOf(core[i-1]) + 1] === id) await page.click('#next-scene');
    else if (i) {
      await page.click('#switch');
      await page.locator('#finder li button').nth(links.indexOf(id)).click();
    }
    await ready();
    if (capture) {
      const box = await canvas.boundingBox();
      const { width, height } = page.viewportSize();
      const target = id === 'solar' ? 1344 : 864;
      await page.setViewportSize({
        width: Math.round(width + (target - box.width) / 0.94),
        height: Math.round(height + (target * 0.625 - box.height) / 0.92),
      });
    }
    assert.equal(new URL(page.url()).hash, '#' + id);
    assert.equal(await page.locator('#toggle').textContent(), 'Play');
    await page.evaluate(async () => {
      // Let the layout settle before waiting for this device's submitted frame.
      // Software WebGPU can present considerably later than the animation callback.
      const frame = () => new Promise(resolve => requestAnimationFrame(resolve));
      await frame();
      await frame();
      await window.terraTestDevice.queue.onSubmittedWorkDone();
      await frame();
    });
    const buffer = await canvas.screenshot({ type: 'jpeg', quality: 91 });
    const litPixels = await page.evaluate(async data => {
      const image = new Image();
      image.src = 'data:image/jpeg;base64,' + data;
      await image.decode();
      const sample = document.createElement('canvas').getContext('2d');
      sample.drawImage(image, 0, 0, 100, 60);
      const rgba = sample.getImageData(0, 0, 100, 60).data;
      let lit = 0;
      for (let i = 0; i < rgba.length; i += 4) if (Math.max(rgba[i], rgba[i + 1], rgba[i + 2]) > 50) lit++;
      return lit;
    }, buffer.toString('base64'));
    assert.ok(litPixels > 180, 'Empty scene: ' + id);
    if (capture) {
      const box = await canvas.boundingBox();
      // Keep fractional layout edges outside the poster.
      const clip = {
        x: Math.ceil(box.x) + 1, y: Math.ceil(box.y) + 1,
        width: Math.floor(box.width) - 4, height: Math.floor(box.height) - 4,
      };
      await page.screenshot({ path: 'examples/gallery/previews/' + id + '.jpg', clip, type: 'jpeg', quality: 86 });
    }
    await page.click('#scene-code');
    await page.locator('#copy:enabled').waitFor();
    assert.equal(await page.locator('#files select option:checked').textContent(), id + '.ts');
    assert.match(await page.locator('code').textContent(), /export (?:async )?function createScene/);
    if (id === 'caldera') {
      for (const label of ['caldera.worker.ts', 'caldera-landscape.ts']) {
        await page.selectOption('#files select', { label });
        await page.locator('#copy:enabled').waitFor();
        assert.match(await page.locator('code').textContent(), /generateLandscape/);
      }
    }
    await page.click('#brief');
    await page.locator('#copy:enabled').waitFor();
    const text = await page.locator('code').textContent();
    assert.ok(text.includes('examples/gallery/' + id + '.ts'));
    assert.match(text, /Acceptance check/);
    const query = text.match(/--find ([\w.]+)/)?.[1];
    assert.ok(publicNames.has(query), 'Brief needs a public API reference for ' + id + ' (' + query + ')');
    await page.click('#brief');
    await page.selectOption('#files select', { label: 'rigid-group.ts' });
    await page.locator('#copy:enabled').waitFor();
    assert.match(await page.locator('code').textContent(), /function attachRigidGroup/);
    if (i === 0 || id === 'spiral' || id === 'bloom') {
      for (const label of await page.locator('#files select option').allTextContents()) {
        await page.selectOption('#files select', { label });
        await page.locator('#copy:enabled').waitFor();
        const text = await page.locator('code').textContent();
        assert.ok(text?.trim().length > 0, 'Empty source file: ' + label);
        assert.ok((await page.locator('#file-path').textContent()).endsWith('/' + label));
      }
    }
    await page.keyboard.press('Escape');
    await canvas.press('ArrowLeft');
    const slider = page.locator('#tune input');
    if (await slider.isVisible()) {
      const initial = await slider.inputValue();
      await slider.press('Home');
      assert.equal(await slider.inputValue(), '0');
      await page.click('#reset');
      assert.equal(await slider.inputValue(), initial);
    } else {
      await page.click('#reset');
    }
    await page.click('#toggle');
    assert.equal(await page.locator('#toggle').textContent(), 'Pause');
    await page.click('#toggle');
    if (id === 'spiral' || id === 'bloom') {
      const idle = id === 'spiral' ? 'Fly through' : 'Bloom again';
      const running = id === 'spiral' ? 'Pull back' : 'Blooming';
      await page.getByRole('button', { name: idle, exact: true }).click();
      await page.getByRole('button', { name: running, exact: true }).waitFor();
      assert.equal(await page.locator('#toggle').textContent(), 'Pause');
      if (id === 'spiral') await page.click('#action');
      await page.click('#toggle');
      await page.click('#reset');
      await page.getByRole('button', { name: idle, exact: true, disabled: false }).waitFor();
      assert.equal(await page.locator('#toggle').textContent(), 'Play');
    }
    console.log('PASS', id, litPixels, 'lit samples');
  }
  await page.click('#back');
  await page.locator('#player').waitFor({ state: 'hidden' });
  if (capture) {
    await checkGameTicks(page);
    const aborted = await page.evaluate(async () => {
      const { createScene } = await import('./caldera.ts');
      const controller = new AbortController();
      const pending = createScene(controller.signal);
      controller.abort();
      return pending.then(() => false, error => error === controller.signal.reason);
    });
    assert.ok(aborted, 'Leaving the scene should cancel background terrain generation');
    console.log('PASS cancellation during terrain generation');
  } else {
    await checkCatalog(page, ready);
    await checkDiscovery(page, ready);
    await checkInputs(page, ready);
    const mobile = await browser.newPage({ viewport: { width: 375, height: 740 } });
    await mobile.addInitScript(() => Object.defineProperty(navigator, 'gpu', { value: undefined }));
    await mobile.goto(url);
    await mobile.waitForFunction(count => document.querySelectorAll('.cards img').length === count &&
      document.querySelector('#hero').naturalWidth > 0, allCards);
    // Exercise native lazy loading. The hidden search dialog should never cause eager thumbnail fetches.
    assert.equal(await mobile.locator('#finder img[loading="lazy"]').count(), allCards);
    for (const image of await mobile.locator('main img:visible').all()) {
      await image.scrollIntoViewIfNeeded();
      await image.evaluate(img => img.decode());
    }
    await mobile.evaluate(() => window.scrollTo(0, 0));
    assert.ok(await mobile.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    assert.ok(await mobile.evaluate(() => [...document.querySelectorAll('main img, header img, #finder img, link[rel=icon]')]
      .every(asset => {
        const src = asset.src || asset.href;
        return src.startsWith('data:image/') || new URL(src).origin === location.origin;
      })));
    await checkNavigation(mobile);
    await mobile.click('a[href="#drift"]');
    await mobile.getByText('Preview only.', { exact: false }).waitFor();
    assert.ok(await mobile.locator('#still').isVisible());
    await mobile.click('#scene-code');
    await mobile.locator('#copy:enabled').waitFor();
    assert.match(await mobile.locator('code').textContent(), /function meteorite/);
    await mobile.click('#brief');
    await mobile.locator('#copy:enabled').waitFor();
    assert.match(await mobile.locator('code').textContent(), /TerraMixedSceneOptions\.gpuLod/);
    assert.ok(await mobile.locator('pre').evaluate(pre => pre.scrollWidth <= pre.clientWidth + 1));
    console.log('PASS mobile previews and code without WebGPU');
    await mobile.close();
    const touch = await browser.newPage({
      viewport: { width: 360, height: 740 }, hasTouch: true, isMobile: true,
      deviceScaleFactor: 1.5, reducedMotion: 'reduce',
    });
    if (software) touch.setDefaultTimeout(125000);
    await observeWebGPU(touch);
    await checkTouch(touch, url);
    await assertWebGPU(touch, software);
    await touch.close();
    const retry = await browser.newPage({ viewport: { width: 760, height: 600 }, reducedMotion: 'reduce' });
    if (software) retry.setDefaultTimeout(125000);
    await retry.goto(url);
    await retry.evaluate(() => Object.defineProperty(navigator, 'gpu', {
      value: { requestAdapter: async () => null }, configurable: true,
    }));
    await retry.click('a[href="#bloom"]');
    await retry.locator('#retry').waitFor();
    assert.ok(await retry.locator('#still').isVisible());
    await retry.evaluate(() => { delete navigator.gpu; });
    await retry.click('#retry');
    await retry.locator('#toggle:enabled').waitFor();
    assert.ok(await retry.locator('canvas').isVisible());
    console.log('PASS real WebGPU retry after a simulated adapter refusal');
  }
  await assertWebGPU(page, software);
  assert.deepEqual(errors, []);
} finally {
  await browser?.close();
  await server.close();
}
