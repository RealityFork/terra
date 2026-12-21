import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { chromium } from 'playwright-core';
import { createServer, preview } from 'vite';
import { observeWebGPU, assertWebGPU, webgpuBrowserOptions } from '../config/webgpu-browser.mjs';
import { collection } from '../examples/gallery/labs/collection.ts';

const capture = process.argv.includes('--capture');
const examples = collection(false);
const local = { host: '127.0.0.1', port: 0 };
const configFile = 'config/vite.gallery.config.ts';
const server = capture ? await createServer({ configFile, server: { ...local, hmr: false, watch: null } })
  : await preview({ configFile, base: '/terra/', preview: local });
let browser;

// Capture the same moment of each live scene regardless of display refresh.
// Only the pilot capture page is affected. Its GPU simulation and render loop
// run normally, with a fixed 60 Hz presentation clock that stops at the shot.
const pilots = new Map([['spotlight', 240], ['tidal-cell', 143], ['cloudlift', 462], ['black-fairway', 141], ['fourier', 2], ['horizon', 300]]);
const pilotsOnly = process.argv.includes('--pilots');
const pilot = process.argv.find(arg => arg.startsWith('--pilot='))?.slice(8);
if (pilot !== undefined) assert.ok(pilots.has(pilot), 'Unknown pilot: ' + pilot);

async function installCaptureClock(page) {
  await page.addInitScript(frames => {
    const id = new URLSearchParams(location.search).get('demo') ?? location.pathname.split('/').pop().replace(/\.html$/, '');
    const limit = frames[id];
    if (!limit) return;
    const schedule = window.requestAnimationFrame.bind(window);
    let frame = 0, last = -1;
    window.requestAnimationFrame = callback => schedule(time => {
      // Loading and pipeline compilation can span many browser frames.
      // Keep time at zero until the gallery has presented the first draw.
      if (time !== last && document.querySelector('#status')?.dataset.state === 'ready') {
        last = time; frame = Math.min(frame + 1, limit);
      }
      callback(1000 + frame * (1000 / 60));
      if (frame === limit) window.terraShotReady = true;
    });
  }, Object.fromEntries(pilots));
}

async function capturePilot(page, id) {
  await page.waitForFunction(() => window.terraShotReady || document.querySelector('#status')?.dataset.state === 'error');
  await sceneReady(page);
  await assertWebGPU(page, false);
  if (id === 'spotlight') await page.locator('.readout').filter({ hasText: 'Wings aligned' }).waitFor();
  if (id === 'cloudlift') await page.locator('.readout').filter({ hasText: '1/1 markers' }).waitFor();
  if (id === 'black-fairway' || id === 'fourier' || id === 'horizon') await page.locator('#scene').evaluate(scene => scene.classList.add('clean'));
  const bytes = await page.locator('canvas').screenshot({ type: 'png' });
  const image = await page.evaluate(async png => {
    const bitmap = await createImageBitmap(await (await fetch('data:image/png;base64,' + png)).blob());
    try {
      const canvas = document.createElement('canvas');
      canvas.width = bitmap.width; canvas.height = bitmap.height;
      canvas.getContext('2d').drawImage(bitmap, 0, 0);
      return canvas.toDataURL('image/webp', .94);
    } finally { bitmap.close(); }
  }, bytes.toString('base64'));
  assert.ok(image.startsWith('data:image/webp;base64,'));
  const media = new URL('../examples/gallery/media/', import.meta.url);
  const manifest = new URL('manifest.json', media);
  const records = JSON.parse(await readFile(manifest, 'utf8'));
  const name = 'previews/' + id + '.webp';
  const webp = Buffer.from(image.split(',')[1], 'base64');
  const sha256 = createHash('sha256').update(webp).digest('hex');
  await writeFile(new URL(name, media), webp);
  records[name] = { bytes: webp.length, sha256 };
  await writeFile(manifest, JSON.stringify(records, null, 2) + '\n');
}

function rendererFrame(page) {
  return page.frames().find(frame => new URL(frame.url()).pathname.endsWith('/light-player.html')) ?? page.mainFrame();
}

async function sceneReady(page) {
  // Baking the Sponza light atlas can take longer than the default 30s.
  const gi = new URL(page.url()).searchParams.get('demo') === 'gi';
  await page.waitForFunction(() => ['ready', 'error'].includes(document.querySelector('#status')?.dataset.state),
    undefined, { timeout: gi ? 120_000 : 30_000 });
  const status = page.locator('#status');
  assert.equal(await status.getAttribute('data-state'), 'ready', await status.textContent());
  await rendererFrame(page).evaluate(async () => {
    await new Promise(resolve => requestAnimationFrame(resolve));
    await window.terraTestDevice.queue.onSubmittedWorkDone();
    await new Promise(resolve => requestAnimationFrame(resolve));
  });
}

async function moveFlight(page, time) {
  await page.getByRole('slider', { name: 'Route (seconds)' }).evaluate((slider, t) => {
    slider.value = String(t);
    slider.dispatchEvent(new Event('input'));
  }, time);
  await sceneReady(page);
}

async function verifyPilotReentry(page, id) {
  // Exercise explicit teardown even on browsers that cache back/forward entries.
  await page.evaluate(() => window.dispatchEvent(new PageTransitionEvent('pagehide', { persisted: false })));
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.reload();
  await sceneReady(page);
  if (id === 'spotlight') {
    assert.equal(await page.getByRole('slider', { name: 'Lamp position' }).inputValue(), '0');
    await page.locator('.readout').filter({ hasText: 'Wings aligned' }).waitFor();
    await page.locator('canvas').press('ArrowRight');
    assert.equal(await page.getByRole('slider', { name: 'Lamp position' }).inputValue(), '2');
  } else if (id === 'horizon') {
    assert.equal(await page.getAttribute('#scene', 'data-time'), '0.000');
    await page.getByRole('button', { name: 'Resume', exact: true }).click();
    await page.waitForFunction(() => Number(document.querySelector('#scene').dataset.time) > 0);
  } else if (id === 'fourier') {
    assert.equal(await page.getAttribute('#audio', 'src'), null);
    assert.equal(await page.getAttribute('#scene', 'data-time'), '0.000');
    await page.click('[data-form="2"]');
    await page.locator('#scene[data-shape="Knot"]').waitFor();
  } else {
    await page.getByRole('button', { name: 'Resume', exact: true }).click();
    await sceneReady(page);
  }
  await page.emulateMedia({ reducedMotion: 'no-preference' });
}

async function verifyPilotFallback(browser, home) {
  const page = await browser.newPage({ viewport: { width:390, height:844 } });
  try {
    await page.addInitScript(() => Object.defineProperty(navigator, 'gpu', { value: undefined }));
    for (const { id, page: path } of examples) {
      if (!pilots.has(id)) continue;
      await page.goto(new URL(path, home).href);
      await page.locator('#status[data-state=error]').waitFor();
      assert.match(await page.locator('#status').textContent(), /WebGPU/);
      assert.ok(await page.locator('#read-source').isVisible());
      assert.ok(await page.locator('#stage-poster').evaluate(img => img.decode().then(() => img.naturalWidth > 0)));
    }
  } finally { await page.close(); }
}

async function exercise(page, id) {
  if (id === 'horizon') {
    const scene = page.locator('#scene');
    await page.keyboard.press('Space');
    for (const t of [0, 6, 12, 6]) {
      await page.locator('#seek').fill(String(t));
      await page.waitForFunction(value => document.querySelector('#scene').dataset.time === value, t.toFixed(3));
    }
    await page.setViewportSize({ width: 390, height: 844 });
    await sceneReady(page);
    assert.equal(await scene.getAttribute('data-time'), '6.000');
    await page.setViewportSize({ width: 3840, height: 2160 });
    await page.waitForFunction(() => document.querySelector('canvas').width === 3840 ||
      document.querySelector('#status').dataset.state === 'error');
    await sceneReady(page);
    assert.deepEqual(await page.locator('canvas').evaluate(c => [c.width, c.height]), [3840, 2160]);
    await page.setViewportSize({ width: 1312, height: 836 });
    await page.keyboard.press('KeyR');
    await page.locator('#scene[data-time="0.000"]').waitFor();
    await page.keyboard.press('Space');
    await page.waitForFunction(() => Number(document.querySelector('#scene').dataset.time) > 0);
  }
  if (id === 'fourier') {
    const scene = page.locator('#scene');
    const audio = page.locator('#audio');
    assert.equal(await audio.getAttribute('src'), null);
    assert.equal(await scene.getAttribute('data-particles'), '196608');
    assert.equal(await scene.getAttribute('data-shape'), 'Eclipse');
    const scrub = async (value, shape) => {
      await page.locator('#seek').fill(String(value));
      await page.waitForFunction(([s, t]) => {
        const { shape, time } = document.querySelector('#scene').dataset;
        return shape === s && Math.abs(Number(time) - t) < .05;
      }, [shape, value]);
      return scene.getAttribute('data-levels');
    };
    const eclipse = await scrub(7, 'Eclipse');
    assert.notEqual(await scrub(14, 'DNA'), eclipse);
    const wings = await scrub(24, 'Seraph');
    assert.notEqual(await scrub(36, 'Bloom'), wings);
    await scrub(48, 'Eclipse');
    await scrub(80, 'Bloom');
    await scrub(115, 'Seraph');
    await scrub(170, 'Bloom');
    assert.equal(await scrub(24, 'Seraph'), wings);
    assert.equal(await scrub(7, 'Eclipse'), eclipse);
    assert.equal(await scene.locator('button[data-form="3"]').getAttribute('aria-current'), 'true');
    await page.click('#volume');
    assert.ok(await audio.evaluate(a => a.muted));
    await page.click('#play');
    await page.waitForFunction(() => document.querySelector('#audio').currentTime > 7.15);
    await page.click('#play');
    assert.ok(await audio.evaluate(a => a.paused));
    await scrub(61, 'DNA');
    await page.click('[data-form="0"]');
    await page.locator('#scene[data-shape="Halo"]').waitFor();
    await page.click('[data-form="4"]');
    await page.locator('#scene[data-shape="Seraph"]').waitFor();
    await page.click('[data-form="1"]');
    await scene.locator('button[data-form="1"][aria-pressed=true]').waitFor();
    await page.locator('#scene[data-shape="Tide"]').waitFor();
    await page.click('#clean');
    assert.ok(await page.locator('footer').isHidden());
    await page.keyboard.press('Escape');
    await page.click('#play');
    await page.waitForFunction(() => document.querySelector('#audio').currentTime > 61.1);
    await page.evaluate(() => window.dispatchEvent(new PageTransitionEvent('pagehide', { persisted: false })));
    assert.ok(await audio.evaluate(a => a.paused && !a.hasAttribute('src')));
    await page.reload();
    await sceneReady(page);
  }
  if (id === 'light') {
    await assertWebGPU(rendererFrame(page), false);
    assert.equal(await page.locator('#audio').getAttribute('src'), null);
    await page.locator('#audio').evaluate(audio => { audio.muted = true; });
    await page.click('#soundtrack');
    await sceneReady(page);
    await page.waitForFunction(() => document.querySelector('#audio').currentTime > 0);
    await page.click('#interactive');
    await sceneReady(page);
    assert.ok(await page.locator('#audio').evaluate(audio => audio.paused));
  }
  if (id === 'black-fairway') {
    await assertWebGPU(page, false);
    assert.equal(await page.locator('nav[aria-label="Rendering engine"]').count(), 0);
    assert.equal(await page.getAttribute('[data-view="3"]', 'aria-pressed'), 'true');
    assert.equal(await page.getAttribute('[data-light="sunset"]', 'aria-pressed'), 'true');
    await page.getByRole('button', { name: 'Storm', exact: true }).click();
    await page.waitForFunction(() => Number(document.querySelector('#scene').dataset.sea) > 1.1);
    await page.click('#pause');
    const time = await page.getAttribute('#scene', 'data-time');
    await page.getByRole('button', { name: 'Moonlight', exact: true }).click();
    assert.equal(await page.getAttribute('[data-light="night"]', 'aria-pressed'), 'true');
    await page.getByRole('button', { name: 'Bow', exact: true }).click();
    assert.equal(await page.getAttribute('[data-view="1"]', 'aria-pressed'), 'true');
    await page.getByRole('button', { name: 'Waterline', exact: true }).click();
    assert.equal(await page.getAttribute('[data-view="1"]', 'aria-pressed'), 'false');
    await page.click('#cinema');
    assert.ok(await page.locator('.controls').isHidden());
    await page.keyboard.press('Escape');
    assert.ok(await page.locator('.controls').isVisible());
    assert.equal(await page.getAttribute('#scene', 'data-time'), time);
    await page.click('#pause');
    await page.waitForFunction(last => Number(document.querySelector('#scene').dataset.time) > last, Number(time));
  }
  if (id === 'gatebreaker') {
    await page.click('#action');
    await page.locator('.game[data-screen="playing"]').waitFor();
    await page.click('#pause');
    await page.locator('.game[data-screen="paused"]').waitFor();
  }
  if (id === 'gi') {
    await page.getByRole('combobox', { name: 'Lighting' }).selectOption({ index: 3 });
    await page.getByRole('slider', { name: 'Comparison divider (%)' }).fill('60');
    await page.locator('.gi-comparison').waitFor();
  }
  if (id === 'spotlight') {
    await page.getByRole('button', { name: 'Align wings' }).click();
    const slider = page.getByRole('slider', { name: 'Lamp position' });
    await page.locator('.readout').filter({ hasText: 'Wings aligned' }).waitFor();
    await slider.fill('-80');
    await page.locator('.readout').filter({ hasText: '12 vanes' }).waitFor();
    await page.getByRole('button', { name: 'Align wings' }).click();
    assert.equal(await slider.inputValue(), '0');
    await page.getByRole('slider', { name: 'View angle' }).fill('25');
    await page.getByRole('button', { name: 'Replay', exact: true }).click();
    await page.getByRole('button', { name: 'Pause sweep' }).click();
  }
  if (id === 'cloudlift') {
    const auto = page.getByRole('button', { name: 'Autopilot' });
    await page.locator('canvas').press('ArrowRight');
    assert.equal(await auto.getAttribute('aria-pressed'), 'false');
    await page.getByRole('button', { name: 'Pause' }).click();
    await page.getByRole('button', { name: 'Restart' }).click();
    assert.equal(await auto.getAttribute('aria-pressed'), 'true');
    await page.getByRole('combobox', { name: 'Sky' }).selectOption('Night');
    await page.getByRole('button', { name: 'Resume' }).click();
  }
  if (id === 'tidal-cell') {
    const display = page.getByRole('combobox', { name: 'Display' });
    const peek = page.getByRole('button', { name: 'Hold to reveal flow' });
    await page.getByRole('button', { name: 'Pause' }).click();
    const frozen = await page.locator('canvas').screenshot();
    await peek.focus();
    await page.keyboard.down('Space');
    await page.locator('.readout').filter({ hasText: '4,640 tracers · Flow' }).waitFor();
    const flow = await page.locator('canvas').screenshot();
    assert.ok(!frozen.equals(flow), 'The flow view must reveal the submerged tracers');
    await page.keyboard.up('Space');
    await page.locator('.readout').filter({ hasText: '4,640 tracers · Surface' }).waitFor();
    assert.ok(frozen.equals(await page.locator('canvas').screenshot()), 'Inspecting flow advanced the wave');
    assert.equal(await display.inputValue(), 'Liquid surface');
    for (const n of ['2,320', '6,144', '4,640']) {
      await page.getByRole('combobox', { name: 'Tracers' }).selectOption(n);
      await page.locator('.readout').filter({ hasText: n + ' tracers' }).waitFor();
      await page.getByRole('button', { name: 'Send a wave' }).click();
      await sceneReady(page);
    }
    await page.locator('canvas').click();
    await display.selectOption('Flow tracers');
    await sceneReady(page);
    await display.selectOption('Liquid surface');
  }
  if (pilots.has(id)) {
    await page.setViewportSize({ width: 390, height: 844 });
    await sceneReady(page);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
  }

  if (id === 'million') {
    await page.getByRole('button', { name: 'Pause flight' }).click();
    await moveFlight(page, 5.8);
    await page.click('#expand');
    await page.setViewportSize({ width: 1680, height: 630 });
    await sceneReady(page);
    await page.keyboard.press('Escape');
    await page.getByRole('button', { name: 'Light trails' }).click();
    await page.setViewportSize({ width: 375, height: 750 });
    await sceneReady(page);
    await page.getByRole('button', { name: 'Restart flight' }).click();
    await page.getByRole('button', { name: 'Resume flight' }).click();
  }
  if (id === 'meteorites') {
    await page.getByRole('button', { name: 'Read LOD counters' }).click();
    await page.getByText(/visible .* triangles/).first().waitFor();
    assert.equal(await page.getByRole('combobox', { name: 'Nanite Lite' }).inputValue(), '2 px');
  }
  await sceneReady(page);
}

try {
  if (capture) await server.listen();
  browser = await chromium.launch(webgpuBrowserOptions());
  const home = server.resolvedUrls.local[0];
  const page = await browser.newPage({ viewport: { width: 1312, height: 836 } });
  await observeWebGPU(page, { keepDevice: true });
  if (capture) await installCaptureClock(page);
  // A sibling dev server or remote CDN must never be needed by the static gallery.
  if (!capture) await page.route(/^https?:/, route =>
    route.request().url().startsWith(home) ? route.continue() : route.abort());
  const errors = [];
  page.on('pageerror', err => errors.push(err.message));
  page.on('response', r => { if (r.status() >= 400) errors.push(r.status() + ' ' + r.url()); });
  for (const { id, page: path } of examples) {
    if (pilot && pilot !== id) continue;
    if (pilotsOnly && !pilots.has(id)) continue;
    if (capture && !pilots.has(id) && !['million', 'meteorites'].includes(id)) continue;
    await page.setViewportSize({ width: 1312, height: 836 });
    if (capture && pilots.has(id)) await page.setViewportSize({ width: 1440, height: id === 'black-fairway' || id === 'horizon' ? 810 : 900 });
    await page.goto(new URL(path, home).href);
    if (id === 'light') await page.click('#interactive');
    await sceneReady(page);
    if (capture && pilots.has(id)) {
      await capturePilot(page, id);
    } else if (capture) {
      if (id === 'million') {
        await page.getByRole('button', { name: 'Pause flight' }).click();
        await moveFlight(page, 4.5);
      } else {
        await page.waitForTimeout(1400);
      }
      const canvas = page.locator('canvas').first();
      await canvas.screenshot({ path: 'examples/gallery/media/captures/' + id + '.jpg', type: 'jpeg', quality: 90 });
    } else {
      await exercise(page, id);
      if (pilots.has(id)) {
        await assertWebGPU(page, false);
        await verifyPilotReentry(page, id);
      }
    }
    const adapter = await assertWebGPU(rendererFrame(page), false);
    assert.deepEqual(errors, []);
    console.log('PASS', id, adapter.vendor);
  }
  if (!capture) await verifyPilotFallback(browser, home);
} finally {
  await browser?.close();
  await server.close();
}
