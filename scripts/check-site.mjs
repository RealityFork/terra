import assert from 'node:assert/strict';
import { mkdir, readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { chromium } from 'playwright-core';
import { preview } from 'vite';
import { assertWebGPU, observeWebGPU, webgpuBrowserOptions } from '../config/webgpu-browser.mjs';

const outDir = resolve(process.env.TERRA_SITE_OUT_DIR || 'dist/site');
const index = JSON.parse(await readFile('packages/terra-experimental/dist/agent-kit/api.json', 'utf8'));
const server = await preview({
  configFile: false, base: '/terra/', appType: 'mpa', build: { outDir },
  preview: { host: '127.0.0.1', port: 0, open: false },
});
const home = server.resolvedUrls.local[0];
let browser;
try {
  const software = process.argv.includes('--software');
  const live = software || process.argv.includes('--live');
  browser = await chromium.launch(webgpuBrowserOptions({ software }));
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const errors = [];
  if (live) await observeWebGPU(page);
  else await page.addInitScript(() => Object.defineProperty(navigator, 'gpu', { value: undefined }));
  page.on('pageerror', error => errors.push(error.message));
  page.on('response', r => { if (r.url().startsWith(home) && r.status() >= 400) errors.push(r.url()); });
  const resources = new Set();
  // Exercise the standalone build with network access restricted to its own prefix.
  // Local browser extensions can inject additional requests. CI uses a clean browser.
  const blockedOrigins = new Set();
  await page.route('**/*', route => {
    const url = new URL(route.request().url());
    if (!['http:', 'https:'].includes(url.protocol)) return route.continue();
    if (url.href.startsWith(home)) {
      resources.add(url.pathname);
      return route.continue();
    }
    blockedOrigins.add(url.origin);
    if (url.origin === new URL(home).origin || process.env.CI) errors.push('Unexpected request outside the project');
    return route.abort();
  });
  // Test copy buttons without touching the system clipboard.
  await page.addInitScript(() => Object.defineProperty(navigator, 'clipboard', {
    value: { writeText: async text => { window.copied = text; } },
  }));
  const fits = async () => {
    const [content, viewport] = await page.evaluate(() => [document.documentElement.scrollWidth, innerWidth]);
    assert.ok(content <= viewport, 'Page width ' + content + ' exceeds viewport ' + viewport);
  };
  await page.goto(home);
  assert.ok((await page.locator('.intro').textContent()).includes(index.version));
  await page.locator('#cover').evaluate(img => img.decode());
  const repo = process.env.GITHUB_REPOSITORY;
  if (repo) assert.equal(await page.locator('a.github').getAttribute('href'), 'https://github.com/' + repo);
  assert.ok(![...resources].some(url => /\.(?:glb|gltf|mp3|wasm|bin)$/i.test(url)), 'The landing page loaded a demo payload');
  const social = process.argv.includes('--social');
  if (process.argv.includes('--cover') || social) {
    // Capture the same Terra artwork and typography in a wide GitHub header.
    await page.evaluate(() => {
      document.querySelector('.intro').prepend(document.querySelector('.brand'));
    });
    await page.addStyleTag({ content: `
      .hero { width:1440px; height:490px; margin-left:calc(50% - 720px); padding:0 62px 0 96px; grid-template-columns:55% 45% }
      .intro { padding:0; display:flex; flex-direction:column; align-items:start }
      .brand { font-size:112px; line-height:1; font-weight:650; gap:26px }
      .brand img { width:98px; height:auto }
      .intro .eyebrow { order:3; font-size:21px; gap:20px; margin-top:42px; letter-spacing:.08em }
      .intro h1 { font-size:49px; margin:34px 0 0; letter-spacing:-.04em }
      .intro h1 br { display:none }
      .intro h1 em { margin-left:.22em }
      .viewport { height:456px }
      .intro h1 { white-space:nowrap }
      .buttons,.lead,figcaption { display:none }
    ` });
    if (social) {
      await page.addStyleTag({ content: `
        .hero { width:1280px; height:640px; margin-left:calc(50% - 640px); padding:0 40px 0 84px; grid-template-columns:48% 52% }
        .intro .eyebrow { font-size:17px; gap:14px; margin-top:42px }
        .intro h1 { font-size:60px; line-height:1.04; margin-top:38px }
        .intro h1 br { display:block }
        .intro h1 em { margin-left:0 }
        .viewport { height:530px }
      ` });
      await mkdir('artifacts', { recursive: true });
    }
    const jpeg = await page.locator('.hero').screenshot({
      path: social ? 'artifacts/terra-social.jpg' : 'docs/terra-cover.jpg', type: 'jpeg', quality: 95,
    });
    if (social) assert.ok(jpeg.length < 1_000_000, 'Social preview exceeds 1 MB');
    await page.reload();
  }
  const cards = page.locator('.featured .cards a');
  const scenes = await cards.evaluateAll(links => links.map(link => link.hash.slice(1)));
  assert.deepEqual(scenes, ['black-fairway', 'spiral', 'bloom', 'million']);
  await cards.locator('img').evaluateAll(images => Promise.all(images.map(image => image.decode())));
  if (live) {
    await page.waitForSelector('figure.running canvas');
    await page.click('#toggle');
    assert.equal(await page.textContent('#state'), 'Paused');
    await page.locator('canvas').press('ArrowRight');
  } else {
    assert.equal(await page.locator('#surface canvas').count(), 0);
    assert.ok(await page.locator('#cover').isVisible());
    assert.ok(await page.locator('#toggle').isHidden());
  }
  for (const id of ['solar','spiral','caldera']) {
    await page.locator('#cover').evaluate(img => img.decode());
    assert.equal(await page.locator('#scene').evaluate(a => a.hash), '#' + id);
    assert.equal(await page.inputValue('#example'), id);
    assert.equal(await page.getAttribute('#source','href'), './gallery/?source=' + id);
    if (live) {
      await page.waitForSelector('figure.ready[data-scene=' + id + '] canvas');
      assert.equal(await page.locator('canvas').count(), 1);
      assert.equal(await page.textContent('#state'), 'Paused');
    }
    await page.click('[data-copy=prompt]');
    assert.equal(await page.evaluate(() => window.copied), await page.locator('#prompt').textContent());
    await page.click('#next');
  }
  if (live) {
    await page.evaluate(() => {
      for (const id of ['prev', 'next', 'next', 'prev']) document.getElementById(id).click();
    });
    await page.waitForSelector('figure.ready[data-scene=solar] canvas');
    await page.click('#toggle');
    await page.waitForSelector('figure.running');
    console.log('PASS live showcase, switching and pause', await assertWebGPU(page, software));
  }
  await page.selectOption('#example','spiral');
  assert.match(await page.textContent('#prompt'), /Spiral Atlas/);
  await page.click('#source');
  await page.waitForSelector('#files[open] #copy:enabled');
  assert.equal(await page.locator('#files select option:checked').textContent(), 'spiral.ts');
  await page.keyboard.press('Escape');
  await page.getByRole('link', { name: 'Terra home' }).click();
  await page.waitForURL(home);
  for (const width of [320, 390, 768, 1024, 360]) {
    await page.setViewportSize({ width, height: 760 });
    await fits();
  }
  await fits();
  await page.getByRole('link', { name: 'API index' }).click();
  await page.waitForSelector('#matches button');
  const actual = await page.locator('#raw').evaluate(a => fetch(a.href).then(r => r.json()));
  assert.deepEqual(actual, index);
  await page.goto(new URL('api.html?q=pickRay', home).href);
  await page.locator('#matches button').first().waitFor();
  assert.equal(await page.inputValue('#query'), 'pickRay');
  assert.equal(await page.locator('#symbol').textContent(), 'TerraStaticGlbRenderer.pickRay');
  await page.locator('summary').first().click();
  await page.locator('details pre').filter({ hasText: 'import' }).first().waitFor();
  await fits();
  await page.click('[data-copy=lookup]');
  assert.match(await page.evaluate(() => window.copied), /--find TerraStaticGlbRenderer.pickRay$/);
  await page.selectOption('#entry', '@realityfork/terra/ecs');
  assert.ok(await page.locator('#details').isHidden());
  await page.fill('#query', 'createTerraEcsWorld');
  assert.equal(await page.locator('#symbol').textContent(), 'createTerraEcsWorld');
  await page.reload();
  await page.locator('#details').waitFor();
  assert.equal(await page.locator('#symbol').textContent(), 'createTerraEcsWorld');
  await page.getByRole('link', { name: 'Gallery', exact: true }).click();
  await page.locator('#card-spiral').waitFor({ state: 'attached' });
  assert.equal(await page.locator('.card').count(), 41);
  assert.equal(await page.locator('#card-horizon a[href="#horizon"]').count(), 1);
  for (const id of scenes) assert.equal(await page.locator('#card-' + id + ' a[href="#' + id + '"]').count(), 1);
  await page.goto(new URL('gallery/credits.html', home).href);
  const original = 'https://the-light.m01-lab.workers.dev/';
  assert.equal(await page.locator('#the-light a').first().getAttribute('href'), original);
  assert.match(await page.textContent('#the-light'), /Mariusz Mitkow/);
  const demo = await page.evaluate(async () => {
    const html = await fetch('./light.html').then(response => response.text());
    const caption = new DOMParser().parseFromString(html, 'text/html').querySelector('figcaption');
    return [caption.querySelector('a').getAttribute('href'), caption.textContent];
  });
  assert.equal(demo[0], original);
  assert.match(demo[1], /Mariusz Mitkow/);
  assert.match(await page.textContent('#black-fairway'), /The Black Wake/);
  const ship = await page.evaluate(async () => {
    const html = await fetch('./black-fairway.html').then(response => response.text());
    return new DOMParser().parseFromString(html, 'text/html').body.textContent;
  });
  assert.match(ship, /Terra WebGPU/);
  assert.doesNotMatch(ship, /Three\.js/i);
  assert.equal(await page.locator('#sponza-license').evaluate(a => fetch(a.href).then(r => r.status)), 200);
  if (blockedOrigins.size) console.warn('Blocked external origins during site test:', blockedOrigins.size);
  assert.deepEqual(errors, []);
  console.log('PASS site, mobile, prompts, gallery and API index (' + index.symbols.length + ' records)');
} finally {
  await browser?.close();
  await server.close();
}
