import assert from 'node:assert/strict';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { chromium } from 'playwright-core';
import { createServer } from 'vite';
import { rendererFixtures } from '../config/renderer-fixtures.mjs';
import { assertWebGPU, observeWebGPU, webgpuBrowserOptions } from '../config/webgpu-browser.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));

async function checkPage(browser, url, { id, path, result = '#result', trigger }, software) {
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  try {
    page.setDefaultTimeout(software ? 125_000 : 45_000);
    await observeWebGPU(page);
    const response = await page.goto(new URL(path, url).href);
    assert.ok(response?.ok(), 'Failed to load ' + path + ' (' + response?.status() + ')');
    if (trigger) await page.locator(trigger).click();
    await page.waitForFunction(selector =>
      ['pass', 'fail', 'skip'].includes(document.querySelector(selector)?.dataset.state), result);
    const output = page.locator(result);
    const message = (await output.textContent()).trim();
    assert.equal(await output.getAttribute('data-state'), 'pass', message.slice(0, 1000));
    const adapter = await assertWebGPU(page, software);
    assert.deepEqual(errors, []);
    console.log('PASS', id, adapter.vendor, adapter.architecture, path);
  } catch (error) {
    throw new Error([id + ' (' + path + ')', ...errors, error.message].join('\n'), { cause: error });
  } finally {
    await page.close();
  }
}

export async function checkRendererFixtures(browser, software, fixtures = rendererFixtures) {
  const server = await createServer({
    root, configFile: false, publicDir: 'tests/fixtures/public',
    optimizeDeps: { noDiscovery: true }, logLevel: 'error',
    server: { host: '127.0.0.1', port: 0, hmr: false },
  });
  try {
    await server.listen();
    for (const fixture of fixtures) {
      await checkPage(browser, server.resolvedUrls.local[0], fixture, software);
    }
  } finally {
    await server.close();
  }
}

async function main() {
  const { values, positionals } = parseArgs({
    options: { software: { type: 'boolean', default: false }, list: { type: 'boolean' } },
    allowPositionals: true,
  });
  if (values.list) {
    for (const { id, path } of rendererFixtures) console.log(id.padEnd(12), path);
    return;
  }
  const fixtures = positionals.length ? [...new Set(positionals)].map(id => {
    const fixture = rendererFixtures.find(entry => entry.id === id);
    if (!fixture) throw new Error('Unknown fixture ' + id + '. Run npm run test:renderer -- --list');
    return fixture;
  }) : rendererFixtures;
  const browser = await chromium.launch(webgpuBrowserOptions({ software: values.software }));
  try {
    await checkRendererFixtures(browser, values.software, fixtures);
  } finally {
    await browser.close();
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) await main();
