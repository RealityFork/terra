import assert from 'node:assert/strict';

// One second of a quiet 440 Hz tone. No bundled soundtrack or external URLs.
function tone() {
  const hz = 16000, bytes = hz * 2;
  const data = Buffer.alloc(44 + bytes);
  data.write('RIFF', 0);
  data.writeUInt32LE(36 + bytes, 4);
  data.write('WAVEfmt ', 8);
  data.writeUInt32LE(16, 16);
  data.writeUInt16LE(1, 20);
  data.writeUInt16LE(1, 22);
  data.writeUInt32LE(hz, 24);
  data.writeUInt32LE(bytes, 28);
  data.writeUInt16LE(2, 32);
  data.writeUInt16LE(16, 34);
  data.write('data', 36);
  data.writeUInt32LE(bytes, 40);
  for (let i = 0; i < hz; i++) data.writeInt16LE(Math.round(1800 * Math.sin(2 * Math.PI * 440 * i / hz)), 44 + i * 2);
  return { name: 'tone.wav', mimeType: 'audio/wav', buffer: data };
}

// Observe the real media element and context without adding test APIs to the demo.
export async function observeMedia(page) {
  await page.addInitScript(() => {
    const media = window.galleryMedia = [];
    const make = AudioContext.prototype.createMediaElementSource;
    AudioContext.prototype.createMediaElementSource = function (element) {
      media.push({ element, context: this });
      return make.call(this, element);
    };
  });
}

// The brief can be shared outside the app. No local metadata should reach the clipboard.
async function checkLocalBrief(page, filename, checkPaused = false) {
  await page.click('#scene-code');
  if (checkPaused) assert.ok(await page.evaluate(() => window.galleryMedia.at(-1).element.paused));
  await page.click('#brief');
  await page.locator('#copy:enabled').waitFor();
  const brief = await page.locator('code').textContent();
  // Limit the clipboard mock to this action, without writing to the host clipboard.
  await page.evaluate(() => {
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: {
      async writeText(text) { window.galleryCopy = text; },
    } });
  });
  try {
    await page.click('#copy');
    assert.equal(await page.evaluate(() => window.galleryCopy), brief);
  } finally {
    await page.evaluate(() => { delete navigator.clipboard; delete window.galleryCopy; });
  }
  assert.ok(brief.includes('Acceptance check') && !brief.includes(filename));
  await page.keyboard.press('Escape');
}

export async function checkInputs(page, ready) {
  const input = page.locator('#local');
  await page.click('a[href="#studio"]');
  await ready();
  await input.setInputFiles('tests/fixtures/public/terra-test.glb');
  await ready();
  assert.equal(await page.locator('#file-state').textContent(), 'terra-test.glb');
  await checkLocalBrief(page, 'terra-test.glb');
  await input.setInputFiles({ name: 'broken.glb', mimeType: 'model/gltf-binary', buffer: Buffer.from('broken') });
  await ready();
  assert.match(await page.locator('#file-state').textContent(), /Could not open/);
  await page.click('#back');
  console.log('PASS local GLB and recovery from invalid input');

  await page.click('a[href="#drift"]');
  await ready();
  await page.click('#stats');
  await page.click('#toggle');
  await page.waitForFunction(() => document.querySelector('#metrics').textContent.includes('FPS'));
  assert.match(await page.locator('#metrics').textContent(), /source tris[\s\S]*GPU frustum culling/);
  await page.click('#stats');
  await page.click('#back');
  console.log('PASS renderer diagnostics and GPU frustum culling in Drift Field');

  await page.click('a[href="#island"]');
  await ready();
  const day = await page.locator('canvas').screenshot();
  await page.locator('#tune input').press('Home');
  await page.waitForFunction(() => document.querySelector('#tune output').textContent === '0%');
  const night = await page.locator('canvas').screenshot();
  assert.ok(!day.equals(night), 'Lighting must update even when the clock is paused');
  await page.click('#stats');
  await page.click('#toggle');
  await page.waitForFunction(() => document.querySelector('#metrics').textContent.includes('FPS'));
  assert.match(await page.locator('#metrics').textContent(), /Frame [\d.]+ ms[\s\S]*CPU\s+[\d.]+ ms/);
  await page.click('#toggle');
  assert.equal(await page.locator('#metrics').textContent(), 'Paused');
  await page.click('#stats');
  await page.click('#back');
  console.log('PASS lighting, pause and live frame intervals');

  await page.click('a[href="#pulse"]');
  await ready();
  await input.setInputFiles(tone());
  await page.waitForFunction(() => window.galleryMedia.at(-1)?.element.currentTime > 0);
  await checkLocalBrief(page, 'tone.wav', true);
  await page.waitForFunction(() => !window.galleryMedia.at(-1).element.paused);
  await input.setInputFiles(tone());
  await page.waitForFunction(() => window.galleryMedia.length === 2 &&
    window.galleryMedia[0].context.state === 'closed' && window.galleryMedia[1].element.currentTime > 0);
  await page.click('#back');
  await page.waitForFunction(() => window.galleryMedia.every(({ element, context }) =>
    element.paused && !element.hasAttribute('src') && context.state === 'closed'));
  console.log('PASS local music playback, replacement, overlay pause and teardown');
}
