import assert from 'node:assert/strict';

// The capture server serves the example module directly. Exercise gameplay without a GPU
// frame per tick or any test-only hooks in the production gallery.
export async function checkGameTicks(page) {
  const [slow, fast] = await page.evaluate(async () => {
    const { createScene } = await import('./cascade.ts');
    return [30, 120].map(rate => {
      const scene = createScene();
      try {
        const { action } = scene;
        let frame = 0;
        const scores = [];
        for (let aim = 0; aim <= 100; aim++) {
          scene.control.set(aim);
          for (let ball = 0; ball < 5; ball++) {
            action.run();
            if (!action.disabled) throw new Error('Second drop allowed during launch');
            const deadline = frame + 6 * rate;
            while (frame < deadline && action.disabled) scene.update(++frame / rate);
            if (action.disabled) throw new Error('Trapped ball at aim ' + aim);
            scores.push(action.status);
          }
          if (action.label !== 'New game') throw new Error('Expected five balls');
          action.run();
          if (action.label !== 'Drop ball' || action.disabled) throw new Error('New game failed');
        }
        return scores;
      } finally {
        scene.dispose();
      }
    });
  });
  assert.deepEqual(slow, fast, 'Every drop should score identically at both display rates');
  assert.equal(slow.length, 505);
  assert.ok(slow.some(text => text.startsWith('You won')));
  assert.ok(slow.some(text => text.startsWith('Game over')));
  console.log('PASS 1,010 fixed-step drops across all 101 aim positions at 30 and 120 Hz');
}

async function focused(locator) {
  assert.ok(await locator.evaluate(element => element === document.activeElement), 'Expected focus on ' + locator);
}

export async function checkNavigation(page) {
  // Browser history is independent of WebGPU. Exercise it with previews only.
  const link = page.locator('main a[href="#cascade"]');
  await link.press('Enter');
  await page.getByText('Preview only.', { exact: false }).waitFor();
  await page.keyboard.press('f');
  assert.ok(await page.locator('#still').isVisible());
  assert.ok(await page.locator('#quick-toggle').isHidden());
  await page.keyboard.press('Escape');
  await focused(page.locator('#expand'));
  await page.keyboard.press(']');
  await page.waitForURL('**/#kinetic-foundry');
  await page.frameLocator('#exhibit').locator('#status[data-state=error]').waitFor();
  await page.goBack();
  await page.waitForURL('**/#cascade');
  await page.goForward();
  await page.waitForURL('**/#kinetic-foundry');
  await page.keyboard.press('Escape');
  await page.locator('#player').waitFor({ state: 'hidden' });
  assert.equal(new URL(page.url()).hash, '');
  await focused(link);
  await page.goForward();
  await page.waitForURL('**/#cascade');
  await page.goBack();
  await page.locator('#player').waitFor({ state: 'hidden' });
  console.log('PASS keyboard entry, gallery return and scene history in both directions');
}

export async function checkTouch(page, url) {
  await page.goto(url + '#cascade');
  await page.locator('#toggle:enabled').waitFor();
  const area = await page.locator('canvas').boundingBox();
  const x = area.x + area.width / 2, y = area.y + area.height / 2;
  await page.touchscreen.tap(x + 48, y + 22);
  await page.locator('#action:disabled').waitFor();
  assert.ok(Number(await page.locator('#tune input').inputValue()) > 60);
  await page.locator('#action:enabled').waitFor();
  assert.match(await page.locator('#file-state').textContent(), /4 left/);
  await page.locator('#expand').tap();
  assert.ok(await page.locator('#tools').isHidden());
  await page.getByRole('button', { name: 'Restore controls' }).tap();
  assert.match(await page.locator('#file-state').textContent(), /4 left/);
  await page.locator('#back').tap();
  await page.locator('#player').waitFor({ state: 'hidden' });
  assert.equal(page.url(), url);
  await focused(page.locator('main a[href="#cascade"]'));
  console.log('PASS direct link, touch launch and scoring at 360×740');
}

async function filterCategory(page, name) {
  const picker = page.locator('#category-picker');
  if (await picker.isVisible()) {
    await picker.selectOption({ value: name });
  } else {
    await page.locator('#filters').getByRole('button', { name, exact: true }).click();
  }
  // Both controls must keep the selection if the viewport changes.
  assert.equal(await picker.inputValue(), name);
  assert.deepEqual(await page.locator('#filters button[aria-pressed=true]').allTextContents(), [name]);
}

export async function checkCatalog(page, ready) {
  await page.click('#browse-scenes');
  await page.getByRole('button', { name: 'List view' }).click();
  await filterCategory(page, 'Simulation');
  const results = page.locator('.card:visible');
  const count = await results.count();
  const water = page.locator('#card-tidal-cell a');
  await water.focus();
  const y = await page.evaluate(() => scrollY);
  await water.press('Enter');
  const frame = page.frameLocator('#exhibit');
  await frame.locator('#status[data-state=ready]').waitFor({ state: 'attached' });
  assert.equal(await page.locator('#position').textContent(), count + ' / ' + count);
  await page.click('#switch');
  assert.match(await page.locator('#finder [aria-current]').textContent(), /Tidal Cell/);
  await page.keyboard.press('Escape');
  await page.click('#expand');
  await frame.locator('body.immersive').waitFor();
  await frame.locator('canvas').press('Escape');
  await frame.locator('body:not(.immersive)').waitFor();
  await frame.locator('canvas').press(']');
  await ready();
  assert.equal(new URL(page.url()).hash, '#spiral');
  assert.equal(await page.locator('#position').textContent(), '1 / ' + count);
  await page.click('#back');
  await page.locator('#player').waitFor({ state: 'hidden' });
  await focused(water);
  assert.equal(await results.count(), count);
  assert.ok(Math.abs((await page.evaluate(() => scrollY)) - y) < 3);
  await page.fill('#query','spiral');
  assert.equal(await results.count(), 1);
  await results.locator('a').click();
  await ready();
  assert.ok(await page.locator('#next-scene').isDisabled());
  await page.click('#back');
  await page.locator('#player').waitFor({ state: 'hidden' });
  await page.fill('#query','no such demo');
  await page.click('#clear-filters');
  await page.getByRole('button', { name: 'Grid view' }).click();
  console.log('PASS filtered scene order, embedded controls, finder, focus and scroll restoration');
}

export async function checkDiscovery(page, ready) {
  await filterCategory(page, 'Simulation');
  assert.deepEqual(await page.locator('.card:visible strong').allTextContents(), ['Spiral Atlas', 'Cascade', 'Kinetic Foundry', 'Kinetic Meteorites', 'Tidal Cell']);
  const codeButton = page.getByRole('button', { name: 'View Cascade code' });
  await codeButton.press('Enter');
  await page.locator('#copy:enabled').waitFor();
  assert.match(await page.locator('code').textContent(), /rayPickIndexedMesh/);
  const wrapped = await page.locator('#wrap').getAttribute('aria-pressed');
  await page.click('#wrap');
  assert.notEqual(await page.locator('#wrap').getAttribute('aria-pressed'), wrapped);
  await page.keyboard.press('Escape');
  await focused(codeButton);
  await filterCategory(page, 'All');

  // Native selects handle typing themselves. Open the finder from its button on narrow screens.
  const compact = await page.locator('#category-picker').isVisible();
  const opener = page.locator(compact ? '#search' : '#filters button[aria-pressed=true]');
  if (compact) await opener.click();
  else await page.keyboard.press('/');
  const search = page.locator('#finder input');
  await focused(search);
  await search.fill('physics');
  await search.press('Escape');
  await focused(opener);
  await page.keyboard.press('/');
  await search.fill('no-such-scene');
  assert.ok(await page.locator('#finder p').isVisible());
  await search.fill('HDR bloom');
  await search.press('ArrowDown');
  await search.press('Enter');
  await ready();
  assert.equal(new URL(page.url()).hash, '#spiral');
  console.log('PASS filters, card source, line wrapping and keyboard discovery');

  const canvas = page.locator('canvas');
  const before = await canvas.screenshot();
  await page.locator('#tune input').press('End');
  const after = await canvas.screenshot();
  assert.ok(!before.equals(after), 'GPU poses should respond to the arm spread slider while paused');
  const viewport = page.viewportSize();
  await page.keyboard.press('f');
  await focused(canvas);
  assert.ok(await page.locator('#tools').isHidden());
  const expanded = await canvas.boundingBox();
  assert.ok(expanded.width >= viewport.width - 1 && expanded.height >= viewport.height - 1);
  await page.keyboard.press('Space');
  assert.equal(await page.locator('#quick-toggle').textContent(), 'Pause');
  await page.click('#quick-toggle');
  await page.keyboard.press('Escape');
  await focused(page.locator('#expand'));
  assert.equal(await page.locator('#toggle').textContent(), 'Play');
  assert.equal(await page.locator('#tune input').inputValue(), '100', 'Resizing preserves scene state');
  assert.equal(new URL(page.url()).hash, '#spiral');
  console.log('PASS expanding a live scene, pause and restore without losing its state');
  await page.setViewportSize({ width: 375, height: 740 });
  await page.waitForFunction(() => {
    const canvas = document.querySelector('canvas');
    return canvas.width === canvas.clientWidth && canvas.height === canvas.clientHeight;
  });
  await page.locator('#tune input').press('Home');
  await canvas.screenshot();
  assert.equal(await page.locator('#message').textContent(), '');
  await page.setViewportSize(viewport);
  await page.keyboard.press(']');
  await ready();
  assert.equal(new URL(page.url()).hash, '#cascade');
  console.log('PASS GPU poses, paused HDR resize and scene switch during target replacement');

  const box = await canvas.boundingBox();
  const x = box.x + box.width / 2, y = box.y + box.height / 2;
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x + 24, y + 6);
  await page.mouse.up();
  const action = page.locator('#action');
  assert.equal(await action.isEnabled(), true, 'An orbit drag must not launch a ball');
  await page.mouse.click(box.x + 5, box.y + 5);
  assert.equal(await action.isEnabled(), true, 'A miss must not launch a ball');
  await page.mouse.click(x, y);
  await page.locator('#action:disabled').waitFor();
  assert.equal(await page.locator('#toggle').textContent(), 'Pause');
  await page.locator('#action:enabled').waitFor();
  assert.match(await page.locator('#file-state').textContent(), /4 left/);
  await page.click('#action');
  await page.click('#reset');
  await page.locator('#action:enabled').waitFor();
  assert.match(await page.locator('#file-state').textContent(), /5 drops/);
  await page.locator('#switch').press('Enter');
  await search.fill('lighting');
  await search.press('Escape');
  await focused(page.locator('#switch'));
  await page.keyboard.press('/');
  await search.fill('eruption');
  await search.press('Enter');
  await ready();
  assert.equal(new URL(page.url()).hash, '#caldera');
  const eruption = await canvas.screenshot();
  await page.locator('#tune input').press('Home');
  assert.ok(!eruption.equals(await canvas.screenshot()), 'Turning off the vent must change the image');
  await page.click('#back');
  console.log('PASS board picking, game score, restart during flight and eruption control');
}
