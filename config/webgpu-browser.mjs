import assert from 'node:assert/strict';

/** Playwright settings shared by installed-package tests and the gallery check. */
export function webgpuBrowserOptions({ software = false, channel = process.env.TERRA_BROWSER_CHANNEL } = {}) {
  const args = ['--mute-audio'];
  if (software) {
    args.push('--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--enable-unsafe-swiftshader');
    // Linux also needs a software compositor to present WebGPU canvas textures.
    if (process.platform === 'linux') args.push('--use-angle=swiftshader', '--use-vulkan=swiftshader', '--enable-features=Vulkan');
  }
  return { channel: channel || 'chrome', headless: true, args };
}

/** Observe the devices used by the app. A separate probe might select a different adapter. */
export async function observeWebGPU(page, { keepDevice = false } = {}) {
  await page.addInitScript(keepDevice => {
    window.terraGpuErrors = [];
    window.terraTestAdapters = [];
    if (!window.GPUAdapter) return;
    const request = GPUAdapter.prototype.requestDevice;
    GPUAdapter.prototype.requestDevice = async function (...args) {
      const device = await request.apply(this, args);
      if (keepDevice) window.terraTestDevice = device;
      const info = device.adapterInfo ?? this.info;
      window.terraTestAdapters.push({
        vendor: info.vendor, architecture: info.architecture, description: info.description,
        fallback: info.isFallbackAdapter ?? this.isFallbackAdapter,
      });
      device.addEventListener('uncapturederror', event => window.terraGpuErrors.push(event.error.message));
      return device;
    };
  }, keepDevice);
}

export async function assertWebGPU(page, software) {
  const { adapters, errors } = await page.evaluate(() => ({
    adapters: window.terraTestAdapters, errors: window.terraGpuErrors,
  }));
  assert.deepEqual(errors, [], 'Uncaptured WebGPU errors: ' + errors.join('\n'));
  assert.ok(adapters.length, 'Expected a WebGPU device for this page');
  for (const info of adapters) {
    const isSoftware = !!info.fallback || /swiftshader|llvmpipe|software/i.test(JSON.stringify(info));
    assert.equal(isSoftware, software, 'Expected ' + (software ? 'software' : 'hardware') + ' WebGPU, got ' + JSON.stringify(info));
  }
  return adapters[0];
}
