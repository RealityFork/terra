import test from 'node:test';

/** Node can run these probes when it exposes WebGPU. The release browser must always run them. */
export function testWithWebGpu(name: string, run: (device: GPUDevice) => Promise<unknown>) {
  const gpu = typeof navigator === 'undefined' ? undefined : navigator.gpu;
  test(name, { skip: !gpu && 'Node runtime exposes no navigator.gpu' }, async t => {
    const adapter = await gpu?.requestAdapter();
    if (!adapter) return t.skip('WebGPU is present but no adapter is available');
    const device = await adapter.requestDevice();
    try {
      await run(device);
    } finally {
      device.destroy();
    }
  });
}
