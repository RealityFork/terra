import { Node } from '../src/terra/scene/scene-graph.ts';
import { createNodeHierarchy } from '../src/terra/renderer/static/static-renderer-node-hierarchy.ts';

const result = document.querySelector<HTMLElement>('#result')!;

async function verify(device: GPUDevice) {
  const count = 4096, stride = 256, size = count * stride;
  const nodes = Array.from({ length: count }, (_, i) => new Node().setLocalTRS(i / 16, 0, 0, 0, 0, 0, 1));
  nodes[0]!.add(nodes[1]!);
  const targets = new Map(nodes.map((node, slot) => {
    const handle = { kind: 'instance', id: String(slot), generation: slot + 1 } as const;
    return [handle, { node, handle, slot, worldMatrix: new Float32Array(16) }] as const;
  }));
  const models = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const readback = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const hierarchy = createNodeHierarchy(device, models, stride, targets, {
    maxSceneCpuBytes: 1e7, maxSceneGpuBytes: 1e7, maxSceneTextureBytes: 0, maxDrawCount: count,
  });
  if (!hierarchy) throw Error('Expected GPU composition');
  async function check(name: string, abandon = false) {
    if (!hierarchy!.sync()) throw Error('Unexpected topology change');
    const encoder = device.createCommandEncoder();
    if (!hierarchy!.encode(encoder)) throw Error('Missing transform dispatch');
    if (abandon) { encoder.finish(); return; }
    encoder.copyBufferToBuffer(models, 0, readback, 0, size);
    device.queue.submit([encoder.finish()]);
    hierarchy!.submitted();
    await readback.mapAsync(GPUMapMode.READ);
    try {
      const actual = new Float32Array(readback.getMappedRange());
      const expected = new Float32Array(16);
      for (let row = 0; row < count; row++) {
        nodes[row]!.getWorldMatrix(expected);
        for (let k = 0; k < 16; k++) {
          const value = actual[row * stride / 4 + k]!;
          if (!(Math.abs(value - expected[k]!) < 0.0001)) {
            throw Error(name + ' mismatch at row ' + row + ', component ' + k + ' got ' + value + ', expected ' + expected[k]);
          }
        }
      }
    } finally { readback.unmap(); }
  }
  try {
    await check('initial');
    for (let i = 64; i >= 0; i--) {
      const row = Math.round(i * (count - 1) / 64);
      nodes[row]!.setLocalTRS(1, i, 0, 0, 0, 0.6, 0.8);
      nodes[row]!.setLocalTRS(2, i, 3, 0, 0, 1, 0, 2);
    }
    await check('both channels with duplicate edits');
    for (let i = 0; i < 64; i++) nodes[i * 63]!.setLocalTRS(i, 2, 1, 0, 0, 0, 1);
    await check('unsubmitted batch', true);
    await check('retry without further changes');
    for (let i = 0; i < 64; i++) nodes[i * 63]!.setLocalTRS(i, 5, 2, 0, 0, 0, 1);
    await check('abandoned packet', true);
    nodes[1]!.setLocalTRS(-5, 2, 0, 0, 0, 0, 1);
    await check('one new edit after abandonment');
    for (let i = 0; i < count; i++) nodes[i]!.setLocalTRS(0, i, 7, 0, 0, 0, 1);
    await check('dense after sparse');
    for (let i = 0; i < 64; i++) nodes[i * 63]!.setLocalTRS(0, i * 63, 7, 1, 0, 0, 0);
    nodes[2]!.setLocalTRS(7, 0, 0, 0, 0, 0, 1);
    await check('sparse rotations with a direct translation');
  } finally {
    hierarchy.dispose();
    readback.destroy();
    models.destroy();
  }
}

async function run() {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw Error('WebGPU unavailable');
  const device = await adapter.requestDevice();
  try {
    device.pushErrorScope('validation');
    await verify(device);
    const error = await device.popErrorScope();
    if (error) throw Error(error.message);
    result.textContent = 'Verified all 4,096 world matrices after each submitted update.';
    result.dataset.state = 'pass';
  } finally { device.destroy(); }
}

run().catch(error => {
  result.textContent = String(error);
  result.dataset.state = 'fail';
});
