import assert from 'node:assert/strict';
import test from 'node:test';
import { createViewerHiZDepthPrepass, type ViewerHiZStaticDepthDraw } from '../src/terra/viewer/geometry/viewer-hiz-depth-prepass.ts';
import { buildViewerHiZDepthPyramid } from '../src/terra/viewer/geometry/viewer-hiz-pyramid.ts';
import { evaluateViewerHiZOcclusion } from '../src/terra/viewer/geometry/viewer-hiz-occlusion.ts';

test('selected depth preserves a simplified hole and an object cannot occlude its own conservative nearest bound', () => {
  const source = new Float32Array(16).fill(0.2);
  const selected = source.slice();
  selected[5] = 1;
  const behind = { minX: 1, minY: 1, maxX: 2, maxY: 2, nearestDepth: 0.8 };
  const self = { minX: 0, minY: 0, maxX: 4, maxY: 4, nearestDepth: 0.19 };
  assert.equal(evaluateViewerHiZOcclusion(4, 4, buildViewerHiZDepthPyramid(4, 4, source), [behind])[0]!.visible, false);
  const selectedPyramid = buildViewerHiZDepthPyramid(4, 4, selected);
  assert.deepEqual(evaluateViewerHiZOcclusion(4, 4, selectedPyramid, [behind, self]).map(result => result.visible), [true, true]);
  assert.equal(evaluateViewerHiZOcclusion(4, 4, selectedPyramid, [{
    minX: 2, minY: 2, maxX: 3, maxY: 3, nearestDepth: 0.8,
  }])[0]!.visible, false);
});

test('depth prepass records each selected indirect level and rejects invalid selector commands', async () => {
  const oldUsage = Object.getOwnPropertyDescriptor(globalThis, 'GPUBufferUsage');
  const oldTexture = Object.getOwnPropertyDescriptor(globalThis, 'GPUTextureUsage');
  const oldStage = Object.getOwnPropertyDescriptor(globalThis, 'GPUShaderStage');
  Object.defineProperty(globalThis, 'GPUBufferUsage', { configurable: true,
    value: { VERTEX: 1, INDEX: 2, INDIRECT: 4, UNIFORM: 8, COPY_DST: 16 } });
  Object.defineProperty(globalThis, 'GPUTextureUsage', { configurable: true, value: { RENDER_ATTACHMENT: 1, TEXTURE_BINDING: 2 } });
  Object.defineProperty(globalThis, 'GPUShaderStage', { configurable: true, value: { VERTEX: 1 } });
  const calls: unknown[][] = [];
  let shaderCode = '';
  const pass = {
    setPipeline() {}, setBindGroup() {},
    setVertexBuffer(_slot: number, buffer: GPUBuffer) { calls.push(['vertex', buffer]); },
    setIndexBuffer(buffer: GPUBuffer, format: GPUIndexFormat) { calls.push(['index', buffer, format]); },
    drawIndexed(...args: number[]) { calls.push(['direct', ...args]); },
    drawIndexedIndirect(buffer: GPUBuffer, offset: number) { calls.push(['indirect', buffer, offset]); },
    end() {},
  };
  const device = {
    limits: {}, lost: new Promise(() => {}), pushErrorScope() {}, async popErrorScope() { return null; },
    createTexture() { return { createView() { return {}; }, destroy() {} }; },
    createBindGroupLayout() { return {}; }, createPipelineLayout() { return {}; },
    createShaderModule(descriptor: GPUShaderModuleDescriptor) { shaderCode = descriptor.code; return {}; }, createRenderPipeline() { return {}; },
    createBuffer(descriptor: GPUBufferDescriptor) { return { size: descriptor.size, usage: descriptor.usage, destroy() {} }; },
    createBindGroup() { return {}; },
    queue: { writeBuffer() {}, async onSubmittedWorkDone() {} },
  } as unknown as GPUDevice;
  const encoder = { beginRenderPass() { return pass; } } as unknown as GPUCommandEncoder;
  const vertex = { size: 256, usage: 1 } as GPUBuffer;
  const index = { size: 128, usage: 2 } as GPUBuffer;
  const commands = { size: 40, usage: 4 } as GPUBuffer;
  const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  const draw: ViewerHiZStaticDepthDraw = {
    visible: true, alphaMode: 'OPAQUE', doubleSided: false,
    vertexBuffer: vertex, indexBuffer: index, indexFormat: 'uint32', indexCount: 6, modelMatrix: identity,
    selectedLodLevels: [
      { vertexBuffer: vertex, indexBuffer: index, indexFormat: 'uint32', indexCount: 6, commandsBuffer: commands, commandOffset: 0 },
      { vertexBuffer: vertex, indexBuffer: index, indexFormat: 'uint32', indexCount: 3, commandsBuffer: commands, commandOffset: 20 },
    ],
  };
  try {
    const prepass = await createViewerHiZDepthPrepass(device, { width: 16, height: 16, maxDrawCount: 1 });
    assert.match(shaderCode, /@invariant\s+@builtin\(position\)/);
    assert.match(shaderCode, /let worldPosition = transforms\.model \* vec4<f32>\(input\.position, 1\.0\)/);
    const frame = prepass.encode(encoder, identity, [draw]);
    assert.deepEqual(calls.filter(call => call[0] === 'indirect'), [['indirect', commands, 0], ['indirect', commands, 20]]);
    assert.equal(calls.some(call => call[0] === 'direct'), false);
    await frame.releaseAfter(Promise.resolve());
    assert.throws(() => prepass.encode(encoder, identity, [{
      ...draw, selectedLodLevels: [{ ...draw.selectedLodLevels![0]!, commandOffset: 24 }],
    }]), /invalid selected LOD buffers or command/);
    prepass.dispose();
  } finally {
    for (const [name, previous] of [['GPUBufferUsage', oldUsage], ['GPUTextureUsage', oldTexture], ['GPUShaderStage', oldStage]] as const) {
      if (previous) Object.defineProperty(globalThis, name, previous);
      else Reflect.deleteProperty(globalThis, name);
    }
  }
});
