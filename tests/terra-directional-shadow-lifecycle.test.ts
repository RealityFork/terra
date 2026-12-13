import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createDirectionalShadowMap,
  validateDirectionalShadowOptions,
} from '../src/terra/lighting/shadows/directional-shadow.ts';

function makeMockGpu() {
  const scopes: GPUErrorFilter[] = [];
  const popped: GPUErrorFilter[] = [];
  const matrixWrites: Float32Array[] = [];
  const passDescriptors: GPURenderPassDescriptor[] = [];
  const drawCounts: number[] = [];
  const pipelineDescriptors: GPURenderPipelineDescriptor[] = [];
  const encodedPipelines: GPURenderPipelineDescriptor[] = [];
  const firstVertices: number[] = [];
  const destroyed: string[] = [];
  let resolveLost!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => { resolveLost = resolve; });
  const texture = {
    createView: () => ({} as GPUTextureView),
    destroy: () => { destroyed.push('texture'); },
  } as GPUTexture;
  const uniform = { destroy: () => { destroyed.push('uniform'); } } as GPUBuffer;
  const device = {
    limits: { maxTextureDimension2D: 8192, maxUniformBufferBindingSize: 65536 },
    lost,
    destroy: () => { destroyed.push('device'); },
    pushErrorScope(filter: GPUErrorFilter) { scopes.push(filter); },
    popErrorScope() {
      const filter = scopes.pop();
      if (!filter) throw new Error('error scope underflow');
      popped.push(filter);
      return Promise.resolve(null);
    },
    createShaderModule: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createRenderPipeline: (descriptor: GPURenderPipelineDescriptor) => { pipelineDescriptors.push(descriptor); return descriptor; },
    createTexture: () => texture,
    createSampler: () => ({}),
    createBuffer: () => uniform,
    createBindGroup: () => ({}),
    queue: {
      writeBuffer(_buffer: GPUBuffer, _offset: number, data: Float32Array) {
        matrixWrites.push(new Float32Array(data));
      },
    },
  };
  const makeEncoder = (): GPUCommandEncoder => ({
    beginRenderPass(descriptor: GPURenderPassDescriptor) {
      passDescriptors.push(descriptor);
      return {
        setPipeline(pipeline: GPURenderPipelineDescriptor) { encodedPipelines.push(pipeline); },
        setBindGroup() {},
        setVertexBuffer() {},
        draw(count: number, _instances?: number, first = 0) { drawCounts.push(count); firstVertices.push(first); },
        end() {},
      } as unknown as GPURenderPassEncoder;
    },
  } as unknown as GPUCommandEncoder);

  return {
    device: device as unknown as GPUDevice,
    scopes, popped, matrixWrites, passDescriptors, drawCounts, destroyed, pipelineDescriptors, encodedPipelines, firstVertices,
    makeEncoder,
    loseDevice: () => resolveLost({ message: 'mock loss', reason: 'unknown' } as GPUDeviceLostInfo),
  };
}

const identity = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
function translatedZ(amount: number): Float32Array {
  const result = new Float32Array(identity);
  result[14] = amount;
  return result;
}

test('accepts exact signed GPUDepthBias bounds and rejects out-of-range values', () => {
  const limits = { maxTextureDimension2D: 8192, maxUniformBufferBindingSize: 65536 };
  assert.doesNotThrow(() => validateDirectionalShadowOptions({ width: 8, height: 8, depthBias: -2_147_483_648 }, limits));
  assert.doesNotThrow(() => validateDirectionalShadowOptions({ width: 8, height: 8, depthBias: 2_147_483_647 }, limits));
  assert.throws(() => validateDirectionalShadowOptions({ width: 8, height: 8, depthBias: -2_147_483_649 }, limits), /signed 32-bit integer/);
  assert.throws(() => validateDirectionalShadowOptions({ width: 8, height: 8, depthBias: 2_147_483_648 }, limits), /signed 32-bit integer/);
  assert.throws(() => validateDirectionalShadowOptions({ width: 8, height: 8, depthBias: 0.25 }, limits), /signed 32-bit integer/);
});

test('encodes changing light VP matrices in order; zero casters still clear the depth map', async () => {
  const gpu = makeMockGpu();
  const oldValues = [globalThis.GPUShaderStage, globalThis.GPUTextureUsage, globalThis.GPUBufferUsage];
  Object.assign(globalThis, {
    GPUShaderStage: { VERTEX: 1 },
    GPUTextureUsage: { RENDER_ATTACHMENT: 1, TEXTURE_BINDING: 2 },
    GPUBufferUsage: { UNIFORM: 1, COPY_DST: 2 },
  });
  try {
    const shadow = await createDirectionalShadowMap(gpu.device, { width: 16, height: 16 });
    const vertices = { size: 36 } as GPUBuffer;
    shadow.encodeCasters(gpu.makeEncoder(), vertices, 3, identity);
    shadow.encodeCasters(gpu.makeEncoder(), vertices, 3, translatedZ(0.25));
    shadow.encodeCasters(gpu.makeEncoder(), vertices, 0, identity);

    assert.deepEqual(gpu.matrixWrites, [identity, translatedZ(0.25), identity]);
    assert.deepEqual(gpu.drawCounts, [3, 3, 0]);
    assert.equal(gpu.passDescriptors.length, 3);
    for (const descriptor of gpu.passDescriptors) {
      assert.deepEqual(descriptor.colorAttachments, []);
      assert.equal(descriptor.depthStencilAttachment?.depthLoadOp, 'clear');
      assert.equal(descriptor.depthStencilAttachment?.depthClearValue, 1);
      assert.equal(descriptor.depthStencilAttachment?.depthStoreOp, 'store');
    }
    assert.deepEqual(gpu.popped, ['out-of-memory', 'validation']);
    assert.equal(gpu.scopes.length, 0);
    shadow.destroy();
  } finally {
    [globalThis.GPUShaderStage, globalThis.GPUTextureUsage, globalThis.GPUBufferUsage] = oldValues;
  }
});

test('opt-in caster ranges select CCW, CW and two-sided depth pipelines', async () => {
  const gpu = makeMockGpu();
  const oldValues = [globalThis.GPUShaderStage, globalThis.GPUTextureUsage, globalThis.GPUBufferUsage];
  Object.assign(globalThis, { GPUShaderStage: { VERTEX: 1 }, GPUTextureUsage: { RENDER_ATTACHMENT: 1, TEXTURE_BINDING: 2 },
    GPUBufferUsage: { UNIFORM: 1, COPY_DST: 2 } });
  try {
    const shadow = await createDirectionalShadowMap(gpu.device, { width: 16, height: 16, respectSidedness: true });
    const vertices = { size: 108 } as GPUBuffer;
    const ranges = [
      { firstVertex: 0, vertexCount: 3, doubleSided: false, mirrored: false },
      { firstVertex: 3, vertexCount: 3, doubleSided: false, mirrored: true },
      { firstVertex: 6, vertexCount: 3, doubleSided: true, mirrored: true },
    ];
    shadow.encodeCasters(gpu.makeEncoder(), vertices, 9, identity, undefined, ranges);
    assert.deepEqual(gpu.encodedPipelines.map(p => [p.primitive?.cullMode, p.primitive?.frontFace]), [
      ['back', 'ccw'], ['back', 'cw'], ['none', 'ccw'],
    ]);
    assert.deepEqual(gpu.firstVertices, [0, 3, 6]);
    const before = gpu.passDescriptors.length;
    assert.throws(() => shadow.encodeCasters(gpu.makeEncoder(), vertices, 9, identity, undefined, ranges.slice(0, 2)), /cover/);
    assert.equal(gpu.passDescriptors.length, before, 'invalid ranges rejected before recording');
    shadow.destroy();
  } finally {
    [globalThis.GPUShaderStage, globalThis.GPUTextureUsage, globalThis.GPUBufferUsage] = oldValues;
  }
});

test('device-loss notification remains caller-owned; helper disposal only releases helper resources', async () => {
  const gpu = makeMockGpu();
  const oldValues = [globalThis.GPUShaderStage, globalThis.GPUTextureUsage, globalThis.GPUBufferUsage];
  Object.assign(globalThis, {
    GPUShaderStage: { VERTEX: 1 },
    GPUTextureUsage: { RENDER_ATTACHMENT: 1, TEXTURE_BINDING: 2 },
    GPUBufferUsage: { UNIFORM: 1, COPY_DST: 2 },
  });
  try {
    const shadow = await createDirectionalShadowMap(gpu.device, { width: 8, height: 8 });
    gpu.loseDevice();
    const info = await gpu.device.lost;
    assert.equal(info.message, 'mock loss');
    assert.deepEqual(gpu.destroyed, []);
    shadow.destroy();
    assert.deepEqual(gpu.destroyed.sort(), ['texture', 'uniform']);
    assert.ok(!gpu.destroyed.includes('device'));
  } finally {
    [globalThis.GPUShaderStage, globalThis.GPUTextureUsage, globalThis.GPUBufferUsage] = oldValues;
  }
});
