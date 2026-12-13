import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createDirectionalShadowMap,
  validateDirectionalShadowOptions,
  directionalShadowPcfWgsl,
} from '../src/terra/lighting/shadows/directional-shadow.ts';

const limits = { maxTextureDimension2D: 8192, maxUniformBufferBindingSize: 65536 };

test('accepts bounded depth map sizes and finite bias configuration', () => {
  assert.doesNotThrow(() => validateDirectionalShadowOptions(
    { width: 1024, height: 512, depthBias: 2, depthBiasSlopeScale: 1.5 }, limits,
  ));
});

test('rejects invalid dimensions, texture limit overflow, weak uniform limit, and non-finite bias', () => {
  assert.throws(() => validateDirectionalShadowOptions({ width: 0, height: 1 }, limits), /positive safe integers/);
  assert.throws(() => validateDirectionalShadowOptions({ width: 1.2, height: 1 }, limits), /positive safe integers/);
  assert.throws(() => validateDirectionalShadowOptions({ width: 8193, height: 1 }, limits), /maxTextureDimension2D/);
  assert.throws(() => validateDirectionalShadowOptions({ width: 1, height: 1 }, { ...limits, maxUniformBufferBindingSize: 63 }), /64-byte/);
  assert.throws(() => validateDirectionalShadowOptions({ width: 1, height: 1, depthBias: Infinity }, limits), /signed 32-bit integer/);
  assert.throws(() => validateDirectionalShadowOptions({ width: 1, height: 1, depthBias: 1.5 }, limits), /signed 32-bit integer/);
  assert.throws(() => validateDirectionalShadowOptions({ width: 1, height: 1, depthBias: 2_147_483_648 }, limits), /signed 32-bit integer/);
  assert.throws(() => validateDirectionalShadowOptions({ width: 1, height: 1, depthBias: -2_147_483_649 }, limits), /signed 32-bit integer/);
});

test('receiver contract uses WebGPU [0,1] clip depth and 3x3 compare PCF', () => {
  assert.match(directionalShadowPcfWgsl, /ndc\.z < 0\.0 \|\| ndc\.z > 1\.0/);
  assert.match(directionalShadowPcfWgsl, /y: i32 = -1; y <= 1/);
  assert.match(directionalShadowPcfWgsl, /x: i32 = -1; x <= 1/);
  assert.match(directionalShadowPcfWgsl, /ndc\.z - receiverBias/);
  assert.match(directionalShadowPcfWgsl, /return visibility \/ 9\.0/);
});

function mockDevice(scopeError?: GPUError) {
  const stack: GPUErrorFilter[] = [];
  const popped: GPUErrorFilter[] = [];
  const destroyed: string[] = [];
  const depth: GPUTexture = {
    createView: () => ({} as GPUTextureView),
    destroy: () => { destroyed.push('texture'); },
  } as GPUTexture;
  const uniform: GPUBuffer = { destroy: () => { destroyed.push('buffer'); } } as GPUBuffer;
  const device = {
    limits,
    pushErrorScope(filter: GPUErrorFilter) { stack.push(filter); },
    popErrorScope() {
      const filter = stack.pop();
      if (!filter) throw new Error('scope underflow');
      popped.push(filter);
      return Promise.resolve(filter === 'out-of-memory' ? scopeError ?? null : null);
    },
    createShaderModule: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createRenderPipeline: () => ({}),
    createTexture: () => depth,
    createSampler: () => ({}),
    createBuffer: () => uniform,
    createBindGroup: () => ({}),
    queue: { writeBuffer() {} },
  };
  return { device: device as unknown as GPUDevice, stack, popped, destroyed };
}

test('creates and disposes resources with balanced LIFO error scopes', async () => {
  const mock = mockDevice();
  const previous = [globalThis.GPUShaderStage, globalThis.GPUTextureUsage, globalThis.GPUBufferUsage];
  Object.assign(globalThis, {
    GPUShaderStage: { VERTEX: 1 },
    GPUTextureUsage: { RENDER_ATTACHMENT: 1, TEXTURE_BINDING: 2 },
    GPUBufferUsage: { UNIFORM: 1, COPY_DST: 2 },
  });
  try {
    const map = await createDirectionalShadowMap(mock.device, { width: 64, height: 32 });
    assert.deepEqual(mock.popped, ['out-of-memory', 'validation']);
    assert.equal(mock.stack.length, 0);
    const descriptors: GPURenderPassDescriptor[] = [];
    const events: string[] = [];
    const encoder = { beginRenderPass(descriptor: GPURenderPassDescriptor) {
      descriptors.push(descriptor); events.push('begin');
      return { setPipeline() {}, setBindGroup() {}, setVertexBuffer() {}, draw() { events.push('draw'); }, end() { events.push('end'); } };
    } } as unknown as GPUCommandEncoder;
    const positions = { size: 36 } as GPUBuffer;
    const writes = { querySet: {} as GPUQuerySet, beginningOfPassWriteIndex: 4, endOfPassWriteIndex: 5 };
    map.encodeCasters(encoder, positions, 3, new Float32Array(16), writes);
    map.encodeCasters(encoder, positions, 3, new Float32Array(16));
    assert.equal(descriptors[0]!.timestampWrites, writes);
    assert.equal(descriptors[1]!.timestampWrites, undefined);
    assert.deepEqual(events, ['begin', 'draw', 'end', 'begin', 'draw', 'end']);
    map.destroy();
    map.destroy();
    assert.deepEqual(mock.destroyed.sort(), ['buffer', 'texture']);
    assert.throws(() => map.encodeCasters({} as GPUCommandEncoder, {} as GPUBuffer, 0, new Float32Array(16)), /destroyed/);
  } finally {
    [globalThis.GPUShaderStage, globalThis.GPUTextureUsage, globalThis.GPUBufferUsage] = previous;
  }
});

test('cleans partial allocations and preserves deferred out-of-memory cause', async () => {
  const oom = { message: 'mock oom' } as GPUOutOfMemoryError;
  const mock = mockDevice(oom);
  const previous = [globalThis.GPUShaderStage, globalThis.GPUTextureUsage, globalThis.GPUBufferUsage];
  Object.assign(globalThis, {
    GPUShaderStage: { VERTEX: 1 },
    GPUTextureUsage: { RENDER_ATTACHMENT: 1, TEXTURE_BINDING: 2 },
    GPUBufferUsage: { UNIFORM: 1, COPY_DST: 2 },
  });
  try {
    await assert.rejects(
      createDirectionalShadowMap(mock.device, { width: 64, height: 32 }),
      (error: unknown) => {
        assert.ok(error instanceof Error);
        assert.equal(error.cause, oom);
        return true;
      },
    );
    assert.deepEqual(mock.popped, ['out-of-memory', 'validation']);
    assert.equal(mock.stack.length, 0);
    assert.deepEqual(mock.destroyed.sort(), ['buffer', 'texture']);
  } finally {
    [globalThis.GPUShaderStage, globalThis.GPUTextureUsage, globalThis.GPUBufferUsage] = previous;
  }
});
