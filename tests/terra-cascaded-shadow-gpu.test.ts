import assert from 'node:assert/strict';
import test from 'node:test';
import {
  cascadedDirectionalShadowWgsl,
  createCascadedDirectionalShadowMaps,
  estimateCascadedShadowGpuBytes,
  TERRA_CSM_GPU_MAX_DEPTH_BYTES,
  validateCascadedShadowGpuOptions,
} from '../src/terra/lighting/shadows/cascaded-shadow-gpu.ts';

const limits = {
  maxTextureDimension2D: 8192,
  maxUniformBufferBindingSize: 65536,
  maxSampledTexturesPerShaderStage: 16,
  maxSamplersPerShaderStage: 16,
  maxBindingsPerBindGroup: 1000,
};
const previousGlobals = () => [globalThis.GPUShaderStage, globalThis.GPUTextureUsage, globalThis.GPUBufferUsage];
function installGlobals(): void {
  Object.assign(globalThis, {
    GPUShaderStage: { VERTEX: 1, FRAGMENT: 2 },
    GPUTextureUsage: { RENDER_ATTACHMENT: 1, TEXTURE_BINDING: 2 },
    GPUBufferUsage: { UNIFORM: 1, COPY_DST: 2, VERTEX: 4 },
  });
}
function restoreGlobals(previous: unknown[]): void {
  [globalThis.GPUShaderStage, globalThis.GPUTextureUsage, globalThis.GPUBufferUsage] = previous as never[];
}

function mockGpu(options: {
  error?: GPUError;
  failCreateBufferAt?: number;
  deferredPops?: boolean;
} = {}) {
  const scopes: GPUErrorFilter[] = [];
  const pops: GPUErrorFilter[] = [];
  const textures: Array<{ descriptor: GPUTextureDescriptor; destroyed: boolean }> = [];
  const buffers: Array<{ descriptor: GPUBufferDescriptor; destroyed: boolean }> = [];
  const groups: GPUBindGroupDescriptor[] = [];
  const bindGroupObjects: GPUBindGroup[] = [];
  const layouts: GPUBindGroupLayout[] = [];
  const passEncoders: GPURenderPassEncoder[] = [];
  const passOperations: string[][] = [];
  const writes: Float32Array[] = [];
  const events: string[] = [];
  const passes: GPURenderPassDescriptor[] = [];
  const draws: number[] = [];
  let createBufferCount = 0;
  const popResolvers: Array<(error: GPUError | null) => void> = [];
  let resolveLost!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>(resolve => { resolveLost = resolve; });
  const textureObjects: GPUTexture[] = [];
  const bufferObjects: GPUBuffer[] = [];
  const device = {
    limits,
    lost,
    createCommandEncoder() {
      return {
        beginRenderPass(descriptor: GPURenderPassDescriptor) {
          passes.push(descriptor);
          const operations: string[] = [];
          const pass = {
            setPipeline() { operations.push('pipeline'); },
            setBindGroup(index: number) { operations.push('group:' + index); },
            setVertexBuffer() { operations.push('vertex'); },
            draw(count: number) { draws.push(count); operations.push('draw:' + count); },
            end() { operations.push('end'); },
          } as unknown as GPURenderPassEncoder;
          passEncoders.push(pass);
          passOperations.push(operations);
          return pass;
        },
        finish() { events.push('finish'); return {} as GPUCommandBuffer; },
      } as unknown as GPUCommandEncoder;
    },
    pushErrorScope(filter: GPUErrorFilter) { scopes.push(filter); },
    popErrorScope() {
      const filter = scopes.pop();
      if (!filter) throw new Error('scope underflow');
      pops.push(filter);
      if (options.deferredPops) return new Promise<GPUError | null>(resolve => { popResolvers.push(resolve); });
      return Promise.resolve(filter === 'out-of-memory' ? options.error ?? null : null);
    },
    createShaderModule: () => ({}),
    createBindGroupLayout: () => {
      const layout = {} as GPUBindGroupLayout;
      layouts.push(layout);
      return layout;
    },
    createPipelineLayout: () => ({}),
    createRenderPipeline: () => ({}),
    createSampler: () => ({}),
    createTexture(descriptor: GPUTextureDescriptor) {
      const record = { descriptor, destroyed: false };
      textures.push(record);
      const texture = {
        createView: () => ({} as GPUTextureView),
        destroy: () => { record.destroyed = true; },
      } as GPUTexture;
      textureObjects.push(texture);
      return texture;
    },
    createBuffer(descriptor: GPUBufferDescriptor) {
      createBufferCount += 1;
      if (options.failCreateBufferAt === createBufferCount) throw new Error('sync buffer allocation failure');
      const record = { descriptor, destroyed: false };
      buffers.push(record);
      const buffer = { size: descriptor.size, destroy: () => { record.destroyed = true; } } as GPUBuffer;
      bufferObjects.push(buffer);
      return buffer;
    },
    createBindGroup(descriptor: GPUBindGroupDescriptor) {
      groups.push(descriptor);
      const group = {} as GPUBindGroup;
      bindGroupObjects.push(group);
      return group;
    },
    queue: {
      writeBuffer(_buffer: GPUBuffer, _offset: number, data: Float32Array) {
        events.push('write');
        writes.push(new Float32Array(data));
      },
      submit() { events.push('submit'); },
    },
  };
  const makeEncoder = (): GPUCommandEncoder => ({
    beginRenderPass(descriptor: GPURenderPassDescriptor) {
      passes.push(descriptor);
      return {
        setPipeline() {},
        setBindGroup() {},
        setVertexBuffer() {},
        draw(count: number) { draws.push(count); },
        end() {},
      } as unknown as GPURenderPassEncoder;
    },
  } as unknown as GPUCommandEncoder);
  return {
    device: device as unknown as GPUDevice, scopes, pops, textures, buffers, groups, bindGroupObjects, layouts,
    passEncoders, passOperations, writes, events, passes, draws,
    makeEncoder,
    resolvePop: (error: GPUError | null = null) => {
      const resolve = popResolvers.shift();
      if (!resolve) throw new Error('no pending pop resolver');
      resolve(error);
    },
    lose: () => resolveLost({ message: 'mock device lost', reason: 'unknown' } as GPUDeviceLostInfo),
    textureObjects, bufferObjects,
  };
}

test('estimates logical depth storage and validates fixed/device limits before allocation', () => {
  assert.deepEqual(estimateCascadedShadowGpuBytes({ width: 32, height: 16, cascadeCount: 3 }), {
    depthBytes: 6144, uniformBytes: 192,
  });
  const options = { width: 128, height: 64, cascadeCount: 4 };
  assert.equal(validateCascadedShadowGpuOptions(options, limits).depthBytes, 131072);
  assert.throws(() => validateCascadedShadowGpuOptions({ width: 1, height: 16, cascadeCount: 1 }, limits), />= 2/);
  assert.throws(() => validateCascadedShadowGpuOptions({ width: 8193, height: 16, cascadeCount: 1 }, limits), /texture limit/);
  assert.throws(() => validateCascadedShadowGpuOptions({ width: 16, height: 16, cascadeCount: 5 }, limits), /cascadeCount/);
  assert.throws(() => validateCascadedShadowGpuOptions({ width: 16, height: 16, cascadeCount: 2 },
    { ...limits, maxSampledTexturesPerShaderStage: 1 }), /limits do not support/);
  assert.throws(() => validateCascadedShadowGpuOptions({ width: 16, height: 16, cascadeCount: 2 },
    { ...limits, maxBindingsPerBindGroup: 2 }), /limits do not support/);
  assert.equal(validateCascadedShadowGpuOptions({
    width: 4096, height: 4096, cascadeCount: 2,
  }, limits).depthBytes, TERRA_CSM_GPU_MAX_DEPTH_BYTES);
  assert.throws(() => validateCascadedShadowGpuOptions({
    width: 4096, height: 4096, cascadeCount: 3,
  }, limits), /128 MiB/);
  assert.throws(() => validateCascadedShadowGpuOptions({
    width: 16, height: 16, cascadeCount: 1, maxDepthBytes: 512,
  }, limits), /128 MiB/);
});

test('WGSL exposes distinct depth bindings and selects by increasing camera-depth boundaries', () => {
  const wgsl = cascadedDirectionalShadowWgsl(3);
  assert.match(wgsl, /binding\(0\).*terraCascadeDepth0/);
  assert.match(wgsl, /binding\(1\).*terraCascadeDepth1/);
  assert.match(wgsl, /binding\(2\).*terraCascadeDepth2/);
  assert.match(wgsl, /binding\(3\).*terraCascadeCompare/);
  assert.match(wgsl, /viewDepth <= splitFarDepths\[0\]/);
  assert.match(wgsl, /viewDepth <= splitFarDepths\[1\]/);
  assert.match(wgsl, /return terraCascadeVisibility2/);
  assert.match(wgsl, /visibility \/ 9\.0/);
  assert.throws(() => cascadedDirectionalShadowWgsl(5), /cascadeCount/);
});

test('allocates all maps under nested scopes and encodes one independently parameterized pass per cascade', async () => {
  const gpu = mockGpu();
  const previous = previousGlobals();
  installGlobals();
  try {
    const maps = await createCascadedDirectionalShadowMaps(gpu.device, { width: 64, height: 32, cascadeCount: 2 });
    assert.deepEqual(gpu.pops, ['out-of-memory', 'validation']);
    assert.equal(gpu.scopes.length, 0);
    assert.equal(gpu.textures.length, 2);
    assert.equal(gpu.buffers.length, 2);
    assert.equal(gpu.groups.length, 3);
    assert.equal(gpu.groups[2]!.entries.length, 3);
    const identity = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
    const moved = new Float32Array(identity); moved[14] = 0.25;
    const vertices = { size: 36, usage: GPUBufferUsage.VERTEX } as GPUBuffer;
    maps.renderCastersAndSubmit([
      { positions: vertices, vertexCount: 3 },
      { positions: vertices, vertexCount: 0 },
    ], [identity, moved]);
    assert.deepEqual(gpu.writes, [identity, moved]);
    assert.deepEqual(gpu.events, ['write', 'write', 'finish', 'submit']);
    assert.deepEqual(gpu.draws, [3, 0]);
    assert.equal(gpu.passes.length, 2);
    for (const pass of gpu.passes) {
      assert.deepEqual(pass.colorAttachments, []);
      assert.equal(pass.depthStencilAttachment?.depthLoadOp, 'clear');
      assert.equal(pass.depthStencilAttachment?.depthClearValue, 1);
    }
    const movedAgain = new Float32Array(moved); movedAgain[13] = 0.5;
    maps.renderCastersAndSubmit([
      { positions: vertices, vertexCount: 3 },
      { positions: vertices, vertexCount: 0 },
    ], [movedAgain, identity]);
    assert.deepEqual(gpu.events.slice(4), ['write', 'write', 'finish', 'submit']);
    maps.destroy();
    maps.destroy();
    assert.ok(gpu.textures.every(item => item.destroyed));
    assert.ok(gpu.buffers.every(item => item.destroyed));
    assert.throws(() => maps.renderCastersAndSubmit([], []), /destroyed/);
  } finally { restoreGlobals(previous); }
});

test('extra caster callback receives the existing matrix group inside each baseline depth pass', async () => {
  const gpu = mockGpu();
  const previous = previousGlobals();
  installGlobals();
  try {
    const maps = await createCascadedDirectionalShadowMaps(gpu.device, { width: 32, height: 16, cascadeCount: 2 });
    assert.equal(maps.casterMatrixBindGroupLayout, gpu.layouts[0]);
    const identity = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
    const vertices = { size: 36, usage: GPUBufferUsage.VERTEX } as GPUBuffer;
    const callbackCalls: Array<{ pass: GPURenderPassEncoder; matrixGroup: GPUBindGroup; cascade: number }> = [];

    maps.renderCastersAndSubmit(
      [{ positions: vertices, vertexCount: 3 }, { positions: vertices, vertexCount: 0 }],
      [identity, identity],
      (pass, matrixGroup, cascade) => {
        callbackCalls.push({ pass, matrixGroup, cascade });
        pass.draw(6);
      },
    );

    assert.deepEqual(callbackCalls, [
      { pass: gpu.passEncoders[0], matrixGroup: gpu.bindGroupObjects[0], cascade: 0 },
      { pass: gpu.passEncoders[1], matrixGroup: gpu.bindGroupObjects[1], cascade: 1 },
    ]);
    assert.deepEqual(gpu.draws, [3, 6, 0, 6]);
    assert.deepEqual(gpu.passOperations[0], [
      'pipeline', 'group:0', 'vertex', 'draw:3', 'draw:6', 'end',
    ]);
    assert.deepEqual(gpu.passOperations[1], [
      'pipeline', 'group:0', 'vertex', 'draw:0', 'draw:6', 'end',
    ]);
    assert.deepEqual(gpu.events, ['write', 'write', 'finish', 'submit']);
    maps.destroy();
  } finally { restoreGlobals(previous); }
});

test('extra caster callback exception closes the pass and prevents command submission', async () => {
  const gpu = mockGpu();
  const previous = previousGlobals();
  installGlobals();
  try {
    const maps = await createCascadedDirectionalShadowMaps(gpu.device, { width: 16, height: 16, cascadeCount: 2 });
    const identity = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
    const vertices = { size: 36, usage: GPUBufferUsage.VERTEX } as GPUBuffer;
    assert.throws(() => maps.renderCastersAndSubmit(
      [{ positions: vertices, vertexCount: 3 }, { positions: vertices, vertexCount: 0 }],
      [identity, identity],
      () => { throw new Error('MASK callback rejected unsupported input'); },
    ), /MASK callback rejected unsupported input/);
    assert.deepEqual(gpu.passOperations[0], ['pipeline', 'group:0', 'vertex', 'draw:3', 'end']);
    assert.deepEqual(gpu.events, ['write']);
    assert.equal(gpu.passEncoders.length, 1);
    maps.destroy();
  } finally { restoreGlobals(previous); }
});

test('validates all per-cascade inputs before writing matrices or encoding any pass', async () => {
  const gpu = mockGpu();
  const previous = previousGlobals();
  installGlobals();
  try {
    const maps = await createCascadedDirectionalShadowMaps(gpu.device, { width: 8, height: 8, cascadeCount: 2 });
    const identity = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
    const vertices = { size: 36, usage: GPUBufferUsage.VERTEX } as GPUBuffer;
    const nonVertexBuffer = { size: 36, usage: GPUBufferUsage.COPY_DST } as GPUBuffer;
    assert.throws(() => maps.renderCastersAndSubmit([
      { positions: nonVertexBuffer, vertexCount: 3 }, { positions: vertices, vertexCount: 0 },
    ], [identity, identity]), /VERTEX usage/);
    assert.equal(gpu.writes.length, 0);
    assert.equal(gpu.passes.length, 0);
    assert.throws(() => maps.renderCastersAndSubmit([
      { positions: vertices, vertexCount: 3 }, { positions: vertices, vertexCount: 1 },
    ], [identity, identity]), /triangle-list/);
    assert.equal(gpu.writes.length, 0);
    assert.equal(gpu.passes.length, 0);
    maps.destroy();
  } finally { restoreGlobals(previous); }
});

test('cleans partial allocations when a synchronous allocation throws', async () => {
  const gpu = mockGpu({ failCreateBufferAt: 2 });
  const previous = previousGlobals();
  installGlobals();
  try {
    await assert.rejects(createCascadedDirectionalShadowMaps(gpu.device, {
      width: 8, height: 8, cascadeCount: 2,
    }), /sync buffer allocation failure/);
    assert.deepEqual(gpu.pops, ['out-of-memory', 'validation']);
    assert.equal(gpu.scopes.length, 0);
    assert.equal(gpu.textures.length, 2);
    assert.equal(gpu.buffers.length, 1);
    assert.ok(gpu.textures.every(item => item.destroyed));
    assert.ok(gpu.buffers.every(item => item.destroyed));
  } finally { restoreGlobals(previous); }
});

test('cleans every candidate texture/buffer on deferred OOM scope error and preserves cause', async () => {
  const oom = { message: 'simulated CSM OOM' } as GPUOutOfMemoryError;
  const gpu = mockGpu({ error: oom });
  const previous = previousGlobals();
  installGlobals();
  try {
    await assert.rejects(createCascadedDirectionalShadowMaps(gpu.device, {
      width: 8, height: 8, cascadeCount: 3,
    }), (error: unknown) => {
      assert.ok(error instanceof Error);
      assert.equal(error.cause, oom);
      return true;
    });
    assert.deepEqual(gpu.pops, ['out-of-memory', 'validation']);
    assert.ok(gpu.textures.every(item => item.destroyed));
    assert.ok(gpu.buffers.every(item => item.destroyed));
  } finally { restoreGlobals(previous); }
});

test('device loss during deferred setup disposes candidate resources before rejecting', async () => {
  const gpu = mockGpu({ deferredPops: true });
  const previous = previousGlobals();
  installGlobals();
  try {
    const creating = createCascadedDirectionalShadowMaps(gpu.device, { width: 8, height: 8, cascadeCount: 2 });
    await Promise.resolve();
    gpu.lose();
    await Promise.resolve();
    gpu.resolvePop();
    gpu.resolvePop();
    await assert.rejects(creating, /device was lost/);
    assert.ok(gpu.textures.every(item => item.destroyed));
    assert.ok(gpu.buffers.every(item => item.destroyed));
  } finally { restoreGlobals(previous); }
});
