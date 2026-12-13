import assert from 'node:assert/strict';
import test from 'node:test';
import {
  assertTerraTextureBloomQualityReplacementBudget,
  createTerraTextureBloomQuality,
  estimateTerraTextureBloomQualityReplacementPeakBytes,
  planTerraTextureBloomQuality,
  type TerraTextureBloomQualityResources,
} from '../src/terra/postprocess/bloom-texture-quality.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}

function makeDevice() {
  const textures: { destroyCount: number; width: number; height: number; format: string; usage: number; createView(): object; destroy(): void }[] = [];
  const buffers: { destroyCount: number; destroy(): void }[] = [];
  let failBindGroup = false;
  let fence: Promise<void> = Promise.resolve();
  let scopeError: { message: string } | null = null;
  let scopeErrorPop = -1;
  let popCount = 0;
  const device = {
    limits: { maxTextureDimension2D: 4096 },
    queue: {
      writeBuffer() {},
      onSubmittedWorkDone() { return fence; },
    },
    pushErrorScope() {},
    popErrorScope() { popCount++; return Promise.resolve(popCount === scopeErrorPop ? scopeError : null); },
    createShaderModule() { return { async getCompilationInfo() { return { messages: [] }; } }; },
    createBuffer() {
      const item = { destroyCount: 0, destroy() { item.destroyCount++; } };
      buffers.push(item);
      return item;
    },
    createBindGroupLayout() { return {}; },
    createPipelineLayout() { return {}; },
    createRenderPipeline() { return {}; },
    createTexture(descriptor: { size: [number, number]; format: string; usage: number }) {
      const item = {
        destroyCount: 0,
        width: descriptor.size[0], height: descriptor.size[1],
        format: descriptor.format, usage: descriptor.usage,
        createView() { return {}; },
        destroy() { item.destroyCount++; },
      };
      textures.push(item);
      return item;
    },
    createBindGroup() {
      if (failBindGroup) { failBindGroup = false; throw new Error('injected bind group failure'); }
      return {};
    },
    setFailBindGroup() { failBindGroup = true; },
    setFence(value: Promise<void>) { fence = value; },
    setScopeError(value: { message: string } | null, atPop = 1) { scopeError = value; scopeErrorPop = atPop; popCount = 0; },
    textures,
    buffers,
  };
  return { device: device as any, textures, buffers, setFailBindGroup: device.setFailBindGroup, setFence: device.setFence, setScopeError: device.setScopeError };
}

function sourceTexture(device: any, width: number, height: number) {
  return device.createTexture({ size: [width, height], format: 'rgba16float', usage: 0x04 | 0x02 });
}

async function create(device: any, width = 16, height = 8, quality: 'low' | 'medium' | 'high' = 'low') {
  const source = sourceTexture(device, width, height);
  try {
    return await createTerraTextureBloomQuality(device, width, height, source, {
      threshold: 1, knee: 0.5, intensity: 0.7,
    }, quality);
  } finally {
    source.destroy();
  }
}

test('replacement budget includes active and candidate texture sets before candidate allocation', async () => {
  const activePlan = planTerraTextureBloomQuality(64, 32, 'medium');
  const candidatePlan = planTerraTextureBloomQuality(128, 64, 'high');
  assert.ok(Object.isFrozen(candidatePlan));
  assert.ok(Object.isFrozen(candidatePlan.levels));
  assert.ok(candidatePlan.levels.every((level) => Object.isFrozen(level)));
  assert.throws(() => estimateTerraTextureBloomQualityReplacementPeakBytes(
    activePlan, { ...candidatePlan, initialPeakBytes: 0 },
  ), /come directly from planTerraTextureBloomQuality/);
  const needed = activePlan.intermediateTextureBytes + 16 + candidatePlan.initialPeakBytes;
  assert.equal(assertTerraTextureBloomQualityReplacementBudget(activePlan, candidatePlan, needed), needed);
  assert.throws(() => assertTerraTextureBloomQualityReplacementBudget(activePlan, candidatePlan, needed - 1), /active\+candidate bytes/);

  const mock = makeDevice();
  assert.throws(() => assertTerraTextureBloomQualityReplacementBudget(activePlan, candidatePlan, needed - 1), /active\+candidate bytes/);
  assert.equal(mock.textures.length, 0, 'preflight is pure and precedes allocations');
});

test('failed candidate setup rolls back only candidate resources and leaves active set usable', async () => {
  const mock = makeDevice();
  const active = await create(mock.device);
  const activeTextures = mock.textures.slice(1);
  const activeBuffers = [...mock.buffers];
  const candidateStart = mock.textures.length;
  mock.setFailBindGroup();
  await assert.rejects(create(mock.device, 24, 12, 'medium'), /injected bind group failure/);
  assert.ok(activeTextures.every((texture) => texture.destroyCount === 0), 'active textures remain owned');
  assert.ok(activeBuffers.every((buffer) => buffer.destroyCount === 0), 'active parameter buffer remains owned');
  const candidateTextures = mock.textures.slice(candidateStart + 1);
  assert.ok(candidateTextures.length > 0);
  assert.ok(candidateTextures.every((texture) => texture.destroyCount === 1), 'partial candidate textures are destroyed once');
  assert.equal(active.isDisposed, false, 'active resources remain usable after candidate rollback');
  active.dispose();
  assert.ok(activeTextures.every((texture) => texture.destroyCount === 1));
});

test('disposeAfterSubmittedWork blocks new frames and retains targets through deferred queue fence', async () => {
  const mock = makeDevice();
  const resources = await create(mock.device);
  const owned = [...mock.textures.slice(1)]; // first texture is caller-owned source
  const parameter = mock.buffers[0]!;
  const fence = deferred<void>();
  mock.setFence(fence.promise);
  const disposal = resources.disposeAfterSubmittedWork();
  assert.equal(resources.isDisposed, true);
  assert.ok(owned.every((texture) => texture.destroyCount === 0));
  assert.equal(parameter.destroyCount, 0);
  assert.throws(() => resources.encode({} as GPUCommandEncoder), /disposed/);
  fence.resolve();
  await disposal;
  assert.ok(owned.every((texture) => texture.destroyCount === 1));
  assert.equal(parameter.destroyCount, 1);
  await resources.disposeAfterSubmittedWork();
  resources.dispose();
  assert.ok(owned.every((texture) => texture.destroyCount === 1), 'idempotent cleanup');
});

test('queue fence rejection during device-loss teardown still releases every resource', async () => {
  const mock = makeDevice();
  const resources = await create(mock.device);
  const owned = [...mock.textures.slice(1)];
  const fence = deferred<void>();
  mock.setFence(fence.promise);
  const disposal = resources.disposeAfterSubmittedWork();
  fence.reject(new Error('device lost'));
  await assert.rejects(disposal, /queue fence failed/);
  assert.ok(owned.every((texture) => texture.destroyCount === 1));
  assert.ok(mock.buffers.every((buffer) => buffer.destroyCount === 1));
});

test('deferred GPU scope error rolls back all candidate allocations after simulated loss', async () => {
  const mock = makeDevice();
  mock.setScopeError({ message: 'out of memory after device loss' }, 3);
  await assert.rejects(create(mock.device, 16, 8, 'low'), /out of memory after device loss/);
  assert.ok(mock.textures.every((texture) => texture.destroyCount === 1));
  assert.ok(mock.buffers.every((buffer) => buffer.destroyCount === 1));
});

test('successful replacement keeps active set through fence then releases it once', async () => {
  const mock = makeDevice();
  const active = await create(mock.device);
  const activeTextures = [...mock.textures.slice(1)];
  const candidateStart = mock.textures.length;
  const candidate = await create(mock.device, 24, 12, 'medium');
  const candidateTextures = mock.textures.slice(candidateStart + 1);
  const fence = deferred<void>();
  mock.setFence(fence.promise);
  const oldRelease = active.disposeAfterSubmittedWork();
  assert.ok(activeTextures.every((texture) => texture.destroyCount === 0));
  assert.ok(candidateTextures.every((texture) => texture.destroyCount === 0));
  fence.resolve();
  await oldRelease;
  assert.ok(activeTextures.every((texture) => texture.destroyCount === 1));
  assert.ok(candidateTextures.every((texture) => texture.destroyCount === 0));
  candidate.dispose();
  assert.ok(candidateTextures.every((texture) => texture.destroyCount === 1));
});
