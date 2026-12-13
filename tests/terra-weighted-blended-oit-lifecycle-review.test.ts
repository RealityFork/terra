import assert from 'node:assert/strict';
import test from 'node:test';
import {
  compositeTerraWeightedOit,
  createTerraWeightedBlendedOit,
  estimateTerraWeightedOit,
  validateTerraWeightedOitConfig,
} from '../src/terra/materials/weighted-blended-oit.ts';

type ScopeFilter = 'validation' | 'out-of-memory';
interface MockTexture {
  destroyCalls: number;
  createView(): object;
  destroy(): void;
}
interface MockDeviceOptions {
  readonly secondTextureError?: GPUError;
  readonly secondTextureErrorFilter?: ScopeFilter;
  readonly throwOnSecondTexture?: Error;
  readonly throwOnSecondScopePush?: Error;
  readonly deferPops?: boolean;
}
function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => { resolve = done; });
  return { promise, resolve };
}
function installGpuConstants(): () => void {
  const target = globalThis as typeof globalThis & {
    GPUTextureUsage?: typeof GPUTextureUsage;
    GPUShaderStage?: typeof GPUShaderStage;
    GPUColorWrite?: typeof GPUColorWrite;
  };
  const previous = {
    textureUsage: target.GPUTextureUsage,
    shaderStage: target.GPUShaderStage,
    colorWrite: target.GPUColorWrite,
  };
  Object.defineProperty(target, 'GPUTextureUsage', { configurable: true, value: { RENDER_ATTACHMENT: 1, TEXTURE_BINDING: 2 } });
  Object.defineProperty(target, 'GPUShaderStage', { configurable: true, value: { FRAGMENT: 2 } });
  Object.defineProperty(target, 'GPUColorWrite', { configurable: true, value: { ALL: 15 } });
  return () => {
    if (previous.textureUsage === undefined) delete target.GPUTextureUsage;
    else Object.defineProperty(target, 'GPUTextureUsage', { configurable: true, value: previous.textureUsage });
    if (previous.shaderStage === undefined) delete target.GPUShaderStage;
    else Object.defineProperty(target, 'GPUShaderStage', { configurable: true, value: previous.shaderStage });
    if (previous.colorWrite === undefined) delete target.GPUColorWrite;
    else Object.defineProperty(target, 'GPUColorWrite', { configurable: true, value: previous.colorWrite });
  };
}
function makeDevice(options: MockDeviceOptions = {}) {
  const scopes: Array<{ filter: ScopeFilter; error?: GPUError }> = [];
  const popOrder: ScopeFilter[] = [];
  const textures: MockTexture[] = [];
  let scopePushes = 0;
  let textureCreates = 0;
  const popBarriers: Array<ReturnType<typeof deferred<GPUError | null>>> = [];
  const lost = deferred<GPUDeviceLostInfo>();
  const device = {
    limits: {
      maxTextureDimension2D: 8192,
      maxColorAttachments: 8,
      maxColorAttachmentBytesPerSample: 32,
      maxSampledTexturesPerShaderStage: 16,
      maxBindingsPerBindGroup: 8,
    },
    lost: lost.promise,
    pushErrorScope(filter: ScopeFilter) {
      scopePushes += 1;
      if (scopePushes === 2 && options.throwOnSecondScopePush) throw options.throwOnSecondScopePush;
      scopes.push({ filter });
    },
    popErrorScope() {
      const scope = scopes.pop();
      assert.ok(scope, 'factory popped a scope it had not pushed');
      popOrder.push(scope.filter);
      if (options.deferPops) {
        const barrier = deferred<GPUError | null>();
        popBarriers.push(barrier);
        return barrier.promise;
      }
      return Promise.resolve(scope.error ?? null);
    },
    createTexture() {
      textureCreates += 1;
      if (textureCreates === 2 && options.throwOnSecondTexture) throw options.throwOnSecondTexture;
      const texture: MockTexture = {
        destroyCalls: 0,
        createView: () => ({}),
        destroy() { this.destroyCalls += 1; },
      };
      textures.push(texture);
      if (textureCreates === 2 && options.secondTextureError) {
        const scope = scopes.find((entry) => entry.filter === (options.secondTextureErrorFilter ?? 'out-of-memory'));
        if (scope) scope.error = options.secondTextureError;
      }
      return texture;
    },
    createShaderModule: () => ({}),
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createRenderPipeline: () => ({}),
  };
  return { device, scopes, popOrder, textures, popBarriers, lost };
}
const config = { width: 64, height: 32, outputFormat: 'rgba8unorm' as GPUTextureFormat };

test('aggregate attachment cap rejects oversized defaults before texture allocation and permits an explicit budget', () => {
  const base = {
    maxTextureDimension2D: 8192,
    maxColorAttachments: 8,
    maxColorAttachmentBytesPerSample: 32,
    maxSampledTexturesPerShaderStage: 16,
    maxBindingsPerBindGroup: 8,
  };
  const belowDefault = { width: 2896, height: 2896, outputFormat: 'rgba8unorm' as GPUTextureFormat };
  const aboveDefault = { width: 2897, height: 2897, outputFormat: 'rgba8unorm' as GPUTextureFormat };
  assert.ok(estimateTerraWeightedOit(belowDefault).targetBytes <= 128 * 1024 * 1024);
  assert.ok(estimateTerraWeightedOit(aboveDefault).targetBytes > 128 * 1024 * 1024);
  assert.doesNotThrow(() => validateTerraWeightedOitConfig(belowDefault, base));
  assert.throws(() => validateTerraWeightedOitConfig(aboveDefault, base), /target.*byte|byte.*cap/i);
  assert.doesNotThrow(() => validateTerraWeightedOitConfig(
    { ...aboveDefault, maxTargetBytes: 160 * 1024 * 1024 },
    base,
  ));
});

test('deferred OOM rejects setup after both scopes drain and rolls back every texture', async () => {
  const restore = installGpuConstants();
  try {
    const oom = { message: 'injected OOM' } as GPUOutOfMemoryError;
    const mock = makeDevice({ secondTextureError: oom });
    await assert.rejects(
      () => Promise.resolve(createTerraWeightedBlendedOit(mock.device as unknown as GPUDevice, config)),
      /out.of.memory|injected OOM/i,
    );
    assert.deepEqual(mock.popOrder, ['validation', 'out-of-memory']);
    assert.equal(mock.scopes.length, 0);
    assert.equal(mock.textures.length, 2);
    assert.deepEqual(mock.textures.map((texture) => texture.destroyCalls), [1, 1]);
  } finally {
    restore();
  }
});

test('deferred validation error also rejects setup and destroys partial textures', async () => {
  const restore = installGpuConstants();
  try {
    const validation = { message: 'injected validation failure' } as GPUValidationError;
    const mock = makeDevice({
      secondTextureError: validation,
      secondTextureErrorFilter: 'validation',
    });
    await assert.rejects(
      () => Promise.resolve(createTerraWeightedBlendedOit(mock.device as unknown as GPUDevice, config)),
      /validation|injected validation failure/i,
    );
    assert.deepEqual(mock.popOrder, ['validation', 'out-of-memory']);
    assert.equal(mock.scopes.length, 0);
    assert.deepEqual(mock.textures.map((texture) => texture.destroyCalls), [1, 1]);
  } finally {
    restore();
  }
});

test('CPU resolve rejects a non-opaque background alpha', () => {
  assert.throws(
    () => compositeTerraWeightedOit([0.2, 0.4, 0.6, 0.5], [
      { color: [1, 0, 0], alpha: 0.5, depth: 0.5 },
    ]),
    /opaque.*alpha|alpha.*opaque/i,
  );
});

test('synchronous allocation failure still drains pushed scopes and preserves the primary cause', async () => {
  const restore = installGpuConstants();
  try {
    const primary = new Error('second texture allocation threw');
    const mock = makeDevice({ throwOnSecondTexture: primary });
    await assert.rejects(
      () => Promise.resolve(createTerraWeightedBlendedOit(mock.device as unknown as GPUDevice, config)),
      (error: unknown) => error === primary,
    );
    assert.deepEqual(mock.popOrder, ['validation', 'out-of-memory']);
    assert.equal(mock.scopes.length, 0);
    assert.equal(mock.textures.length, 1);
    assert.equal(mock.textures[0]!.destroyCalls, 1);
  } finally {
    restore();
  }
});

test('device loss during deferred scope completion prevents publishing and destroys candidate textures', async () => {
  const restore = installGpuConstants();
  try {
    const mock = makeDevice({ deferPops: true });
    const setup = Promise.resolve(createTerraWeightedBlendedOit(mock.device as unknown as GPUDevice, config));
    await Promise.resolve();
    assert.equal(mock.popBarriers.length, 2, 'both scope pops should have started before awaiting either');
    mock.lost.resolve({ reason: 'destroyed', message: 'injected device loss' } as GPUDeviceLostInfo);
    for (const barrier of mock.popBarriers) barrier.resolve(null);
    await assert.rejects(() => setup, /device.*lost/i);
    assert.equal(mock.textures.length, 2);
    assert.deepEqual(mock.textures.map((texture) => texture.destroyCalls), [1, 1]);
  } finally {
    restore();
  }
});
