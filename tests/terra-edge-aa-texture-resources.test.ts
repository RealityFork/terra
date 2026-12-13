import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createEdgeAaTextureResourceController,
  estimateEdgeAaTextureCandidateBytes,
  estimateEdgeAaTextureResizePeakBytes,
  type EdgeAaTextureCandidateAllocator,
  type EdgeAaTextureResourceCandidate,
} from '../src/terra/postprocess/edge-aa-texture-resources.ts';

const limits = {
  maxTextureDimension2D: 8192,
  maxUniformBufferBindingSize: 65536,
  maxSampledTexturesPerShaderStage: 16,
  maxColorAttachments: 8,
};
function deviceWithLoss() {
  let lose!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => { lose = resolve; });
  const device = { limits, lost } as unknown as GPUDevice;
  return { device, lose };
}
function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}
function candidate(width: number, height: number, _options: { strength?: number } = {}, disposeThrows = false): EdgeAaTextureResourceCandidate & { textureDestroyed: () => number; disposed: () => number; applied: () => number[] } {
  let textureDestroyCount = 0, disposeCount = 0;
  const applied: number[] = [];
  const texture = { destroy() { textureDestroyCount += 1; } } as unknown as GPUTexture;
  const pass = {
    width, height, disposed: false, colorSpace: 'srgb', outputFormat: 'rgba8unorm',
    updateOptions(value: { strength?: number }) {
      applied.push(value.strength ?? 0.25);
      if (value.strength === 0.49) throw new Error('candidate parameter update failed');
    },
    encode() {},
    dispose() { disposeCount += 1; if (disposeThrows) throw new Error('pass dispose failed'); },
  } as unknown as EdgeAaTextureResourceCandidate['pass'];
  return {
    width, height, texture, view: {} as GPUTextureView, pass,
    footprintBytes: estimateEdgeAaTextureCandidateBytes(width, height),
    textureDestroyed: () => textureDestroyCount,
    disposed: () => disposeCount,
    applied: () => applied,
  };
}
function config(width = 4, height = 4) {
  return { width, height, colorSpace: 'srgb' as const, sourceFormat: 'rgba8unorm' as const, outputFormat: 'rgba8unorm' as const };
}
function manager(allocator: EdgeAaTextureCandidateAllocator, width = 4, height = 4) {
  const { device, lose } = deviceWithLoss();
  return { resources: createEdgeAaTextureResourceController(device, config(width, height), allocator), lose };
}

function textureCreationDevice(mode: 'view-throws' | 'deferred-oom') {
  Object.defineProperty(globalThis, 'GPUTextureUsage', {
    configurable: true,
    value: { RENDER_ATTACHMENT: 1, TEXTURE_BINDING: 2 },
  });
  const scopes: Array<{ filter: GPUErrorFilter; error: GPUError | null }> = [];
  let destroyCalls = 0;
  const oom = new Error('deferred texture allocation OOM') as GPUError;
  const device = {
    limits,
    lost: new Promise<GPUDeviceLostInfo>(() => {}),
    pushErrorScope(filter: GPUErrorFilter) { scopes.push({ filter, error: null }); },
    popErrorScope() {
      const scope = scopes.pop()!;
      return Promise.resolve(scope.error);
    },
    createTexture() {
      if (mode === 'deferred-oom') {
        for (let i = scopes.length - 1; i >= 0; i -= 1) {
          if (scopes[i]!.filter === 'out-of-memory') { scopes[i]!.error = oom; break; }
        }
      }
      return {
        createView() {
          if (mode === 'view-throws') throw new Error('texture view creation failed');
          return {} as GPUTextureView;
        },
        destroy() { destroyCalls += 1; },
      } as unknown as GPUTexture;
    },
  } as unknown as GPUDevice;
  return { device, oom, destroyCalls: () => destroyCalls, scopeCount: () => scopes.length };
}

function scopeFailureTextureDevice(
  mode: 'push-validation-throws' | 'push-oom-throws' | 'pop-oom-throws' | 'deferred-validation',
) {
  Object.defineProperty(globalThis, 'GPUTextureUsage', {
    configurable: true,
    value: { RENDER_ATTACHMENT: 1, TEXTURE_BINDING: 2 },
  });
  const scopes: Array<{ filter: GPUErrorFilter; error: GPUError | null }> = [];
  const events: string[] = [];
  let destroyCalls = 0;
  const failure = new Error('mock scope operation failure') as GPUError;
  const device = {
    limits,
    lost: new Promise<GPUDeviceLostInfo>(() => {}),
    pushErrorScope(filter: GPUErrorFilter) {
      events.push('push:' + filter);
      if (mode === 'push-validation-throws' && filter === 'validation') throw failure;
      if (mode === 'push-oom-throws' && filter === 'out-of-memory') throw failure;
      scopes.push({ filter, error: null });
    },
    popErrorScope() {
      const scope = scopes.pop()!;
      events.push('pop:' + scope.filter);
      if (mode === 'pop-oom-throws' && scope.filter === 'out-of-memory') throw failure;
      if (mode === 'deferred-validation' && scope.filter === 'validation') {
        return Promise.resolve(failure);
      }
      return Promise.resolve(scope.error);
    },
    createTexture() {
      if (mode === 'deferred-validation') {
        const validation = scopes.find((scope) => scope.filter === 'validation');
        if (validation) validation.error = failure;
      }
      return {
        createView() { return {} as GPUTextureView; },
        destroy() { destroyCalls += 1; },
      } as unknown as GPUTexture;
    },
  } as unknown as GPUDevice;
  return { device, failure, events, destroyCalls: () => destroyCalls, scopeCount: () => scopes.length };
}

test('error-scope setup preserves a synchronous validation push failure without leaving a scope', async () => {
  const mock = scopeFailureTextureDevice('push-validation-throws');
  await assert.rejects(
    createEdgeAaTextureResourceController(mock.device, config()).resize(4, 4),
    (error: unknown) => error instanceof Error && error.cause === mock.failure,
  );
  assert.deepEqual(mock.events, ['push:validation']);
  assert.equal(mock.scopeCount(), 0);
  assert.equal(mock.destroyCalls(), 0);
});

test('failed inner push pops the already-pushed outer scope synchronously', async () => {
  const mock = scopeFailureTextureDevice('push-oom-throws');
  await assert.rejects(
    createEdgeAaTextureResourceController(mock.device, config()).resize(4, 4),
    (error: unknown) => error instanceof Error && error.cause === mock.failure,
  );
  assert.deepEqual(mock.events, ['push:validation', 'push:out-of-memory', 'pop:validation']);
  assert.equal(mock.scopeCount(), 0);
});

test('synchronous inner pop failure still attempts outer pop and destroys the texture', async () => {
  const mock = scopeFailureTextureDevice('pop-oom-throws');
  await assert.rejects(
    createEdgeAaTextureResourceController(mock.device, config()).resize(4, 4),
    (error: unknown) => error instanceof Error && error.cause === mock.failure,
  );
  assert.deepEqual(mock.events, ['push:validation', 'push:out-of-memory', 'pop:out-of-memory', 'pop:validation']);
  assert.equal(mock.scopeCount(), 0);
  assert.equal(mock.destroyCalls(), 1);
});

test('deferred validation scope error rejects setup and destroys the candidate texture', async () => {
  const mock = scopeFailureTextureDevice('deferred-validation');
  await assert.rejects(
    createEdgeAaTextureResourceController(mock.device, config()).resize(4, 4),
    (error: unknown) => error instanceof Error && error.cause === mock.failure,
  );
  assert.equal(mock.scopeCount(), 0);
  assert.equal(mock.destroyCalls(), 1);
});

test('destroys a texture if createView throws synchronously', async () => {
  const mock = textureCreationDevice('view-throws');
  await assert.rejects(
    createEdgeAaTextureResourceController(mock.device, config()).resize(4, 4),
    /texture view creation failed/,
  );
  assert.equal(mock.destroyCalls(), 1);
  assert.equal(mock.scopeCount(), 0);
});

test('deferred texture OOM scope rejects and destroys the invalid candidate texture', async () => {
  const mock = textureCreationDevice('deferred-oom');
  await assert.rejects(
    createEdgeAaTextureResourceController(mock.device, config()).resize(4, 4),
    (error: unknown) => error instanceof Error && error.cause === mock.oom,
  );
  assert.equal(mock.destroyCalls(), 1);
  assert.equal(mock.scopeCount(), 0);
});

test('estimates candidate and resize overlap footprints under explicit pixel/memory caps', () => {
  assert.equal(estimateEdgeAaTextureCandidateBytes(4, 3), 4 * 3 * 4 + 32);
  assert.equal(estimateEdgeAaTextureResizePeakBytes(5, 3, estimateEdgeAaTextureCandidateBytes(4, 3)), (5 * 3 + 4 * 3) * 4 + 64);
  assert.throws(() => estimateEdgeAaTextureCandidateBytes(8192, 8192), /pixel count/);
  assert.throws(() => estimateEdgeAaTextureResizePeakBytes(4, 4, -1), /non-negative/);
});

test('successful resize atomically installs candidate then destroys old pass and texture', async () => {
  const candidates: ReturnType<typeof candidate>[] = [];
  const allocator: EdgeAaTextureCandidateAllocator = async (width, height) => {
    const item = candidate(width, height);
    candidates.push(item);
    return item;
  };
  const { resources } = manager(allocator);
  const seeded = await resources.resize(4, 4);
  assert.equal(seeded, true);
  const previous = resources.sourceTexture;
  const resized = await resources.resize(8, 4);
  assert.equal(resized, true);
  assert.equal(resources.isReadyFor(8, 4), true);
  assert.notEqual(resources.sourceTexture, previous);
  assert.equal(candidates[0]!.textureDestroyed(), 1);
  assert.equal(candidates[0]!.disposed(), 1);
  assert.equal(resources.footprintBytes, estimateEdgeAaTextureCandidateBytes(8, 4));
  resources.dispose();
  assert.equal(candidates[1]!.textureDestroyed(), 1);
});

test('deferred validation/OOM failure preserves the old pair and allocator cleans partial candidate', async () => {
  const first = candidate(4, 4);
  let calls = 0;
  const partial = candidate(9, 7);
  const gate = deferred<EdgeAaTextureResourceCandidate>();
  const allocator: EdgeAaTextureCandidateAllocator = async () => {
    calls += 1;
    if (calls === 1) return first;
    try {
      await gate.promise;
      return partial;
    } catch (error) {
      // The real candidate allocator owns cleanup when scopes reject after createTexture.
      partial.pass.dispose();
      partial.texture.destroy();
      throw error;
    }
  };
  const { resources } = manager(allocator);
  await resources.resize(4, 4);
  gate.reject(new Error('deferred validation/OOM scope rejection'));
  await assert.rejects(resources.resize(9, 7), /previous pair remains active/);
  assert.equal(resources.sourceTexture, first.texture);
  assert.equal(resources.isReadyFor(4, 4), true);
  assert.equal(first.textureDestroyed(), 0);
  assert.equal(first.disposed(), 0);
  assert.equal(partial.textureDestroyed(), 1);
  assert.equal(partial.disposed(), 1);
  resources.dispose();
});

test('rapid A-to-B resizes serialize allocation, dispose stale A, and commit only B', async () => {
  const first = candidate(4, 4);
  const aGate = deferred<EdgeAaTextureResourceCandidate>();
  const bGate = deferred<EdgeAaTextureResourceCandidate>();
  const aStarted = deferred<void>();
  const bStarted = deferred<void>();
  let calls = 0, activeAllocations = 0, maxActiveAllocations = 0;
  const allocator: EdgeAaTextureCandidateAllocator = async (width, height) => {
    calls += 1;
    if (calls === 1) return first;
    activeAllocations += 1;
    maxActiveAllocations = Math.max(maxActiveAllocations, activeAllocations);
    try {
      if (calls === 2) {
        aStarted.resolve(undefined);
        return await aGate.promise;
      }
      if (calls === 3) {
        bStarted.resolve(undefined);
        return await bGate.promise;
      }
      throw new Error('unexpected extra allocation');
    } finally {
      activeAllocations -= 1;
    }
  };
  const { resources } = manager(allocator);
  await resources.resize(4, 4);
  const resizeA = resources.resize(8, 4);
  await aStarted.promise;
  const resizeB = resources.resize(12, 4);
  assert.equal(calls, 2, 'B must wait while A candidate allocation is pending');
  const a = candidate(8, 4), b = candidate(12, 4);
  aGate.resolve(a);
  assert.equal(await resizeA, false);
  await bStarted.promise;
  assert.equal(calls, 3);
  assert.equal(maxActiveAllocations, 1, 'at most one candidate may be pending beside the active pair');
  bGate.resolve(b);
  assert.equal(await resizeB, true);
  assert.equal(resources.sourceTexture, b.texture);
  assert.equal(a.textureDestroyed(), 1);
  assert.equal(a.disposed(), 1);
  assert.equal(first.textureDestroyed(), 1);
  resources.dispose();
  assert.equal(b.textureDestroyed(), 1);
});

test('resize to current dimensions skips an older queued allocation without replacing active resources', async () => {
  const first = candidate(4, 4);
  let calls = 0;
  const allocator: EdgeAaTextureCandidateAllocator = async () => {
    calls += 1;
    return first;
  };
  const { resources } = manager(allocator);
  await resources.resize(4, 4);
  const pending = resources.resize(9, 5);
  assert.equal(await resources.resize(4, 4), true);
  assert.equal(await pending, false);
  assert.equal(calls, 1, 'the superseded candidate is never allocated');
  assert.equal(resources.sourceTexture, first.texture);
  assert.equal(first.textureDestroyed(), 0);
  resources.dispose();
});

test('option changes during pending resize are applied to the candidate before commit', async () => {
  const first = candidate(4, 4);
  const next = candidate(8, 4);
  const gate = deferred<EdgeAaTextureResourceCandidate>();
  let call = 0;
  const allocator: EdgeAaTextureCandidateAllocator = (width, height) => ++call === 1 ? Promise.resolve(first) : gate.promise;
  const { resources } = manager(allocator);
  await resources.resize(4, 4);
  const pending = resources.resize(8, 4);
  resources.updateOptions({ strength: 0.4 });
  gate.resolve(next);
  assert.equal(await pending, true);
  assert.equal(next.applied().at(-1), 0.4);
  assert.equal(resources.sourceTexture, next.texture);
  resources.dispose();
});

test('device loss prevents queued resize allocation and drains pending candidate cleanup', async () => {
  const first = candidate(4, 4);
  const gateA = deferred<EdgeAaTextureResourceCandidate>();
  let calls = 0;
  const allocator: EdgeAaTextureCandidateAllocator = (width, height) => {
    calls += 1;
    if (calls === 1) return Promise.resolve(first);
    if (calls === 2) return gateA.promise;
    throw new Error('queued resize must not allocate after device loss');
  };
  const { resources, lose } = manager(allocator);
  await resources.resize(4, 4);
  const resizeA = resources.resize(8, 4);
  await Promise.resolve();
  const resizeB = resources.resize(12, 4);
  lose({ reason: 'destroyed', message: 'mock device loss' } as GPUDeviceLostInfo);
  await Promise.resolve();
  const lateA = candidate(8, 4);
  gateA.resolve(lateA);
  assert.equal(await resizeA, false);
  assert.equal(await resizeB, false);
  assert.equal(calls, 2, 'the queued B allocator must be skipped after loss');
  assert.equal(lateA.textureDestroyed(), 1);
  assert.equal(lateA.disposed(), 1);
  assert.equal(resources.ready, false);
  assert.equal(resources.sourceTexture, undefined);
  resources.dispose();
});

test('device loss clears active resources and cleans a late candidate after deferred allocation', async () => {
  const first = candidate(4, 4);
  const gate = deferred<EdgeAaTextureResourceCandidate>();
  let call = 0;
  const allocator: EdgeAaTextureCandidateAllocator = (width, height) => ++call === 1 ? Promise.resolve(first) : gate.promise;
  const { resources, lose } = manager(allocator);
  await resources.resize(4, 4);
  const pending = resources.resize(10, 6);
  lose({ reason: 'destroyed', message: 'mock device loss' } as GPUDeviceLostInfo);
  await Promise.resolve();
  assert.equal(resources.deviceLost, true);
  assert.equal(resources.ready, false);
  assert.equal(resources.sourceTexture, undefined);
  assert.equal(first.textureDestroyed(), 1);
  const late = candidate(10, 6);
  gate.resolve(late);
  assert.equal(await pending, false);
  assert.equal(late.textureDestroyed(), 1);
  assert.equal(late.disposed(), 1);
  assert.throws(() => resources.encode({} as GPUCommandEncoder, {} as GPUTextureView, 10, 6), /device is lost/);
  resources.dispose();
});

test('cleanup attempts texture destruction even when pass dispose throws', async () => {
  const only = candidate(4, 4, {}, true);
  const allocator: EdgeAaTextureCandidateAllocator = async () => only;
  const { resources } = manager(allocator);
  await resources.resize(4, 4);
  assert.throws(() => resources.dispose(), /pass dispose failed/);
  assert.equal(only.disposed(), 1);
  assert.equal(only.textureDestroyed(), 1);
  assert.equal(resources.disposed, true);
});
