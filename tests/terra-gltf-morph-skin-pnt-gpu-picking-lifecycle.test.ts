import assert from 'node:assert/strict';
import test from 'node:test';
import {
  GltfMorphSkinPntGpuPicker,
  type GltfMorphSkinPntGpuPickItem,
  type GltfMorphSkinPntGpuPickStamp,
} from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gpu-picking.ts';

const IDENTITY = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);

class Deferred<T> {
  readonly promise: Promise<T>;
  resolve!: (value: T) => void;
  reject!: (reason?: unknown) => void;
  constructor() {
    this.promise = new Promise<T>((resolve, reject) => { this.resolve = resolve; this.reject = reject; });
  }
}

class MockTexture {
  destroyed = false;
  createView(): GPUTextureView { return {} as GPUTextureView; }
  destroy(): void { this.destroyed = true; }
}

class MockReadback {
  destroyed = false;
  mapState: GPUBufferMapState = 'unmapped';
  private mappedBytes = new ArrayBuffer(256);
  private pending: Deferred<void> | undefined;
  readonly mapStarted: Promise<void>;
  private signalMapStarted!: () => void;
  constructor() { this.mapStarted = new Promise(resolve => { this.signalMapStarted = resolve; }); }
  mapAsync(): Promise<void> {
    this.pending = new Deferred<void>();
    this.signalMapStarted();
    return this.pending.promise;
  }
  finish(id: number): void {
    new DataView(this.mappedBytes).setUint32(0, id, true);
    this.mapState = 'mapped';
    this.pending?.resolve();
  }
  getMappedRange(): ArrayBuffer { return this.mappedBytes; }
  unmap(): void { this.mapState = 'unmapped'; }
  destroy(): void {
    this.destroyed = true;
    this.pending?.reject(new Error('buffer destroyed while mapping'));
  }
}

function installGpuConstants(): void {
  const globals = globalThis as unknown as Record<string, unknown>;
  globals.GPUTextureUsage ??= { RENDER_ATTACHMENT: 0x10, COPY_SRC: 0x01 };
  globals.GPUBufferUsage ??= { COPY_DST: 0x08, MAP_READ: 0x01 };
  globals.GPUMapMode ??= { READ: 0x01 };
}

function makeDevice() {
  const idTexture = new MockTexture();
  const depthTexture = new MockTexture();
  const readback = new MockReadback();
  let resolveLost!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>(resolve => { resolveLost = resolve; });
  let textureIndex = 0;
  const textures = [idTexture, depthTexture];
  const device = {
    lost,
    pushErrorScope() {},
    popErrorScope: async () => null,
    createTexture: () => textures[textureIndex++] as unknown as GPUTexture,
    createBuffer: () => readback as unknown as GPUBuffer,
    createCommandEncoder: () => ({
      beginRenderPass: () => ({
        setPipeline() {}, setBindGroup() {}, setVertexBuffer() {}, setIndexBuffer() {},
        draw() {}, drawIndexed() {}, end() {},
      }),
      copyTextureToBuffer() {},
      finish: () => ({} as GPUCommandBuffer),
    }),
    queue: { submit() {} },
  } as unknown as GPUDevice;
  return {
    device, idTexture, depthTexture, readback,
    lose: () => resolveLost({ reason: 'unknown', message: 'test device loss' } as GPUDeviceLostInfo),
  };
}

function makeItem(objectId = 7) {
  const events: string[] = [];
  const instance = {
    targetCount: 1,
    beginFrame() {
      return {
        encode() { events.push('encode'); },
        draw(_pass: GPURenderPassEncoder, setup: (pass: GPURenderPassEncoder, buffers: any) => void) {
          events.push('draw');
          setup({} as GPURenderPassEncoder, {});
        },
        commit() { events.push('commit'); },
        cancel() { events.push('cancel'); },
      };
    },
  };
  const pose = Object.freeze({
    animationIndex: 0,
    timeSeconds: 0.25,
    targetCount: 1,
    weights: new Float32Array([0.5]),
    jointMatrices: new Float32Array(16),
  });
  const item: GltfMorphSkinPntGpuPickItem = {
    key: 'object',
    objectId,
    alphaMode: 'OPAQUE',
    instance: instance as unknown as GltfMorphSkinPntGpuPickItem['instance'],
    pose,
    modelMatrix: IDENTITY,
    setupPickDrawState(_pass, _buffers, context) {
      assert.equal(context.objectId, objectId);
      assert.equal(context.key, 'object');
    },
  };
  return { item, events };
}

function request(stamp: GltfMorphSkinPntGpuPickStamp, item: GltfMorphSkinPntGpuPickItem) {
  return {
    stamp, viewProjection: IDENTITY, pixelX: 0, pixelY: 0,
    viewportWidth: 1, viewportHeight: 1, items: [item],
  };
}

async function makePicker(current: { value: GltfMorphSkinPntGpuPickStamp }) {
  installGpuConstants();
  const mocks = makeDevice();
  const picker = await GltfMorphSkinPntGpuPicker.create({
    device: mocks.device,
    getCurrentStamp: () => current.value,
  });
  return { picker, ...mocks };
}

test('invalidation wakes as stale but picker remains busy until submitted map drains', async () => {
  const current = { value: { sceneGeneration: 1, frameId: 2 } };
  const { picker, readback } = await makePicker(current);
  const { item, events } = makeItem();
  const pending = picker.pick(request(current.value, item));
  await readback.mapStarted;
  picker.invalidatePending();
  assert.deepEqual(await pending, { status: 'stale', sceneGeneration: 1, frameId: 2 });
  assert.deepEqual(await picker.pick(request(current.value, item)), {
    status: 'busy', sceneGeneration: 1, frameId: 2,
  });
  readback.finish(7);
  await Promise.resolve();
  await Promise.resolve();
  const next = picker.pick(request(current.value, item));
  await readback.mapStarted;
  readback.finish(7);
  assert.deepEqual(await next, { status: 'hit', objectId: 7, sceneGeneration: 1, frameId: 2 });
  picker.dispose();
  assert.ok(events.includes('commit'));
});

test('device loss during mapping resolves promptly and blocks subsequent work', async () => {
  const current = { value: { sceneGeneration: 2, frameId: 4 } };
  const { picker, readback, lose } = await makePicker(current);
  const { item } = makeItem();
  const pending = picker.pick(request(current.value, item));
  await readback.mapStarted;
  lose();
  assert.deepEqual(await pending, { status: 'device-lost', sceneGeneration: 2, frameId: 4 });
  assert.deepEqual(await picker.pick(request(current.value, item)), {
    status: 'device-lost', sceneGeneration: 2, frameId: 4,
  });
  readback.finish(7);
  await Promise.resolve();
  await Promise.resolve();
  picker.dispose();
});

test('dispose wakes a pending pick, destroys owned targets, and later calls report disposed', async () => {
  const current = { value: { sceneGeneration: 3, frameId: 8 } };
  const { picker, idTexture, depthTexture, readback } = await makePicker(current);
  const { item } = makeItem();
  const pending = picker.pick(request(current.value, item));
  await readback.mapStarted;
  picker.dispose();
  assert.deepEqual(await pending, { status: 'disposed', sceneGeneration: 3, frameId: 8 });
  assert.equal(idTexture.destroyed, true);
  assert.equal(depthTexture.destroyed, true);
  assert.equal(readback.destroyed, true);
  assert.deepEqual(await picker.pick(request(current.value, item)), {
    status: 'disposed', sceneGeneration: 3, frameId: 8,
  });
});

test('zero ID is miss and a changed frame stamp makes mapped ID stale', async () => {
  const current = { value: { sceneGeneration: 4, frameId: 10 } };
  const { picker, readback } = await makePicker(current);
  const { item } = makeItem();
  const miss = picker.pick(request(current.value, item));
  await readback.mapStarted;
  readback.finish(0);
  assert.deepEqual(await miss, { status: 'miss', sceneGeneration: 4, frameId: 10 });

  const second = picker.pick(request(current.value, item));
  await readback.mapStarted;
  current.value = { sceneGeneration: 4, frameId: 11 };
  readback.finish(7);
  assert.deepEqual(await second, { status: 'stale', sceneGeneration: 4, frameId: 10 });
  picker.dispose();
});
