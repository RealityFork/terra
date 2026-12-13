import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraGltfSheenDirectionalAlbedoGpuResources,
  TerraGltfSheenDirectionalAlbedoGpuError,
} from '../src/terra/gltf/materials/gltf-sheen-directional-albedo-gpu.ts';
import { createTerraGltfSheenDirectionalAlbedoLut } from '../src/terra/gltf/materials/gltf-sheen-directional-albedo-lut.ts';

type Deferred<T> = {
  readonly promise: Promise<T>;
  resolve(value: T): void;
};

function deferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => { resolve = done; });
  return { promise, resolve };
}

class MockTexture {
  destroyed = 0;
  readonly descriptor: Record<string, unknown>;
  constructor(descriptor: Record<string, unknown>) { this.descriptor = descriptor; }
  createView(descriptor?: Record<string, unknown>): GPUTextureView {
    return { texture: this, descriptor } as unknown as GPUTextureView;
  }
  destroy(): void { this.destroyed += 1; }
}

class MockBuffer {
  destroyed = 0;
  readonly descriptor: Record<string, unknown>;
  constructor(descriptor: Record<string, unknown>) { this.descriptor = descriptor; }
  destroy(): void { this.destroyed += 1; }
}

class MockQueue {
  readonly calls: Array<{ kind: string; resource?: MockBuffer | MockTexture; data?: ArrayBufferView; layout?: Record<string, unknown> }> = [];
  writeTexture(
    destination: { texture: MockTexture },
    data: ArrayBufferView,
    layout: Record<string, unknown>,
    size: Record<string, unknown>,
  ): void {
    this.calls.push({ kind: 'texture', resource: destination.texture, data, layout: { ...layout, ...size } });
  }
  writeBuffer(buffer: MockBuffer, _offset: number, data: ArrayBufferView): void {
    this.calls.push({ kind: String(buffer.descriptor.label), resource: buffer, data });
  }
}

class MockDevice {
  readonly queue = new MockQueue();
  readonly textures: MockTexture[] = [];
  readonly buffers: MockBuffer[] = [];
  readonly pushed: string[] = [];
  readonly popped: string[] = [];
  readonly stack: string[] = [];
  readonly limits = {
    maxTextureDimension2D: 8192,
    maxBufferSize: 1 << 20,
    maxStorageBufferBindingSize: 1 << 20,
    maxStorageBuffersPerShaderStage: 8,
    maxSampledTexturesPerShaderStage: 16,
  };
  readonly lostDeferred = deferred<GPUDeviceLostInfo>();
  readonly lost = this.lostDeferred.promise;
  popDeferred: Deferred<GPUError | null>[] = [];
  popErrors = new Map<string, GPUError>();
  createTextureThrowAt = 0;
  createBufferThrowAt = 0;
  pushThrowAt = 0;
  private pushCount = 0;
  private textureCount = 0;
  private bufferCount = 0;

  pushErrorScope(filter: string): void {
    this.pushCount += 1;
    if (this.pushCount === this.pushThrowAt) throw new Error('pushErrorScope failed');
    this.pushed.push(filter);
    this.stack.push(filter);
  }
  popErrorScope(): Promise<GPUError | null> {
    const filter = this.stack.pop();
    if (!filter) throw new Error('no error scope');
    this.popped.push(filter);
    const deferredPop = this.popDeferred.shift();
    if (deferredPop) return deferredPop.promise;
    return Promise.resolve(this.popErrors.get(filter) ?? null);
  }
  createTexture(descriptor: Record<string, unknown>): MockTexture {
    this.textureCount += 1;
    if (this.textureCount === this.createTextureThrowAt) throw new Error('createTexture failed');
    const texture = new MockTexture(descriptor);
    this.textures.push(texture);
    return texture;
  }
  createBuffer(descriptor: Record<string, unknown>): MockBuffer {
    this.bufferCount += 1;
    if (this.bufferCount === this.createBufferThrowAt) throw new Error('createBuffer failed');
    const buffer = new MockBuffer(descriptor);
    this.buffers.push(buffer);
    return buffer;
  }
  lose(): void { this.lostDeferred.resolve({ reason: 'destroyed', message: 'mock loss' } as GPUDeviceLostInfo); }
}

function asDevice(device: MockDevice): GPUDevice {
  return device as unknown as GPUDevice;
}

test('uploads an R32Float table and nonuniform axes in queue order, then idempotently disposes owned resources', async () => {
  const device = new MockDevice();
  const lut = createTerraGltfSheenDirectionalAlbedoLut({ noVSampleCount: 7, roughnessSampleCount: 5 });
  const values = lut.copyR32FloatData();
  const noV = lut.copyNoVCoordinates();
  const roughness = lut.copyRoughnessCoordinates();
  const resources = await createTerraGltfSheenDirectionalAlbedoGpuResources(asDevice(device), lut);

  assert.deepEqual(device.pushed, ['validation', 'out-of-memory']);
  assert.deepEqual(device.popped, ['out-of-memory', 'validation']);
  assert.equal(device.stack.length, 0);
  assert.equal(device.textures.length, 1);
  assert.equal(device.textures[0]!.descriptor.format, 'r32float');
  assert.deepEqual(device.textures[0]!.descriptor.size, [7, 5, 1]);
  assert.equal(device.textures[0]!.descriptor.usage, 0x06);
  assert.equal(device.buffers.length, 2);
  assert.deepEqual(device.buffers.map(buffer => buffer.descriptor.size), [7 * 4, 5 * 4]);
  assert.ok(device.buffers.every(buffer => buffer.descriptor.usage === (0x80 | 0x08)));
  assert.deepEqual(device.queue.calls.map(call => call.kind), [
    'texture',
    'Terra glTF sheen LUT NdotV axis',
    'Terra glTF sheen LUT roughness axis',
  ]);
  const upload = device.queue.calls[0]!;
  assert.equal(upload.layout!.bytesPerRow, 256);
  assert.equal(upload.layout!.rowsPerImage, 5);
  const padded = new Uint8Array(upload.data!.buffer, upload.data!.byteOffset, upload.data!.byteLength);
  const packedValues = new Uint8Array(values.buffer, values.byteOffset, values.byteLength);
  for (let row = 0; row < 5; row += 1) {
    assert.deepEqual(padded.slice(row * 256, row * 256 + 7 * 4),
      packedValues.slice(row * 7 * 4, (row + 1) * 7 * 4));
  }
  assert.deepEqual(new Float32Array(device.queue.calls[1]!.data!.buffer), noV);
  assert.deepEqual(new Float32Array(device.queue.calls[2]!.data!.buffer), roughness);
  assert.equal(resources.texture, device.textures[0]);
  assert.equal(resources.textureView !== undefined, true);
  assert.equal(resources.textureByteLength, values.byteLength);
  assert.equal(resources.axisByteLength, noV.byteLength + roughness.byteLength);
  assert.equal(resources.totalByteLength, resources.textureByteLength + resources.axisByteLength);
  assert.equal(resources.disposed, false);

  resources.dispose();
  resources.dispose();
  assert.equal(resources.disposed, true);
  assert.deepEqual(device.textures.map(texture => texture.destroyed), [1]);
  assert.deepEqual(device.buffers.map(buffer => buffer.destroyed), [1, 1]);
});

test('rejects insufficient texture/storage limits before creating resources', async () => {
  const tooSmall = new MockDevice();
  tooSmall.limits.maxTextureDimension2D = 6;
  await assert.rejects(
    createTerraGltfSheenDirectionalAlbedoGpuResources(asDevice(tooSmall), createTerraGltfSheenDirectionalAlbedoLut({ noVSampleCount: 7, roughnessSampleCount: 5 })),
    TerraGltfSheenDirectionalAlbedoGpuError,
  );
  assert.equal(tooSmall.textures.length, 0);
  assert.equal(tooSmall.buffers.length, 0);

  const lowStorage = new MockDevice();
  lowStorage.limits.maxStorageBufferBindingSize = 16;
  await assert.rejects(
    createTerraGltfSheenDirectionalAlbedoGpuResources(asDevice(lowStorage), createTerraGltfSheenDirectionalAlbedoLut({ noVSampleCount: 7, roughnessSampleCount: 5 })),
    /NdotV axis exceeds/,
  );
  assert.equal(lowStorage.textures.length, 0);

  const lowSlots = new MockDevice();
  lowSlots.limits.maxStorageBuffersPerShaderStage = 1;
  await assert.rejects(
    createTerraGltfSheenDirectionalAlbedoGpuResources(asDevice(lowSlots), createTerraGltfSheenDirectionalAlbedoLut()),
    /Device limits do not allow/,
  );
  assert.equal(lowSlots.textures.length, 0);
});

test('rolls back partial allocations and balances scopes on a synchronous create failure', async () => {
  const device = new MockDevice();
  device.createBufferThrowAt = 2;
  await assert.rejects(
    createTerraGltfSheenDirectionalAlbedoGpuResources(asDevice(device), createTerraGltfSheenDirectionalAlbedoLut({ noVSampleCount: 7, roughnessSampleCount: 5 })),
    (error: unknown) => error instanceof TerraGltfSheenDirectionalAlbedoGpuError &&
      error.message.includes('createBuffer failed') && error.cause instanceof Error,
  );
  assert.deepEqual(device.popped, ['out-of-memory', 'validation']);
  assert.equal(device.stack.length, 0);
  assert.deepEqual(device.textures.map(texture => texture.destroyed), [1]);
  assert.deepEqual(device.buffers.map(buffer => buffer.destroyed), [1]);
});

test('captured OOM fails setup and destroys allocated resources', async () => {
  const device = new MockDevice();
  device.popErrors.set('out-of-memory', { message: 'mock allocation OOM' } as GPUError);
  await assert.rejects(
    createTerraGltfSheenDirectionalAlbedoGpuResources(asDevice(device), createTerraGltfSheenDirectionalAlbedoLut({ noVSampleCount: 7, roughnessSampleCount: 5 })),
    /mock allocation OOM/,
  );
  assert.deepEqual(device.textures.map(texture => texture.destroyed), [1]);
  assert.deepEqual(device.buffers.map(buffer => buffer.destroyed), [1, 1]);
});

test('a synchronous second scope push failure pops the already-open validation scope', async () => {
  const device = new MockDevice();
  device.pushThrowAt = 2;
  await assert.rejects(
    createTerraGltfSheenDirectionalAlbedoGpuResources(asDevice(device), createTerraGltfSheenDirectionalAlbedoLut({ noVSampleCount: 7, roughnessSampleCount: 5 })),
    /pushErrorScope failed/,
  );
  assert.deepEqual(device.pushed, ['validation']);
  assert.deepEqual(device.popped, ['validation']);
  assert.equal(device.stack.length, 0);
  assert.equal(device.textures.length, 0);
});

test('waits for error scopes before publishing resources and destroys candidate if device is lost while waiting', async () => {
  const device = new MockDevice();
  const oomPop = deferred<GPUError | null>();
  const validationPop = deferred<GPUError | null>();
  device.popDeferred = [oomPop, validationPop];
  const pending = createTerraGltfSheenDirectionalAlbedoGpuResources(
    asDevice(device),
    createTerraGltfSheenDirectionalAlbedoLut({ noVSampleCount: 7, roughnessSampleCount: 5 }),
  );
  await Promise.resolve();
  assert.deepEqual(device.popped, ['out-of-memory', 'validation']);
  assert.equal(device.textures.length, 1);
  device.lose();
  await Promise.resolve();
  oomPop.resolve(null);
  validationPop.resolve(null);
  await assert.rejects(pending, /device was lost during sheen LUT upload/);
  assert.deepEqual(device.textures.map(texture => texture.destroyed), [1]);
  assert.deepEqual(device.buffers.map(buffer => buffer.destroyed), [1, 1]);
});

test('device loss after publication automatically disposes helper-owned resources', async () => {
  const device = new MockDevice();
  const resources = await createTerraGltfSheenDirectionalAlbedoGpuResources(
    asDevice(device),
    createTerraGltfSheenDirectionalAlbedoLut({ noVSampleCount: 7, roughnessSampleCount: 5 }),
  );
  device.lose();
  await Promise.resolve();
  assert.equal(resources.disposed, true);
  assert.deepEqual(device.textures.map(texture => texture.destroyed), [1]);
  assert.deepEqual(device.buffers.map(buffer => buffer.destroyed), [1, 1]);
});
