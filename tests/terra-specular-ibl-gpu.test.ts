import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraSpecularIblGpuResources,
  estimateTerraSpecularIblGpuCandidatePeakBytes,
  MAX_TERRA_SPECULAR_IBL_GPU_CANDIDATE_PEAK_BYTES,
  TerraSpecularIblGpuError,
} from '../src/terra/lighting/environment/specular-ibl-gpu.ts';
import {
  estimateSpecularIblWorkerJob,
  runSpecularIblWorkerRequest,
  type SpecularIblPrecomputeResult,
} from '../src/terra/lighting/environment/specular-ibl-worker.ts';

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
  readonly views: Record<string, unknown>[] = [];
  constructor(readonly descriptor: Record<string, unknown>) {}
  createView(descriptor: Record<string, unknown> = {}): object {
    this.views.push(descriptor);
    return { descriptor, texture: this };
  }
  destroy(): void { this.destroyed += 1; }
}

class MockDevice {
  readonly textures: MockTexture[] = [];
  readonly samplers: Record<string, unknown>[] = [];
  readonly writes: { destination: any; data: Uint8Array; layout: any; size: any }[] = [];
  readonly pushed: string[] = [];
  readonly popped: string[] = [];
  readonly errors: (GPUError | null)[] = [];
  readonly stack: string[] = [];
  writeCount = 0;
  throwOnWrite = -1;
  createTextureCount = 0;
  createTextureThrowAt = -1;
  pendingPops: Deferred<GPUError | null>[] | undefined;
  readonly limits = {
    maxBindGroups: 4,
    maxTextureDimension2D: 8192,
    maxTextureArrayLayers: 256,
  };
  readonly features = new Set<string>();
  private resolveLost!: (info: GPUDeviceLostInfo) => void;
  readonly lost = new Promise<GPUDeviceLostInfo>((resolve) => { this.resolveLost = resolve; });
  readonly queue = {
    writeTexture: (destination: unknown, data: BufferSource, layout: unknown, size: unknown) => {
      this.writeCount += 1;
      if (this.writeCount === this.throwOnWrite) throw new Error('writeTexture failed');
      this.writes.push({ destination, data: data as Uint8Array, layout, size });
    },
  };
  pushErrorScope(filter: string): void {
    this.pushed.push(filter);
    this.stack.push(filter);
  }
  popErrorScope(): Promise<GPUError | null> {
    const filter = this.stack.pop();
    assert.ok(filter);
    this.popped.push(filter);
    if (this.pendingPops) {
      const next = this.pendingPops.shift();
      assert.ok(next);
      return next.promise;
    }
    return Promise.resolve(this.errors.shift() ?? null);
  }
  createTexture(descriptor: Record<string, unknown>): MockTexture {
    this.createTextureCount += 1;
    if (this.createTextureCount === this.createTextureThrowAt) throw new Error('createTexture failed');
    const texture = new MockTexture(descriptor);
    this.textures.push(texture);
    return texture;
  }
  createSampler(descriptor: Record<string, unknown>): object {
    this.samplers.push(descriptor);
    return { descriptor };
  }
  lose(): void { this.resolveLost({ reason: 'destroyed', message: 'mock loss' } as GPUDeviceLostInfo); }
}

function makePrecomputed(): SpecularIblPrecomputeResult {
  const options = {
    faceSize: 2,
    sampleCount: 1,
    mipCount: 2,
    lutWidth: 2,
    lutHeight: 2,
    lutSamples: 1,
  };
  const environment = new Float32Array([2, 3, 4]);
  const estimate = estimateSpecularIblWorkerJob(
    1,
    1,
    { faceSize: options.faceSize, sampleCount: options.sampleCount, mipCount: options.mipCount },
    { width: options.lutWidth, height: options.lutHeight, sampleCount: options.lutSamples },
  );
  const result = runSpecularIblWorkerRequest({
    type: 'precompute',
    id: 1,
    environmentWidth: 1,
    environmentHeight: 1,
    environmentRgb: environment.buffer,
    options: {
      faceSize: options.faceSize,
      prefilterSamples: options.sampleCount,
      mipCount: options.mipCount,
      lutWidth: options.lutWidth,
      lutHeight: options.lutHeight,
      lutSamples: options.lutSamples,
    },
  });
  return {
    prefilter: result.prefilter,
    lut: result.lut,
    sampleWorkUnits: estimate.sampleWorkUnits,
    cpuArrayBytes: estimate.cpuArrayBytes,
  };
}

test('encodes rgba16float ties with round-to-nearest-even', async () => {
  const device = new MockDevice();
  const input = makePrecomputed();
  input.prefilter.levels[0]!.faces[0]!.set([
    1.00048828125,
    1.00146484375,
    2 ** -25,
  ]);
  const resources = await createTerraSpecularIblGpuResources(device as unknown as GPUDevice, input);
  const packed = new DataView(device.writes[0]!.data.buffer);
  assert.equal(packed.getUint16(0, true), 0x3c00);
  assert.equal(packed.getUint16(2, true), 0x3c02);
  assert.equal(packed.getUint16(4, true), 0x0000);
  resources.dispose();
});

test('uploads the complete cube and LUT with scoped validation and owns idempotent cleanup', async () => {
  const device = new MockDevice();
  const input = makePrecomputed();
  const resources = await createTerraSpecularIblGpuResources(device as unknown as GPUDevice, input);

  assert.deepEqual(device.pushed, ['validation', 'out-of-memory']);
  assert.deepEqual(device.popped, ['out-of-memory', 'validation']);
  assert.equal(device.stack.length, 0);
  assert.equal(device.textures.length, 2);
  assert.equal(device.textures[0]!.descriptor.format, 'rgba16float');
  assert.equal(device.textures[0]!.descriptor.mipLevelCount, 2);
  assert.equal(device.textures[0]!.descriptor.usage, 0x06);
  assert.equal(device.textures[1]!.descriptor.format, 'rgba16float');
  assert.equal(device.textures[1]!.descriptor.mipLevelCount, 1);
  assert.equal(device.textures[0]!.views[0]!.dimension, 'cube');
  assert.equal(device.textures[0]!.views[0]!.arrayLayerCount, 6);
  assert.equal(device.textures[1]!.views[0]!.dimension, '2d');
  assert.equal(device.writes.length, 13);
  assert.ok(device.writes.every((write) => write.layout.bytesPerRow % 256 === 0));
  assert.ok(device.writes.every((write) => write.data.byteLength > 0));
  assert.equal(device.samplers[0]!.addressModeU, 'clamp-to-edge');
  assert.equal(device.samplers[0]!.mipmapFilter, 'linear');
  assert.equal(device.samplers[0]!.lodMaxClamp, 1);
  assert.equal(device.samplers[1]!.mipmapFilter, 'nearest');
  assert.equal(resources.candidatePeakBytes, estimateTerraSpecularIblGpuCandidatePeakBytes(input));
  assert.equal(resources.disposed, false);

  resources.dispose();
  resources.dispose();
  assert.equal(resources.disposed, true);
  assert.deepEqual(device.textures.map((texture) => texture.destroyed), [1, 1]);
});

test('validates device caps, result values, and replacement peak before allocating', async () => {
  const input = makePrecomputed();
  const tooSmall = new MockDevice();
  tooSmall.limits.maxTextureDimension2D = 1;
  await assert.rejects(
    createTerraSpecularIblGpuResources(tooSmall as unknown as GPUDevice, input),
    TerraSpecularIblGpuError,
  );
  assert.equal(tooSmall.createTextureCount, 0);

  const tooFewGroups = new MockDevice();
  tooFewGroups.limits.maxBindGroups = 3;
  await assert.rejects(
    createTerraSpecularIblGpuResources(tooFewGroups as unknown as GPUDevice, input),
    /four-group viewer pipeline/,
  );
  assert.equal(tooFewGroups.createTextureCount, 0);

  const overBudget = new MockDevice();
  await assert.rejects(
    createTerraSpecularIblGpuResources(overBudget as unknown as GPUDevice, input, {
      existingTextureBytes: MAX_TERRA_SPECULAR_IBL_GPU_CANDIDATE_PEAK_BYTES,
    }),
    /replacement peak exceeds/,
  );
  assert.equal(overBudget.createTextureCount, 0);

  const baselineBytes = estimateTerraSpecularIblGpuCandidatePeakBytes(input);
  const exactBoundary = await createTerraSpecularIblGpuResources(
    new MockDevice() as unknown as GPUDevice,
    input,
    { existingTextureBytes: MAX_TERRA_SPECULAR_IBL_GPU_CANDIDATE_PEAK_BYTES - baselineBytes },
  );
  assert.equal(exactBoundary.candidatePeakBytes, MAX_TERRA_SPECULAR_IBL_GPU_CANDIDATE_PEAK_BYTES);
  exactBoundary.dispose();

  const invalid = makePrecomputed();
  invalid.prefilter.levels[0]!.faces[0]![0] = 65505;
  const invalidDevice = new MockDevice();
  await assert.rejects(
    createTerraSpecularIblGpuResources(invalidDevice as unknown as GPUDevice, invalid),
    /finite rgba16float range/,
  );
  assert.equal(invalidDevice.createTextureCount, 0);
});

test('pops both scopes after a synchronous upload throw and destroys partial textures', async () => {
  const device = new MockDevice();
  device.throwOnWrite = 3;
  await assert.rejects(
    createTerraSpecularIblGpuResources(device as unknown as GPUDevice, makePrecomputed()),
    (error: unknown) => error instanceof TerraSpecularIblGpuError &&
      error.message.includes('writeTexture failed') && error.cause instanceof Error,
  );
  assert.deepEqual(device.popped, ['out-of-memory', 'validation']);
  assert.equal(device.stack.length, 0);
  assert.deepEqual(device.textures.map((texture) => texture.destroyed), [1, 1]);
});

test('deferred error-scope pops finish before rejection and rollback both textures', async () => {
  const device = new MockDevice();
  const firstPop = deferred<GPUError | null>();
  const secondPop = deferred<GPUError | null>();
  device.pendingPops = [firstPop, secondPop];
  let settled = false;
  const pending = createTerraSpecularIblGpuResources(device as unknown as GPUDevice, makePrecomputed())
    .finally(() => { settled = true; });

  await Promise.resolve();
  assert.deepEqual(device.popped, ['out-of-memory', 'validation']);
  assert.equal(device.stack.length, 0);
  assert.equal(settled, false);
  firstPop.resolve({ message: 'mock OOM' } as GPUError);
  secondPop.resolve(null);
  await assert.rejects(pending, /mock OOM/);
  assert.deepEqual(device.textures.map((texture) => texture.destroyed), [1, 1]);
});

test('a synchronous second texture allocation throw rolls back the first texture and scopes', async () => {
  const device = new MockDevice();
  device.createTextureThrowAt = 2;
  await assert.rejects(
    createTerraSpecularIblGpuResources(device as unknown as GPUDevice, makePrecomputed()),
    (error: unknown) => error instanceof TerraSpecularIblGpuError &&
      error.message.includes('createTexture failed') && error.cause instanceof Error,
  );
  assert.deepEqual(device.popped, ['out-of-memory', 'validation']);
  assert.equal(device.stack.length, 0);
  assert.equal(device.textures.length, 1);
  assert.equal(device.textures[0]!.destroyed, 1);
  assert.equal(device.writes.length, 0);
});

test('device loss destroys created candidate textures and prevents publishing them', async () => {
  const device = new MockDevice();
  const firstPop = deferred<GPUError | null>();
  const secondPop = deferred<GPUError | null>();
  device.pendingPops = [firstPop, secondPop];
  const pending = createTerraSpecularIblGpuResources(device as unknown as GPUDevice, makePrecomputed());
  await Promise.resolve();
  assert.equal(device.textures.length, 2);
  device.lose();
  await Promise.resolve();
  firstPop.resolve(null);
  secondPop.resolve(null);
  await assert.rejects(pending, /device was lost/);
  assert.deepEqual(device.textures.map((texture) => texture.destroyed), [1, 1]);
});

test('device loss after publish auto-disposes candidate resources', async () => {
  const device = new MockDevice();
  const resources = await createTerraSpecularIblGpuResources(device as unknown as GPUDevice, makePrecomputed());
  device.lose();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(resources.disposed, true);
  assert.deepEqual(device.textures.map((texture) => texture.destroyed), [1, 1]);
});
