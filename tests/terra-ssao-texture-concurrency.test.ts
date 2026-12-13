import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraTextureSsaoGpuPass,
  TerraTextureSsaoGpuError,
  type TerraTextureSsaoProjection,
} from '../src/terra/postprocess/ssao-texture-gpu.ts';

const limits: GPUSupportedLimits = {
  maxTextureDimension2D: 8192,
  maxBufferSize: 1 << 28,
  maxUniformBufferBindingSize: 1 << 16,
  maxComputeWorkgroupsPerDimension: 65_535,
  maxSampledTexturesPerShaderStage: 16,
  maxStorageTexturesPerShaderStage: 4,
} as GPUSupportedLimits;

const projection: TerraTextureSsaoProjection = {
  projection: new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, -1 / 9, 0,
    0, 0, -1 / 9, 1,
  ]),
  inverseProjection: new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, -9, 0,
    0, 0, -1, 1,
  ]),
};
const options = { radius: 1, bias: 0.01, sampleRadiusPixels: 1, intensity: 1 };

interface MockScope {
  readonly filter: GPUErrorFilter;
  error: GPUError | null;
}
interface PendingPop {
  readonly filter: GPUErrorFilter;
  readonly error: GPUError | null;
  resolve(): void;
}

function mockGpu(options: { readonly failFirstTexture?: GPUError; readonly deferPops?: boolean } = {}) {
  Object.defineProperty(globalThis, 'GPUTextureUsage', {
    configurable: true,
    value: { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8 },
  });
  Object.defineProperty(globalThis, 'GPUBufferUsage', {
    configurable: true,
    value: { UNIFORM: 64, COPY_DST: 8 },
  });
  const stack: MockScope[] = [];
  const pendingPops: PendingPop[] = [];
  const popOrder: GPUErrorFilter[] = [];
  const events: string[] = [];
  const createdBuffers: { destroyCalls: number; destroy(): void }[] = [];
  const createdTextures: { destroyCalls: number; destroy(): void }[] = [];
  let textureCreations = 0;
  let failFirstTexture = options.failFirstTexture;
  const inputTexture = (format: GPUTextureFormat, width = 4): GPUTexture => {
    let destroyed = false;
    return {
      width, height: 4, depthOrArrayLayers: 1, dimension: '2d', format,
      usage: GPUTextureUsage.TEXTURE_BINDING, mipLevelCount: 1, sampleCount: 1,
      createView() {
        if (destroyed) throw new Error('createView on destroyed caller texture');
        return {} as GPUTextureView;
      },
      destroy() { destroyed = true; },
    } as unknown as GPUTexture;
  };
  const capture = (filter: GPUErrorFilter, error: GPUError): void => {
    for (let index = stack.length - 1; index >= 0; index -= 1) {
      if (stack[index]!.filter === filter) {
        stack[index]!.error ??= error;
        return;
      }
    }
  };
  const lost = new Promise<GPUDeviceLostInfo>(() => {});
  const device = {
    limits,
    lost,
    pushErrorScope(filter: GPUErrorFilter) { stack.push({ filter, error: null }); },
    popErrorScope() {
      const scope = stack.pop()!;
      popOrder.push(scope.filter);
      if (!options.deferPops) return Promise.resolve(scope.error);
      return new Promise<GPUError | null>((resolve) => {
        pendingPops.push({
          filter: scope.filter,
          error: scope.error,
          resolve: () => resolve(scope.error),
        });
      });
    },
    createBuffer() {
      const buffer = { destroyCalls: 0, destroy() { this.destroyCalls += 1; } };
      createdBuffers.push(buffer);
      return buffer;
    },
    createTexture(descriptor: GPUTextureDescriptor) {
      textureCreations += 1;
      if (textureCreations === 1 && failFirstTexture) {
        capture('validation', failFirstTexture);
        failFirstTexture = undefined;
      }
      const texture = {
        descriptor, destroyCalls: 0,
        createView() { return {} as GPUTextureView; },
        destroy() { this.destroyCalls += 1; },
      };
      createdTextures.push(texture);
      return texture;
    },
    createShaderModule() {
      return { async getCompilationInfo() { return { messages: [] }; } };
    },
    createComputePipeline() { return { getBindGroupLayout() { return {}; } }; },
    createBindGroup() { return {}; },
    queue: {
      writeBuffer() { events.push('writeBuffer'); },
      submit() { events.push('submit'); },
    },
    createCommandEncoder() {
      events.push('encoder');
      return {
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups(x: number, y: number) { events.push('dispatch:' + x + ':' + y); },
            end() {},
          };
        },
        finish() { return {}; },
      };
    },
  } as unknown as GPUDevice;
  return {
    device,
    stack,
    pendingPops,
    popOrder,
    events,
    createdBuffers,
    createdTextures,
    depth: inputTexture('depth32float'),
    normal: inputTexture('rgba16float'),
    malformedTexture: inputTexture('rgba8unorm'),
    mismatchedTexture: inputTexture('rgba16float', 3),
    destroyInput(texture: GPUTexture) { texture.destroy(); },
  };
}

async function waitForPops(mock: ReturnType<typeof mockGpu>, count: number): Promise<void> {
  for (let attempt = 0; mock.pendingPops.length < count && attempt < 40; attempt += 1) {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
  assert.equal(mock.pendingPops.length, count, 'expected all current GPU error scopes to be popped before awaiting');
}
function releasePops(mock: ReturnType<typeof mockGpu>): void {
  const pending = mock.pendingPops.splice(0);
  for (const pop of pending) pop.resolve();
}

test('parallel initializations on separate devices keep error scopes isolated', async () => {
  const firstDeviceError = new Error('first device validation error') as GPUError;
  const first = mockGpu({ failFirstTexture: firstDeviceError, deferPops: true });
  const second = mockGpu({ deferPops: true });
  const firstPromise = createTerraTextureSsaoGpuPass(first.device, {
    width: 4, height: 4, depthTexture: first.depth, normalTexture: first.normal,
  });
  const secondPromise = createTerraTextureSsaoGpuPass(second.device, {
    width: 4, height: 4, depthTexture: second.depth, normalTexture: second.normal,
  });
  const firstResult = firstPromise.then(
    (value) => ({ ok: true as const, value }),
    (error: unknown) => ({ ok: false as const, error }),
  );
  const secondResult = secondPromise.then(
    (value) => ({ ok: true as const, value }),
    (error: unknown) => ({ ok: false as const, error }),
  );

  await Promise.all([waitForPops(first, 2), waitForPops(second, 2)]);
  assert.deepEqual(first.popOrder, ['out-of-memory', 'validation']);
  assert.deepEqual(second.popOrder, ['out-of-memory', 'validation']);
  assert.equal(first.stack.length, 0);
  assert.equal(second.stack.length, 0);
  releasePops(first);
  releasePops(second);

  const failed = await firstResult;
  assert.equal(failed.ok, false);
  if (!failed.ok) {
    assert.ok(failed.error instanceof TerraTextureSsaoGpuError);
    assert.equal(failed.error.cause, firstDeviceError);
  }

  await waitForPops(second, 2);
  assert.deepEqual(second.popOrder, ['out-of-memory', 'validation', 'out-of-memory', 'validation']);
  assert.equal(second.stack.length, 0);
  releasePops(second);
  const success = await secondResult;
  assert.equal(success.ok, true);
  if (success.ok) success.value.dispose();
});

test('rejects destroyed, dimension-mismatched and wrong-format caller textures', async () => {
  const destroyed = mockGpu();
  destroyed.destroyInput(destroyed.normal);
  await assert.rejects(
    createTerraTextureSsaoGpuPass(destroyed.device, {
      width: 4, height: 4, depthTexture: destroyed.depth, normalTexture: destroyed.normal,
    }),
    (error: unknown) => {
      assert.ok(error instanceof TerraTextureSsaoGpuError);
      assert.match(String(error.cause), /destroyed caller texture/);
      return true;
    },
  );
  assert.equal(destroyed.stack.length, 0);
  assert.ok(destroyed.createdBuffers.every((buffer) => buffer.destroyCalls === 1));
  assert.ok(destroyed.createdTextures.every((texture) => texture.destroyCalls === 1));

  for (const invalidNormal of [destroyed.mismatchedTexture, destroyed.malformedTexture]) {
    const mock = mockGpu();
    await assert.rejects(createTerraTextureSsaoGpuPass(mock.device, {
      width: 4, height: 4, depthTexture: mock.depth, normalTexture: invalidNormal,
    }), /unsupported format|matching single-sample/);
    assert.equal(mock.createdBuffers.length, 0);
    assert.equal(mock.createdTextures.length, 0);
  }
});

test('queue writes and dispatch precede the caller consumer submit; output is shared across encodes', async () => {
  const mock = mockGpu();
  const pass = await createTerraTextureSsaoGpuPass(mock.device, {
    width: 4, height: 4, depthTexture: mock.depth, normalTexture: mock.normal,
  });
  mock.events.length = 0;

  const outputA = pass.encode(projection, options);
  // A queue consumer of outputA must be submitted before encode B overwrites it.
  mock.device.queue.submit([]);
  const outputB = pass.encode(projection, options);

  assert.equal(outputA, outputB);
  assert.equal(outputA, pass.outputTexture);
  assert.deepEqual(mock.events, [
    'writeBuffer', 'encoder', 'dispatch:1:1', 'submit', 'submit',
    'writeBuffer', 'encoder', 'dispatch:1:1', 'submit',
  ]);
  pass.dispose();
});
