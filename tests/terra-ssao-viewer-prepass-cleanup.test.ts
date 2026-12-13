import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraViewerSsaoPrepass,
  createTerraViewerSsaoSetup,
} from '../src/terra/postprocess/ssao-viewer-prepass.ts';

const limits = {
  maxTextureDimension2D: 8192,
  maxBufferSize: 1 << 28,
  maxUniformBufferBindingSize: 1 << 16,
  maxComputeWorkgroupsPerDimension: 65_535,
  maxSampledTexturesPerShaderStage: 16,
  maxStorageTexturesPerShaderStage: 4,
} as GPUSupportedLimits;

interface MockOptions {
  readonly failure?: 'pipeline' | 'visibility';
  readonly deferFirstPops?: number;
}
function mockDevice(options: MockOptions = {}) {
  Object.defineProperty(globalThis, 'GPUTextureUsage', {
    configurable: true,
    value: { COPY_SRC: 1, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 },
  });
  Object.defineProperty(globalThis, 'GPUBufferUsage', {
    configurable: true,
    value: { UNIFORM: 64, COPY_DST: 8 },
  });
  Object.defineProperty(globalThis, 'GPUShaderStage', {
    configurable: true,
    value: { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 },
  });

  const scopeStack: GPUErrorFilter[] = [];
  const poppedScopes: GPUErrorFilter[] = [];
  const deferred: Array<() => void> = [];
  let deferredRemaining = options.deferFirstPops ?? 0;
  const createdTextures: { destroyCalls: number; createView(): object; destroy(): void }[] = [];
  const createdBuffers: { destroyCalls: number; destroy(): void }[] = [];
  const syncFailure = new Error('forced synchronous SSAO creation failure');
  let failureUsed = false;
  const device = {
    limits,
    lost: new Promise<GPUDeviceLostInfo>(() => {}),
    pushErrorScope(filter: GPUErrorFilter) { scopeStack.push(filter); },
    popErrorScope() {
      const filter = scopeStack.pop();
      assert.ok(filter, 'scope pop must have a matching push');
      poppedScopes.push(filter);
      if (deferredRemaining > 0) {
        deferredRemaining -= 1;
        return new Promise<GPUError | null>((resolve) => deferred.push(() => resolve(null)));
      }
      return Promise.resolve(null);
    },
    createTexture(descriptor: GPUTextureDescriptor) {
      const texture = {
        descriptor,
        width: 4, height: 4, depthOrArrayLayers: 1, dimension: '2d',
        format: descriptor.format, usage: descriptor.usage, mipLevelCount: 1, sampleCount: 1,
        destroyCalls: 0,
        createView() { return {}; },
        destroy() { this.destroyCalls += 1; },
      };
      createdTextures.push(texture);
      return texture;
    },
    createBuffer(descriptor: GPUBufferDescriptor) {
      const buffer = { descriptor, destroyCalls: 0, destroy() { this.destroyCalls += 1; } };
      createdBuffers.push(buffer);
      return buffer;
    },
    createShaderModule() {
      return { async getCompilationInfo() { return { messages: [] }; } };
    },
    createComputePipeline() { return { getBindGroupLayout() { return {}; } }; },
    createBindGroupLayout() { return {}; },
    createPipelineLayout() { return {}; },
    createBindGroup(descriptor: GPUBindGroupDescriptor) {
      if (!failureUsed &&
          ((options.failure === 'visibility' && descriptor.label === 'Terra viewer SSAO visibility bind group'))) {
        failureUsed = true;
        throw syncFailure;
      }
      return {};
    },
    createRenderPipeline(descriptor: GPURenderPipelineDescriptor) {
      if (!failureUsed && options.failure === 'pipeline' &&
          descriptor.label === 'Terra viewer SSAO normal prepass') {
        failureUsed = true;
        throw syncFailure;
      }
      return {};
    },
  } as unknown as GPUDevice;
  return {
    device, scopeStack, poppedScopes, deferred, createdTextures, createdBuffers, syncFailure,
    deferNextPops(count: number) { deferredRemaining = count; },
    releaseDeferred() { for (const resolve of deferred.splice(0)) resolve(); },
  };
}

async function waitForDeferred(mock: ReturnType<typeof mockDevice>, count: number): Promise<void> {
  for (let attempt = 0; mock.deferred.length < count && attempt < 50; attempt += 1) {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
  assert.equal(mock.deferred.length, count, 'expected error-scope pops to be pending before resolving them');
}

test('prepass sync pipeline throw pops scopes and destroys every partial allocation', async () => {
  const mock = mockDevice({ failure: 'pipeline' });
  await assert.rejects(
    createTerraViewerSsaoPrepass(mock.device, {} as GPUBindGroupLayout, 4, 4),
    (error: unknown) => error === mock.syncFailure,
  );

  assert.deepEqual(mock.scopeStack, [], 'all pushed GPU scopes must be popped after synchronous throws');
  assert.deepEqual(mock.poppedScopes.slice(-2), ['validation', 'out-of-memory']);
  assert.equal(mock.createdTextures.length, 3, 'depth, normals, and SSAO output should have been allocated');
  assert.equal(mock.createdBuffers.length, 2, 'SSAO parameters and camera uniforms should have been allocated');
  for (const texture of mock.createdTextures) assert.equal(texture.destroyCalls, 1);
  for (const buffer of mock.createdBuffers) assert.equal(buffer.destroyCalls, 1);
});

test('visibility bind-group sync throw disposes the uncommitted prepass and pops its scope', async () => {
  const mock = mockDevice({ failure: 'visibility' });
  await assert.rejects(
    createTerraViewerSsaoSetup(mock.device, {} as GPUBindGroupLayout, {} as GPUBindGroupLayout, 4, 4),
    (error: unknown) => error === mock.syncFailure,
  );

  assert.deepEqual(mock.scopeStack, []);
  assert.equal(mock.poppedScopes.at(-1), 'validation');
  assert.equal(mock.createdTextures.length, 3);
  assert.equal(mock.createdBuffers.length, 2);
  for (const texture of mock.createdTextures) assert.equal(texture.destroyCalls, 1);
  for (const buffer of mock.createdBuffers) assert.equal(buffer.destroyCalls, 1);
});

test('concurrent prepass inits pop each allocation scope pair before awaiting either pop', async () => {
  const mock = mockDevice({ deferFirstPops: 4 });
  const first = createTerraViewerSsaoPrepass(mock.device, {} as GPUBindGroupLayout, 4, 4);

  await waitForDeferred(mock, 2);
  assert.deepEqual(mock.poppedScopes, ['validation', 'out-of-memory']);
  const second = createTerraViewerSsaoPrepass(mock.device, {} as GPUBindGroupLayout, 4, 4);

  await waitForDeferred(mock, 4);
  assert.deepEqual(mock.poppedScopes, [
    'validation', 'out-of-memory',
    'validation', 'out-of-memory',
  ]);
  assert.deepEqual(mock.scopeStack, [], 'deferred scope resolutions must not leave a scope on the device stack');

  const assertLastPops = (expected: GPUErrorFilter[]) => {
    assert.deepEqual(mock.poppedScopes.slice(-expected.length), expected);
  };
  mock.deferNextPops(4);
  mock.releaseDeferred();
  await waitForDeferred(mock, 4);
  assertLastPops(['out-of-memory', 'validation', 'out-of-memory', 'validation']);

  mock.deferNextPops(4);
  mock.releaseDeferred();
  await waitForDeferred(mock, 4);
  assertLastPops(['out-of-memory', 'validation', 'out-of-memory', 'validation']);

  mock.deferNextPops(4);
  mock.releaseDeferred();
  await waitForDeferred(mock, 4);
  assertLastPops(['validation', 'out-of-memory', 'validation', 'out-of-memory']);
  mock.releaseDeferred();

  const [firstPass, secondPass] = await Promise.all([first, second]);
  assert.deepEqual(mock.scopeStack, []);
  firstPass.dispose();
  secondPass.dispose();
  assert.equal(mock.createdTextures.length, 6);
  assert.equal(mock.createdBuffers.length, 4);
  for (const texture of mock.createdTextures) assert.equal(texture.destroyCalls, 1);
  for (const buffer of mock.createdBuffers) assert.equal(buffer.destroyCalls, 1);
});
