import assert from 'node:assert/strict';
import test from 'node:test';
import { createTerraTextureBloom } from '../src/terra/postprocess/bloom-texture.ts';

interface FakeTexture {
  width: number;
  height: number;
  format: GPUTextureFormat;
  usage: number;
  destroyed: number;
  label: string;
  createView(): GPUTextureView;
  destroy(): void;
}
interface DeferredPop {
  type: GPUErrorFilter;
  resolve(value: GPUError | null): void;
}

function mockDevice() {
  Object.defineProperty(globalThis, 'GPUBufferUsage', { configurable: true, value: { UNIFORM: 1, COPY_DST: 2 } });
  Object.defineProperty(globalThis, 'GPUTextureUsage', { configurable: true, value: { RENDER_ATTACHMENT: 1, TEXTURE_BINDING: 2, COPY_SRC: 4 } });
  Object.defineProperty(globalThis, 'GPUShaderStage', { configurable: true, value: { FRAGMENT: 2 } });
  const textures: FakeTexture[] = [];
  const buffers: { label: string; destroyed: number; destroy(): void }[] = [];
  const deferred: DeferredPop[] = [];
  const scopeStack: GPUErrorFilter[] = [];
  let nextWriteDefersScopes = false;
  let deferScopePops = false;
  const device: Partial<GPUDevice> = {
    limits: { maxTextureDimension2D: 8192 } as GPUSupportedLimits,
    queue: {
      writeBuffer() {
        if (nextWriteDefersScopes) { nextWriteDefersScopes = false; deferScopePops = true; }
      },
    } as unknown as GPUQueue,
    pushErrorScope(type: GPUErrorFilter) { scopeStack.push(type); },
    popErrorScope() {
      const type = scopeStack.pop() ?? 'validation';
      if (deferScopePops) {
        return new Promise<GPUError | null>((resolve) => { deferred.push({ type, resolve }); }) as Promise<GPUError | null>;
      }
      return Promise.resolve(null);
    },
    createShaderModule() {
      return { getCompilationInfo: async () => ({ messages: [] }) } as unknown as GPUShaderModule;
    },
    createBuffer(descriptor) {
      const buffer = { label: descriptor.label ?? '', destroyed: 0, destroy() { this.destroyed += 1; } };
      buffers.push(buffer);
      return buffer as unknown as GPUBuffer;
    },
    createBindGroupLayout() { return {} as GPUBindGroupLayout; },
    createPipelineLayout() { return {} as GPUPipelineLayout; },
    createRenderPipeline() { return {} as GPURenderPipeline; },
    createTexture(descriptor) {
      const size = descriptor.size as GPUExtent3D;
      const width = Array.isArray(size) ? size[0] as number : size.width ?? 0;
      const height = Array.isArray(size) ? size[1] as number : size.height ?? 0;
      const texture: FakeTexture = {
        width, height, format: descriptor.format, usage: descriptor.usage ?? 0, destroyed: 0,
        label: descriptor.label ?? '', createView: () => ({}) as GPUTextureView,
        destroy() { this.destroyed += 1; },
      };
      textures.push(texture);
      return texture as unknown as GPUTexture;
    },
    createBindGroup() { return {} as GPUBindGroup; },
  };
  return {
    device: device as GPUDevice,
    textures,
    buffers,
    deferNextResizeTargets() { nextWriteDefersScopes = true; },
    async waitForDeferred(count: number) {
      for (let i = 0; i < 50 && deferred.length < count; i += 1) await new Promise((resolve) => setTimeout(resolve, 0));
      assert.equal(deferred.length, count, 'both error scopes were popped');
    },
    resolveDeferred(filter: GPUErrorFilter, error: GPUError | null) {
      const pending = deferred.splice(0);
      deferScopePops = false;
      pending.forEach((entry) => entry.resolve(entry.type === filter ? error : null));
    },
  };
}
function source(device: GPUDevice, width: number, height: number): GPUTexture {
  return device.createTexture({
    size: [width, height], format: 'rgba16float',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
}
const options = { threshold: 1, knee: 0.5, radius: 2, intensity: 0.7 };

test('resize retains old targets until deferred OOM is known, then rolls back', async () => {
  const mock = mockDevice();
  const bloom = await createTerraTextureBloom(mock.device, 2, 2, source(mock.device, 2, 2), options);
  const oldOutput = bloom.outputTexture;
  const oldTargets = mock.textures.slice(1);
  const nextSource = source(mock.device, 4, 2);
  const candidateStart = mock.textures.length;
  mock.deferNextResizeTargets();
  const pending = bloom.resize(4, 2, nextSource);
  await mock.waitForDeferred(2);
  assert.equal(bloom.width, 2);
  assert.equal(bloom.outputTexture, oldOutput);
  assert.ok(oldTargets.every((texture) => texture.destroyed === 0));
  mock.resolveDeferred('out-of-memory', { message: 'delayed resize OOM' } as GPUOutOfMemoryError);
  await assert.rejects(pending, (error: unknown) => {
    const cause = (error as Error).cause as Error;
    assert.match(String(error), /resize candidate failed/);
    assert.equal(((cause as Error).cause as GPUOutOfMemoryError).message, 'delayed resize OOM');
    return true;
  });
  assert.equal(bloom.width, 2);
  assert.equal(bloom.outputTexture, oldOutput);
  assert.ok(oldTargets.every((texture) => texture.destroyed === 0));
  assert.ok(mock.textures.slice(candidateStart).every((texture) => texture.destroyed === 1));
  bloom.dispose();
});

test('resize retains old targets through deferred validation failure', async () => {
  const mock = mockDevice();
  const bloom = await createTerraTextureBloom(mock.device, 2, 2, source(mock.device, 2, 2), options);
  const oldOutput = bloom.outputTexture;
  const oldTargets = mock.textures.slice(1);
  mock.deferNextResizeTargets();
  const pending = bloom.resize(4, 2, source(mock.device, 4, 2));
  await mock.waitForDeferred(2);
  mock.resolveDeferred('validation', { message: 'delayed resize validation' } as GPUValidationError);
  await assert.rejects(pending, (error: unknown) => {
    const cause = (error as Error).cause as Error;
    assert.equal(((cause as Error).cause as GPUValidationError).message, 'delayed resize validation');
    return true;
  });
  assert.equal(bloom.width, 2);
  assert.equal(bloom.outputTexture, oldOutput);
  assert.ok(oldTargets.every((texture) => texture.destroyed === 0));
  bloom.dispose();
});

test('dispose during pending resize cleans both current and candidate resources', async () => {
  const mock = mockDevice();
  const bloom = await createTerraTextureBloom(mock.device, 2, 2, source(mock.device, 2, 2), options);
  const oldTargets = mock.textures.slice(1);
  const nextSource = source(mock.device, 4, 2);
  const candidateStart = mock.textures.length;
  mock.deferNextResizeTargets();
  const pending = bloom.resize(4, 2, nextSource);
  await mock.waitForDeferred(2);

  bloom.dispose();
  assert.ok(oldTargets.every((texture) => texture.destroyed === 1));
  mock.resolveDeferred('out-of-memory', null);
  await assert.rejects(pending, /disposed while resize was pending/);
  assert.ok(mock.textures.slice(candidateStart).every((texture) => texture.destroyed === 1));
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed === 1));
});

test('successful scoped resize swaps targets and releases previous textures', async () => {
  const mock = mockDevice();
  const bloom = await createTerraTextureBloom(mock.device, 2, 2, source(mock.device, 2, 2), options);
  const oldOutput = bloom.outputTexture;
  const oldTargets = mock.textures.slice(1);
  mock.deferNextResizeTargets();
  const pending = bloom.resize(4, 2, source(mock.device, 4, 2));
  await mock.waitForDeferred(2);
  assert.equal(bloom.outputTexture, oldOutput, 'swap waits until both GPU scopes resolve');
  mock.resolveDeferred('out-of-memory', null);
  await pending;
  assert.equal(bloom.width, 4);
  assert.equal(bloom.height, 2);
  assert.notEqual(bloom.outputTexture, oldOutput);
  assert.ok(oldTargets.every((texture) => texture.destroyed === 1));
  bloom.dispose();
});
