import assert from 'node:assert/strict';
import test from 'node:test';
import { createTerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { buildStaticRendererGlb } from './terra-static-glb-renderer-fixture.ts';

interface Scope {
  readonly kind: string;
  deferredError?: Promise<GPUError | null>;
}
interface MockTexture {
  readonly label: string;
  destroyCount: number;
  destroy(): void;
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => { resolve = done; });
  return { promise, resolve };
}

function gpuFixture() {
  Object.defineProperties(globalThis, {
    GPUBufferUsage: { configurable: true, value: { MAP_READ: 1, COPY_SRC: 2, COPY_DST: 4, INDEX: 8, VERTEX: 16, UNIFORM: 32, STORAGE: 64 } },
    GPUTextureUsage: { configurable: true, value: { COPY_DST: 2, TEXTURE_BINDING: 4, RENDER_ATTACHMENT: 16 } },
    GPUShaderStage: { configurable: true, value: { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 } },
  });
  const scopes: Scope[] = [];
  const textures: MockTexture[] = [];
  let samplerCount = 0;
  let samplerThreeHadScope = false;
  const imageViewScopeDepths: number[] = [];
  let resolveInjectedOom: ((value: GPUError | null) => void) | undefined;
  let queueFenceCount = 0;
  const cleanupFence = deferred<void>();
  const lost = new Promise<GPUDeviceLostInfo>(() => {});
  const device = {
    limits: {
      maxBufferSize: 1 << 24,
      maxStorageBufferBindingSize: 1 << 23,
      maxUniformBufferBindingSize: 1 << 16,
      maxTextureDimension2D: 8192,
      maxVertexBuffers: 8,
      maxVertexAttributes: 16,
      maxVertexBufferArrayStride: 2048,
      maxColorAttachments: 8,
    },
    lost,
    queue: {
      writeBuffer() {},
      writeTexture() {},
      copyExternalImageToTexture() {},
      submit() {},
      onSubmittedWorkDone() {
        queueFenceCount += 1;
        return queueFenceCount === 2 ? cleanupFence.promise : Promise.resolve();
      },
    },
    pushErrorScope(kind: string) { scopes.push({ kind }); },
    popErrorScope() {
      const scope = scopes.pop();
      if (!scope) throw new Error('no mock GPU error scope');
      return scope.deferredError ?? Promise.resolve(null);
    },
    createBuffer(descriptor: GPUBufferDescriptor) {
      return {
        size: descriptor.size,
        getMappedRange() { return new ArrayBuffer(descriptor.size); },
        unmap() {},
        destroy() {},
      };
    },
    createTexture(descriptor: GPUTextureDescriptor) {
      const texture: MockTexture & { createView: () => GPUTextureView } = {
        label: descriptor.label ?? 'texture',
        destroyCount: 0,
        createView() {
          if (texture.label === 'Terra ImageBitmap Texture') imageViewScopeDepths.push(scopes.length);
          return {} as GPUTextureView;
        },
      };
      texture.destroy = () => { texture.destroyCount += 1; };
      textures.push(texture);
      return texture;
    },
    createSampler() {
      samplerCount += 1;
      if (samplerCount === 3) {
        const oom = scopes.find((scope) => scope.kind === 'out-of-memory');
        samplerThreeHadScope = oom !== undefined;
        if (!oom) throw new Error('per-texture sampler created outside error scope');
        const pending = deferred<GPUError | null>();
        resolveInjectedOom = pending.resolve;
        oom.deferredError = pending.promise;
      }
      return {} as GPUSampler;
    },
    createShaderModule() {
      return { async getCompilationInfo() { return { messages: [] }; } };
    },
    createBindGroupLayout() { return {} as GPUBindGroupLayout; },
    createPipelineLayout() { return {} as GPUPipelineLayout; },
    createBindGroup() { return {} as GPUBindGroup; },
    createRenderPipeline() { return {} as GPURenderPipeline; },
  } as unknown as GPUDevice;
  const context = {
    configure() {},
    unconfigure() {},
  } as unknown as GPUCanvasContext;
  const canvas = {
    clientWidth: 32,
    clientHeight: 32,
    width: 32,
    height: 32,
    getContext() { return context; },
  } as unknown as HTMLCanvasElement;
  return {
    device, context, canvas, textures, scopes,
    samplerThreeHadScope: () => samplerThreeHadScope,
    imageViewScopeDepths: () => imageViewScopeDepths,
    samplerCount: () => samplerCount,
    queueFenceCount: () => queueFenceCount,
    resolveInjectedOom: () => resolveInjectedOom?.({ message: 'injected deferred OOM' } as GPUError),
    resolveCleanupFence: () => cleanupFence.resolve(),
  };
}

test('per-texture base-color sampler is scoped and deferred OOM cleanup waits for queue completion', async () => {
  const previousDecoder = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  Object.defineProperty(globalThis, 'createImageBitmap', {
    configurable: true,
    value: async () => ({ width: 2, height: 2, close() {} } as ImageBitmap),
  });
  const gpu = gpuFixture();
  const renderer = await createTerraStaticGlbRenderer(gpu.canvas, {
    device: gpu.device,
    context: gpu.context,
    format: 'rgba8unorm',
  });
  let operationSettled = false;
  const operation = renderer.setScene(buildStaticRendererGlb({ texture: true }))
    .finally(() => { operationSettled = true; });
  try {
    for (let i = 0; i < 100 && gpu.samplerCount() < 3; i += 1) {
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
    assert.equal(gpu.samplerCount(), 3, 'fixture reaches the renderer per-texture sampler creation');
    assert.equal(gpu.samplerThreeHadScope(), true,
      'the actual per-texture sampler must be created inside validation/OOM scopes');
    assert.ok(gpu.imageViewScopeDepths().at(-1)! > 0,
      'the binding view for the uploaded image must be created inside validation/OOM scopes');
    assert.equal(operationSettled, false, 'setScene must await deferred scope results');

    gpu.resolveInjectedOom();
    for (let i = 0; i < 100 && gpu.queueFenceCount() < 2; i += 1) {
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
    assert.equal(gpu.queueFenceCount(), 2, 'OOM cleanup must wait for submitted upload work');
    const uploaded = gpu.textures.find((texture) => texture.label === 'Terra ImageBitmap Texture');
    assert.ok(uploaded);
    assert.equal(uploaded.destroyCount, 0, 'texture remains alive while the cleanup fence is pending');

    gpu.resolveCleanupFence();
    await assert.rejects(operation, /injected deferred OOM|Base-color texture upload failed/i);
    assert.equal(uploaded.destroyCount, 1, 'failed upload texture is destroyed after the cleanup fence');
    assert.equal(renderer.activeDrawCount, 0, 'failed candidate is never published');
  } finally {
    gpu.resolveInjectedOom();
    gpu.resolveCleanupFence();
    await operation.catch(() => undefined);
    await renderer.dispose();
    if (previousDecoder) Object.defineProperty(globalThis, 'createImageBitmap', previousDecoder);
    else Reflect.deleteProperty(globalThis, 'createImageBitmap');
  }
});
