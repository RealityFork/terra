import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraGltfClearcoatTextureOwner,
  replaceTerraGltfClearcoatTextureOwner,
  TerraGltfClearcoatTextureOwnerError,
} from '../src/terra/gltf/materials/gltf-clearcoat-texture-owner.ts';
import type { GltfImageResolution, GltfTextureImageDescriptor } from '../src/terra/gltf/gltf-images.ts';
import type { GltfClearcoatTextureMaterialInput } from '../src/terra/gltf/materials/gltf-clearcoat-texture-pbr.ts';

interface TextureRecord {
  readonly descriptor: GPUTextureDescriptor;
  readonly destroyed: { value: number };
}

function image(width: number, height: number): ImageBitmap {
  return { width, height } as unknown as ImageBitmap;
}

function resolution(
  entries: readonly { readonly width: number; readonly height: number; readonly sampler?: Record<string, number> }[],
): GltfImageResolution {
  const textures = entries.map((entry, textureIndex) => ({
    textureIndex,
    imageIndex: textureIndex,
    image: image(entry.width, entry.height),
    samplerIndex: null,
    sampler: {
      source: Object.freeze({ ...(entry.sampler ?? {}) }),
      effective: Object.freeze({
        magFilter: 9729 as const,
        minFilter: (entry.sampler?.minFilter ?? 'auto') as 9728 | 9729 | 9984 | 9985 | 9986 | 9987 | 'auto',
        wrapS: 10497 as const,
        wrapT: 10497 as const,
      }),
    },
  } satisfies GltfTextureImageDescriptor));
  return { textures, images: new Map(), dispose() {} };
}

function material(indices: readonly [number | null, number | null, number | null]): GltfClearcoatTextureMaterialInput {
  const slot = (textureIndex: number | null, channel: 'r' | 'g' | 'rgb') => textureIndex === null ? null : ({
    textureIndex,
    texCoord: 0 as const,
    colorSpace: 'linear' as const,
    channel,
    transform: { offset: [0, 0] as const, rotation: 0, scale: [1, 1] as const, texCoord: 0 },
  });
  return {
    sourceIndex: 0,
    clearcoatFactor: 1,
    clearcoatRoughnessFactor: 1,
    clearcoatNormalScale: 1,
    textures: {
      clearcoat: slot(indices[0], 'r'),
      roughness: slot(indices[1], 'g'),
      normal: slot(indices[2], 'rgb'),
    },
    abiBytes: 112,
  };
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((ok, fail) => { resolve = ok; reject = fail; });
  return { promise, resolve, reject };
}

function mockDevice() {
  const createdTextures: TextureRecord[] = [];
  const samplerDescriptors: GPUSamplerDescriptor[] = [];
  const buffers: { destroy(): void }[] = [];
  const scopes: string[] = [];
  let failTextureAt = -1;
  let lostResolve!: (value: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => { lostResolve = resolve; });
  let fence: Promise<void> = Promise.resolve();
  const device = {
    limits: { maxTextureDimension2D: 4096 },
    lost,
    pushErrorScope(type: string) { scopes.push(type); },
    popErrorScope() {
      scopes.pop();
      return Promise.resolve(null);
    },
    createSampler(descriptor: GPUSamplerDescriptor) {
      samplerDescriptors.push(descriptor);
      return { descriptor } as unknown as GPUSampler;
    },
    createTexture(descriptor: GPUTextureDescriptor) {
      if (createdTextures.length === failTextureAt) throw new Error('injected texture allocation failure');
      const destroyed = { value: 0 };
      const record = { descriptor, destroyed };
      createdTextures.push(record);
      return {
        width: (descriptor.size as GPUExtent3DStrict).width,
        height: (descriptor.size as GPUExtent3DStrict).height,
        format: descriptor.format,
        createView(viewDescriptor?: GPUTextureViewDescriptor) { return { viewDescriptor } as unknown as GPUTextureView; },
        destroy() { destroyed.value += 1; },
      } as unknown as GPUTexture;
    },
    createShaderModule() { return {} as GPUShaderModule; },
    createBindGroupLayout() { return {} as GPUBindGroupLayout; },
    createPipelineLayout() { return {} as GPUPipelineLayout; },
    createRenderPipeline() { return {} as GPURenderPipeline; },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          return { setPipeline() {}, setBindGroup() {}, draw() {}, end() {} } as unknown as GPURenderPassEncoder;
        },
        finish() { return {} as GPUCommandBuffer; },
      } as unknown as GPUCommandEncoder;
    },
    createBuffer(descriptor: GPUBufferDescriptor) {
      const record = { destroy() {} };
      buffers.push(record);
      return { ...record, size: descriptor.size } as unknown as GPUBuffer;
    },
    createBindGroup() { return {} as GPUBindGroup; },
    queue: {
      copyExternalImageToTexture() {},
      writeBuffer() {},
      submit() {},
      onSubmittedWorkDone() { return fence; },
    },
  } as unknown as GPUDevice;
  return {
    device,
    createdTextures,
    samplerDescriptors,
    buffers,
    setFailTextureAt(index: number) { failTextureAt = index; },
    setFence(value: Promise<void>) { fence = value; },
    lose() { lostResolve({ reason: 'unknown', message: 'test loss' } as GPUDeviceLostInfo); },
  };
}

test('owner preflights aggregate storage, uploads linear maps independently and selects each mip policy', async () => {
  const mock = mockDevice();
  const sources = resolution([
    { width: 2, height: 2, sampler: { minFilter: 9729, magFilter: 9728, wrapS: 33071 } },
    { width: 2, height: 2, sampler: { minFilter: 9987, magFilter: 9729, wrapT: 33648 } },
    { width: 2, height: 2, sampler: { minFilter: 9984, magFilter: 9728 } },
  ]);
  const owner = await createTerraGltfClearcoatTextureOwner(mock.device, sources, [material([0, 1, 2])], {
    maxGpuBytes: 88,
  });
  assert.equal(owner.textureCount, 3);
  assert.equal(owner.gpuByteLength, 88); // 16 + (20 texel + 16 transient) + (20 + 16)
  assert.deepEqual(mock.createdTextures.map(({ descriptor }) => [descriptor.format, descriptor.mipLevelCount]), [
    ['rgba8unorm', 1], ['rgba8unorm', 2], ['rgba8unorm', 2],
  ]);
  assert.deepEqual(mock.samplerDescriptors.map((sampler) => [
    sampler.minFilter, sampler.magFilter, sampler.mipmapFilter, sampler.addressModeU, sampler.addressModeV,
  ]), [
    ['linear', 'nearest', 'nearest', 'clamp-to-edge', 'repeat'],
    ['linear', 'linear', 'linear', 'repeat', 'mirror-repeat'],
    ['nearest', 'nearest', 'nearest', 'repeat', 'repeat'],
  ]);
  assert.equal(owner.getTexture(0).format, 'rgba8unorm');
  owner.dispose();
  owner.dispose();
  assert.deepEqual(mock.createdTextures.map((record) => record.destroyed.value), [1, 1, 1]);
});

test('aggregate cap rejects before texture allocation', async () => {
  const mock = mockDevice();
  await assert.rejects(
    createTerraGltfClearcoatTextureOwner(mock.device, resolution([{ width: 4, height: 4 }]), [material([0, null, null])], {
      maxGpuBytes: 63,
    }),
    TerraGltfClearcoatTextureOwnerError,
  );
  assert.equal(mock.createdTextures.length, 0);
});

test('replacement budget includes both the active owner and candidate before allocation', async () => {
  const mock = mockDevice();
  const oldOwner = await createTerraGltfClearcoatTextureOwner(
    mock.device, resolution([{ width: 1, height: 1 }]), [material([0, null, null])],
  );
  assert.equal(oldOwner.gpuByteLength, 4);
  await assert.rejects(
    replaceTerraGltfClearcoatTextureOwner(
      mock.device, oldOwner, resolution([{ width: 1, height: 1 }]), [material([0, null, null])],
      { maxGpuBytes: 7 },
    ),
    /transaction peak 8 bytes exceeds configured maxGpuBytes 7/,
  );
  assert.equal(mock.createdTextures.length, 1);
  assert.equal(oldOwner.isDisposed, false);
  oldOwner.dispose();
});

test('candidate upload failure rolls back partial resources and preserves previous owner', async () => {
  const mock = mockDevice();
  const oldOwner = await createTerraGltfClearcoatTextureOwner(
    mock.device, resolution([{ width: 1, height: 1 }]), [material([0, null, null])],
  );
  const oldTexture = mock.createdTextures[0]!;
  mock.setFailTextureAt(2); // candidate texture 0 succeeds; candidate texture 1 throws.
  await assert.rejects(
    replaceTerraGltfClearcoatTextureOwner(
      mock.device, oldOwner, resolution([{ width: 1, height: 1 }, { width: 1, height: 1 }]),
      [material([0, 1, null])],
    ),
    /injected texture allocation failure/,
  );
  assert.equal(oldOwner.isDisposed, false);
  assert.equal(oldTexture.destroyed.value, 0);
  assert.equal(mock.createdTextures[1]!.destroyed.value, 1);
});

test('replacement fences old textures; device loss invalidates and destroys the active set', async () => {
  const mock = mockDevice();
  const oldOwner = await createTerraGltfClearcoatTextureOwner(
    mock.device, resolution([{ width: 1, height: 1 }]), [material([0, null, null])],
  );
  const oldTexture = mock.createdTextures[0]!;
  const fence = deferred<void>();
  mock.setFence(fence.promise);
  const replacement = replaceTerraGltfClearcoatTextureOwner(
    mock.device, oldOwner, resolution([{ width: 1, height: 1 }]), [material([0, null, null])],
  );
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(oldTexture.destroyed.value, 0);
  fence.resolve();
  const newOwner = await replacement;
  assert.equal(oldTexture.destroyed.value, 1);
  assert.equal(newOwner.isDisposed, false);

  const activeTexture = mock.createdTextures[1]!;
  mock.lose();
  await Promise.resolve();
  assert.equal(newOwner.isDeviceLost, true);
  assert.equal(activeTexture.destroyed.value, 1);
  assert.throws(() => newOwner.getTexture(0), TerraGltfClearcoatTextureOwnerError);
  newOwner.dispose();
});
