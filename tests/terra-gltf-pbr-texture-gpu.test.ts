import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { resolveGltfTextureImages } from '../src/terra/gltf/gltf-images.ts';
import {
  createGltfPbrMaterialTextureSet,
  estimateGltfPbrMaterialTextureSetBytes,
  GltfPbrTextureGpuError,
  resolveGltfPbrEffectiveTextureParameters,
} from '../src/terra/gltf/materials/gltf-pbr-texture-gpu.ts';
import { ktx2LevelLayout, type BasisTextureTranscoder, type Ktx2BasisTexture } from '../src/terra/materials/ktx2.ts';
import { buildGltfPbrTextureGlb } from './terra-gltf-pbr-texture-fixture.ts';

function fakeBitmap(width = 1, height = 1): ImageBitmap {
  return { width, height, close() {} } as unknown as ImageBitmap;
}

function mockDevice(overrides: Record<string, unknown> = {}) {
  Object.defineProperties(globalThis, {
    GPUBufferUsage: { configurable: true, value: { COPY_DST: 8, UNIFORM: 64 } },
    GPUShaderStage: { configurable: true, value: { FRAGMENT: 2 } },
  });
  const textures: Array<{ descriptor: GPUTextureDescriptor; destroyed: number; view: unknown }> = [];
  const samplers: GPUSamplerDescriptor[] = [];
  const copies: GPUTexture[] = [];
  const scope: string[] = [];
  const device: any = {
    limits: { maxTextureDimension2D: 4096 },
    lost: new Promise(() => {}),
    queue: {
      copyExternalImageToTexture(_source: unknown, destination: { texture: GPUTexture }) {
        copies.push(destination.texture);
      },
      writeBuffer() {},
      submit() {},
      onSubmittedWorkDone: async () => {},
    },
    pushErrorScope(kind: string) { scope.push(kind); },
    popErrorScope() {
      scope.pop();
      return Promise.resolve(null);
    },
    createSampler(descriptor: GPUSamplerDescriptor) {
      samplers.push(descriptor);
      return { descriptor };
    },
    createTexture(descriptor: GPUTextureDescriptor) {
      const resource = {
        descriptor,
        destroyed: 0,
        view: { descriptor: undefined as unknown },
        createView(viewDescriptor: unknown) {
          this.view = { descriptor: viewDescriptor };
          return this.view;
        },
        destroy() { this.destroyed += 1; },
      };
      textures.push(resource);
      return resource;
    },
    createShaderModule() { return { getCompilationInfo: async () => ({ messages: [] }) }; },
    createBindGroupLayout() { return {}; },
    createPipelineLayout() { return {}; },
    createRenderPipeline() { return {}; },
    createBuffer() { return { destroy() {} }; },
    createBindGroup() { return {}; },
    createCommandEncoder() {
      return {
        beginRenderPass() { return { setPipeline() {}, setBindGroup() {}, draw() {}, end() {} }; },
        finish() { return {}; },
      };
    },
    ...overrides,
  };
  return { device, textures, samplers, copies, scope };
}

async function resolveFixture() {
  const bytes = buildGltfPbrTextureGlb();
  const parsed = parseGLB(bytes);
  const scene = parseStaticGLB(bytes, { textureHandling: 'external' });
  const materials = resolveGltfMaterialDescriptors(parsed.json, 3);
  const images = await resolveGltfTextureImages(
    parsed.json as any,
    parsed.bin ? [parsed.bin] : [],
    {
      maxImageBytes: 4096,
      createImageBitmap: async () => fakeBitmap(),
    },
  );
  return {
    parsed,
    material: materials.materials[0]!,
    primitive: scene.primitives[0]!,
    images,
  };
}

test('actual GLB texture infos resolve linear channel semantics and independent samplers', async () => {
  const { material, primitive, images } = await resolveFixture();
  try {
    const mock = mockDevice();
    const result = await createGltfPbrMaterialTextureSet(mock.device, material, images, { primitive });
    assert.equal(result.sourceMaterialIndex, 0);
    assert.deepEqual(result.metallicRoughness && {
      textureIndex: result.metallicRoughness.binding.textureIndex,
      colorSpace: result.metallicRoughness.binding.colorSpace,
      metallicChannel: result.metallicRoughness.metallicChannel,
      roughnessChannel: result.metallicRoughness.roughnessChannel,
    }, {
      textureIndex: 0, colorSpace: 'linear', metallicChannel: 'b', roughnessChannel: 'g',
    });
    assert.deepEqual(result.normal && {
      textureIndex: result.normal.binding.textureIndex,
      channels: result.normal.channels,
      coordinateSpace: result.normal.coordinateSpace,
      scale: result.normal.scale,
    }, { textureIndex: 1, channels: 'rgb', coordinateSpace: 'tangent', scale: 0.5 });
    assert.deepEqual(result.occlusion && {
      textureIndex: result.occlusion.binding.textureIndex,
      channel: result.occlusion.channel,
      strength: result.occlusion.strength,
    }, { textureIndex: 2, channel: 'r', strength: 0.25 });
    assert.equal(mock.textures.length, 3);
    assert.equal(mock.samplers.length, 3);
    assert.notEqual(result.metallicRoughness!.binding.texture.sampler, result.normal!.binding.texture.sampler);
    assert.notEqual(result.normal!.binding.texture.sampler, result.occlusion!.binding.texture.sampler);
    assert.equal(result.metallicRoughness!.binding.texture.format, 'rgba8unorm');
    assert.equal(result.normal!.binding.texture.format, 'rgba8unorm');
    assert.deepEqual(mock.samplers.map((sampler) => sampler.addressModeU), [
      'clamp-to-edge', 'mirror-repeat', 'repeat',
    ]);
    assert.deepEqual(mock.samplers.map((sampler) => sampler.magFilter), [
      'nearest', 'linear', 'nearest',
    ]);
    assert.equal(result.byteSize, 12);
    await result.dispose();
    await result.dispose();
    assert.deepEqual(mock.textures.map((texture) => texture.destroyed), [1, 1, 1]);
  } finally {
    images.dispose();
  }
});

test('CPU oracle applies metallic B, roughness G, tangent normal scale and occlusion R strength', async () => {
  const { material, images } = await resolveFixture();
  try {
    const resolved = resolveGltfPbrEffectiveTextureParameters(material, {
      metallicRoughnessRgb: [0.2, 102 / 255, 179 / 255],
      normalRgb: [128 / 255, 191 / 255, 1],
      occlusionR: 51 / 255,
    });
    assert.equal(resolved.metallic, Math.fround(Math.fround(0.8) * Math.fround(179 / 255)));
    assert.equal(resolved.roughness, Math.fround(Math.fround(0.5) * Math.fround(102 / 255)));
    assert.ok(resolved.tangentNormal);
    assert.ok(Math.abs(Math.hypot(...resolved.tangentNormal) - 1) < 1e-6);
    assert.equal(resolved.occlusion, Math.fround(1 + Math.fround(0.25) * (Math.fround(51 / 255) - 1)));
    assert.throws(() => resolveGltfPbrEffectiveTextureParameters(material, {
      metallicRoughnessRgb: [0.2, 0.4, 0.7],
      normalRgb: [0.5, 0.5, 0.5],
      occlusionR: 0.2,
    }), /cannot be normalized/);
  } finally {
    images.dispose();
  }
});

test('rejects unsupported UV sets, transformed coordinates and non-linear semantics before GPU allocation', async () => {
  const { material, primitive, images } = await resolveFixture();
  try {
    const mock = mockDevice();
    await assert.rejects(() => createGltfPbrMaterialTextureSet(mock.device, material, images), /primitive.*required/);
    await assert.rejects(() => createGltfPbrMaterialTextureSet(mock.device, material, images, { primitive: { ...primitive, materialIndex: 1 } }), /primitive.materialIndex.*match/);
    await assert.rejects(() => createGltfPbrMaterialTextureSet(mock.device, material, images, { primitive: { ...primitive, attributes: {} } }), /primitive.TEXCOORD_0/);
    const badUv = {
      ...material,
      textures: {
        ...material.textures,
        metallicRoughness: { ...material.textures.metallicRoughness!, texCoord: 1 },
      },
    };
    await assert.rejects(() => createGltfPbrMaterialTextureSet(mock.device, badUv, images, { primitive }), /only TEXCOORD_0/);
    const transformed = {
      ...material,
      textures: {
        ...material.textures,
        normal: {
          ...material.textures.normal!,
          textureTransform: { offset: [0, 0], rotation: 0, scale: [1, 1], texCoord: 0 },
        },
      },
    };
    await assert.rejects(() => createGltfPbrMaterialTextureSet(mock.device, transformed as any, images, { primitive }), /KHR_texture_transform is unsupported/);
    const srgb = {
      ...material,
      textures: {
        ...material.textures,
        occlusion: { ...material.textures.occlusion!, colorSpace: 'srgb' },
      },
    };
    await assert.rejects(() => createGltfPbrMaterialTextureSet(mock.device, srgb as any, images, { primitive }), /colorSpace.*linear/);
    assert.equal(mock.textures.length, 0);
    assert.equal(mock.samplers.length, 0);
  } finally {
    images.dispose();
  }
});

test('AO-only UV1 upload contract validates the real stream and preserves strict defaults and caps', async () => {
  const { material, primitive, images } = await resolveFixture();
  try {
    const aoOnly = { ...material, textures: { ...material.textures, baseColor: null, metallicRoughness: null, normal: null, emissive: null } };
    const sourceUv = primitive.attributes.TEXCOORD_0!;
    const uv1Primitive = { ...primitive, attributes: { TEXCOORD_1: sourceUv } };
    const mock = mockDevice();
    const explicit = { primitive: uv1Primitive, occlusionOnlyUsesUv1: true } as const;
    assert.throws(() => estimateGltfPbrMaterialTextureSetBytes(aoOnly, images, { primitive: uv1Primitive }), /TEXCOORD_0/);
    await assert.rejects(() => createGltfPbrMaterialTextureSet(mock.device, aoOnly, images, { primitive: uv1Primitive }), /TEXCOORD_0/);
    const estimated = estimateGltfPbrMaterialTextureSetBytes(aoOnly, images, explicit);
    const result = await createGltfPbrMaterialTextureSet(mock.device, aoOnly, images, explicit);
    assert.equal(result.byteSize, estimated);
    assert.ok(result.occlusion);
    assert.equal(result.occlusion.binding.texCoord, 0, 'upload binding is not the effective shader UV selector');
    await result.dispose();
    for (const type of [5121, 5123]) {
      const uv = { ...sourceUv, componentType: type, normalized: true,
        values: Float64Array.from(sourceUv.values, () => .5) };
      assert.equal(estimateGltfPbrMaterialTextureSetBytes(aoOnly, images,
        { primitive: { ...uv1Primitive, attributes: { TEXCOORD_1: uv } }, occlusionOnlyUsesUv1: true }), estimated);
    }
    const bad = (uv: typeof sourceUv | undefined) => ({ ...uv1Primitive, attributes: uv ? { TEXCOORD_1: uv } : {} });
    for (const invalid of [undefined, { ...sourceUv, count: sourceUv.count + 1 },
      { ...sourceUv, componentType: 5120, normalized: true },
      { ...sourceUv, values: Float64Array.from(sourceUv.values, () => NaN) },
      { ...sourceUv, componentType: 5121, normalized: true, values: Float64Array.from(sourceUv.values, () => 2) }]) {
      assert.throws(() => estimateGltfPbrMaterialTextureSetBytes(aoOnly, images,
        { primitive: bad(invalid), occlusionOnlyUsesUv1: true }), /TEXCOORD_1/);
      await assert.rejects(() => createGltfPbrMaterialTextureSet(mock.device, aoOnly, images,
        { primitive: bad(invalid), occlusionOnlyUsesUv1: true }), /TEXCOORD_1/);
    }
    assert.throws(() => estimateGltfPbrMaterialTextureSetBytes(material, images, explicit), /only an occlusion texture/);
    assert.throws(() => estimateGltfPbrMaterialTextureSetBytes(aoOnly, images,
      { ...explicit, estimateUnusedTexCoords: true }), /selected material/);
    await assert.rejects(() => createGltfPbrMaterialTextureSet(mock.device, aoOnly, images,
      { ...explicit, maxTextureBytes: estimated - 1 }), /exceeds maxTextureBytes/);
    await assert.rejects(() => createGltfPbrMaterialTextureSet(mock.device, aoOnly, images,
      { ...explicit, primitive: { ...uv1Primitive, materialIndex: 1 } }), /primitive.materialIndex/);
    assert.equal(mock.textures.length, 1, 'invalid inputs and over-budget plans allocate nothing');
  } finally { images.dispose(); }
});

test('aggregate byte cap rejects before any GPU allocation', async () => {
  const { material, primitive, images } = await resolveFixture();
  try {
    const mock = mockDevice();
    await assert.rejects(
      () => createGltfPbrMaterialTextureSet(mock.device, material, images, { maxTextureBytes: 11, primitive }),
      /exceeds maxTextureBytes/,
    );
    assert.equal(mock.textures.length, 0);
  } finally {
    images.dispose();
  }
});

test('device loss during the first upload destroys the candidate and suppresses later slot uploads', async () => {
  const { material, primitive, images } = await resolveFixture();
  try {
    let lose!: (info: { message: string }) => void;
    const lost = new Promise<{ message: string }>((resolve) => { lose = resolve; });
    let copyCount = 0;
    const mock = mockDevice({
      lost,
      queue: {
        copyExternalImageToTexture(_source: unknown, destination: { texture: GPUTexture }) {
          mock.copies.push(destination.texture);
          copyCount += 1;
          if (copyCount === 1) lose({ message: 'loss during upload' });
        },
        onSubmittedWorkDone: async () => {},
      },
    });
    await assert.rejects(
      () => createGltfPbrMaterialTextureSet(mock.device, material, images, { primitive }),
      /device was lost during texture preparation/,
    );
    assert.equal(mock.textures.length, 1);
    assert.deepEqual(mock.textures.map((texture) => texture.destroyed), [1]);
    assert.equal(mock.copies.length, 1);
  } finally {
    images.dispose();
  }
});

test('failed later upload destroys earlier candidate textures and does not leak error scopes', async () => {
  const { material, primitive, images } = await resolveFixture();
  try {
    let count = 0;
    const candidateTextures: Array<{ destroyed: number }> = [];
    const mock = mockDevice({
      createTexture(descriptor: GPUTextureDescriptor) {
        count += 1;
        if (count === 2) throw new Error('injected second texture allocation failure');
        const resource = {
          descriptor,
          destroyed: 0,
          createView() { return {}; },
          destroy() { this.destroyed += 1; },
        };
        candidateTextures.push(resource);
        return resource;
      },
    });
    await assert.rejects(
      () => createGltfPbrMaterialTextureSet(mock.device, material, images, { primitive }),
      (error: unknown) => error instanceof GltfPbrTextureGpuError && /injected second texture allocation failure/.test(error.message),
    );
    assert.deepEqual(mock.scope, []);
    assert.deepEqual(candidateTextures.map((texture) => texture.destroyed), [1]);
  } finally {
    images.dispose();
  }
});

test('a pre-lost device is rejected without texture allocation', async () => {
  const { material, primitive, images } = await resolveFixture();
  try {
    const mock = mockDevice({
      lost: Promise.resolve({ message: 'injected loss' }),
    });
    await assert.rejects(
      () => createGltfPbrMaterialTextureSet(mock.device, material, images, { primitive }),
      /device was lost during texture preparation/,
    );
    assert.equal(mock.textures.length, 0);
  } finally {
    images.dispose();
  }
});

test('repeated texture indices reuse one linear texture and sampler across PBR slots', async () => {
  const { material, primitive, images } = await resolveFixture();
  try {
    const shared = {
      ...material,
      textures: {
        ...material.textures,
        normal: { ...material.textures.normal!, index: material.textures.metallicRoughness!.index },
        occlusion: { ...material.textures.occlusion!, index: material.textures.metallicRoughness!.index },
      },
    };
    const mock = mockDevice();
    const result = await createGltfPbrMaterialTextureSet(mock.device, shared, images, { primitive });
    assert.equal(mock.textures.length, 1);
    assert.equal(mock.samplers.length, 1);
    assert.equal(result.byteSize, 4);
    assert.equal(result.metallicRoughness!.binding.texture, result.normal!.binding.texture);
    assert.equal(result.normal!.binding.texture, result.occlusion!.binding.texture);
    await result.dispose();
    assert.deepEqual(mock.textures.map((texture) => texture.destroyed), [1]);
  } finally {
    images.dispose();
  }
});

test('mipmapped sampling uses a full-chain view and cap accounts for every mip level', async () => {
  const { material, primitive, images } = await resolveFixture();
  try {
    const onlyMr = {
      ...material,
      textures: { ...material.textures, normal: null, occlusion: null },
    };
    const mipImages = {
      ...images,
      textures: images.textures.map((entry) => entry.textureIndex === 0 ? {
        ...entry,
        image: fakeBitmap(2, 2),
        sampler: {
          ...entry.sampler,
          source: { ...entry.sampler.source, minFilter: 9987 },
          effective: { ...entry.sampler.effective, minFilter: 9987 },
        },
      } : entry),
    };
    const mock = mockDevice();
    const result = await createGltfPbrMaterialTextureSet(mock.device, onlyMr, mipImages, {
      primitive,
      maxTextureBytes: 20,
    });
    assert.equal(result.byteSize, 20, '2x2 base plus 1x1 mip is five RGBA8 texels');
    assert.equal(result.metallicRoughness!.binding.texture.mipLevelCount, 2);
    assert.equal(result.metallicRoughness!.binding.texture.format, 'rgba8unorm');
    assert.equal(mock.samplers[0]!.minFilter, 'linear');
    assert.equal(mock.samplers[0]!.mipmapFilter, 'linear');
    assert.equal(mock.textures[0]!.descriptor.mipLevelCount, 2);
    const view = result.metallicRoughness!.binding.texture.view as unknown as { descriptor: GPUTextureViewDescriptor };
    assert.equal(view.descriptor.mipLevelCount, 2);
    await result.dispose();

    const tooSmall = mockDevice();
    await assert.rejects(
      () => createGltfPbrMaterialTextureSet(tooSmall.device, onlyMr, mipImages, {
        primitive,
        maxTextureBytes: 19,
      }),
      /exceeds maxTextureBytes/,
    );
    assert.equal(tooSmall.textures.length, 0, 'full-chain byte cap rejects before texture creation');
  } finally {
    images.dispose();
  }
});

test('Basis maps use the enabled format and authored mips within the PBR byte budget', async () => {
  const { material, primitive, images } = await resolveFixture();
  try {
    const shared = {
      ...material,
      textures: {
        ...material.textures,
        normal: { ...material.textures.normal!, index: 0 },
        occlusion: { ...material.textures.occlusion!, index: 0 },
      },
    };
    const basis: Ktx2BasisTexture = {
      bytes: new Uint8Array(),
      width: 8,
      height: 8,
      encoding: 'uastc',
      colorSpace: 'linear',
      channels: 'rgb',
      levels: [
        { width: 8, height: 8, byteOffset: 0, byteLength: 64, uncompressedByteLength: 64 },
        { width: 4, height: 4, byteOffset: 64, byteLength: 16, uncompressedByteLength: 16 },
      ],
    };
    const targets: GPUTextureFormat[] = [];
    const transcoder: BasisTextureTranscoder = async (source, target, mipCount) => {
      targets.push(target.format);
      return source.levels.slice(0, mipCount).map((level) => new Uint8Array(ktx2LevelLayout(level, target).byteLength));
    };
    const entry = images.textures[0]!;
    const resolution = {
      ...images,
      textures: [{
        textureIndex: entry.textureIndex,
        imageIndex: entry.imageIndex,
        samplerIndex: entry.samplerIndex,
        sampler: {
          source: { ...entry.sampler.source, minFilter: 9987 },
          effective: { ...entry.sampler.effective, minFilter: 9987 as const },
        },
        basis,
        transcoder,
      }, ...images.textures.slice(1)],
    };
    const textureFeatures = new Set<GPUFeatureName>(['texture-compression-bc']);
    assert.equal(estimateGltfPbrMaterialTextureSetBytes(shared, resolution, { primitive, textureFeatures }), 80);
    assert.equal(estimateGltfPbrMaterialTextureSetBytes(shared, resolution, { primitive }), 320);

    const mock = mockDevice({ features: textureFeatures });
    const writes: Array<[number, number]> = [];
    mock.device.queue.writeTexture = ({ mipLevel }: { mipLevel: number }, data: Uint8Array) => {
      writes.push([mipLevel, data.byteLength]);
    };
    await assert.rejects(() => createGltfPbrMaterialTextureSet(mock.device, shared, resolution, {
      primitive, maxTextureBytes: 79,
    }), /exceeds maxTextureBytes/);
    assert.deepEqual(targets, []);
    assert.deepEqual(mock.textures, []);

    const result = await createGltfPbrMaterialTextureSet(mock.device, shared, resolution, {
      primitive, maxTextureBytes: 80,
    });
    assert.equal(result.byteSize, 80);
    assert.deepEqual(targets, ['bc7-rgba-unorm']);
    assert.deepEqual(writes, [[0, 64], [1, 16]]);
    assert.equal(mock.textures[0]!.descriptor.mipLevelCount, 2);
    assert.equal(result.metallicRoughness!.binding.texture, result.normal!.binding.texture);
    assert.equal(result.normal!.binding.texture, result.occlusion!.binding.texture);
    await result.dispose();
    assert.deepEqual(mock.textures.map((texture) => texture.destroyed), [1]);
  } finally {
    images.dispose();
  }
});

test('texture set disposal waits for the caller queue fence before destroying uploads', async () => {
  const { material, primitive, images } = await resolveFixture();
  try {
    const mock = mockDevice();
    let waitForDisposeFence = false;
    let releaseFence: (() => void) | undefined;
    mock.device.queue = {
      ...mock.device.queue,
      onSubmittedWorkDone() {
        if (!waitForDisposeFence) return Promise.resolve();
        return new Promise<void>((resolve) => { releaseFence = resolve; });
      },
    };
    const result = await createGltfPbrMaterialTextureSet(mock.device, material, images, { primitive });
    waitForDisposeFence = true;
    const disposal = result.dispose();
    await Promise.resolve();
    assert.deepEqual(mock.textures.map((texture) => texture.destroyed), [0, 0, 0]);
    assert.ok(releaseFence, 'dispose should request a queue completion fence');
    releaseFence!();
    await disposal;
    assert.deepEqual(mock.textures.map((texture) => texture.destroyed), [1, 1, 1]);
  } finally {
    images.dispose();
  }
});
