import assert from 'node:assert/strict';
import test from 'node:test';
import { createTerraStaticGlbRenderer, type TerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { buildStaticRendererGlb } from './terra-static-glb-renderer-fixture.ts';
import { buildGltfPbrTextureGlb } from './terra-gltf-pbr-texture-fixture.ts';
import { terraViewerShader } from '../src/terra/viewer/materials/viewer-shader.ts';

type TrackedTexture = GPUTexture & {
  readonly format: GPUTextureFormat;
  readonly mipLevelCount: number;
  destroyCount: number;
  createView(descriptor?: GPUTextureViewDescriptor): GPUTextureView;
};

function transformedPbrGlb(options: { unsupportedSlot?: 'normal' | 'occlusion'; texCoord?: number; baseTexCoord?: number; invalid?: boolean } = {}): Uint8Array {
  const parsed = parseGLB(buildGltfPbrTextureGlb({ baseColorSharesMrTexture: true }));
  assert.ok(parsed.bin);
  const document = structuredClone(parsed.json) as Record<string, any>;
  document.extensionsUsed = ['KHR_texture_transform'];
  document.extensionsRequired = ['KHR_texture_transform'];
  const material = document.materials[0];
  if (options.baseTexCoord !== undefined) material.pbrMetallicRoughness.baseColorTexture.texCoord = options.baseTexCoord;
  material.pbrMetallicRoughness.baseColorTexture.extensions = { KHR_texture_transform: {
    offset: [0.25, 0.5], scale: [2, 3], rotation: Math.PI / 2,
    ...(options.texCoord === undefined ? {} : { texCoord: options.texCoord }),
  } };
  material.pbrMetallicRoughness.metallicRoughnessTexture.extensions = { KHR_texture_transform: {
    offset: [-0.125, 0.75], scale: [-1, 0.5], rotation: 0,
  } };
  if (options.invalid) material.pbrMetallicRoughness.baseColorTexture.extensions.KHR_texture_transform.scale = [1e40, 1];
  if (options.unsupportedSlot) material[options.unsupportedSlot + 'Texture'].extensions = {
    KHR_texture_transform: { offset: [0.1, 0.2] },
  };
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = Math.ceil(json.length / 4) * 4;
  const binLength = Math.ceil(parsed.bin.length / 4) * 4;
  const result = new Uint8Array(12 + 8 + jsonLength + 8 + binLength);
  const view = new DataView(result.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, result.length, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  result.fill(0x20, 20, 20 + jsonLength);
  result.set(json, 20);
  const binOffset = 20 + jsonLength;
  view.setUint32(binOffset, binLength, true);
  view.setUint32(binOffset + 4, 0x004e4942, true);
  result.set(parsed.bin, binOffset + 8);
  return result;
}

function mixedBlendGlb(): Uint8Array {
  const parsed = parseGLB(buildStaticRendererGlb({ alphaMode: 'BLEND', doubleSided: true }));
  assert.ok(parsed.bin);
  const document = structuredClone(parsed.json) as Record<string, any>;
  document.materials.push({ pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 1] }, alphaMode: 'OPAQUE' });
  document.meshes.push(structuredClone(document.meshes[0]));
  document.meshes[1].primitives[0].material = 1;
  document.nodes = [
    { mesh: 0, translation: [8, 0, -4] },
    { mesh: 1, translation: [0, 0, -3] },
    { mesh: 0, translation: [0, 0, -6], scale: [-1, 1, 1] },
  ];
  document.scenes[0].nodes = [0, 1, 2];
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = Math.ceil(json.length / 4) * 4;
  const binLength = Math.ceil(parsed.bin.length / 4) * 4;
  const result = new Uint8Array(28 + jsonLength + binLength);
  const view = new DataView(result.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, result.length, true);
  view.setUint32(12, jsonLength, true); view.setUint32(16, 0x4e4f534a, true);
  result.fill(0x20, 20, 20 + jsonLength); result.set(json, 20);
  const offset = 20 + jsonLength;
  view.setUint32(offset, binLength, true); view.setUint32(offset + 4, 0x004e4942, true);
  result.set(parsed.bin, offset + 8);
  return result;
}

function makeTextureDevice(compressed = false) {
  Object.defineProperties(globalThis, {
    GPUBufferUsage: { configurable: true, value: { COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128 } },
    GPUTextureUsage: { configurable: true, value: { COPY_DST: 2, TEXTURE_BINDING: 4, RENDER_ATTACHMENT: 16 } },
    GPUShaderStage: { configurable: true, value: { VERTEX: 1, FRAGMENT: 2 } },
  });
  const textures: TrackedTexture[] = [];
  const bindGroups: GPUBindGroupDescriptor[] = [];
  const samplers: GPUSamplerDescriptor[] = [];
  const copyCalls: Array<{ source: unknown; destination: GPUImageCopyTexture; size: GPUExtent3D }> = [];
  const bufferWrites: Array<{ label: string; bytes: Uint8Array }> = [];
  const shaderSources: string[] = [];
  const pipelines: GPURenderPipelineDescriptor[] = [];
  const drawPipelines: GPURenderPipelineDescriptor[] = [];
  const drawModelZ: number[] = [];
  const bufferData = new Map<GPUBuffer, Uint8Array>();
  let failNextBindGroup = false;
  let rejectSrgb = false;
  const scopeStack: string[] = [];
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
      maxBindGroups: 4,
      maxStorageBuffersPerShaderStage: 4,
    },
    features: new Set(compressed ? ['texture-compression-bc'] : []),
    lost: new Promise<GPUDeviceLostInfo>(() => {}),
    queue: {
      writeBuffer(buffer: GPUBuffer, _offset: number, data: ArrayBuffer | ArrayBufferView, dataOffset = 0, size?: number) {
        const bytes = data instanceof ArrayBuffer
          ? new Uint8Array(data, dataOffset, size ?? (data.byteLength - dataOffset))
          : new Uint8Array(data.buffer, data.byteOffset + dataOffset, size ?? (data.byteLength - dataOffset));
        bufferWrites.push({ label: (buffer as GPUBuffer & { label?: string }).label ?? '', bytes: bytes.slice() });
        bufferData.set(buffer, bytes.slice());
      },
      writeTexture() {},
      copyExternalImageToTexture(source: unknown, destination: GPUImageCopyTexture, size: GPUExtent3D) {
        copyCalls.push({ source, destination, size });
      },
      submit() {},
      onSubmittedWorkDone() { return Promise.resolve(); },
    },
    pushErrorScope(filter: string) { scopeStack.push(filter); },
    popErrorScope() { scopeStack.pop(); return Promise.resolve(null); },
    createBuffer(descriptor: GPUBufferDescriptor) {
      return { label: descriptor.label, size: descriptor.size, usage: descriptor.usage ?? 0, destroy() {} } as GPUBuffer;
    },
    createTexture(descriptor: GPUTextureDescriptor) {
      const size = descriptor.size as GPUExtent3D;
      const extent = Array.isArray(size) ? { width: size[0]!, height: size[1]! } : size as GPUExtent3D;
      const texture = {
        width: extent.width,
        height: extent.height,
        format: descriptor.format,
        mipLevelCount: descriptor.mipLevelCount ?? 1,
        destroyCount: 0,
        createView(viewDescriptor?: GPUTextureViewDescriptor) { return { texture: this, viewDescriptor } as unknown as GPUTextureView; },
        destroy() { this.destroyCount += 1; },
      } as TrackedTexture;
      textures.push(texture);
      return texture;
    },
    createSampler(descriptor: GPUSamplerDescriptor) { samplers.push(descriptor); return {} as GPUSampler; },
    createShaderModule(descriptor: GPUShaderModuleDescriptor) {
      shaderSources.push(String(descriptor.code));
      return { getCompilationInfo: async () => ({ messages: [] }) } as unknown as GPUShaderModule;
    },
    createBindGroup(descriptor: GPUBindGroupDescriptor) {
      if (failNextBindGroup) { failNextBindGroup = false; throw new Error('injected bind group failure'); }
      bindGroups.push(descriptor);
      return descriptor as unknown as GPUBindGroup;
    },
    createBindGroupLayout() { return {} as GPUBindGroupLayout; },
    createPipelineLayout() { return {} as GPUPipelineLayout; },
    createRenderPipeline(descriptor: GPURenderPipelineDescriptor) { pipelines.push(descriptor); return descriptor as unknown as GPURenderPipeline; },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          let pipeline: GPURenderPipelineDescriptor;
          let model: GPUBindGroupDescriptor | undefined;
          return { setPipeline(value: GPURenderPipelineDescriptor) { pipeline = value; },
            setBindGroup(index: number, value: GPUBindGroupDescriptor) { if (index === 2) model = value; },
            setVertexBuffer() {}, setIndexBuffer() {}, drawIndexed() {
              drawPipelines.push(pipeline);
              const resource = model?.entries[0]?.resource as GPUBufferBinding | undefined;
              const bytes = resource && bufferData.get(resource.buffer);
              if (bytes) drawModelZ.push(new Float32Array(bytes.buffer, bytes.byteOffset)[14]!);
            }, draw() {}, end() {} };
        },
        finish() { return {}; },
      } as unknown as GPUCommandEncoder;
    },
  } as unknown as GPUDevice;

  const context = {
    configure(descriptor: GPUCanvasConfiguration) { if (rejectSrgb && Array.from(descriptor.viewFormats ?? []).length) throw new Error('unsupported sRGB view'); },
    unconfigure() {},
    getCurrentTexture() { return { createView() { return {}; } }; },
  } as unknown as GPUCanvasContext;
  const canvas = {
    clientWidth: 32,
    clientHeight: 32,
    width: 32,
    height: 32,
    getContext() { return context; },
  } as unknown as HTMLCanvasElement;
  return {
    device, context, canvas, textures, bindGroups, samplers, copyCalls, bufferWrites, scopeStack, pipelines, drawPipelines, drawModelZ, shaderSources,
    failNextBindGroup() { failNextBindGroup = true; },
    rejectSrgb() { rejectSrgb = true; },
  };
}

async function createRenderer(mock: ReturnType<typeof makeTextureDevice>, options: { maxSceneTextureBytes?: number } = {}): Promise<TerraStaticGlbRenderer> {
  return createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device,
    context: mock.context,
    format: 'rgba8unorm',
    ...options,
  });
}

function installImageDecoder(width = 2, height = 2) {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  const bitmaps: Array<{ width: number; height: number; closed: number }> = [];
  Object.defineProperty(globalThis, 'createImageBitmap', {
    configurable: true,
    value: async () => {
      const bitmap = { width, height, closed: 0, close() { this.closed += 1; } };
      bitmaps.push(bitmap);
      return bitmap as unknown as ImageBitmap;
    },
  });
  return {
    bitmaps,
    restore() {
      if (previous) Object.defineProperty(globalThis, 'createImageBitmap', previous);
      else delete (globalThis as { createImageBitmap?: unknown }).createImageBitmap;
    },
  };
}

const frame = {
  viewProjectionMatrix: new Float32Array([0.8, 0, 0, 0, 0, 0.8, 0, 0, 0, 0, 0.5, 0, 0, 0, 0.5, 1]),
  cameraPosition: [0, 0, 4] as const,
};

test('opt-in transforms base-color and MR UV0 rows on a real GLB and rejects unsupported replacements atomically', async () => {
  const decoder = installImageDecoder(1, 1);
  const mock = makeTextureDevice();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm', textureTransform: 'base-mr-uv0',
  });
  try {
    await renderer.setScene(transformedPbrGlb());
    const write = mock.bufferWrites.find(item => item.label === 'Terra static material 0')!;
    const row = new Float32Array(write.bytes.buffer, write.bytes.byteOffset, write.bytes.byteLength / 4);
    const expected = [0, -3, 0.25, 0, 2, 0, 0.5, 0, -1, 0, -0.125, 0, 0, 0.5, 0.75, 0];
    for (let index = 0; index < expected.length; index += 1) {
      assert.ok(Math.abs(row[16 + index]! - expected[index]!) < 1e-6, 'independent base/MR UV transform row component ' + index);
    }
    assert.equal(renderer.activeDrawCount, 1);
    renderer.render(frame);
    await renderer.setScene(transformedPbrGlb({ baseTexCoord: 1, texCoord: 0 }));
    assert.equal(renderer.activeDrawCount, 1, 'extension TEXCOORD_0 overrides core TEXCOORD_1');
    for (const glb of [transformedPbrGlb({ texCoord: 1 }), transformedPbrGlb({ unsupportedSlot: 'normal' }),
      transformedPbrGlb({ unsupportedSlot: 'occlusion' }), transformedPbrGlb({ invalid: true })]) {
      await assert.rejects(renderer.setScene(glb), /TEXCOORD_0|transform|Float32|extensions/i);
      assert.equal(renderer.activeDrawCount, 1, 'failed candidate preserves current scene');
    }
    renderer.render(frame);

  } finally {
    await renderer.dispose();
    decoder.restore();
  }
  const noOpt = makeTextureDevice();
  const baseline = await createRenderer(noOpt);
  try {
    await assert.rejects(baseline.setScene(transformedPbrGlb()), /texture_transform|extension/i);
  } finally {
    await baseline.dispose();
  }
});

test('BLEND uses linear sRGB attachment pipelines and tracks mirrored double-sided variants', async () => {
  const mock = makeTextureDevice();
  const renderer = await createRenderer(mock);
  try {
    await renderer.setScene(buildStaticRendererGlb({ alphaMode: 'BLEND', doubleSided: true, baseColor: [1, 1, 1, 0.5] }));
    renderer.render(frame);
    assert.equal(mock.drawPipelines.length, 2);
    for (const [index, pipeline] of mock.drawPipelines.entries()) {
      assert.equal(pipeline.fragment?.targets[0]?.format, 'rgba8unorm-srgb');
      assert.equal(pipeline.depthStencil?.depthWriteEnabled, false);
      assert.equal(pipeline.depthStencil?.depthCompare, 'less');
      assert.equal(pipeline.primitive?.cullMode, 'none');
      assert.equal(pipeline.primitive?.frontFace, index === 0 ? 'ccw' : 'cw');
      assert.deepEqual(pipeline.fragment?.targets[0]?.blend?.color,
        { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' });
    }
    assert.ok(mock.shaderSources.some(source => source.includes('return vec4<f32>(clamp(linearColor, vec3<f32>(0.0), vec3<f32>(1.0)), outputAlpha);')));
    const material = mock.bufferWrites.find(item => item.label === 'Terra static material 0')!;
    assert.equal(new Float32Array(material.bytes.buffer, material.bytes.byteOffset)[12], 2);
  } finally {
    await renderer.dispose();
  }
});

test('mixed scene draws opaque first and transparent primitives back to front', async () => {
  const mock = makeTextureDevice();
  const renderer = await createRenderer(mock);
  try {
    await renderer.setScene(mixedBlendGlb());
    const projection = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1.001001, -1, 0, 0, -0.1001001, 0]);
    renderer.render({ ...frame, viewProjectionMatrix: projection, cameraPosition: [0, 0, 0] });
    assert.deepEqual(mock.drawModelZ, [-3, -6, -4], 'projected depth takes precedence over off-axis radial distance');
    assert.deepEqual(mock.drawPipelines.map(p => p.depthStencil?.depthWriteEnabled), [true, false, false]);
    assert.deepEqual(mock.drawPipelines.map(p => p.primitive?.frontFace), ['ccw', 'cw', 'ccw']);
    const invalidW = projection.slice();
    invalidW[11] = 0;
    invalidW[15] = -1;
    renderer.render({ ...frame, viewProjectionMatrix: invalidW, cameraPosition: [0, 0, 0] });
    assert.deepEqual(mock.drawModelZ.slice(3), [-3, -4, -6], 'nonprojectable centers keep scene order');
  } finally { await renderer.dispose(); }
});

test('bounded direct light uses linear BLEND pipeline', async () => {
  const mock = makeTextureDevice();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm', directLighting: 'bounded',
  });
  try {
    await renderer.setScene(mixedBlendGlb());
    renderer.render(frame, { directLights: [] });
    assert.equal(mock.drawPipelines.length, 3);
    assert.ok(mock.drawPipelines.every(p => p.fragment?.targets[0]?.format === 'rgba8unorm-srgb'));
    assert.deepEqual(mock.drawPipelines.map(p => p.depthStencil?.depthWriteEnabled), [true, false, false]);
  } finally { await renderer.dispose(); }
});

test('unsupported sRGB canvas views reject BLEND without replacing the scene', async () => {
  const mock = makeTextureDevice();
  const renderer = await createRenderer(mock);
  try {
    await renderer.setScene(buildStaticRendererGlb());
    mock.rejectSrgb();
    await assert.rejects(renderer.setScene(mixedBlendGlb()), /compatible sRGB canvas views/);
    assert.equal(renderer.activeDrawCount, 2);
    renderer.render(frame);
    assert.equal(mock.drawPipelines.length, 2);
    assert.equal(mock.drawPipelines[0]!.fragment?.targets[0]?.format, 'rgba8unorm');
  } finally { await renderer.dispose(); }
});

test('uploads embedded baseColor as shared sRGB image, uses the glTF sampler, and retires it transactionally', async () => {
  const decoder = installImageDecoder();
  const mock = makeTextureDevice();
  const renderer = await createRenderer(mock);
  try {
    await renderer.setScene(buildStaticRendererGlb({ texture: true, minFilter: 9728 }));
    assert.equal(renderer.activeDrawCount, 2);
    assert.equal(mock.copyCalls.length, 1);
    assert.equal(mock.copyCalls[0]!.destination.colorSpace, 'srgb');
    assert.equal(decoder.bitmaps[0]!.closed, 1, 'decoded ImageBitmap is released after upload completion');

    const uploaded = mock.textures.find((texture) => texture.format === 'rgba8unorm-srgb')!;
    assert.ok(uploaded, 'baseColor uses hardware sRGB decode');
    const materialGroup = mock.bindGroups.find((group) => group.label === 'Terra static material bind group 0')!;
    const baseColorView = materialGroup.entries!.find((entry) => entry.binding === 1)!.resource as GPUTextureView & { texture: TrackedTexture };
    assert.equal(baseColorView.texture, uploaded);
    assert.ok(mock.samplers.some((sampler) => sampler.minFilter === 'nearest' && sampler.addressModeU === 'repeat'));

    mock.failNextBindGroup();
    await assert.rejects(renderer.setScene(buildStaticRendererGlb({ texture: true, textureColor: [0, 0, 255, 255] })), /allocation failed|injected bind group failure/);
    const uploadedTextures = mock.textures.filter((texture) => texture.format === 'rgba8unorm-srgb');
    assert.equal(uploadedTextures.length, 2);
    assert.equal(uploadedTextures[0]!.destroyCount, 0, 'failed candidate must preserve active scene texture');
    assert.equal(uploadedTextures[1]!.destroyCount, 1, 'failed candidate texture must be destroyed');
    assert.equal(renderer.activeDrawCount, 2);

    renderer.render(frame);
    await renderer.setScene(undefined);
    assert.equal(uploadedTextures[0]!.destroyCount, 1, 'clear retires the committed scene texture');
    assert.equal(mock.scopeStack.length, 0);
  } finally {
    await renderer.dispose();
    decoder.restore();
  }
});

test('enforces decoded texture budget before upload allocation', async () => {
  const decoder = installImageDecoder();
  const mock = makeTextureDevice();
  const renderer = await createRenderer(mock, { maxSceneTextureBytes: 8 });
  try {
    await assert.rejects(renderer.setScene(buildStaticRendererGlb({ texture: true })), /maxPixels|maxTotalPixels/);
    assert.equal(mock.copyCalls.length, 0);
    assert.equal(mock.textures.filter((texture) => texture.format === 'rgba8unorm-srgb').length, 0);
    assert.equal(decoder.bitmaps.length, 0, 'image pixel limits reject before decoder allocation');
  } finally {
    await renderer.dispose();
    decoder.restore();
  }
});

test('supports requested mip filtering within the texture byte budget', async () => {
  const decoder = installImageDecoder();
  const mock = makeTextureDevice();
  const renderer = await createRenderer(mock);
  try {
    await renderer.setScene(buildStaticRendererGlb({ texture: true, minFilter: 9987 }));
    const uploaded = mock.textures.find((texture) => texture.format === 'rgba8unorm-srgb')!;
    assert.equal(uploaded.mipLevelCount, 2);
    assert.ok(mock.samplers.some((sampler) => sampler.mipmapFilter === 'linear'));
    assert.equal(decoder.bitmaps[0]!.closed, 1);
  } finally {
    await renderer.dispose();
    decoder.restore();
  }
});

test('loads a required external Basis image into the public color material with one authored mip', async () => {
  const glb = parseGLB(buildStaticRendererGlb({ texture: true, minFilter: 9987 }));
  const document = glb.json;
  const extension = 'KHR_texture_basisu';
  document.extensionsUsed = [extension];
  document.extensionsRequired = [extension];
  (document.buffers as Array<{ uri?: string }>)[0]!.uri = 'fixture.bin';
  document.textures = [{ sampler: 0, extensions: { [extension]: { source: 0 } } }];
  document.images = [{ uri: 'color.ktx2' }];

  const image = new Uint8Array(176);
  image.set([0xab, 0x4b, 0x54, 0x58, 0x20, 0x32, 0x30, 0xbb, 0x0d, 0x0a, 0x1a, 0x0a]);
  const header = new DataView(image.buffer);
  [0, 1, 4, 4, 0, 0, 1, 1, 0, 104, 44].forEach((value, i) => header.setUint32(12 + i * 4, value, true));
  header.setUint32(80, 160, true);
  header.setUint32(88, 16, true);
  header.setUint32(96, 16, true);
  header.setUint32(104, 44, true);
  header.setUint32(112, (40 << 16) | 2, true);
  image.set([166, 1, 2, 0, 3, 3, 0, 0, 16], 116);
  image.set([127, 3], 134);
  header.setUint32(144, 255, true);
  header.setBigUint64(160, 0x17n, true);

  const mock = makeTextureDevice(true);
  const renderer = await createRenderer(mock);
  try {
    const source = new Blob([JSON.stringify(document)]);
    const files = [
      { path: 'fixture.bin', blob: new Blob([Uint8Array.from(glb.bin!)]) },
      { path: 'color.ktx2', blob: new Blob([image]) },
    ];
    await assert.rejects(renderer.setSceneFromGltf(source, files), /requires a Basis transcoder/);
    let transcodes = 0;
    await renderer.setSceneFromGltf(source, files, {
      basisTranscoder: async (_source, target, mipCount) => {
        transcodes += 1;
        assert.equal(mipCount, 1);
        assert.equal(target.format, 'bc7-rgba-unorm-srgb');
        return [new Uint8Array(16)];
      },
    });
    const texture = mock.textures.find(item => item.format === 'bc7-rgba-unorm-srgb');
    assert.equal(texture?.mipLevelCount, 1);
    assert.equal(transcodes, 1);
    assert.equal(mock.copyCalls.length, 0);
    const material = mock.bindGroups.find(item => item.label === 'Terra static material bind group 0');
    const view = material?.entries && [...material.entries].find(item => item.binding === 1)?.resource;
    assert.equal((view as { texture: GPUTexture }).texture, texture);
    assert.equal(renderer.activeDrawCount, 2);
    renderer.render(frame);
  } finally {
    await renderer.dispose();
  }
});

test('routes imported GLB metallic-roughness, normal and occlusion maps into production material bindings', async () => {
  const decoder = installImageDecoder(1, 1);
  const mock = makeTextureDevice();
  const renderer = await createRenderer(mock);
  try {
    await renderer.setScene(buildGltfPbrTextureGlb({ baseColorSharesMrTexture: true }));
    assert.equal(mock.copyCalls.length, 4, 'the shared source image is uploaded once for sRGB base color and once as linear MR data');
    const uploaded = mock.textures.filter((texture) => texture.format === 'rgba8unorm').slice(4);
    assert.deepEqual(uploaded.map((texture) => texture.format), ['rgba8unorm', 'rgba8unorm', 'rgba8unorm'],
      'data maps use linear UNORM formats, not hardware sRGB decode');
    assert.equal(uploaded.length, 3);

    const group = mock.bindGroups.find((item) => item.label === 'Terra static material bind group 0')!;
    const viewTexture = (binding: number) => {
      const view = group.entries!.find((entry) => entry.binding === binding)!.resource as GPUTextureView & { texture: TrackedTexture };
      return view.texture;
    };
    assert.equal(viewTexture(3), uploaded[0], 'MR map occupies shader binding 3');
    const baseColorView = group.entries!.find((entry) => entry.binding === 1)!.resource as GPUTextureView & { texture: TrackedTexture };
    const srgbBase = mock.textures.find((texture) => texture.format === 'rgba8unorm-srgb')!;
    assert.equal(baseColorView.texture, srgbBase, 'base color uses hardware sRGB decoding');
    assert.notEqual(baseColorView.texture, viewTexture(3), 'one source texture has separate sRGB and linear GPU views');
    assert.equal(viewTexture(7), uploaded[1], 'normal map occupies shader binding 7');
    assert.equal(viewTexture(9), uploaded[2], 'occlusion map occupies shader binding 9');

    const materialWrite = mock.bufferWrites.find((write) => write.label === 'Terra static material 0')!;
    const factors = new Float32Array(materialWrite.bytes.buffer, materialWrite.bytes.byteOffset, materialWrite.bytes.byteLength / 4);
    assert.equal(factors[8], Math.fround(0.8));
    assert.equal(factors[9], Math.fround(0.5));
    assert.equal(factors[11], 0.5, 'normalTexture.scale is passed through the material uniform');
    assert.equal(factors[14], 0.25, 'occlusionTexture.strength is passed through the material uniform');
    const shWrite = mock.bufferWrites.find((write) => write.label === 'Terra static zero SH uniforms')!;
    const shUniforms = new Float32Array(shWrite.bytes.buffer, shWrite.bytes.byteOffset, shWrite.bytes.byteLength / 4);
    assert.equal(shUniforms[36], 0, 'the public static renderer does not enable diffuse IBL');
    const indirectGate = terraViewerShader.indexOf('if (diffuseSh.controls.x > 0.5)');
    const directRadiance = terraViewerShader.indexOf('var linearRadiance = direct;');
    const indirectBlockEnd = terraViewerShader.indexOf('let linearColor =', indirectGate);
    const indirectBlock = terraViewerShader.slice(indirectGate, indirectBlockEnd);
    assert.ok(directRadiance >= 0 && indirectGate > directRadiance && indirectBlock.includes('let sampledOcclusion'),
      'the occlusion sample is only evaluated by the diffuse indirect-light branch');
    assert.equal(decoder.bitmaps.length, 3);
    assert.ok(decoder.bitmaps.every((bitmap) => bitmap.closed === 1));

    mock.failNextBindGroup();
    await assert.rejects(
      renderer.setScene(buildGltfPbrTextureGlb({ baseColorSharesMrTexture: true })),
      /GPU scene allocation failed/,
    );
    const afterFailedCandidate = mock.textures.filter((texture) => texture.format === 'rgba8unorm').slice(4);
    assert.equal(afterFailedCandidate.length, 6);
    assert.deepEqual(afterFailedCandidate.slice(0, 3).map((texture) => texture.destroyCount), [0, 0, 0],
      'failed replacement must preserve the active PBR texture set');
    assert.deepEqual(afterFailedCandidate.slice(3).map((texture) => texture.destroyCount), [1, 1, 1],
      'failed replacement destroys only its candidate linear maps');
    assert.equal(renderer.activeDrawCount, 1);
    renderer.render(frame);

    await renderer.setScene(undefined);
    assert.deepEqual(uploaded.map((texture) => texture.destroyCount), [1, 1, 1],
      'scene clear retires all linear data textures after the queue fence');
    assert.equal(mock.scopeStack.length, 0);
  } finally {
    await renderer.dispose();
    decoder.restore();
  }
});

test('scene texture budget accounts for separate sRGB base-color and linear MR copies before GPU allocation', async () => {
  const decoder = installImageDecoder(1, 1);
  const mock = makeTextureDevice();
  const renderer = await createRenderer(mock, { maxSceneTextureBytes: 15 });
  try {
    await assert.rejects(
      renderer.setScene(buildGltfPbrTextureGlb({ baseColorSharesMrTexture: true })),
      /Scene material texture storage exceeds configured maxSceneTextureBytes/,
    );
    assert.equal(mock.copyCalls.length, 0, 'aggregate storage preflight must run before any image upload');
    assert.equal(mock.textures.length, 4, 'only renderer fallback textures exist after preflight rejection');
    assert.equal(decoder.bitmaps.length, 3);
    assert.ok(decoder.bitmaps.every((bitmap) => bitmap.closed === 1));
  } finally {
    await renderer.dispose();
    decoder.restore();
  }
});
