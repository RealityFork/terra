import { evaluateSpecularSplitSum, integrateSpecularBrdfLut } from '../src/terra/lighting/environment/specular-ibl.ts';
import { withTerraSpecularIbl, validateTerraSpecularIblDeviceLimits } from '../src/terra/lighting/environment/specular-ibl-shader.ts';
import { parseAnimatedTexturedSceneGLB, parseTexturedSceneGLB } from '../src/terra/gltf/gltf-textured-scene.ts';
import { uploadImageBitmapWithMipmaps, type TerraTexture } from '../src/terra/materials/texture.ts';
import { terraViewerShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import type { GltfMaterialDescriptor } from '../src/terra/gltf/materials/gltf-materials.ts';

type MaterialInput = {
  baseColor: readonly [number, number, number, number];
  metallic: number;
  roughness: number;
  emissive: readonly [number, number, number];
  alphaMode: 'OPAQUE' | 'MASK' | 'BLEND';
  alphaCutoff: number;
  doubleSided: boolean;
  normalScale: number;
  occlusionStrength: number;
  baseColorTexture: number | null;
  metallicRoughnessTexture: number | null;
  normalTexture: number | null;
  emissiveTexture: number | null;
  occlusionTexture: number | null;
};

type GpuTextureRef = {
  readonly view: GPUTextureView;
  readonly sampler: GPUSampler;
};

function fail(message: string): never { throw new Error(message); }

function assertClose(actual: number, expected: number, tolerance: number, label: string): void {
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > tolerance) {
    fail(label + ': GPU=' + actual + ', CPU=' + expected + ', tolerance=' + tolerance);
  }
}

function srgbToLinear(value: number): number {
  return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
}

function descriptorMaterial(descriptor: GltfMaterialDescriptor): MaterialInput {
  return {
    baseColor: descriptor.parameters.pbrMetallicRoughness.baseColorFactor,
    metallic: descriptor.parameters.pbrMetallicRoughness.metallicFactor,
    roughness: descriptor.parameters.pbrMetallicRoughness.roughnessFactor,
    emissive: descriptor.parameters.emissiveFactor,
    alphaMode: descriptor.parameters.alphaMode,
    alphaCutoff: descriptor.parameters.alphaCutoff,
    doubleSided: descriptor.parameters.doubleSided,
    normalScale: descriptor.textures.normal?.scale ?? 0,
    occlusionStrength: descriptor.textures.occlusion?.strength ?? 0,
    baseColorTexture: descriptor.textures.baseColor?.index ?? null,
    metallicRoughnessTexture: descriptor.textures.metallicRoughness?.index ?? null,
    normalTexture: descriptor.textures.normal?.index ?? null,
    emissiveTexture: descriptor.textures.emissive?.index ?? null,
    occlusionTexture: descriptor.textures.occlusion?.index ?? null,
  };
}

function imagePixels(image: ImageBitmap): Uint8ClampedArray {
  const canvas = document.createElement('canvas');
  canvas.width = image.width;
  canvas.height = image.height;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  if (!context) fail('Could not create 2D context for source texture CPU oracle.');
  context.drawImage(image, 0, 0);
  return context.getImageData(0, 0, image.width, image.height).data;
}

function floatToHalf(value: number): number {
  if (!Number.isFinite(value) || Math.abs(value) > 65504) fail('Fixture value exceeds finite rgba16float.');
  const bits = new Uint32Array(new Float32Array([value]).buffer)[0]!;
  const sign = (bits >>> 16) & 0x8000;
  let exponent = ((bits >>> 23) & 0xff) - 127 + 15;
  const mantissa = bits & 0x7fffff;
  if (exponent <= 0) {
    if (exponent < -10) return sign;
    return sign | ((((mantissa | 0x800000) >>> (1 - exponent)) + 0x1000) >>> 13);
  }
  let roundedMantissa = (mantissa + 0x1000) >>> 13;
  if (roundedMantissa === 0x400) {
    roundedMantissa = 0;
    exponent += 1;
  }
  if (exponent >= 31) fail('Fixture value overflows rgba16float.');
  return sign | (exponent << 10) | roundedMantissa;
}

function halfToFloat(bits: number): number {
  const sign = (bits & 0x8000) === 0 ? 1 : -1;
  const exponent = (bits >>> 10) & 31;
  const fraction = bits & 1023;
  if (exponent === 0) return sign * Math.pow(2, -14) * fraction / 1024;
  if (exponent === 31) return fraction === 0 ? sign * Infinity : NaN;
  return sign * Math.pow(2, exponent - 15) * (1 + fraction / 1024);
}

function alignedRowBytes(width: number): number {
  return Math.ceil(width * 8 / 256) * 256;
}

function writeRgba16(
  device: GPUDevice,
  texture: GPUTexture,
  width: number,
  height: number,
  color: readonly [number, number, number, number],
  mipLevel = 0,
  origin: GPUOrigin3D = { x: 0, y: 0, z: 0 },
): void {
  const bytesPerRow = alignedRowBytes(width);
  const words = new Uint16Array(bytesPerRow * height / 2);
  const packed = color.map(floatToHalf);
  const rowWords = bytesPerRow / 2;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const offset = y * rowWords + x * 4;
      words.set(packed, offset);
    }
  }
  device.queue.writeTexture(
    { texture, mipLevel, origin },
    new Uint8Array(words.buffer),
    { offset: 0, bytesPerRow, rowsPerImage: height },
    { width, height, depthOrArrayLayers: 1 },
  );
}

function createSolidTexture(
  device: GPUDevice,
  color: readonly [number, number, number, number],
): { readonly ref: GpuTextureRef; destroy(): void } {
  const texture = device.createTexture({
    label: 'specular GLB test fallback texture',
    size: { width: 1, height: 1, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  const rgba = new Uint8Array(color.map((component) => Math.round(component * 255)));
  device.queue.writeTexture({ texture }, rgba, { bytesPerRow: 4, rowsPerImage: 1 }, { width: 1, height: 1 });
  const view = texture.createView();
  const sampler = device.createSampler({ minFilter: 'nearest', magFilter: 'nearest' });
  return { ref: { view, sampler }, destroy: () => texture.destroy() };
}

function materialUniform(material: MaterialInput): Float32Array {
  const mode = material.alphaMode === 'MASK' ? 1 : material.alphaMode === 'BLEND' ? 2 : 0;
  return new Float32Array([
    ...material.baseColor,
    ...material.emissive, 1,
    material.metallic, material.roughness, material.doubleSided ? 1 : 0, material.normalScale,
    mode, material.alphaCutoff, material.occlusionStrength, 0,
    1, 0, 0, 0,
    0, 1, 0, 0,
    1, 0, 0, 0,
    0, 1, 0, 0,
    1, 0, 0, 0,
    0, 1, 0, 0,
  ]);
}

function sceneUniform(): Float32Array {
  const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  return new Float32Array([
    ...identity,
    0, 0, 3, 1,
    0, 0, 1, 0,
    0, 0, 0, 0,
  ]);
}

function diffuseUniform(): Float32Array {
  return new Float32Array(40);
}

function modelUniform(): Float32Array {
  const values = new Float32Array(36);
  values[0] = values[5] = values[10] = values[15] = 1;
  values[16] = values[21] = values[26] = values[31] = 1;
  values[32] = 1;
  return values;
}

function createFullscreenVertexBuffer(device: GPUDevice): GPUBuffer {
  const vertices = new Float32Array([
    // clip xyz, normal xyz, UV, tangent xyzw, color rgba
    -1, -1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1,
     3, -1, 0, 0, 0, 1, 2, 1, 1, 0, 0, 1, 1, 1, 1, 1,
    -1,  3, 0, 0, 0, 1, 0,-1, 1, 0, 0, 1, 1, 1, 1, 1,
  ]);
  const buffer = device.createBuffer({
    label: 'specular GLB test fullscreen material probe',
    size: vertices.byteLength,
    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(buffer, 0, vertices);
  return buffer;
}

function makeBindGroupLayouts(device: GPUDevice): {
  readonly scene: GPUBindGroupLayout;
  readonly material: GPUBindGroupLayout;
  readonly model: GPUBindGroupLayout;
  readonly unusedShadow: GPUBindGroupLayout;
  readonly pipeline: GPUPipelineLayout;
} {
  const scene = device.createBindGroupLayout({
    label: 'specular GLB fixture extended scene layout',
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 112 } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 160 } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: 'cube' } },
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 6, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 7, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 16 } },
    ],
  });
  const materialEntries: GPUBindGroupLayoutEntry[] = [
    { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 160 } },
  ];
  for (let binding = 1; binding <= 10; binding += 1) {
    materialEntries.push(binding % 2 === 1
      ? { binding, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } }
      : { binding, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } });
  }
  const material = device.createBindGroupLayout({ label: 'specular GLB fixture material layout', entries: materialEntries });
  const model = device.createBindGroupLayout({
    label: 'specular GLB fixture model layout',
    entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform', minBindingSize: 144 } }],
  });
  const unusedShadow = device.createBindGroupLayout({
    label: 'empty fourth group required by the viewer-like pipeline layout',
    entries: [],
  });
  const pipeline = device.createPipelineLayout({
    label: 'specular GLB fixture four-group viewer pipeline',
    bindGroupLayouts: [scene, material, model, unusedShadow],
  });
  return { scene, material, model, unusedShadow, pipeline };
}

async function createPipeline(
  device: GPUDevice,
  layouts: ReturnType<typeof makeBindGroupLayouts>,
  blend: boolean,
): Promise<GPURenderPipeline> {
  const code = withTerraSpecularIbl(terraViewerShader);
  const module = device.createShaderModule({ label: 'viewer shader + specular IBL material fixture', code });
  const compilation = await module.getCompilationInfo();
  const errors = compilation.messages.filter((message) => message.type === 'error');
  if (errors.length) fail('WGSL compilation failed: ' + errors.map((message) => 'line ' + message.lineNum + ' ' + message.message).join('; '));
  return device.createRenderPipeline({
    label: blend ? 'viewer specular BLEND integration fixture' : 'viewer specular OPAQUE/MASK integration fixture',
    layout: layouts.pipeline,
    vertex: {
      module,
      entryPoint: 'vertexMain',
      buffers: [{
        arrayStride: 64,
        attributes: [
          { shaderLocation: 0, offset: 0, format: 'float32x3' },
          { shaderLocation: 1, offset: 12, format: 'float32x3' },
          { shaderLocation: 2, offset: 24, format: 'float32x2' },
          { shaderLocation: 3, offset: 32, format: 'float32x4' },
          { shaderLocation: 4, offset: 48, format: 'float32x4' },
        ],
      }],
    },
    fragment: {
      module,
      entryPoint: 'fragmentMain',
      targets: [{
        format: 'rgba16float',
        ...(blend ? {
          blend: {
            color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
          },
        } : {}),
      }],
    },
    primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'none' },
  });
}

function materialBindGroup(
  device: GPUDevice,
  layout: GPUBindGroupLayout,
  material: MaterialInput,
  textures: ReadonlyMap<string, GpuTextureRef>,
  fallbackWhite: GpuTextureRef,
  fallbackNormal: GpuTextureRef,
): { readonly group: GPUBindGroup; readonly buffer: GPUBuffer } {
  const textureAt = (
    index: number | null,
    colorSpace: 'srgb' | 'linear',
    normal = false,
  ): GpuTextureRef => {
    if (index === null) return normal ? fallbackNormal : fallbackWhite;
    const value = textures.get(colorSpace + ':' + index);
    if (!value) fail('Missing uploaded ' + colorSpace + ' texture index ' + index);
    return value;
  };
  const base = textureAt(material.baseColorTexture, 'srgb');
  const mr = textureAt(material.metallicRoughnessTexture, 'linear');
  const emissive = textureAt(material.emissiveTexture, 'srgb');
  const normal = textureAt(material.normalTexture, 'linear', true);
  const occlusion = textureAt(material.occlusionTexture, 'linear');
  const buffer = device.createBuffer({ label: 'specular GLB fixture material uniform', size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(buffer, 0, materialUniform(material));
  const group = device.createBindGroup({
    layout,
    entries: [
      { binding: 0, resource: { buffer } },
      { binding: 1, resource: base.view }, { binding: 2, resource: base.sampler },
      { binding: 3, resource: mr.view }, { binding: 4, resource: mr.sampler },
      { binding: 5, resource: emissive.view }, { binding: 6, resource: emissive.sampler },
      { binding: 7, resource: normal.view }, { binding: 8, resource: normal.sampler },
      { binding: 9, resource: occlusion.view }, { binding: 10, resource: occlusion.sampler },
    ],
  });
  return { group, buffer };
}

function sampledTexel(pixels: Uint8ClampedArray, width: number, height: number, x: number, y: number): [number, number, number, number] {
  const offset = (y * width + x) * 4;
  return [pixels[offset]! / 255, pixels[offset + 1]! / 255, pixels[offset + 2]! / 255, pixels[offset + 3]! / 255];
}

function sceneTexel(
  scene: Awaited<ReturnType<typeof parseTexturedSceneGLB>>,
  textureIndex: number | null,
  x: number,
  y: number,
): [number, number, number, number] {
  if (textureIndex === null) return [1, 1, 1, 1];
  const item = scene.textureImages.textures.find((texture) => texture.textureIndex === textureIndex);
  if (!item) fail('No decoded image for glTF texture index ' + textureIndex);
  if (item.image.width !== 2 || item.image.height !== 2) {
    fail('Material GPU fixture expects 2x2 source images, got ' + item.image.width + 'x' + item.image.height);
  }
  return sampledTexel(imagePixels(item.image), 2, 2, x, y);
}

function cpuSpecular(
  material: MaterialInput,
  baseTexelSrgb: readonly number[],
  mrTexelLinear: readonly number[],
  noV: number,
  lut: ReturnType<typeof integrateSpecularBrdfLut>,
): [number, number, number] {
  const baseColor = material.baseColor.map((value, channel) =>
    value * srgbToLinear(baseTexelSrgb[channel]!) * 1) as [number, number, number, number];
  const roughness = material.roughness * mrTexelLinear[1]!;
  const metallic = Math.max(0, Math.min(1, material.metallic * mrTexelLinear[2]!));
  const f0 = baseColor.slice(0, 3).map((value) => 0.04 * (1 - metallic) + value * metallic) as [number, number, number];
  return evaluateSpecularSplitSum(lut, noV, roughness, f0);
}

function readHalfTarget(buffer: GPUBuffer, width: number, height: number): Float32Array {
  const mapped = new Uint16Array(buffer.getMappedRange());
  const rowWords = 256 / 2;
  const result = new Float32Array(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const source = y * rowWords + x * 4;
      const target = (y * width + x) * 4;
      for (let channel = 0; channel < 4; channel += 1) result[target + channel] = halfToFloat(mapped[source + channel]!);
    }
  }
  buffer.unmap();
  return result;
}

async function renderAndRead(
  device: GPUDevice,
  pipeline: GPURenderPipeline,
  groups: readonly GPUBindGroup[],
  vertexBuffer: GPUBuffer,
  target: GPUTexture,
  readback: GPUBuffer,
  clear: GPUColor,
): Promise<Float32Array> {
  device.pushErrorScope('validation');
  const encoder = device.createCommandEncoder({ label: 'viewer specular GLB material readback' });
  const pass = encoder.beginRenderPass({
    colorAttachments: [{
      view: target.createView(),
      clearValue: clear,
      loadOp: 'clear',
      storeOp: 'store',
    }],
  });
  pass.setPipeline(pipeline);
  for (let index = 0; index < groups.length; index += 1) pass.setBindGroup(index, groups[index]!);
  pass.setVertexBuffer(0, vertexBuffer);
  pass.draw(3);
  pass.end();
  encoder.copyTextureToBuffer(
    { texture: target },
    { buffer: readback, offset: 0, bytesPerRow: 256, rowsPerImage: 2 },
    { width: 2, height: 2, depthOrArrayLayers: 1 },
  );
  device.queue.submit([encoder.finish()]);
  await readback.mapAsync(GPUMapMode.READ);
  const pixels = readHalfTarget(readback, 2, 2);
  const validation = await device.popErrorScope();
  if (validation) fail('GPU draw/readback validation error: ' + validation.message);
  return pixels;
}

async function uploadSceneTextures(
  device: GPUDevice,
  scene: Awaited<ReturnType<typeof parseTexturedSceneGLB>>,
  owned: TerraTexture[],
): Promise<ReadonlyMap<string, GpuTextureRef>> {
  const roles = new Map<number, Set<'srgb' | 'linear'>>();
  for (const material of scene.materialDescriptors.materials) {
    const roleEntries: Array<[number | undefined, 'srgb' | 'linear']> = [
      [material.textures.baseColor?.index, 'srgb'],
      [material.textures.emissive?.index, 'srgb'],
      [material.textures.metallicRoughness?.index, 'linear'],
      [material.textures.normal?.index, 'linear'],
      [material.textures.occlusion?.index, 'linear'],
    ];
    for (const [index, colorSpace] of roleEntries) {
      if (index === undefined) continue;
      const set = roles.get(index) ?? new Set<'srgb' | 'linear'>();
      set.add(colorSpace);
      roles.set(index, set);
    }
  }
  const result = new Map<string, GpuTextureRef>();
  for (const item of scene.textureImages.textures) {
    const sampler = item.sampler.effective;
    const settings = {
      magFilter: sampler.magFilter === 'auto' ? 9729 : sampler.magFilter,
      minFilter: sampler.minFilter === 'auto' ? 9729 : sampler.minFilter,
      wrapS: sampler.wrapS,
      wrapT: sampler.wrapT,
    };
    for (const colorSpace of roles.get(item.textureIndex) ?? ['linear']) {
      const upload = await uploadImageBitmapWithMipmaps(device, item.image, { colorSpace, sampler: settings });
      owned.push(upload);
      result.set(colorSpace + ':' + item.textureIndex, { view: upload.view, sampler: upload.sampler });
    }
  }
  return result;
}

export async function runSpecularGlbGpuIntegrationFixture(): Promise<void> {
  const output = document.querySelector<HTMLPreElement>('#result');
  if (!output) throw new Error('Missing #result.');
  try {
    if (!navigator.gpu) fail('WebGPU is unavailable.');
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) fail('No WebGPU adapter.');
    const device = await adapter.requestDevice();
    const uploads: TerraTexture[] = [];
    const disposable: Array<{ destroy(): void }> = [];
    const scenes: Array<Awaited<ReturnType<typeof parseTexturedSceneGLB>>> = [];
    const errors: string[] = [];
    device.addEventListener('uncapturederror', (event) => errors.push((event as GPUUncapturedErrorEvent).error.message));
    device.pushErrorScope('validation');
    try {
      validateTerraSpecularIblDeviceLimits(device.limits, { faceSize: 4, mipCount: 3, brdfWidth: 8, brdfHeight: 8 });
      const layouts = makeBindGroupLayouts(device);
      const opaquePipeline = await createPipeline(device, layouts, false);
      const blendPipeline = await createPipeline(device, layouts, true);
      const vertex = createFullscreenVertexBuffer(device);
      const target = device.createTexture({
        size: { width: 2, height: 2, depthOrArrayLayers: 1 }, format: 'rgba16float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
      const readback = device.createBuffer({ size: 512, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      disposable.push(vertex, target, readback);

      const environment = device.createTexture({
        size: { width: 4, height: 4, depthOrArrayLayers: 6 }, mipLevelCount: 3,
        format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      for (let mip = 0; mip < 3; mip += 1) {
        const size = Math.max(1, 4 >> mip);
        for (let face = 0; face < 6; face += 1) writeRgba16(device, environment, size, size, [1.5, 0.8, 0.35, 1], mip, { x: 0, y: 0, z: face });
      }
      const lut = device.createTexture({
        size: { width: 8, height: 8, depthOrArrayLayers: 1 }, format: 'rgba16float',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      writeRgba16(device, lut, 8, 8, [0.72, 0.08, 0, 1]);
      disposable.push(environment, lut);

      const sceneBuffer = device.createBuffer({ size: 112, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const shBuffer = device.createBuffer({ size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const controlsBuffer = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const modelBuffer = device.createBuffer({ size: 144, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(sceneBuffer, 0, sceneUniform());
      device.queue.writeBuffer(shBuffer, 0, diffuseUniform());
      device.queue.writeBuffer(controlsBuffer, 0, new Float32Array([1, 0, 2, 0]));
      device.queue.writeBuffer(modelBuffer, 0, modelUniform());
      const sceneGroup = device.createBindGroup({
        layout: layouts.scene,
        entries: [
          { binding: 0, resource: { buffer: sceneBuffer } }, { binding: 1, resource: { buffer: shBuffer } },
          { binding: 3, resource: environment.createView({ dimension: 'cube' }) },
          { binding: 4, resource: device.createSampler({ minFilter: 'linear', magFilter: 'linear', mipmapFilter: 'linear' }) },
          { binding: 5, resource: lut.createView() },
          { binding: 6, resource: device.createSampler({ minFilter: 'linear', magFilter: 'linear' }) },
          { binding: 7, resource: { buffer: controlsBuffer } },
        ],
      });
      const modelGroup = device.createBindGroup({ layout: layouts.model, entries: [{ binding: 0, resource: { buffer: modelBuffer } }] });
      const emptyFourthGroup = device.createBindGroup({ layout: layouts.unusedShadow, entries: [] });
      disposable.push(sceneBuffer, shBuffer, controlsBuffer, modelBuffer);

      const load = async (name: string, animated = false) => {
        const response = await fetch('/' + name);
        if (!response.ok) fail('Could not fetch ' + name + ': ' + response.status);
        const bytes = new Uint8Array(await response.arrayBuffer());
        const scene = animated
          ? await parseAnimatedTexturedSceneGLB(bytes)
          : await parseTexturedSceneGLB(bytes);
        scenes.push(scene);
        return scene;
      };
      const metalScene = await load('terra-test-metalrough.glb');
      const maskScene = await load('terra-test-alpha-mask.glb');
      const blendScene = await load('terra-test-blend-animation.glb', true);

      const draw = async (scene: Awaited<ReturnType<typeof parseTexturedSceneGLB>>, index: number, useBlend: boolean) => {
        const material = descriptorMaterial(scene.materialDescriptors.materials[index]!);
        const uploaded = await uploadSceneTextures(device, scene, uploads);
        const white = createSolidTexture(device, [1, 1, 1, 1]);
        const normal = createSolidTexture(device, [0.5, 0.5, 1, 1]);
        disposable.push(white, normal);
        const materialGroup = materialBindGroup(device, layouts.material, material, uploaded, white.ref, normal.ref);
        disposable.push(materialGroup.buffer);
        return renderAndRead(
          device, useBlend ? blendPipeline : opaquePipeline,
          [sceneGroup, materialGroup.group, modelGroup, emptyFourthGroup], vertex, target, readback,
          useBlend ? { r: 0.12, g: 0.08, b: 0.04, a: 0.25 } : { r: 0, g: 0, b: 0, a: 0 },
        );
      };

      const brdfAb = new Float32Array(8 * 8 * 2);
      for (let i = 0; i < 64; i += 1) { brdfAb[i * 2] = 0.72; brdfAb[i * 2 + 1] = 0.08; }
      const cpuLut = { width: 8, height: 8, ab: brdfAb, sampleCount: 1, byteLength: brdfAb.byteLength };
      const environmentRadiance = [
        1.24674125 * 1.5 - 0.0417652466 * 0.8,
        0.948278923 * 0.8,
        0.0111834121 * 0.8 + 0.897441223 * 0.35,
      ];
      const assertMaterialColor = (
        scene: Awaited<ReturnType<typeof parseTexturedSceneGLB>>,
        material: MaterialInput,
        actual: Float32Array,
        blendMode: boolean,
        label: string,
      ) => {
        const expectedPixels: number[] = [];
        for (let y = 0; y < 2; y += 1) for (let x = 0; x < 2; x += 1) {
          const base = sceneTexel(scene, material.baseColorTexture, x, y);
          const mr = sceneTexel(scene, material.metallicRoughnessTexture, x, y);
          const specular = cpuSpecular(material, base, mr, 3 / Math.sqrt(9.5), cpuLut);
          const alpha = material.baseColor[3] * base[3];
          const clear = [0.12, 0.08, 0.04];
          const expectedRgb = specular.map((value, c) => {
            const source = value * environmentRadiance[c]!;
            return blendMode ? source * alpha + clear[c]! * (1 - alpha) : source;
          });
          expectedPixels.push(...expectedRgb, blendMode ? alpha + 0.25 * (1 - alpha) : 1);
        }
        if (actual.some((value, i) => Math.abs(value - expectedPixels[i]!) > (i % 4 === 3 ? 0.01 : 0.035))) {
          fail(label + ' readback mismatch: GPU RGBA pixels=' + JSON.stringify(Array.from(actual)) +
            ', CPU RGBA pixels=' + JSON.stringify(expectedPixels));
        }
      };

      const metalIndex = sceneIndexForMaterial(metalScene, 'OPAQUE');
      const metalMaterial = descriptorMaterial(metalScene.materialDescriptors.materials[metalIndex]!);
      const metal = await draw(metalScene, metalIndex, false);
      assertMaterialColor(metalScene, metalMaterial, metal, false, 'OPAQUE metalrough');
      for (let p = 0; p < 4; p += 1) assertClose(metal[p * 4 + 3]!, 1, 0.002, 'OPAQUE alpha');

      let sawDiscard = false;
      let sawCovered = false;
      for (let index = 0; index < maskScene.materialDescriptors.materials.length; index += 1) {
        const descriptor = maskScene.materialDescriptors.materials[index]!;
        if (descriptor.parameters.alphaMode !== 'MASK' || !descriptor.textures.baseColor) continue;
        const material = descriptorMaterial(descriptor);
        const pixels = await draw(maskScene, index, false);
        for (let y = 0; y < 2; y += 1) for (let x = 0; x < 2; x += 1) {
          const alpha = material.baseColor[3] * sceneTexel(maskScene, material.baseColorTexture, x, y)[3];
          const p = (y * 2 + x) * 4;
          const discarded = alpha < material.alphaCutoff;
          assertClose(pixels[p + 3]!, discarded ? 0 : 1, 0.002, 'MASK coverage ' + x + ',' + y);
          if (discarded) sawDiscard = true;
          else {
            sawCovered = true;
            const expected = cpuSpecular(
              material,
              sceneTexel(maskScene, material.baseColorTexture, x, y),
              sceneTexel(maskScene, material.metallicRoughnessTexture, x, y),
              3 / Math.sqrt(9.5),
              cpuLut,
            );
            for (let c = 0; c < 3; c += 1) {
              assertClose(pixels[p + c]!, expected[c]! * environmentRadiance[c]!, 0.035, 'MASK covered radiance');
            }
          }
        }
      }
      if (!sawDiscard || !sawCovered) fail('MASK GLB did not exercise both covered and discarded texels.');

      const blendIndex = sceneIndexForMaterial(blendScene, 'BLEND');
      const blendMaterial = descriptorMaterial(blendScene.materialDescriptors.materials[blendIndex]!);
      const blendPixels = await draw(blendScene, blendIndex, true);
      assertMaterialColor(blendScene, blendMaterial, blendPixels, true, 'BLEND');

      const scopedError = await device.popErrorScope();
      if (scopedError) errors.push(scopedError.message);
      if (errors.length) fail('WebGPU diagnostics: ' + errors.join('; '));
      output.textContent =
        'PASS: composed viewer WGSL compiled and sampled real GLB material descriptors/textures.\n' +
        'OPAQUE metallic/roughness produced specular response; MASK exercised covered/discarded samples; BLEND alpha composition matched its material factor.\n' +
        'The 2x2 material probe is not imported geometry. Shared texture indices get separate sRGB and linear uploads.';
    } finally {
      for (const scene of scenes) scene.dispose();
      for (const texture of uploads) texture.destroy();
      for (const resource of disposable) resource.destroy();
      device.destroy();
    }
  } catch (error) {
    output.textContent = 'FAIL: ' + (error instanceof Error ? error.stack ?? error.message : String(error));
    throw error;
  }
}

function sceneIndexForMaterial(scene: Awaited<ReturnType<typeof parseTexturedSceneGLB>>, mode: MaterialInput['alphaMode']): number {
  const index = scene.materialDescriptors.materials.findIndex((material) => material.parameters.alphaMode === mode);
  if (index < 0) fail('GLB fixture has no ' + mode + ' material.');
  return index;
}

void runSpecularGlbGpuIntegrationFixture().catch(() => {});

