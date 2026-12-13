import { parseGLB } from '../src/terra/gltf/glb.ts';
import { KHR_MATERIALS_CLEARCOAT } from '../src/terra/gltf/materials/gltf-clearcoat-materials.ts';
import type { GltfImageResolution } from '../src/terra/gltf/gltf-images.ts';
import { resolveTerraGltfClearcoatDataImages } from '../src/terra/gltf/materials/gltf-clearcoat-texture-owner.ts';
import { composeTerraGltfClearcoatShader, evaluateTerraGltfClearcoatDirect } from '../src/terra/gltf/materials/gltf-clearcoat.ts';
import {
  packTerraGltfClearcoatTextureUniformTail,
  prepareGltfClearcoatTextureMaterials,
  TERRA_GLTF_CLEARCOAT_TEXTURE_WGSL,
  transformTerraGltfClearcoatNormalFromTexture,
} from '../src/terra/gltf/materials/gltf-clearcoat-texture-pbr.ts';
import { createTerraGltfClearcoatTextureOwner, type TerraGltfClearcoatTextureOwner } from '../src/terra/gltf/materials/gltf-clearcoat-texture-owner.ts';

// Standalone production-composed shader/owner fixture, not public-renderer
// integration. Embedded PNG channel bytes are untagged fixture data; the normal
// helper receives a canonical synthetic TEXCOORD_0 tangent frame (T,B,N).
const TEXELS = [
  [153, 72, 36, 255],  // clearcoat texture: sample R
  [40, 179, 70, 255],  // roughness texture: sample G
  [130, 126, 255, 255], // clearcoat normal texture: sample RGB
] as const;
const TEXEL_GRIDS = [
  [[230, 20, 20, 255], [60, 30, 30, 255], [100, 40, 40, 255], [180, 50, 50, 255]],
  [[10, 210, 10, 255], [11, 40, 11, 255], [12, 80, 12, 255], [13, 170, 13, 255]],
  [[128, 128, 255, 255], [220, 120, 240, 255], [130, 200, 220, 255], [100, 100, 255, 255]],
] as const;
const CLEARCOAT_FACTOR = 0.68;
const ROUGHNESS_FACTOR = 0.4;
const NORMAL_SCALE = 0.75;
const BASE_RADIANCE = [0.12, 0.08, 0.04] as const;
const EMISSIVE_RADIANCE = [0.01, 0.015, 0.02] as const;
const INCIDENT_RADIANCE = [0.3, 0.25, 0.2] as const;
const VIEW_DIRECTION = [0, 0, 1] as const;
const LIGHT_DIRECTION = [0.2, 0, 0.9797958971] as const;

function align4(value: number): number {
  return Math.ceil(value / 4) * 4;
}

function crc32(bytes: Uint8Array): number {
  let crc = 0xffffffff;
  for (const byte of bytes) {
    crc ^= byte;
    for (let bit = 0; bit < 8; bit += 1) crc = (crc >>> 1) ^ ((crc & 1) ? 0xedb88320 : 0);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function pngChunk(type: string, data: Uint8Array): Uint8Array {
  const typeBytes = new TextEncoder().encode(type);
  const output = new Uint8Array(12 + data.byteLength);
  const view = new DataView(output.buffer);
  view.setUint32(0, data.byteLength, false);
  output.set(typeBytes, 4);
  output.set(data, 8);
  const crcInput = new Uint8Array(typeBytes.byteLength + data.byteLength);
  crcInput.set(typeBytes);
  crcInput.set(data, typeBytes.byteLength);
  view.setUint32(8 + data.byteLength, crc32(crcInput), false);
  return output;
}

function png1x1(pixel: readonly number[]): Uint8Array {
  const signature = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdr = new Uint8Array(13);
  const header = new DataView(ihdr.buffer);
  header.setUint32(0, 1, false);
  header.setUint32(4, 1, false);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  const scanline = new Uint8Array([0, pixel[0]!, pixel[1]!, pixel[2]!, pixel[3]!]);
  const zlib = new Uint8Array(2 + 5 + scanline.byteLength + 4);
  zlib.set([0x78, 0x01, 0x01, scanline.byteLength, 0, 0xff - scanline.byteLength, 0xff], 0);
  zlib.set(scanline, 7);
  let a = 1;
  let b = 0;
  for (const value of scanline) {
    a = (a + value) % 65521;
    b = (b + a) % 65521;
  }
  const adlerOffset = 7 + scanline.byteLength;
  const adler = new DataView(zlib.buffer);
  adler.setUint32(adlerOffset, ((b << 16) | a) >>> 0, false);
  const chunks = [
    pngChunk('IHDR', ihdr),
    pngChunk('IDAT', zlib),
    pngChunk('IEND', new Uint8Array(0)),
  ];
  const total = signature.byteLength + chunks.reduce((sum, chunk) => sum + chunk.byteLength, 0);
  const output = new Uint8Array(total);
  let offset = 0;
  output.set(signature, offset); offset += signature.byteLength;
  for (const chunk of chunks) { output.set(chunk, offset); offset += chunk.byteLength; }
  return output;
}

function png2x2(pixels: readonly (readonly number[])[]): Uint8Array {
  if (pixels.length !== 4 || pixels.some((pixel) => pixel.length !== 4)) {
    throw new Error('2x2 PNG fixture requires four RGBA texels');
  }
  const signature = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdr = new Uint8Array(13);
  const header = new DataView(ihdr.buffer);
  header.setUint32(0, 2, false);
  header.setUint32(4, 2, false);
  ihdr[8] = 8;
  ihdr[9] = 6;
  const scanline = new Uint8Array(18);
  for (let y = 0; y < 2; y += 1) {
    scanline[y * 9] = 0;
    for (let x = 0; x < 2; x += 1) scanline.set(pixels[y * 2 + x]!, y * 9 + 1 + x * 4);
  }
  const zlib = new Uint8Array(2 + 5 + scanline.byteLength + 4);
  const n = scanline.byteLength;
  zlib.set([0x78, 0x01, 0x01, n & 0xff, n >>> 8, (~n) & 0xff, ((~n) >>> 8) & 0xff], 0);
  zlib.set(scanline, 7);
  let a = 1;
  let b = 0;
  for (const value of scanline) {
    a = (a + value) % 65521;
    b = (b + a) % 65521;
  }
  new DataView(zlib.buffer).setUint32(7 + scanline.byteLength, ((b << 16) | a) >>> 0, false);
  const chunks = [pngChunk('IHDR', ihdr), pngChunk('IDAT', zlib), pngChunk('IEND', new Uint8Array(0))];
  const output = new Uint8Array(signature.byteLength + chunks.reduce((sum, chunk) => sum + chunk.byteLength, 0));
  let offset = 0;
  output.set(signature, offset); offset += signature.byteLength;
  for (const chunk of chunks) { output.set(chunk, offset); offset += chunk.byteLength; }
  return output;
}

function buildClearcoatGlb(includeTextureTransforms = false): Uint8Array {
  const pngs = includeTextureTransforms
    ? TEXEL_GRIDS.map((pixels) => png2x2(pixels))
    : TEXELS.map((pixel) => png1x1(pixel));
  const offsets: number[] = [];
  let binLength = 0;
  for (const png of pngs) {
    binLength = align4(binLength);
    offsets.push(binLength);
    binLength += png.byteLength;
  }
  const bin = new Uint8Array(align4(binLength));
  const bufferViews = pngs.map((png, index) => {
    bin.set(png, offsets[index]!);
    return { buffer: 0, byteOffset: offsets[index], byteLength: png.byteLength };
  });
  const json = {
    asset: { version: '2.0', generator: 'Terra self-authored clearcoat GPU fixture' },
    extensionsUsed: includeTextureTransforms
      ? [KHR_MATERIALS_CLEARCOAT, 'KHR_texture_transform']
      : [KHR_MATERIALS_CLEARCOAT],
    extensionsRequired: includeTextureTransforms
      ? [KHR_MATERIALS_CLEARCOAT, 'KHR_texture_transform']
      : undefined,
    buffers: [{ byteLength: binLength }],
    bufferViews,
    images: pngs.map((_, index) => ({ bufferView: index, mimeType: 'image/png' })),
    textures: pngs.map((_, index) => ({ source: index })),
    materials: [{
      name: 'fixture clearcoat',
      extensions: {
        [KHR_MATERIALS_CLEARCOAT]: {
          clearcoatFactor: CLEARCOAT_FACTOR,
          clearcoatTexture: {
            index: 0,
            ...(includeTextureTransforms ? { extensions: { KHR_texture_transform: { offset: [0, 0], scale: [0.5, 0.5] } } } : {}),
          },
          clearcoatRoughnessFactor: ROUGHNESS_FACTOR,
          clearcoatRoughnessTexture: {
            index: 1,
            texCoord: 0,
            ...(includeTextureTransforms ? { extensions: { KHR_texture_transform: { offset: [0.5, 0], scale: [0.5, 0.5] } } } : {}),
          },
          clearcoatNormalTexture: {
            index: 2,
            scale: NORMAL_SCALE,
            ...(includeTextureTransforms ? { extensions: { KHR_texture_transform: {
              offset: [0.5, 0.5], rotation: Math.PI / 2, scale: [0.5, 0.5], texCoord: 0,
            } } } : {}),
          },
        },
      },
    }],
  };
  const jsonBytes = new TextEncoder().encode(JSON.stringify(json));
  const jsonLength = align4(jsonBytes.byteLength);
  const totalLength = 12 + 8 + jsonLength + 8 + bin.byteLength;
  const output = new Uint8Array(totalLength);
  const view = new DataView(output.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  output.fill(0x20, 20, 20 + jsonLength);
  output.set(jsonBytes, 20);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, bin.byteLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  output.set(bin, binHeader + 8);
  return output;
}

export function createGltfClearcoatMaterialGpuFixtureGlb(): Uint8Array {
  return buildClearcoatGlb();
}

export function createGltfClearcoatTextureTransformFixtureGlb(): Uint8Array {
  return buildClearcoatGlb(true);
}

function wgslFixture(): string {
  return composeTerraGltfClearcoatShader(TERRA_GLTF_CLEARCOAT_TEXTURE_WGSL + ` ` + `
struct ClearcoatFixtureUniforms {
  clearcoatFactor: f32,
  clearcoatRoughnessFactor: f32,
  clearcoatNormalScale: f32,
  textureMask: f32,
  clearcoatRow0: vec4<f32>,
  clearcoatRow1: vec4<f32>,
  roughnessRow0: vec4<f32>,
  roughnessRow1: vec4<f32>,
  normalRow0: vec4<f32>,
  normalRow1: vec4<f32>,
}
@group(0) @binding(0) var<uniform> material: ClearcoatFixtureUniforms;
@group(0) @binding(1) var clearcoatTexture: texture_2d<f32>;
@group(0) @binding(2) var clearcoatSampler: sampler;
@group(0) @binding(3) var roughnessTexture: texture_2d<f32>;
@group(0) @binding(4) var roughnessSampler: sampler;
@group(0) @binding(5) var normalTexture: texture_2d<f32>;
@group(0) @binding(6) var normalSampler: sampler;

struct VertexOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) uv: vec2<f32>,
}

@vertex
fn vertexMain(@builtin(vertex_index) index: u32) -> VertexOutput {
  let positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0)
  );
  let p = positions[index];
  var result: VertexOutput;
  result.position = vec4<f32>(p, 0.0, 1.0);
  result.uv = vec2<f32>(0.5, 0.5);
  return result;
}

@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4<f32> {
  let coatUv = terraGltfClearcoatTextureUv(input.uv, material.clearcoatRow0, material.clearcoatRow1);
  let roughnessUv = terraGltfClearcoatTextureUv(input.uv, material.roughnessRow0, material.roughnessRow1);
  let normalUv = terraGltfClearcoatTextureUv(input.uv, material.normalRow0, material.normalRow1);
  let coatTexel = textureSample(clearcoatTexture, clearcoatSampler, coatUv);
  let roughnessTexel = textureSample(roughnessTexture, roughnessSampler, roughnessUv);
  let normalTexel = textureSample(normalTexture, normalSampler, normalUv);
  let clearcoatNormal = terraGltfClearcoatNormalFromTexture(
    normalTexel.rgb,
    material.clearcoatNormalScale,
    vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(0.0, 1.0, 0.0),
    vec3<f32>(0.0, 0.0, 1.0),
    material.normalRow0,
    material.normalRow1
  );
  let radiance = terraGltfClearcoatDirect(
    vec3<f32>(${BASE_RADIANCE.join(', ')}),
    vec3<f32>(${EMISSIVE_RADIANCE.join(', ')}),
    vec3<f32>(${INCIDENT_RADIANCE.join(', ')}),
    material.clearcoatFactor,
    coatTexel.r,
    material.clearcoatRoughnessFactor,
    roughnessTexel.g,
    clearcoatNormal,
    vec3<f32>(${VIEW_DIRECTION.join(', ')}),
    vec3<f32>(${LIGHT_DIRECTION.join(', ')})
  );
  return vec4<f32>(radiance, 1.0);
}
`);
}

function halfToFloat(bits: number): number {
  const sign = (bits & 0x8000) === 0 ? 1 : -1;
  const exponent = (bits >>> 10) & 31;
  const fraction = bits & 1023;
  if (exponent === 0) return sign * Math.pow(2, -14) * fraction / 1024;
  if (exponent === 31) return fraction === 0 ? sign * Infinity : NaN;
  return sign * Math.pow(2, exponent - 15) * (1 + fraction / 1024);
}

function assertClose(actual: number, expected: number, label: string): void {
  const tolerance = 0.002 + Math.abs(expected) * 0.003;
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > tolerance) {
    throw new Error(`${label}: GPU=${actual}, CPU=${expected}, tolerance=${tolerance}`);
  }
}

export async function runGltfClearcoatMaterialGpuFixture(withTextureTransforms = false): Promise<string> {
  if (!('gpu' in navigator)) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const textures: GPUTexture[] = [];
  const buffers: GPUBuffer[] = [];
  let textureOwner: TerraGltfClearcoatTextureOwner | undefined;
  let readback: GPUBuffer | undefined;
  let imageResolution: GltfImageResolution | undefined;
  try {
    const parsed = parseGLB(buildClearcoatGlb(withTextureTransforms));
    if (!parsed.bin) throw new Error('Generated clearcoat GLB is missing its BIN chunk');
    const textureCount = (parsed.json.textures as unknown[]).length;
    const texturePbr = prepareGltfClearcoatTextureMaterials(parsed.json as unknown as Parameters<typeof prepareGltfClearcoatTextureMaterials>[0], {
      enabled: true,
    }).materials[0];
    if (!texturePbr?.textures.clearcoat || !texturePbr.textures.roughness || !texturePbr.textures.normal) {
      throw new Error('Generated GLB did not produce all three clearcoat texture bindings');
    }

    // Resolve numeric clearcoat maps through the production data-image path:
    // it disables browser color conversion and alpha premultiplication.
    imageResolution = await resolveTerraGltfClearcoatDataImages(
      parsed.json as unknown as Parameters<typeof resolveTerraGltfClearcoatDataImages>[0],
      [parsed.bin],
      { createImageBitmap: (blob, options) => createImageBitmap(blob, options) },
    );
    if (imageResolution.textures.length !== textureCount) {
      throw new Error('Embedded clearcoat texture/image resolution did not preserve texture order');
    }
    if (withTextureTransforms && imageResolution.textures.some((entry) => entry.image.width !== 2 || entry.image.height !== 2)) {
      throw new Error('Transformed clearcoat fixture PNGs did not decode as 2x2 images');
    }

    textureOwner = await createTerraGltfClearcoatTextureOwner(
      device,
      imageResolution,
      [texturePbr],
      { maxGpuBytes: 1024 * 1024 },
    );
    const textureFor = (input: NonNullable<typeof texturePbr.textures.clearcoat>) =>
      textureOwner!.getTexture(input.textureIndex);
    const uniformValues = packTerraGltfClearcoatTextureUniformTail(texturePbr);
    const uniformBuffer = device.createBuffer({
      label: 'clearcoat fixture material factors and independent UV rows',
      size: uniformValues.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    buffers.push(uniformBuffer);
    device.queue.writeBuffer(uniformBuffer, 0, uniformValues);

    const bindGroupLayout = device.createBindGroupLayout({
      label: 'fixture-only clearcoat sample layout',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 112 } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 6, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });
    const pipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [bindGroupLayout],
    });
    const shader = device.createShaderModule({
      label: 'standalone glTF clearcoat material pixel fixture',
      code: wgslFixture(),
    });
    const compilation = await shader.getCompilationInfo();
    const errors = compilation.messages.filter((message) => message.type === 'error');
    if (errors.length > 0) {
      throw new Error('Clearcoat WGSL compilation failed: ' +
        errors.map((message) => `line ${message.lineNum}: ${message.message}`).join('; '));
    }

    device.pushErrorScope('validation');
    let pipeline: GPURenderPipeline | undefined;
    try {
      pipeline = device.createRenderPipeline({
        label: 'clearcoat factors and texture channels pixel pipeline',
        layout: pipelineLayout,
        vertex: { module: shader, entryPoint: 'vertexMain' },
        fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format: 'rgba16float' }] },
        primitive: { topology: 'triangle-list' },
      });
    } catch (error) {
      await device.popErrorScope();
      throw error;
    }
    const pipelineError = await device.popErrorScope();
    if (pipelineError) throw new Error('Clearcoat pixel pipeline rejected: ' + pipelineError.message);
    if (!pipeline) throw new Error('Clearcoat pixel pipeline was not created');

    const clearcoatTexture = textureFor(texturePbr.textures.clearcoat);
    const roughnessTexture = textureFor(texturePbr.textures.roughness!);
    const normalTexture = textureFor(texturePbr.textures.normal!);
    const bindGroup = device.createBindGroup({
      layout: bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 1, resource: clearcoatTexture.view },
        { binding: 2, resource: clearcoatTexture.sampler },
        { binding: 3, resource: roughnessTexture.view },
        { binding: 4, resource: roughnessTexture.sampler },
        { binding: 5, resource: normalTexture.view },
        { binding: 6, resource: normalTexture.sampler },
      ],
    });
    const target = device.createTexture({
      label: 'clearcoat fixture one-pixel radiance output',
      size: { width: 1, height: 1, depthOrArrayLayers: 1 },
      format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    textures.push(target);
    readback = device.createBuffer({
      label: 'clearcoat fixture pixel readback',
      size: 256,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    buffers.push(readback);

    device.pushErrorScope('validation');
    try {
      const encoder = device.createCommandEncoder({ label: 'clearcoat material pixel evaluation' });
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: target.createView(),
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.draw(3);
      pass.end();
      encoder.copyTextureToBuffer(
        { texture: target },
        { buffer: readback, bytesPerRow: 256, rowsPerImage: 1 },
        { width: 1, height: 1, depthOrArrayLayers: 1 },
      );
      device.queue.submit([encoder.finish()]);
    } catch (error) {
      await device.popErrorScope();
      throw error;
    }
    const frameError = await device.popErrorScope();
    if (frameError) throw new Error('Clearcoat draw/readback validation failed: ' + frameError.message);
    if (!readback) throw new Error('Clearcoat pixel readback buffer was not created');

    await readback.mapAsync(GPUMapMode.READ);
    const bytes = new Uint8Array(readback.getMappedRange().slice(0));
    const halfs = new DataView(bytes.buffer);
    const gpuColor = [0, 1, 2, 3].map((channel) => halfToFloat(halfs.getUint16(channel * 2, true)));
    const selectedPixels = withTextureTransforms
      ? [TEXEL_GRIDS[texturePbr.textures.clearcoat.textureIndex]![0]!,
        TEXEL_GRIDS[texturePbr.textures.roughness.textureIndex]![1]!,
        TEXEL_GRIDS[texturePbr.textures.normal.textureIndex]![2]!]
      : [TEXELS[texturePbr.textures.clearcoat.textureIndex]!,
        TEXELS[texturePbr.textures.roughness.textureIndex]!,
        TEXELS[texturePbr.textures.normal.textureIndex]!];
    const texR = selectedPixels[0]![0]! / 255;
    const roughG = selectedPixels[1]![1]! / 255;
    const normalPixel = selectedPixels[2]!;
    const clearcoatNormal = transformTerraGltfClearcoatNormalFromTexture(
      [normalPixel[0] / 255, normalPixel[1] / 255, normalPixel[2] / 255],
      texturePbr.clearcoatNormalScale,
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
      texturePbr.textures.normal!.transform,
    );
    if (!clearcoatNormal) throw new Error('CPU normal transform rejected fixture tangent frame');
    const cpu = evaluateTerraGltfClearcoatDirect({
      baseLayerRadiance: BASE_RADIANCE,
      emissiveRadiance: EMISSIVE_RADIANCE,
      incidentRadiance: INCIDENT_RADIANCE,
      clearcoatFactor: texturePbr.clearcoatFactor,
      clearcoatTextureR: texR,
      clearcoatRoughnessFactor: texturePbr.clearcoatRoughnessFactor,
      clearcoatRoughnessTextureG: roughG,
      clearcoatNormal,
      viewDirection: VIEW_DIRECTION,
      lightDirection: LIGHT_DIRECTION,
    }).radiance;
    for (let channel = 0; channel < 3; channel += 1) {
      assertClose(gpuColor[channel]!, cpu[channel]!, 'pixel RGB channel ' + channel);
    }
    assertClose(gpuColor[3]!, 1, 'pixel alpha');

    return `PASS: ${withTextureTransforms ? 'actual GLB clearcoat slot transforms + ' : ''}R/G/RGB linear texture bindings produced pixel [${gpuColor.map((value) => value.toFixed(5)).join(', ')}], matching the CPU clearcoat oracle [${[...cpu, 1].map((value) => value.toFixed(5)).join(', ')}]. This covers only the bounded direct clearcoat material sample, not full extension rendering.`;
  } finally {
    if (readback?.mapState === 'mapped') readback.unmap();
    if (textureOwner) await textureOwner.disposeAfterSubmittedWork();
    imageResolution?.dispose();
    for (const buffer of buffers) buffer.destroy();
    for (const texture of textures) texture.destroy();
    device.destroy();
  }
}
