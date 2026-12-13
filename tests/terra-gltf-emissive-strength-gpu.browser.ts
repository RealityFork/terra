import { parseGLB } from '../src/terra/gltf/glb.ts';
import { resolveGltfTextureImages } from '../src/terra/gltf/gltf-images.ts';
import { uploadImageBitmap } from '../src/terra/materials/texture.ts';
import {
  KHR_MATERIALS_EMISSIVE_STRENGTH,
  TERRA_GLTF_EMISSIVE_STRENGTH_WGSL,
  evaluateGltfEmissiveRadiance,
  gltfEmissiveSrgbToLinearRgb,
  gltfEmissiveStrengthToF32,
  resolveGltfEmissiveStrengthDescriptors,
} from '../src/terra/gltf/materials/gltf-emissive-strength.ts';

const F32_MAX = float32FromBits(0x7f7fffff);
const F32_PREVIOUS_MAX = float32FromBits(0x7f7ffffe);
const F32_MIN_NORMAL = float32FromBits(0x00800000);
const F32_MIN_SUBNORMAL = float32FromBits(0x00000001);
const BOUNDARY_STRENGTHS = [0, 1, 4, F32_PREVIOUS_MAX, F32_MAX, F32_MIN_NORMAL] as const;
const COLOR_STRENGTHS = [2, 2, 2] as const;
const TOO_LARGE_VALID_JSON_STRENGTH = 1e100;
const COLOR_FACTOR = [0.7, 0.45, 0.2] as const;
const TEXELS = new Uint8Array([
  255, 255, 255, 255,
  128, 64, 32, 255,
  0, 12, 200, 255,
  40, 200, 80, 255,
]);
const F32 = Float32Array.BYTES_PER_ELEMENT;

function float32FromBits(bits: number): number {
  const bytes = new ArrayBuffer(4);
  new DataView(bytes).setUint32(0, bits, true);
  return new DataView(bytes).getFloat32(0, true);
}

function align4(value: number): number { return Math.ceil(value / 4) * 4; }

function crc32(bytes: Uint8Array): number {
  let crc = 0xffffffff;
  for (const byte of bytes) {
    crc ^= byte;
    for (let bit = 0; bit < 8; bit += 1) {
      crc = (crc >>> 1) ^ ((crc & 1) ? 0xedb88320 : 0);
    }
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function pngChunk(type: string, data: Uint8Array): Uint8Array {
  const name = new TextEncoder().encode(type);
  const output = new Uint8Array(12 + data.length);
  const view = new DataView(output.buffer);
  view.setUint32(0, data.length, false);
  output.set(name, 4);
  output.set(data, 8);
  const crcInput = new Uint8Array(name.length + data.length);
  crcInput.set(name);
  crcInput.set(data, name.length);
  view.setUint32(8 + data.length, crc32(crcInput), false);
  return output;
}

function pngRgba2x2(): Uint8Array {
  const signature = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const header = new Uint8Array(13);
  const headerView = new DataView(header.buffer);
  headerView.setUint32(0, 2, false);
  headerView.setUint32(4, 2, false);
  header[8] = 8;
  header[9] = 6;
  const raw = new Uint8Array(18);
  for (let y = 0; y < 2; y += 1) {
    raw[y * 9] = 0;
    raw.set(TEXELS.subarray(y * 8, (y + 1) * 8), y * 9 + 1);
  }
  const deflate = new Uint8Array(2 + 5 + raw.length + 4);
  deflate.set([0x78, 0x01, 0x01, raw.length & 255, raw.length >>> 8, (~raw.length) & 255, ((~raw.length) >>> 8) & 255]);
  deflate.set(raw, 7);
  let a = 1;
  let b = 0;
  for (const byte of raw) {
    a = (a + byte) % 65521;
    b = (b + a) % 65521;
  }
  new DataView(deflate.buffer).setUint32(7 + raw.length, ((b << 16) | a) >>> 0, false);
  const chunks = [
    pngChunk('IHDR', header),
    pngChunk('IDAT', deflate),
    pngChunk('IEND', new Uint8Array()),
  ];
  const result = new Uint8Array(signature.length + chunks.reduce((sum, item) => sum + item.length, 0));
  let offset = 0;
  result.set(signature, offset);
  offset += signature.length;
  for (const chunk of chunks) {
    result.set(chunk, offset);
    offset += chunk.length;
  }
  return result;
}

function packGlb(document: Record<string, unknown>, bin: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = align4(json.length);
  const binLength = align4(bin.length);
  const total = 12 + 8 + jsonLength + 8 + binLength;
  const bytes = new Uint8Array(total);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, total, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  bytes.fill(0x20, 20, 20 + jsonLength);
  bytes.set(json, 20);
  const binOffset = 20 + jsonLength;
  view.setUint32(binOffset, binLength, true);
  view.setUint32(binOffset + 4, 0x004e4942, true);
  bytes.set(bin, binOffset + 8);
  return bytes;
}

/** Valid GLB with a 2x2 sRGB emissive image and material strengths near f32 limits. */
export function createGltfEmissiveStrengthGpuFixtureGlb(): Uint8Array {
  const image = pngRgba2x2();
  const strengthValues = [
    ...BOUNDARY_STRENGTHS,
    ...COLOR_STRENGTHS,
    TOO_LARGE_VALID_JSON_STRENGTH,
  ];
  const materials = strengthValues.map((emissiveStrength, index) => ({
    name: 'emissive strength fixture ' + index,
    emissiveFactor: [1, 1, 1],
    emissiveTexture: { index: 0 },
    extensions: {
      [KHR_MATERIALS_EMISSIVE_STRENGTH]: { emissiveStrength },
    },
  }));
  return packGlb({
    asset: { version: '2.0', generator: 'Terra self-authored emissive strength GPU fixture' },
    extensionsUsed: [KHR_MATERIALS_EMISSIVE_STRENGTH],
    buffers: [{ byteLength: image.length }],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: image.length }],
    images: [{ bufferView: 0, mimeType: 'image/png' }],
    samplers: [{ magFilter: 9728, minFilter: 9728, wrapS: 33071, wrapT: 33071 }],
    textures: [{ source: 0, sampler: 0 }],
    materials,
  }, image);
}

function shaderSource(): string {
  return TERRA_GLTF_EMISSIVE_STRENGTH_WGSL + `

@group(0) @binding(0) var emissiveImage: texture_2d<f32>;
@group(0) @binding(1) var emissiveSampler: sampler;
@group(0) @binding(2) var<storage, read> strengths: array<f32>;
@group(0) @binding(3) var<storage, read_write> outputRadiance: array<vec4<f32>>;

@compute @workgroup_size(8)
fn computeEmissive(@builtin(global_invocation_id) globalId: vec3<u32>) {
  let index = globalId.x;
  if (index >= arrayLength(&strengths)) {
    return;
  }
  var texelIndex = 0u;
  var factor = vec3<f32>(1.0);
  if (index >= 6u) {
    texelIndex = index - 5u;
    factor = vec3<f32>(0.7, 0.45, 0.2);
  }
  let texel = vec2<u32>(texelIndex % 2u, texelIndex / 2u);
  let uv = (vec2<f32>(texel) + vec2<f32>(0.5)) / 2.0;
  let linearSample = textureSampleLevel(emissiveImage, emissiveSampler, uv, 0.0).rgb;
  let radiance = terraGltfEmissiveRadiance(factor, linearSample, strengths[index]);
  outputRadiance[index] = vec4<f32>(radiance, 1.0);
}
`;
}

function expectedRadiance(index: number, strength: number): Float32Array {
  if (index < BOUNDARY_STRENGTHS.length) {
    return evaluateGltfEmissiveRadiance([1, 1, 1], [1, 1, 1], strength);
  }
  const texelIndex = index - BOUNDARY_STRENGTHS.length + 1;
  const offset = texelIndex * 4;
  const srgb = [
    TEXELS[offset]! / 255,
    TEXELS[offset + 1]! / 255,
    TEXELS[offset + 2]! / 255,
  ];
  return evaluateGltfEmissiveRadiance(COLOR_FACTOR, gltfEmissiveSrgbToLinearRgb(srgb), strength);
}

function assertRgbClose(
  actual: Float32Array,
  expected: Float32Array,
  label: string,
  tolerance: number,
  outputScale: readonly [number, number, number] = [1, 1, 1],
): number {
  let maxNormalizedError = 0;
  for (let channel = 0; channel < 3; channel += 1) {
    const error = Math.abs(actual[channel]! - expected[channel]!);
    const normalizedError = outputScale[channel] === 0 ? error : error / outputScale[channel]!;
    maxNormalizedError = Math.max(maxNormalizedError, normalizedError);
    if (!Number.isFinite(actual[channel]!) || normalizedError > tolerance) {
      throw new Error(label + ' channel ' + channel + ': GPU ' + actual[channel] +
        ', CPU ' + expected[channel] + ', absError ' + error +
        ', normalizedLinearSampleError ' + normalizedError +
        '; GPU RGB=' + Array.from(actual).join(',') +
        ', CPU RGB=' + Array.from(expected).join(','));
    }
  }
  return maxNormalizedError;
}

export async function runGltfEmissiveStrengthGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const buffers: GPUBuffer[] = [];
  let textureImage: ReturnType<typeof uploadImageBitmap> | undefined;
  let resolvedImages: Awaited<ReturnType<typeof resolveGltfTextureImages>> | undefined;
  try {
    const glb = parseGLB(createGltfEmissiveStrengthGpuFixtureGlb());
    const document = glb.json as Record<string, unknown>;
    const descriptors = resolveGltfEmissiveStrengthDescriptors(document);
    const gpuCaseCount = BOUNDARY_STRENGTHS.length + COLOR_STRENGTHS.length;
    if (descriptors.materials.length !== gpuCaseCount + 1) {
      throw new Error('GLB parser did not return all emissive-strength material descriptors');
    }
    for (let index = 0; index < descriptors.materials.length; index += 1) {
      const expectedStrength = [
        ...BOUNDARY_STRENGTHS,
        ...COLOR_STRENGTHS,
        TOO_LARGE_VALID_JSON_STRENGTH,
      ][index]!;
      if (descriptors.materials[index]!.emissiveStrength !== expectedStrength) {
        throw new Error('GLB material ' + index + ' emissiveStrength descriptor mismatch');
      }
    }
    if (descriptors.materials[gpuCaseCount]!.emissiveStrength !== TOO_LARGE_VALID_JSON_STRENGTH) {
      throw new Error('Parser must preserve valid JSON strength above Float32 range');
    }
    let f32OverflowRejected = false;
    try {
      gltfEmissiveStrengthToF32(TOO_LARGE_VALID_JSON_STRENGTH);
    } catch {
      f32OverflowRejected = true;
    }
    if (!f32OverflowRejected) throw new Error('Shader adapter must reject strength that overflows Float32');
    if (gltfEmissiveStrengthToF32(F32_MIN_SUBNORMAL) !== F32_MIN_SUBNORMAL) {
      throw new Error('Smallest positive Float32 subnormal should remain representable at the conversion boundary');
    }

    const gpuStrengthValues = Float32Array.from(
      descriptors.materials.slice(0, gpuCaseCount),
      (material) => gltfEmissiveStrengthToF32(material.emissiveStrength),
    );
    if (!Array.from(gpuStrengthValues).every(Number.isFinite)) {
      throw new Error('GPU fixture strengths must be finite f32 values');
    }
    const expected = Array.from(gpuStrengthValues, (strength, index) => expectedRadiance(index, strength));

    resolvedImages = await resolveGltfTextureImages(
      { ...document, buffers: [{ byteLength: glb.bin!.byteLength }] },
      [glb.bin!],
    );
    const resolvedTexture = resolvedImages.textures[0]!;
    textureImage = uploadImageBitmap(device, resolvedTexture.image, {
      colorSpace: 'srgb',
      sampler: { magFilter: 9728, minFilter: 9728, wrapS: 33071, wrapT: 33071 },
    });
    if (textureImage.format !== 'rgba8unorm-srgb') {
      throw new Error('Emissive texture must use the production sRGB texture format');
    }

    const strengthBuffer = device.createBuffer({
      label: 'GLB emissive-strength f32 inputs',
      size: gpuStrengthValues.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    buffers.push(strengthBuffer);
    device.queue.writeBuffer(strengthBuffer, 0, gpuStrengthValues);

    const outputBuffer = device.createBuffer({
      label: 'WGSL linear HDR emissive output',
      size: gpuCaseCount * 4 * F32,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    buffers.push(outputBuffer);
    const readback = device.createBuffer({
      label: 'emissive HDR readback',
      size: gpuCaseCount * 4 * F32,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    buffers.push(readback);

    const shader = device.createShaderModule({
      label: 'KHR_materials_emissive_strength WGSL fixture',
      code: shaderSource(),
    });
    const compilation = await shader.getCompilationInfo();
    const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
    if (shaderErrors.length > 0) {
      throw new Error('Emissive WGSL compilation failed: ' + shaderErrors.map((message) =>
        'line ' + message.lineNum + ': ' + message.message).join('; '));
    }

    const layout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, sampler: { type: 'filtering' } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
    ] });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    const bindGroup = device.createBindGroup({
      layout,
      entries: [
        { binding: 0, resource: textureImage.view },
        { binding: 1, resource: textureImage.sampler },
        { binding: 2, resource: { buffer: strengthBuffer } },
        { binding: 3, resource: { buffer: outputBuffer } },
      ],
    });

    device.pushErrorScope('validation');
    let pipeline: GPUComputePipeline | undefined;
    try {
      pipeline = device.createComputePipeline({
        label: 'KHR_materials_emissive_strength compute pipeline',
        layout: pipelineLayout,
        compute: { module: shader, entryPoint: 'computeEmissive' },
      });
    } catch (error) {
      const validation = await device.popErrorScope();
      throw new Error('Emissive pipeline creation failed: ' +
        (validation?.message ?? (error instanceof Error ? error.message : String(error))));
    }
    const pipelineError = await device.popErrorScope();
    if (pipelineError) throw new Error('Emissive pipeline validation failed: ' + pipelineError.message);
    if (!pipeline) throw new Error('Emissive compute pipeline was not created');

    device.pushErrorScope('validation');
    try {
      const encoder = device.createCommandEncoder({ label: 'emissive HDR compute/readback' });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(2);
      pass.end();
      encoder.copyBufferToBuffer(outputBuffer, 0, readback, 0, gpuCaseCount * 4 * F32);
      device.queue.submit([encoder.finish()]);
    } catch (error) {
      const validation = await device.popErrorScope();
      throw new Error('Emissive dispatch failed: ' +
        (validation?.message ?? (error instanceof Error ? error.message : String(error))));
    }
    const dispatchError = await device.popErrorScope();
    if (dispatchError) throw new Error('Emissive dispatch validation failed: ' + dispatchError.message);

    await readback.mapAsync(GPUMapMode.READ);
    const actual = new Float32Array(readback.getMappedRange().slice(0));
    readback.unmap();
    const rows: string[] = [];
    for (let index = 0; index < gpuCaseCount; index += 1) {
      const actualRgba = actual.subarray(index * 4, index * 4 + 4);
      // WebGPU specifies -srgb conversion as algorithmically close without a numeric error bound.
      // Compare after removing the known factor*strength multiplier, in linear sampled-texture space.
      const isSrgbColorCase = index >= BOUNDARY_STRENGTHS.length;
      const tolerance = isSrgbColorCase ? 1e-3 : 0;
      const outputScale = isSrgbColorCase
        ? [
          COLOR_FACTOR[0] * gpuStrengthValues[index]!,
          COLOR_FACTOR[1] * gpuStrengthValues[index]!,
          COLOR_FACTOR[2] * gpuStrengthValues[index]!,
        ] as const
        : [1, 1, 1] as const;
      const caseError = assertRgbClose(
        actualRgba,
        expected[index]!,
        'emissive strength ' + gpuStrengthValues[index],
        tolerance,
        outputScale,
      );
      if (actualRgba[3] !== 1) throw new Error('Readback alpha sentinel changed at case ' + index);
      rows.push('strength ' + gpuStrengthValues[index] + ' → GPU [' +
        Array.from(actualRgba).slice(0, 3).join(', ') + '], CPU [' +
        Array.from(expected[index]!).join(', ') + '], maxNormalizedSampleError ' + caseError);
    }

    return 'PASS: real GLB material descriptors + sRGB texture view → WGSL linear HDR emissive. ' +
      rows.join('; ') +
      '. Boundary checks include zero, one, previous/max finite f32, min normal f32 with exact white-texel output; colored sRGB samples allow at most 1e-3 absolute linear-sample error after dividing out emissiveFactor×strength (WebGPU specifies algorithmically-close conversion without a fixed numeric bound). ' +
      'The GLB parser accepts 1e100 while f32 conversion rejects it. ' +
      'This validates only emissive multiplication/color transfer, not tone mapping or indirect lighting.';
  } finally {
    textureImage?.destroy();
    resolvedImages?.dispose();
    for (const buffer of buffers) buffer.destroy();
    device.destroy();
  }
}
