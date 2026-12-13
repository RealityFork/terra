import { parseGLB } from '../src/terra/gltf/glb.ts';
import { readAccessor } from '../src/terra/gltf/gltf-accessor.ts';
import { resolveGltfTextureImages } from '../src/terra/gltf/gltf-images.ts';
import { resolveGltfUnlitMaterialDescriptors, KHR_MATERIALS_UNLIT } from '../src/terra/gltf/materials/gltf-unlit-materials.ts';
import { prepareGltfUnlitGpuMaterialInputs, evaluateGltfUnlitMaterial, srgbChannelToLinear } from '../src/terra/gltf/materials/gltf-unlit-gpu-input.ts';

const SOURCE_TEXEL = [128, 64, 192, 128] as const;
const FACTOR = [0.8, 0.6, 0.4, 0.75] as const;

function align4(n: number): number { return Math.ceil(n / 4) * 4; }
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
  const chunk = new Uint8Array(12 + data.length);
  const view = new DataView(chunk.buffer);
  view.setUint32(0, data.length, false);
  chunk.set(typeBytes, 4);
  chunk.set(data, 8);
  const crcData = new Uint8Array(typeBytes.length + data.length);
  crcData.set(typeBytes);
  crcData.set(data, typeBytes.length);
  view.setUint32(8 + data.length, crc32(crcData), false);
  return chunk;
}
function png1x1(rgba: readonly number[]): Uint8Array {
  const signature = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdr = new Uint8Array(13);
  const header = new DataView(ihdr.buffer);
  header.setUint32(0, 1, false);
  header.setUint32(4, 1, false);
  ihdr[8] = 8;
  ihdr[9] = 6;
  const row = new Uint8Array([0, ...rgba]);
  const zlib = new Uint8Array(2 + 5 + row.length + 4);
  zlib.set([0x78, 0x01, 0x01, row.length, 0, 0xff - row.length, 0xff]);
  zlib.set(row, 7);
  let a = 1;
  let b = 0;
  for (const value of row) { a = (a + value) % 65521; b = (b + a) % 65521; }
  new DataView(zlib.buffer).setUint32(7 + row.length, ((b << 16) | a) >>> 0, false);
  const chunks = [pngChunk('IHDR', ihdr), pngChunk('IDAT', zlib), pngChunk('IEND', new Uint8Array())];
  const png = new Uint8Array(signature.length + chunks.reduce((sum, x) => sum + x.length, 0));
  let offset = 0;
  png.set(signature, offset); offset += signature.length;
  for (const chunk of chunks) { png.set(chunk, offset); offset += chunk.length; }
  return png;
}
function packGlb(json: Record<string, unknown>, bin: Uint8Array): Uint8Array {
  const jsonBytes = new TextEncoder().encode(JSON.stringify(json));
  const jsonLength = align4(jsonBytes.length);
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
  bytes.set(jsonBytes, 20);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  bytes.set(bin, binHeader + 8);
  return bytes;
}

/** Four valid unlit materials + a back-face single-sided control over shared embedded image/vertex-color data. */
export function createGltfUnlitMaterialGpuFixtureGlb(): Uint8Array {
  const png = png1x1(SOURCE_TEXEL);
  const normal = [-1, -1, 0, 3, -1, 0, -1, 3, 0];
  const reverse = [-1, -1, 0, -1, 3, 0, 3, -1, 0];
  const imageOffset = 84;
  const rawBinLength = imageOffset + png.length;
  const bin = new Uint8Array(align4(rawBinLength));
  const view = new DataView(bin.buffer);
  for (const [baseOffset, positions] of [[0, normal], [36, reverse]] as const) {
    positions.forEach((value, i) => view.setFloat32(baseOffset + i * 4, value, true));
  }
  bin.set([
    128, 192, 64, 128,
    128, 192, 64, 128,
    128, 192, 64, 128,
  ], 72);
  bin.set(png, imageOffset);

  return packGlb({
    asset: { version: '2.0', generator: 'Terra self-authored unlit GPU fixture' },
    extensionsUsed: [KHR_MATERIALS_UNLIT],
    buffers: [{ byteLength: rawBinLength }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: 36, target: 34962 },
      { buffer: 0, byteOffset: 36, byteLength: 36, target: 34962 },
      { buffer: 0, byteOffset: 72, byteLength: 12, target: 34962 },
      { buffer: 0, byteOffset: imageOffset, byteLength: png.length },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [-1, -1, 0], max: [3, 3, 0] },
      { bufferView: 1, componentType: 5126, count: 3, type: 'VEC3', min: [-1, -1, 0], max: [3, 3, 0] },
      { bufferView: 2, componentType: 5121, normalized: true, count: 3, type: 'VEC4' },
    ],
    images: [{ bufferView: 3, mimeType: 'image/png' }],
    textures: [{ source: 0 }],
    materials: [
      { pbrMetallicRoughness: { baseColorFactor: FACTOR, baseColorTexture: { index: 0 } }, alphaMode: 'MASK', alphaCutoff: 0.18, doubleSided: true, extensions: { [KHR_MATERIALS_UNLIT]: {} } },
      { pbrMetallicRoughness: { baseColorFactor: FACTOR, baseColorTexture: { index: 0 } }, alphaMode: 'MASK', alphaCutoff: 0.2, doubleSided: true, extensions: { [KHR_MATERIALS_UNLIT]: {} } },
      { pbrMetallicRoughness: { baseColorFactor: FACTOR, baseColorTexture: { index: 0 } }, alphaMode: 'OPAQUE', doubleSided: false, extensions: { [KHR_MATERIALS_UNLIT]: {} } },
      { pbrMetallicRoughness: { baseColorFactor: FACTOR, baseColorTexture: { index: 0 } }, alphaMode: 'BLEND', doubleSided: true, extensions: { [KHR_MATERIALS_UNLIT]: {} } },
    ],
    meshes: [{ primitives: [
      { attributes: { POSITION: 1, COLOR_0: 2 }, material: 0 },
      { attributes: { POSITION: 1, COLOR_0: 2 }, material: 1 },
      { attributes: { POSITION: 0, COLOR_0: 2 }, material: 2 },
      { attributes: { POSITION: 1, COLOR_0: 2 }, material: 3 },
      { attributes: { POSITION: 1, COLOR_0: 2 }, material: 2 },
    ] }],
  }, bin);
}

/** Same embedded GLB, with selected material indices deliberately using regular lit PBR. */
export function createGltfMixedMaterialPipelineGpuFixtureGlb(pbrMaterialIndices: readonly number[] = [2]): Uint8Array {
  const parsed = parseGLB(createGltfUnlitMaterialGpuFixtureGlb());
  if (!parsed.bin) throw new Error('Fixture GLB has no BIN chunk');
  const document = parsed.json as Record<string, unknown>;
  const materials = document.materials;
  if (!Array.isArray(materials)) throw new Error('Fixture GLB materials are missing');
  for (const materialIndex of pbrMaterialIndices) {
    if (!Number.isSafeInteger(materialIndex) || materialIndex < 0 || materialIndex >= materials.length) {
      throw new RangeError('Fixture PBR material index is out of range');
    }
    const pbrMaterial = materials[materialIndex];
    if (!pbrMaterial || typeof pbrMaterial !== 'object' || Array.isArray(pbrMaterial)) {
      throw new Error('Fixture PBR material is malformed');
    }
    const extensions = (pbrMaterial as Record<string, unknown>).extensions;
    if (!extensions || typeof extensions !== 'object' || Array.isArray(extensions)) {
      throw new Error('Fixture PBR material extensions are malformed');
    }
    delete (extensions as Record<string, unknown>)[KHR_MATERIALS_UNLIT];
  }
  return packGlb(document, parsed.bin);
}

function wgsl(): string {
  return `
struct Material {
  baseColorFactor: vec4<f32>,
  alphaCutoff: f32,
  alphaMode: u32,
  padding: vec2<u32>,
}
@group(0) @binding(0) var<uniform> material: Material;
@group(0) @binding(1) var baseColorTexture: texture_2d<f32>;
@group(0) @binding(2) var materialSampler: sampler;

struct VertexOut {
  @builtin(position) position: vec4<f32>,
  @location(0) color: vec4<f32>,
  @location(1) uv: vec2<f32>,
}

@vertex
fn vertexMain(@location(0) position: vec3<f32>, @location(1) color: vec4<f32>) -> VertexOut {
  var out: VertexOut;
  out.position = vec4<f32>(position, 1.0);
  out.color = color;
  out.uv = vec2<f32>(0.5, 0.5);
  return out;
}

@fragment
fn fragmentMain(input: VertexOut) -> @location(0) vec4<f32> {
  let texel = textureSample(baseColorTexture, materialSampler, input.uv);
  var rgba = material.baseColorFactor * texel * input.color;
  if (material.alphaMode == 1u) {
    if (rgba.a < material.alphaCutoff) {
      discard;
    }
    rgba.a = 1.0;
  }
  if (material.alphaMode == 0u) {
    rgba.a = 1.0;
  }
  return rgba;
}
`;
}

function srgbToLinear(encoded: number): number {
  return srgbChannelToLinear(encoded / 255);
}
function toByte(value: number): number {
  return Math.round(Math.max(0, Math.min(1, value)) * 255);
}
function assertPixel(actual: Uint8Array, expected: readonly number[], label: string): void {
  const tolerance = 2;
  for (let i = 0; i < 4; i += 1) {
    const got = actual[i]!;
    if (Math.abs(got - expected[i]!) > tolerance) {
      throw new Error(label + ' RGBA mismatch: GPU [' + Array.from(actual).join(',') +
        '], CPU [' + expected.join(',') + '], tolerance ' + tolerance + ' byte');
    }
  }
}

async function renderPixel(
  device: GPUDevice,
  pipeline: GPURenderPipeline,
  bindGroup: GPUBindGroup,
  vertexBuffer: GPUBuffer,
  vertexOffset: number,
  background: readonly [number, number, number, number],
): Promise<Uint8Array> {
  const target = device.createTexture({
    label: 'unlit one-pixel fixture target',
    size: { width: 1, height: 1, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const readback = device.createBuffer({
    label: 'unlit one-pixel fixture readback',
    size: 256,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    device.pushErrorScope('validation');
    try {
      const encoder = device.createCommandEncoder({ label: 'unlit fixture draw' });
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: target.createView(),
          clearValue: { r: background[0], g: background[1], b: background[2], a: background[3] },
          loadOp: 'clear',
          storeOp: 'store',
        }],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.setVertexBuffer(0, vertexBuffer, vertexOffset, 84);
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
    const validationError = await device.popErrorScope();
    if (validationError) throw new Error('unlit draw validation failed: ' + validationError.message);
    await readback.mapAsync(GPUMapMode.READ);
    const result = new Uint8Array(readback.getMappedRange().slice(0, 4));
    readback.unmap();
    return result;
  } finally {
    readback.destroy();
    target.destroy();
  }
}

export async function runGltfUnlitMaterialGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const buffers: GPUBuffer[] = [];
  const textures: GPUTexture[] = [];
  let imageResolution: Awaited<ReturnType<typeof resolveGltfTextureImages>> | undefined;
  try {
    const parsed = parseGLB(createGltfUnlitMaterialGpuFixtureGlb());
    if (!parsed.bin) throw new Error('Fixture GLB has no BIN chunk');
    const doc = parsed.json as Record<string, unknown>;
    imageResolution = await resolveGltfTextureImages(
      doc as unknown as Parameters<typeof resolveGltfTextureImages>[0],
      [parsed.bin],
      { createImageBitmap: (blob) => createImageBitmap(blob, {
        colorSpaceConversion: 'none',
        premultiplyAlpha: 'none',
      }) },
    );
    if (imageResolution.textures.length !== 1 || imageResolution.textures[0]?.imageIndex !== 0) {
      throw new Error('Production image resolver did not preserve embedded baseColor texture index');
    }

    const descriptors = resolveGltfUnlitMaterialDescriptors(doc);
    const textureCount = (doc.textures as unknown[]).length;
    const inputs = descriptors.materials.map((descriptor) => {
      if (!descriptor) throw new Error('Fixture material is not unlit');
      return prepareGltfUnlitGpuMaterialInputs(descriptor, textureCount);
    });
    const normalPositions = readAccessor(doc, [parsed.bin], 0).values;
    const reversePositions = readAccessor(doc, [parsed.bin], 1).values;
    const colors = readAccessor(doc, [parsed.bin], 2).values;
    const interleaved = new Float32Array(6 * 7);
    for (let vertex = 0; vertex < 3; vertex += 1) {
      const offset = vertex * 7;
      interleaved.set(Array.from(normalPositions.slice(vertex * 3, vertex * 3 + 3)), offset);
      interleaved.set(Array.from(colors.slice(vertex * 4, vertex * 4 + 4)), offset + 3);
      const reverseOffset = (vertex + 3) * 7;
      interleaved.set(Array.from(reversePositions.slice(vertex * 3, vertex * 3 + 3)), reverseOffset);
      interleaved.set(Array.from(colors.slice(vertex * 4, vertex * 4 + 4)), reverseOffset + 3);
    }
    const vertexBuffer = device.createBuffer({
      label: 'GLB POSITION + normalized COLOR_0 vertices',
      size: interleaved.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    buffers.push(vertexBuffer);
    device.queue.writeBuffer(vertexBuffer, 0, interleaved);

    // The GLB embeds this exact RGBA8 texel; an sRGB GPU texture view performs
    // the RGB transfer decode while leaving alpha linear as required by glTF.
    const texture = device.createTexture({
      label: 'embedded glTF baseColorTexture sRGB view',
      size: { width: 1, height: 1, depthOrArrayLayers: 1 },
      format: 'rgba8unorm-srgb',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    textures.push(texture);
    device.queue.writeTexture(
      { texture },
      new Uint8Array(SOURCE_TEXEL),
      { bytesPerRow: 4, rowsPerImage: 1 },
      { width: 1, height: 1, depthOrArrayLayers: 1 },
    );
    const sampler = device.createSampler({ minFilter: 'nearest', magFilter: 'nearest' });

    const shader = device.createShaderModule({ label: 'standalone KHR_materials_unlit fixture WGSL', code: wgsl() });
    const compilation = await shader.getCompilationInfo();
    const compileErrors = compilation.messages.filter((message) => message.type === 'error');
    if (compileErrors.length) {
      throw new Error('Unlit WGSL compilation failed: ' + compileErrors.map((e) =>
        'line ' + e.lineNum + ': ' + e.message).join('; '));
    }

    const bgl = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 32 } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
    ] });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
    device.pushErrorScope('validation');
    const pipelines: GPURenderPipeline[] = [];
    try {
      const cache = new Map<string, GPURenderPipeline>();
      for (const input of inputs) {
        const mode = input.alphaMode;
        const key = mode + ':' + (input.doubleSided ? 'double' : 'single');
        let pipeline = cache.get(key);
        if (!pipeline) {
          const blend = mode === 'BLEND' ? {
            color: { srcFactor: 'src-alpha' as const, dstFactor: 'one-minus-src-alpha' as const, operation: 'add' as const },
            alpha: { srcFactor: 'one' as const, dstFactor: 'one-minus-src-alpha' as const, operation: 'add' as const },
          } : undefined;
          pipeline = device.createRenderPipeline({
            label: 'unlit ' + key,
            layout,
            vertex: {
              module: shader,
              entryPoint: 'vertexMain',
              buffers: [{
                arrayStride: 28,
                attributes: [
                  { shaderLocation: 0, offset: 0, format: 'float32x3' },
                  { shaderLocation: 1, offset: 12, format: 'float32x4' },
                ],
              }],
            },
            fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm', ...(blend ? { blend } : {}) }] },
            primitive: {
              topology: 'triangle-list',
              frontFace: 'ccw',
              cullMode: input.doubleSided ? 'none' : 'back',
            },
          });
          cache.set(key, pipeline);
          pipelines.push(pipeline);
        }
      }
    } catch (error) {
      const validationError = await device.popErrorScope();
      throw new Error('Unlit pipeline creation failed: ' + validationError?.message + '; ' + String(error));
    }
    const pipelineError = await device.popErrorScope();
    if (pipelineError) throw new Error('Unlit pipeline validation failed: ' + pipelineError.message);

    const bindGroups = inputs.map((input) => {
      const uniform = device.createBuffer({
        label: 'unlit material ' + input.sourceIndex + ' factors',
        size: 32,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      buffers.push(uniform);
      const data = new ArrayBuffer(32);
      const uniformView = new DataView(data);
      input.baseColorFactor.forEach((component, i) => uniformView.setFloat32(i * 4, component, true));
      uniformView.setFloat32(16, input.alphaCutoff, true);
      uniformView.setUint32(20, input.alphaMode === 'OPAQUE' ? 0 : input.alphaMode === 'MASK' ? 1 : 2, true);
      device.queue.writeBuffer(uniform, 0, data);
      return device.createBindGroup({
        layout: bgl,
        entries: [
          { binding: 0, resource: { buffer: uniform } },
          { binding: 1, resource: texture.createView() },
          { binding: 2, resource: sampler },
        ],
      });
    });

    const primitiveMaterials = [0, 1, 2, 3, 2];
    const primitivePositionOffsets = [84, 84, 0, 84, 84];
    const bg: readonly [number, number, number, number] = [0.25, 0.125, 0.5, 0.25];
    const pixels: Uint8Array[] = [];
    for (let primitive = 0; primitive < primitiveMaterials.length; primitive += 1) {
      const materialIndex = primitiveMaterials[primitive]!;
      const input = inputs[materialIndex]!;
      const pipelineKey = input.alphaMode + ':' + (input.doubleSided ? 'double' : 'single');
      const pipeline = pipelines.find((candidate) => candidate.label === 'unlit ' + pipelineKey);
      if (!pipeline) throw new Error('Missing pipeline ' + pipelineKey);
      const clear = primitive === 3 ? bg : [0, 0, 0, 0] as const;
      pixels.push(await renderPixel(
        device,
        pipeline,
        bindGroups[materialIndex]!,
        vertexBuffer,
        primitivePositionOffsets[primitive]!,
        clear,
      ));
    }

    const texelLinear = [
      srgbToLinear(SOURCE_TEXEL[0]),
      srgbToLinear(SOURCE_TEXEL[1]),
      srgbToLinear(SOURCE_TEXEL[2]),
      SOURCE_TEXEL[3] / 255,
    ] as const;
    const vertexColor = colors.slice(0, 4);
    const maskAccepted = evaluateGltfUnlitMaterial(inputs[0]!, {
      baseColorTextureLinearRgba: texelLinear,
      vertexColor,
    });
    const maskRejected = evaluateGltfUnlitMaterial(inputs[1]!, {
      baseColorTextureLinearRgba: texelLinear,
      vertexColor,
    });
    const opaque = evaluateGltfUnlitMaterial(inputs[2]!, {
      baseColorTextureLinearRgba: texelLinear,
      vertexColor,
    });
    const blend = evaluateGltfUnlitMaterial(inputs[3]!, {
      baseColorTextureLinearRgba: texelLinear,
      vertexColor,
    });

    if (maskAccepted.discarded || !maskRejected.discarded || blend.discarded) {
      throw new Error('CPU alpha oracle did not produce expected accepted/rejected/BLEND states');
    }
    assertPixel(pixels[0]!, maskAccepted.rgba.map(toByte), 'double-sided MASK accepted');
    assertPixel(pixels[1]!, [0, 0, 0, 0], 'double-sided MASK rejected');
    assertPixel(pixels[2]!, opaque.rgba.map(toByte), 'single-sided OPAQUE');
    if (pixels[4]!.some((value) => value !== 0)) {
      throw new Error('single-sided back-facing OPAQUE should be culled; GPU pixel [' + Array.from(pixels[4]!).join(',') + ']');
    }

    const clearQuantized = bg.map((value) => Math.round(value * 255) / 255) as [number, number, number, number];
    const blendExpected = [
      blend.rgba[0] * blend.rgba[3] + clearQuantized[0] * (1 - blend.rgba[3]),
      blend.rgba[1] * blend.rgba[3] + clearQuantized[1] * (1 - blend.rgba[3]),
      blend.rgba[2] * blend.rgba[3] + clearQuantized[2] * (1 - blend.rgba[3]),
      blend.rgba[3] + clearQuantized[3] * (1 - blend.rgba[3]),
    ].map(toByte);
    assertPixel(pixels[3]!, blendExpected, 'double-sided BLEND over known background');

    return 'PASS: GLB embedded sRGB RGBA texture + normalized COLOR_0; MASK keep/discard, OPAQUE alpha ignore, BLEND over, and double-sided cull semantics. ' +
      'Pixels mask=[' + Array.from(pixels[0]!).join(',') + '] reject=[' + Array.from(pixels[1]!).join(',') +
      '] opaque=[' + Array.from(pixels[2]!).join(',') + '] blend=[' + Array.from(pixels[3]!).join(',') + '] backfaceCull=[' +
      Array.from(pixels[4]!).join(',') + '].';
  } finally {
    imageResolution?.dispose();
    for (const buffer of buffers) buffer.destroy();
    for (const texture of textures) texture.destroy();
    device.destroy();
  }
}
