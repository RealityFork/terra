import { parseGLB } from '../src/terra/gltf/glb.ts';
import { readAccessor } from '../src/terra/gltf/gltf-accessor.ts';
import { resolveGltfTextureImages } from '../src/terra/gltf/gltf-images.ts';
import { resolveGltfTextureTransform, transformGltfUv, prepareGltfTextureTransformGpuInputs, TERRA_GLTF_TEXTURE_TRANSFORM_WGSL, KHR_TEXTURE_TRANSFORM } from '../src/terra/gltf/materials/gltf-texture-transform.ts';
import { uploadImageBitmap } from '../src/terra/materials/texture.ts';
import { srgbChannelToLinear } from '../src/terra/gltf/materials/gltf-unlit-gpu-input.ts';

const IMAGE_SIZE = 4;
const OFFSET = [0.1, 0.05] as const;
const SCALE = [2, -1.5] as const;
const ROTATION = Math.PI / 2;

function align4(value: number): number { return Math.ceil(value / 4) * 4; }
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
  const output = new Uint8Array(12 + data.length);
  const view = new DataView(output.buffer);
  view.setUint32(0, data.length, false);
  output.set(typeBytes, 4);
  output.set(data, 8);
  const crcData = new Uint8Array(typeBytes.length + data.length);
  crcData.set(typeBytes);
  crcData.set(data, typeBytes.length);
  view.setUint32(8 + data.length, crc32(crcData), false);
  return output;
}
function pngRgba(width: number, height: number, rgba: Uint8Array): Uint8Array {
  const signature = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdr = new Uint8Array(13);
  const ihdrView = new DataView(ihdr.buffer);
  ihdrView.setUint32(0, width, false);
  ihdrView.setUint32(4, height, false);
  ihdr[8] = 8;
  ihdr[9] = 6;
  const rowBytes = width * 4 + 1;
  const raw = new Uint8Array(rowBytes * height);
  for (let y = 0; y < height; y += 1) {
    raw[y * rowBytes] = 0;
    raw.set(rgba.subarray(y * width * 4, (y + 1) * width * 4), y * rowBytes + 1);
  }
  const zlib = new Uint8Array(2 + 5 + raw.length + 4);
  zlib.set([0x78, 0x01, 0x01, raw.length & 255, raw.length >>> 8]);
  const nlen = (~raw.length) & 0xffff;
  zlib[5] = nlen & 255;
  zlib[6] = nlen >>> 8;
  zlib.set(raw, 7);
  let a = 1;
  let b = 0;
  for (const value of raw) { a = (a + value) % 65521; b = (b + a) % 65521; }
  new DataView(zlib.buffer).setUint32(7 + raw.length, ((b << 16) | a) >>> 0, false);
  const chunks = [pngChunk('IHDR', ihdr), pngChunk('IDAT', zlib), pngChunk('IEND', new Uint8Array())];
  const total = signature.length + chunks.reduce((sum, chunk) => sum + chunk.length, 0);
  const output = new Uint8Array(total);
  let offset = 0;
  output.set(signature, offset); offset += signature.length;
  for (const chunk of chunks) { output.set(chunk, offset); offset += chunk.length; }
  return output;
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
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  bytes.set(bin, binHeader + 8);
  return bytes;
}

function fixtureTexels(): Uint8Array {
  const bytes = new Uint8Array(IMAGE_SIZE * IMAGE_SIZE * 4);
  for (let y = 0; y < IMAGE_SIZE; y += 1) {
    for (let x = 0; x < IMAGE_SIZE; x += 1) {
      const offset = (y * IMAGE_SIZE + x) * 4;
      bytes[offset] = 17 + x * 53;
      bytes[offset + 1] = 19 + y * 57;
      bytes[offset + 2] = 11 + (x * 29 + y * 37) % 230;
      bytes[offset + 3] = 255;
    }
  }
  return bytes;
}

function makeGridGlb(): Uint8Array {
  const texels = fixtureTexels();
  const png = pngRgba(IMAGE_SIZE, IMAGE_SIZE, texels);
  const positions: number[] = [];
  const texcoords0: number[] = [];
  const texcoords1: number[] = [];
  for (let y = 0; y < IMAGE_SIZE; y += 1) {
    for (let x = 0; x < IMAGE_SIZE; x += 1) {
      const x0 = -1 + 2 * x / IMAGE_SIZE;
      const x1 = -1 + 2 * (x + 1) / IMAGE_SIZE;
      const yTop = 1 - 2 * y / IMAGE_SIZE;
      const yBottom = 1 - 2 * (y + 1) / IMAGE_SIZE;
      const quad = [
        [x0, yTop], [x0, yBottom], [x1, yBottom],
        [x0, yTop], [x1, yBottom], [x1, yTop],
      ];
      const targetU = (x + 0.5) / IMAGE_SIZE;
      const targetV = (y + 0.5) / IMAGE_SIZE;
      // Inverse of offset + R(pi/2) * (uv * [2,-1.5]).
      const uv1 = [
        (targetV - OFFSET[1]) / SCALE[0],
        -(targetU - OFFSET[0]) / SCALE[1],
      ];
      for (const [px, py] of quad) {
        positions.push(px!, py!, 0);
        texcoords0.push(0.53, 0.46); // Decoy set proves the extension's texCoord=1 override is used.
        texcoords1.push(uv1[0]!, uv1[1]!);
      }
    }
  }

  const positionBytes = new Uint8Array(positions.length * 4);
  const uv0Bytes = new Uint8Array(texcoords0.length * 4);
  const uv1Bytes = new Uint8Array(texcoords1.length * 4);
  const positionView = new DataView(positionBytes.buffer);
  const uv0View = new DataView(uv0Bytes.buffer);
  const uv1View = new DataView(uv1Bytes.buffer);
  positions.forEach((value, i) => positionView.setFloat32(i * 4, value, true));
  texcoords0.forEach((value, i) => uv0View.setFloat32(i * 4, value, true));
  texcoords1.forEach((value, i) => uv1View.setFloat32(i * 4, value, true));

  const positionOffset = 0;
  const uv0Offset = positionBytes.length;
  const uv1Offset = uv0Offset + uv0Bytes.length;
  const imageOffset = uv1Offset + uv1Bytes.length;
  const rawLength = imageOffset + png.length;
  const bin = new Uint8Array(align4(rawLength));
  bin.set(positionBytes, positionOffset);
  bin.set(uv0Bytes, uv0Offset);
  bin.set(uv1Bytes, uv1Offset);
  bin.set(png, imageOffset);

  return packGlb({
    asset: { version: '2.0', generator: 'Terra self-authored KHR_texture_transform GPU fixture' },
    extensionsUsed: [KHR_TEXTURE_TRANSFORM],
    buffers: [{ byteLength: rawLength }],
    bufferViews: [
      { buffer: 0, byteOffset: positionOffset, byteLength: positionBytes.length, target: 34962 },
      { buffer: 0, byteOffset: uv0Offset, byteLength: uv0Bytes.length, target: 34962 },
      { buffer: 0, byteOffset: uv1Offset, byteLength: uv1Bytes.length, target: 34962 },
      { buffer: 0, byteOffset: imageOffset, byteLength: png.length },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: positions.length / 3, type: 'VEC3', min: [-1, -1, 0], max: [1, 1, 0] },
      { bufferView: 1, componentType: 5126, count: texcoords0.length / 2, type: 'VEC2' },
      { bufferView: 2, componentType: 5126, count: texcoords1.length / 2, type: 'VEC2' },
    ],
    images: [{ bufferView: 3, mimeType: 'image/png' }],
    samplers: [{ magFilter: 9728, minFilter: 9728, wrapS: 33071, wrapT: 33071 }],
    textures: [{ source: 0, sampler: 0 }],
    materials: [{
      pbrMetallicRoughness: {
        baseColorTexture: {
          index: 0,
          texCoord: 0,
          extensions: {
            [KHR_TEXTURE_TRANSFORM]: {
              offset: OFFSET,
              rotation: ROTATION,
              scale: SCALE,
              texCoord: 1,
            },
          },
        },
      },
    }],
    meshes: [{ primitives: [{
      attributes: { POSITION: 0, TEXCOORD_0: 1, TEXCOORD_1: 2 },
      material: 0,
    }] }],
  }, bin);
}

/** Exposed for the CPU fixture test; bytes represent a self-authored valid GLB with a 4x4 PNG. */
export function createGltfTextureTransformGpuFixtureGlb(): Uint8Array {
  return makeGridGlb();
}

function shaderSource(): string {
  return TERRA_GLTF_TEXTURE_TRANSFORM_WGSL + `

@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var imageSampler: sampler;
@group(0) @binding(2) var<uniform> transformParams: TransformParams;

struct TransformParams {
  offset: vec2<f32>,
  scale: vec2<f32>,
  rotation: f32,
  padding0: f32,
  padding1: vec2<f32>,
}
struct VertexOut {
  @builtin(position) position: vec4<f32>,
  @location(0) uv: vec2<f32>,
}
@vertex
fn vertexMain(@location(0) position: vec3<f32>, @location(1) uv: vec2<f32>) -> VertexOut {
  var out: VertexOut;
  out.position = vec4<f32>(position, 1.0);
  out.uv = uv;
  return out;
}
@fragment
fn fragmentMain(input: VertexOut) -> @location(0) vec4<f32> {
  let transformed = terraGltfTransformTextureUv(
    input.uv,
    transformParams.offset,
    transformParams.scale,
    transformParams.rotation
  );
  return textureSample(image, imageSampler, transformed);
}
`;
}

function clampNearestIndex(uv: number, size: number): number {
  return Math.max(0, Math.min(size - 1, Math.floor(uv * size)));
}
function toByte(value: number): number {
  return Math.round(Math.max(0, Math.min(1, value)) * 255);
}
function assertPixel(actual: Uint8Array, expected: readonly number[], label: string): void {
  for (let channel = 0; channel < 4; channel += 1) {
    if (Math.abs(actual[channel]! - expected[channel]!) > 2) {
      throw new Error(label + ' GPU RGBA [' + Array.from(actual).join(',') +
        '] != CPU [' + expected.join(',') + '] (2 byte tolerance)');
    }
  }
}

export async function runGltfTextureTransformGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const buffers: GPUBuffer[] = [];
  const textures: GPUTexture[] = [];
  let decoded: Awaited<ReturnType<typeof resolveGltfTextureImages>> | undefined;
  let uploaded: ReturnType<typeof uploadImageBitmap> | undefined;
  let target: GPUTexture | undefined;
  let readback: GPUBuffer | undefined;
  try {
    const glb = parseGLB(makeGridGlb());
    if (!glb.bin) throw new Error('Texture-transform fixture GLB has no BIN chunk');
    const gltfDocument = glb.json as Record<string, unknown>;
    decoded = await resolveGltfTextureImages(
      gltfDocument as unknown as Parameters<typeof resolveGltfTextureImages>[0],
      [glb.bin],
      { createImageBitmap: (blob) => createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' }) },
    );
    const image = decoded.images.get(0);
    if (!image || image.width !== IMAGE_SIZE || image.height !== IMAGE_SIZE) {
      throw new Error('Production image resolver did not decode the embedded 4x4 PNG');
    }
    const canvas = document.createElement('canvas');
    canvas.width = IMAGE_SIZE;
    canvas.height = IMAGE_SIZE;
    const context = canvas.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('2D context unavailable for decoded-image CPU oracle');
    context.drawImage(image, 0, 0);
    const decodedPixels = context.getImageData(0, 0, IMAGE_SIZE, IMAGE_SIZE).data;

    const material = (gltfDocument.materials as Array<Record<string, unknown>>)[0]!;
    const pbr = material.pbrMetallicRoughness as Record<string, unknown>;
    const textureInfo = pbr.baseColorTexture;
    const transform = resolveGltfTextureTransform(gltfDocument, textureInfo);
    if (transform.texCoord !== 1) {
      throw new Error('KHR_texture_transform texCoord override was not resolved to TEXCOORD_1');
    }
    const gpuTransform = prepareGltfTextureTransformGpuInputs(transform);
    uploaded = uploadImageBitmap(device, image, {
      colorSpace: 'srgb',
      sampler: { minFilter: 9728, magFilter: 9728, wrapS: 33071, wrapT: 33071 },
      flipY: false,
    });
    textures.push(uploaded.texture);

    const primitive = ((gltfDocument.meshes as Array<Record<string, unknown>>)[0]!.primitives as Array<Record<string, unknown>>)[0]!;
    const attributes = primitive.attributes as Record<string, number>;
    const uvAccessorIndex = attributes['TEXCOORD_' + transform.texCoord];
    if (uvAccessorIndex !== 2) throw new Error('Fixture must choose its TEXCOORD_1 accessor by transform override');
    const positions = readAccessor(gltfDocument, [glb.bin], attributes.POSITION!).values;
    const uvs = readAccessor(gltfDocument, [glb.bin], uvAccessorIndex).values;
    const vertexCount = positions.length / 3;
    const interleaved = new Float32Array(vertexCount * 5);
    for (let vertex = 0; vertex < vertexCount; vertex += 1) {
      interleaved[vertex * 5] = positions[vertex * 3]!;
      interleaved[vertex * 5 + 1] = positions[vertex * 3 + 1]!;
      interleaved[vertex * 5 + 2] = positions[vertex * 3 + 2]!;
      interleaved[vertex * 5 + 3] = uvs[vertex * 2]!;
      interleaved[vertex * 5 + 4] = uvs[vertex * 2 + 1]!;
    }
    const vertexBuffer = device.createBuffer({
      label: 'GLB POSITION + extension-selected TEXCOORD_1 vertex data',
      size: interleaved.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    buffers.push(vertexBuffer);
    device.queue.writeBuffer(vertexBuffer, 0, interleaved);

    const params = new ArrayBuffer(32);
    const paramsView = new DataView(params);
    paramsView.setFloat32(0, gpuTransform.offset[0], true);
    paramsView.setFloat32(4, gpuTransform.offset[1], true);
    paramsView.setFloat32(8, gpuTransform.scale[0], true);
    paramsView.setFloat32(12, gpuTransform.scale[1], true);
    paramsView.setFloat32(16, gpuTransform.rotation, true);
    const uniform = device.createBuffer({
      label: 'KHR_texture_transform f32 parameters',
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    buffers.push(uniform);
    device.queue.writeBuffer(uniform, 0, params);

    const shader = device.createShaderModule({ label: 'KHR_texture_transform WGSL sampling fixture', code: shaderSource() });
    const compilation = await shader.getCompilationInfo();
    const errors = compilation.messages.filter((message) => message.type === 'error');
    if (errors.length) {
      throw new Error('Texture-transform WGSL compilation failed: ' + errors.map((error) =>
        'line ' + error.lineNum + ': ' + error.message).join('; '));
    }
    const bgl = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'non-filtering' } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 32 } },
    ] });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
    const bindGroup = device.createBindGroup({
      layout: bgl,
      entries: [
        { binding: 0, resource: uploaded.view },
        { binding: 1, resource: uploaded.sampler },
        { binding: 2, resource: { buffer: uniform } },
      ],
    });

    device.pushErrorScope('validation');
    let pipeline: GPURenderPipeline | undefined;
    try {
      pipeline = device.createRenderPipeline({
        label: 'KHR_texture_transform sampling pipeline',
        layout,
        vertex: {
          module: shader,
          entryPoint: 'vertexMain',
          buffers: [{
            arrayStride: 20,
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x3' },
              { shaderLocation: 1, offset: 12, format: 'float32x2' },
            ],
          }],
        },
        fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm' }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      });
    } catch (error) {
      await device.popErrorScope();
      throw error;
    }
    const pipelineError = await device.popErrorScope();
    if (pipelineError) throw new Error('Texture-transform pipeline rejected: ' + pipelineError.message);
    if (!pipeline) throw new Error('Texture-transform pipeline was not created');

    target = device.createTexture({
      label: 'texture-transform 4x4 linear color readback target',
      size: { width: IMAGE_SIZE, height: IMAGE_SIZE, depthOrArrayLayers: 1 },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    textures.push(target);
    readback = device.createBuffer({
      label: 'texture-transform 4x4 readback',
      size: 256 * IMAGE_SIZE,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    buffers.push(readback);
    device.pushErrorScope('validation');
    try {
      const encoder = device.createCommandEncoder({ label: 'texture-transform GPU sampling readback' });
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
      pass.setVertexBuffer(0, vertexBuffer);
      pass.draw(vertexCount);
      pass.end();
      encoder.copyTextureToBuffer(
        { texture: target },
        { buffer: readback, bytesPerRow: 256, rowsPerImage: IMAGE_SIZE },
        { width: IMAGE_SIZE, height: IMAGE_SIZE, depthOrArrayLayers: 1 },
      );
      device.queue.submit([encoder.finish()]);
    } catch (error) {
      await device.popErrorScope();
      throw error;
    }
    const drawError = await device.popErrorScope();
    if (drawError) throw new Error('Texture-transform draw validation failed: ' + drawError.message);
    await readback.mapAsync(GPUMapMode.READ);
    const output = new Uint8Array(readback.getMappedRange().slice(0));
    readback.unmap();

    const cpuPixels = new Uint8Array(IMAGE_SIZE * IMAGE_SIZE * 4);
    for (let pixel = 0; pixel < IMAGE_SIZE * IMAGE_SIZE; pixel += 1) {
      const cellFirstVertex = pixel * 6;
      const uv = [uvs[cellFirstVertex * 2]!, uvs[cellFirstVertex * 2 + 1]!];
      const transformedUv = transformGltfUv(uv, {
        ...transform,
        offset: gpuTransform.offset,
        rotation: gpuTransform.rotation,
        scale: gpuTransform.scale,
      });
      const tx = clampNearestIndex(transformedUv[0], IMAGE_SIZE);
      const ty = clampNearestIndex(transformedUv[1], IMAGE_SIZE);
      const sourceOffset = (ty * IMAGE_SIZE + tx) * 4;
      const outOffset = pixel * 4;
      cpuPixels[outOffset] = toByte(srgbChannelToLinear(decodedPixels[sourceOffset]! / 255));
      cpuPixels[outOffset + 1] = toByte(srgbChannelToLinear(decodedPixels[sourceOffset + 1]! / 255));
      cpuPixels[outOffset + 2] = toByte(srgbChannelToLinear(decodedPixels[sourceOffset + 2]! / 255));
      cpuPixels[outOffset + 3] = decodedPixels[sourceOffset + 3]!;
    }

    const maxError = [0, 0, 0, 0];
    for (let y = 0; y < IMAGE_SIZE; y += 1) {
      for (let x = 0; x < IMAGE_SIZE; x += 1) {
        const actualOffset = y * 256 + x * 4;
        const expectedOffset = (y * IMAGE_SIZE + x) * 4;
        const actual = output.slice(actualOffset, actualOffset + 4);
        const expected = cpuPixels.slice(expectedOffset, expectedOffset + 4);
        assertPixel(actual, Array.from(expected), 'pixel ' + x + ',' + y);
        for (let channel = 0; channel < 4; channel += 1) {
          maxError[channel] = Math.max(maxError[channel]!, Math.abs(actual[channel]! - expected[channel]!));
        }
      }
    }

    return 'PASS: embedded GLB PNG resolved and uploaded as sRGB; KHR_texture_transform offset/rotation/negative scale plus texCoord=1 override sampled 16 varied UVs. ' +
      'max RGBA byte error=[' + maxError.join(',') + '], transform=' +
      JSON.stringify({ offset: gpuTransform.offset, rotation: gpuTransform.rotation, scale: gpuTransform.scale, texCoord: gpuTransform.texCoord }) + '.';
  } finally {
    readback?.destroy();
    for (const buffer of buffers) buffer.destroy();
    uploaded?.destroy();
    if (target) target.destroy();
    decoded?.dispose();
    device.destroy();
  }
}
