import { parseSkinnedSceneGLB, type GltfSkinnedMeshInstance, type GltfSkinnedPrimitive, type ImportedGltfSkinnedScene } from '../../../../src/terra/gltf/animation/gltf-skinned-scene.ts';
import { uploadImageBitmap, type TerraTexture } from '../../../../src/terra/materials/texture.ts';
import type { GltfImageResolution } from '../../../../src/terra/gltf/gltf-images.ts';
import { createGltfGpuSkinningDeformer, type GltfGpuSkinningDeformer } from '../../../../src/terra/gltf/animation/gltf-skinning-gpu.ts';
import { createGltfIndirectSkinningDeformer, type GltfIndirectSkinningDeformer } from '../../../../src/terra/gltf/animation/gltf-skinning-indirect.ts';

export type SkinnedGlbSkinningMode = 'strict' | 'fail-closed';

export interface SkinnedGlbDemoVerification {
  readonly bindPoseMaxPositionError: number;
  readonly animatedPoseMaxPositionError: number;
  readonly bindPoseMaxNormalError: number;
  readonly animatedPoseMaxNormalError: number;
  readonly verificationReadbacks: number;
  readonly frameReadbacks: 0;
  readonly textureTexelDifference: number;
  readonly disabledTextureFactorError: number;
  readonly strictVsIndirectMaxPixelDifference: number;
  readonly animationPixelDifference: number;
  readonly failClosedStatus: number;
  readonly failClosedIndexCount: number;
  readonly recoveryIndexCount: number;
}

export interface SkinnedGlbDemo {
  readonly imported: ImportedGltfSkinnedScene;
  readonly instance: GltfSkinnedMeshInstance;
  readonly primitive: GltfSkinnedPrimitive;
  readonly verification: SkinnedGlbDemoVerification;
  readonly vertexCount: number;
  readonly triangleCount: number;
  readonly mode: SkinnedGlbSkinningMode;
  setMode(mode: SkinnedGlbSkinningMode): void;
  play(): void;
  pause(): void;
  reset(): void;
  start(): void;
  dispose(): void;
}


const RENDER_WGSL = [
  'struct Frame { mvp: mat4x4<f32> };',
  'struct Material { baseColorFactor: vec4<f32> };',
  '@group(0) @binding(0) var<uniform> frame: Frame;',
  '@group(0) @binding(1) var baseColorTexture: texture_2d<f32>;',
  '@group(0) @binding(2) var baseColorSampler: sampler;',
  '@group(0) @binding(3) var<uniform> material: Material;',
  'struct VertexOut { @builtin(position) clip: vec4<f32>, @location(0) uv: vec2<f32>, @location(1) normal: vec3<f32> };',
  '@vertex fn vertexMain(@location(0) position: vec4<f32>, @location(1) normal: vec4<f32>, @location(2) uv: vec2<f32>) -> VertexOut {',
  '  var output: VertexOut;',
  '  output.clip = frame.mvp * vec4<f32>(position.xyz, 1.0);',
  '  output.uv = uv;',
  '  output.normal = normalize(normal.xyz);',
  '  return output;',
  '}',
  '@fragment fn fragmentMain(input: VertexOut) -> @location(0) vec4<f32> {',
  '  let light = normalize(vec3<f32>(0.25, 0.4, 1.0));',
  '  let diffuse = max(dot(normalize(input.normal), light), 0.0);',
  '  let baseColor = textureSample(baseColorTexture, baseColorSampler, input.uv) * material.baseColorFactor;',
  '  return vec4<f32>(baseColor.rgb * (0.28 + 0.72 * diffuse), 1.0);',
  '}',
].join('\n');

const COLOR_VERIFY_WGSL = [
  'struct Material { baseColorFactor: vec4<f32>, useTexture: u32, pad0: u32, pad1: u32, pad2: u32 };',
  '@group(0) @binding(0) var tex: texture_2d<f32>;',
  '@group(0) @binding(1) var texSampler: sampler;',
  '@group(0) @binding(2) var<uniform> material: Material;',
  'struct VertexOut { @builtin(position) position: vec4<f32>, @location(0) uv: vec2<f32> };',
  '@vertex fn vertexMain(@builtin(vertex_index) index: u32) -> VertexOut {',
  '  var positions = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));',
  '  let p = positions[index];',
  '  var output: VertexOut;',
  '  output.position = vec4<f32>(p, 0.0, 1.0);',
  '  output.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5);',
  '  return output;',
  '}',
  '@fragment fn fragmentMain(input: VertexOut) -> @location(0) vec4<f32> {',
  '  var color = material.baseColorFactor;',
  '  if (material.useTexture != 0u) { color *= textureSample(tex, texSampler, input.uv); }',
  '  return color;',
  '}',
].join('\n');

function concatBytes(parts: readonly Uint8Array[]): Uint8Array {
  const output = new Uint8Array(parts.reduce((size, part) => size + part.byteLength, 0));
  let offset = 0;
  for (const part of parts) { output.set(part, offset); offset += part.byteLength; }
  return output;
}

function pngChunk(type: string, data: Uint8Array): Uint8Array {
  const typeBytes = new TextEncoder().encode(type);
  const bytes = new Uint8Array(12 + data.byteLength);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, data.byteLength, false);
  bytes.set(typeBytes, 4);
  bytes.set(data, 8);
  let crc = 0xffffffff;
  for (let i = 4; i < 8 + data.byteLength; i += 1) {
    crc ^= bytes[i]!;
    for (let bit = 0; bit < 8; bit += 1) crc = (crc >>> 1) ^ ((crc & 1) ? 0xedb88320 : 0);
  }
  view.setUint32(8 + data.byteLength, (crc ^ 0xffffffff) >>> 0, false);
  return bytes;
}

/** Build an original 2x1 RGBA PNG with red and blue texels for deterministic GPU sampling. */
function buildTwoTexelPng(): Uint8Array {
  const scanline = new Uint8Array([0, 240, 32, 24, 255, 24, 64, 240, 255]);
  let adlerB = 0;
  let runningA = 1;
  for (const value of scanline) {
    runningA = (runningA + value) % 65521;
    adlerB = (adlerB + runningA) % 65521;
  }
  const zlib = new Uint8Array(2 + 5 + scanline.byteLength + 4);
  zlib[0] = 0x78; zlib[1] = 0x01; zlib[2] = 0x01;
  zlib[3] = scanline.byteLength; zlib[4] = 0;
  zlib[5] = (~scanline.byteLength) & 0xff; zlib[6] = ((~scanline.byteLength) >>> 8) & 0xff;
  zlib.set(scanline, 7);
  const adler = ((adlerB << 16) | runningA) >>> 0;
  new DataView(zlib.buffer).setUint32(7 + scanline.byteLength, adler, false);
  const header = new Uint8Array(13);
  const headerView = new DataView(header.buffer);
  headerView.setUint32(0, 2, false); headerView.setUint32(4, 1, false);
  header[8] = 8; header[9] = 6;
  return concatBytes([
    new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    pngChunk('IHDR', header), pngChunk('IDAT', zlib), pngChunk('IEND', new Uint8Array(0)),
  ]);
}

function appendAligned(chunks: Uint8Array[], source: ArrayBufferView): number {
  let length = chunks.reduce((sum, item) => sum + item.byteLength, 0);
  const padding = (4 - length % 4) % 4;
  if (padding > 0) {
    chunks.push(new Uint8Array(padding));
    length += padding;
  }
  const data = new Uint8Array(source.buffer, source.byteOffset, source.byteLength).slice();
  const offset = length;
  chunks.push(data);
  return offset;
}

/** Build a small in-memory GLB fixture so the demo always exercises the adapter. */
export function buildTwoJointRibbonGLB(): Uint8Array {
  const segments = 20;
  const positions = new Float32Array((segments + 1) * 2 * 3);
  const normals = new Float32Array(positions.length);
  const joints = new Uint8Array((segments + 1) * 2 * 4);
  const weights = new Float32Array(joints.length);
  const indices = new Uint16Array(segments * 6);

  for (let step = 0; step <= segments; step += 1) {
    const x = -1 + 2 * step / segments;
    const blend = Math.max(0, Math.min(1, (x + 0.2) / 0.8));
    for (let side = 0; side < 2; side += 1) {
      const vertex = step * 2 + side;
      const p = vertex * 3;
      positions[p] = x;
      positions[p + 1] = side === 0 ? -0.16 : 0.16;
      positions[p + 2] = 0;
      normals[p + 2] = 1;
      const j = vertex * 4;
      joints[j] = 0;
      joints[j + 1] = 1;
      weights[j] = 1 - blend;
      weights[j + 1] = blend;
    }
  }
  let index = 0;
  for (let step = 0; step < segments; step += 1) {
    const bottom = step * 2;
    const top = bottom + 1;
    const nextBottom = bottom + 2;
    const nextTop = bottom + 3;
    indices[index++] = bottom;
    indices[index++] = nextBottom;
    indices[index++] = top;
    indices[index++] = top;
    indices[index++] = nextBottom;
    indices[index++] = nextTop;
  }

  const texcoords = new Float32Array((segments + 1) * 2 * 2);
  for (let step = 0; step <= segments; step += 1) {
    for (let side = 0; side < 2; side += 1) {
      const vertex = step * 2 + side;
      texcoords[vertex * 2] = step / segments;
      texcoords[vertex * 2 + 1] = side;
    }
  }

  const inverseBind = new Float32Array(32);
  inverseBind[0] = inverseBind[5] = inverseBind[10] = inverseBind[15] = 1;
  inverseBind[16] = 1;
  inverseBind[21] = 1;
  inverseBind[26] = 1;
  inverseBind[31] = 1;
  inverseBind[28] = -0.5;

  const times = new Float32Array([0, 1, 2]);
  const rootRotation = new Float32Array([
    0, 0, 0, 1,
    0, 0, Math.sin(-0.28 / 2), Math.cos(-0.28 / 2),
    0, 0, 0, 1,
  ]);
  const childRotation = new Float32Array([
    0, 0, 0, 1,
    0, 0, Math.sin(0.68 / 2), Math.cos(0.68 / 2),
    0, 0, 0, 1,
  ]);

  const chunks: Uint8Array[] = [];
  const bufferViews: Array<{ buffer: number; byteOffset: number; byteLength: number }> = [];
  const accessors: Array<Record<string, unknown>> = [];
  const addAccessor = (
    data: ArrayBufferView,
    componentType: number,
    type: string,
    count: number,
    extra: Record<string, unknown> = {},
  ): number => {
    const byteOffset = appendAligned(chunks, data);
    const byteLength = data.byteLength;
    bufferViews.push({ buffer: 0, byteOffset, byteLength });
    accessors.push({ bufferView: bufferViews.length - 1, componentType, type, count, ...extra });
    return accessors.length - 1;
  };

  const positionMin = [-1, -0.16, 0];
  const positionMax = [1, 0.16, 0];
  const positionAccessor = addAccessor(positions, 5126, 'VEC3', positions.length / 3, { min: positionMin, max: positionMax });
  const normalAccessor = addAccessor(normals, 5126, 'VEC3', normals.length / 3);
  const jointAccessor = addAccessor(joints, 5121, 'VEC4', joints.length / 4);
  const weightAccessor = addAccessor(weights, 5126, 'VEC4', weights.length / 4);
  const indexAccessor = addAccessor(indices, 5123, 'SCALAR', indices.length);
  const texcoordAccessor = addAccessor(texcoords, 5126, 'VEC2', texcoords.length / 2);
  const imageBytes = buildTwoTexelPng();
  const imageOffset = appendAligned(chunks, imageBytes);
  const imageBufferView = bufferViews.length;
  bufferViews.push({ buffer: 0, byteOffset: imageOffset, byteLength: imageBytes.byteLength });
  const inverseBindAccessor = addAccessor(inverseBind, 5126, 'MAT4', 2);
  const timeAccessor = addAccessor(times, 5126, 'SCALAR', times.length, { min: [0], max: [2] });
  const rootRotationAccessor = addAccessor(rootRotation, 5126, 'VEC4', 3);
  const childRotationAccessor = addAccessor(childRotation, 5126, 'VEC4', 3);

  const byteLength = chunks.reduce((sum, item) => sum + item.byteLength, 0);
  const bin = new Uint8Array(byteLength);
  let offset = 0;
  for (const chunk of chunks) {
    bin.set(chunk, offset);
    offset += chunk.byteLength;
  }

  const gltf = {
    asset: { version: '2.0', generator: 'Terra skinned GLB demo fixture' },
    buffers: [{ byteLength }],
    bufferViews,
    accessors,
    meshes: [{
      primitives: [{
        attributes: {
          POSITION: positionAccessor,
          NORMAL: normalAccessor,
          JOINTS_0: jointAccessor,
          WEIGHTS_0: weightAccessor,
          TEXCOORD_0: texcoordAccessor,
        },
        indices: indexAccessor,
        material: 0,
        mode: 4,
      }],
    }],
    nodes: [
      { mesh: 0, skin: 0 },
      { children: [2] },
      { translation: [0.5, 0, 0] },
    ],
    skins: [{ joints: [1, 2], inverseBindMatrices: inverseBindAccessor }],
    materials: [{
      name: 'Terra two-texel base color',
      pbrMetallicRoughness: {
        baseColorFactor: [0.72, 0.86, 1, 1],
        metallicFactor: 0,
        roughnessFactor: 0.8,
        baseColorTexture: { index: 0 },
      },
      alphaMode: 'OPAQUE',
    }],
    textures: [{ source: 0, sampler: 0 }],
    images: [{ bufferView: imageBufferView, mimeType: 'image/png' }],
    samplers: [{ magFilter: 9728, minFilter: 9728, wrapS: 33071, wrapT: 33071 }],
    scenes: [{ nodes: [0, 1] }],
    scene: 0,
    animations: [{
      samplers: [
        { input: timeAccessor, output: rootRotationAccessor, interpolation: 'LINEAR' },
        { input: timeAccessor, output: childRotationAccessor, interpolation: 'LINEAR' },
      ],
      channels: [
        { sampler: 0, target: { node: 1, path: 'rotation' } },
        { sampler: 1, target: { node: 2, path: 'rotation' } },
      ],
    }],
  };

  const encoder = new TextEncoder();
  const jsonBytes = encoder.encode(JSON.stringify(gltf));
  const jsonChunk = new Uint8Array((jsonBytes.length + 3) & ~3);
  jsonChunk.fill(0x20);
  jsonChunk.set(jsonBytes);
  const binChunk = new Uint8Array((bin.length + 3) & ~3);
  binChunk.set(bin);
  const total = 12 + 8 + jsonChunk.length + 8 + binChunk.length;
  const glb = new Uint8Array(total);
  const view = new DataView(glb.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, total, true);
  view.setUint32(12, jsonChunk.length, true);
  view.setUint32(16, 0x4e4f534a, true);
  glb.set(jsonChunk, 20);
  const binHeader = 20 + jsonChunk.length;
  view.setUint32(binHeader, binChunk.length, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  glb.set(binChunk, binHeader + 8);
  return glb;
}

function createStaticBuffer(device: GPUDevice, label: string, data: ArrayBufferView, usage: GPUBufferUsageFlags): GPUBuffer {
  const buffer = device.createBuffer({ label, size: Math.max(16, data.byteLength), usage, mappedAtCreation: true });
  new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data.buffer as ArrayBuffer, data.byteOffset, data.byteLength));
  buffer.unmap();
  return buffer;
}

function makeColors(positions: Float32Array): Float32Array {
  const count = positions.length / 3;
  const colors = new Float32Array(new ArrayBuffer(count * 16));
  for (let i = 0; i < count; i += 1) {
    const t = (positions[i * 3]! + 1) * 0.5;
    colors[i * 4] = 0.15 + 0.2 * (1 - t);
    colors[i * 4 + 1] = 0.45 + 0.3 * t;
    colors[i * 4 + 2] = 0.82 - 0.35 * t;
    colors[i * 4 + 3] = 1;
  }
  return colors;
}

function matrixForNode(instance: GltfSkinnedMeshInstance): Float32Array {
  const world = instance.node.worldMatrix;
  const sx = 0.78;
  const sy = 2.2;
  const result = new Float32Array(new ArrayBuffer(64));
  for (let column = 0; column < 4; column += 1) {
    const at = column * 4;
    result[at] = world[at]! * sx;
    result[at + 1] = world[at + 1]! * sy;
    result[at + 2] = world[at + 2]!;
    result[at + 3] = world[at + 3]!;
  }
  return result;
}

function maximumDifference(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== b.length) return Infinity;
  let maximum = 0;
  for (let i = 0; i < a.length; i += 1) maximum = Math.max(maximum, Math.abs(a[i]! - b[i]!));
  return maximum;
}
function maximumByteDifference(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== b.length) return Infinity;
  let maximum = 0;
  for (let i = 0; i < a.length; i += 1) maximum = Math.max(maximum, Math.abs(a[i]! - b[i]!));
  return maximum;
}

async function verifyBaseColorTexture(
  device: GPUDevice,
  texture: TerraTexture,
  factor: readonly number[],
): Promise<{ texelDifference: number; disabledFactorError: number }> {
  const colorTexture = device.createTexture({
    label: 'one-shot base color sample verification target',
    size: { width: 2, height: 1, depthOrArrayLayers: 1 },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const uniform = device.createBuffer({
    label: 'one-shot color verification material',
    size: 32,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const staging = device.createBuffer({
    label: 'one-shot color verification readback',
    size: 256,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const module = device.createShaderModule({ label: 'base color texture verification shader', code: COLOR_VERIFY_WGSL });
    const pipeline = await device.createRenderPipelineAsync({
      label: 'base color texture verification pipeline',
      layout: 'auto',
      vertex: { module, entryPoint: 'vertexMain' },
      fragment: { module, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: texture.view },
        { binding: 1, resource: texture.sampler },
        { binding: 2, resource: { buffer: uniform } },
      ],
    });
    const render = async (useTexture: boolean): Promise<Uint8Array> => {
      const bytes = new ArrayBuffer(32);
      const values = new Float32Array(bytes);
      values.set(factor.slice(0, 4), 0);
      new DataView(bytes).setUint32(16, useTexture ? 1 : 0, true);
      device.queue.writeBuffer(uniform, 0, bytes);
      const encoder = device.createCommandEncoder({ label: 'one-shot texture sample verification' });
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: colorTexture.createView(),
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
        { texture: colorTexture },
        { buffer: staging, bytesPerRow: 256, rowsPerImage: 1 },
        { width: 2, height: 1, depthOrArrayLayers: 1 },
      );
      device.queue.submit([encoder.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      const result = new Uint8Array(staging.getMappedRange().slice(0, 8));
      staging.unmap();
      return result;
    };
    const sampled = await render(true);
    const factorOnly = await render(false);
    const texelDifference = Math.max(
      Math.abs(sampled[0]! - sampled[4]!),
      Math.abs(sampled[1]! - sampled[5]!),
      Math.abs(sampled[2]! - sampled[6]!),
    );
    const expectedFactor = factor.slice(0, 4).map((value) => Math.round(value * 255));
    const disabledFactorError = Math.max(
      ...expectedFactor.map((expected, channel) => Math.abs(factorOnly[channel]! - expected)),
      ...expectedFactor.map((expected, channel) => Math.abs(factorOnly[4 + channel]! - expected)),
    );
    if (texelDifference < 64) {
      throw new Error('Base-color texture verification did not distinguish the two PNG texels');
    }
    if (disabledFactorError > 2) {
      throw new Error('Texture-disabled baseColorFactor check exceeded tolerance: ' + disabledFactorError + ' byte values');
    }
    return { texelDifference, disabledFactorError };
  } finally {
    if (staging.mapState === 'mapped') staging.unmap();
    staging.destroy();
    uniform.destroy();
    colorTexture.destroy();
  }
}

export async function createSkinnedGlbRealtimeDemo(
  device: GPUDevice,
  canvas: HTMLCanvasElement,
  format: GPUTextureFormat,
  onPoseStatus: (message: string) => void,
): Promise<SkinnedGlbDemo> {
  const imported = parseSkinnedSceneGLB(buildTwoJointRibbonGLB());
  if (imported.meshInstances.length !== 1 || imported.primitives.length !== 1) {
    throw new Error('Demo fixture must contain exactly one mesh instance and one primitive');
  }
  const instance = imported.meshInstances[0]!;
  const primitive = instance.primitives[0]!;
  const vertexCount = primitive.vertexCount;
  const triangleCount = primitive.triangleCount;
  const outputBytes = vertexCount * 16;

  if (primitive.texcoords0 === null) throw new Error('Demo GLB primitive is missing TEXCOORD_0');
  const baseColorTextureInfo = primitive.material.textures.baseColor;
  if (baseColorTextureInfo === null) throw new Error('Demo GLB primitive is missing baseColorTexture');
  const materialFactor = primitive.material.parameters.pbrMetallicRoughness.baseColorFactor;
  if (primitive.material.parameters.alphaMode !== 'OPAQUE') {
    throw new Error('Demo only supports OPAQUE base-color materials');
  }
  let imageResolution: GltfImageResolution | undefined = await imported.resolveTextureImages();
  const disposeImageResolution = (): void => {
    const resolution = imageResolution;
    imageResolution = undefined;
    resolution?.dispose();
  };
  const textureDescriptor = imageResolution.textures[baseColorTextureInfo.index];
  if (textureDescriptor === undefined) {
    imageResolution.dispose();
    throw new Error('Imported baseColorTexture has no resolved embedded image');
  }
  const context = canvas.getContext('webgpu');
  if (!context) {
    imageResolution.dispose();
    throw new Error('Canvas WebGPU context is unavailable');
  }
  const ratio = Math.min(2, window.devicePixelRatio || 1);
  const resize = (): void => {
    const rect = canvas.getBoundingClientRect();
    canvas.width = Math.max(1, Math.floor(rect.width * ratio));
    canvas.height = Math.max(1, Math.floor(rect.height * ratio));
  };
  resize();
  try {
    context.configure({ device, format, alphaMode: 'opaque' });
  } catch (error) {
    imageResolution.dispose();
    throw error;
  }

  const buffers: GPUBuffer[] = [];
  let baseColorTexture: TerraTexture | undefined;
  let depth: GPUTexture | undefined;
  let raf = 0;
  let disposed = false;
  let playing = false;
  let elapsed = 0;
  let lastTimestamp = 0;
  let errorScopeOpen = true;
  let deformer: GltfGpuSkinningDeformer | undefined;
  let indirectDeformer: GltfIndirectSkinningDeformer | undefined;
  let mode: SkinnedGlbSkinningMode = 'strict';
  let modeGeneration = 0;
  let frameNumber = 0;
  let lastAsyncError: string | undefined;
  const statusPollBuffers: Array<{ buffer: GPUBuffer; busy: boolean }> = [];
  let outputPositions: GPUBuffer;
  let outputNormals: GPUBuffer;

  device.pushErrorScope('validation');
  let renderPipeline: GPURenderPipeline;
  let renderBindGroup: GPUBindGroup;
  let mvpBuffer: GPUBuffer;
  let stagePositions: GPUBuffer;
  let stageNormals: GPUBuffer;
  let stagePixels: GPUBuffer;
  let stageStatus: GPUBuffer;
  let stageDrawArgs: GPUBuffer;
  let verificationTarget: GPUTexture | undefined;
  let texcoordBuffer: GPUBuffer;
  let materialBuffer: GPUBuffer;
  let indexBuffer: GPUBuffer;

  try {
    deformer = await createGltfGpuSkinningDeformer(device, {
      positions: primitive.positions,
      normals: primitive.normals,
      jointIndices0: primitive.jointIndices0,
      weights0: primitive.weights0,
      jointCount: instance.skin.joints.length,
    });
    outputPositions = deformer.positionsBuffer;
    outputNormals = deformer.normalsBuffer;
    indirectDeformer = await createGltfIndirectSkinningDeformer(device, {
      positions: primitive.positions,
      normals: primitive.normals,
      jointIndices0: primitive.jointIndices0,
      weights0: primitive.weights0,
      indices: primitive.indices,
      jointCount: instance.skin.joints.length,
    });
    stagePositions = device.createBuffer({ label: 'verification staging positions', size: outputBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    buffers.push(stagePositions);
    stageNormals = device.createBuffer({ label: 'verification staging normals', size: outputBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    buffers.push(stageNormals);
    mvpBuffer = createStaticBuffer(device, 'scene node world and view matrix', matrixForNode(instance), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    buffers.push(mvpBuffer);
    texcoordBuffer = createStaticBuffer(device, 'glTF TEXCOORD_0', primitive.texcoords0, GPUBufferUsage.VERTEX);
    buffers.push(texcoordBuffer);
    materialBuffer = createStaticBuffer(
      device,
      'glTF core baseColorFactor',
      new Float32Array(materialFactor),
      GPUBufferUsage.UNIFORM,
    );
    buffers.push(materialBuffer);
    const uploadTextureScopeOpen = { value: true };
    device.pushErrorScope('validation');
    try {
      baseColorTexture = uploadImageBitmap(device, textureDescriptor.image, {
        colorSpace: 'srgb',
        sampler: textureDescriptor.sampler.source,
      });
      const uploadValidationError = await device.popErrorScope();
      uploadTextureScopeOpen.value = false;
      await device.queue.onSubmittedWorkDone();
      if (uploadValidationError) throw new Error('Terra baseColorTexture upload failed: ' + uploadValidationError.message);
      disposeImageResolution();
    } catch (error) {
      if (uploadTextureScopeOpen.value) {
        uploadTextureScopeOpen.value = false;
        try { await device.popErrorScope(); } catch { /* Preserve the upload failure. */ }
      }
      try { await device.queue.onSubmittedWorkDone(); } catch { /* Drain any queued external-image copy before closing its bitmap. */ }
      disposeImageResolution();
      baseColorTexture?.destroy();
      baseColorTexture = undefined;
      throw error;
    }
    indexBuffer = createStaticBuffer(device, 'GLB triangle indices', primitive.indices, GPUBufferUsage.INDEX);
    buffers.push(indexBuffer);

    const renderModule = device.createShaderModule({ label: 'skinned GLB render', code: RENDER_WGSL });
    renderPipeline = await device.createRenderPipelineAsync({
      label: 'skinned GLB render pipeline',
      layout: 'auto',
      vertex: {
        module: renderModule,
        entryPoint: 'vertexMain',
        buffers: [
          { arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] },
          { arrayStride: 16, attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x4' }] },
          { arrayStride: 8, attributes: [{ shaderLocation: 2, offset: 0, format: 'float32x2' }] },
        ],
      },
      fragment: { module: renderModule, entryPoint: 'fragmentMain', targets: [{ format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });

    renderBindGroup = device.createBindGroup({
      label: 'render mesh transform and base color material',
      layout: renderPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: mvpBuffer } },
        { binding: 1, resource: baseColorTexture!.view },
        { binding: 2, resource: baseColorTexture!.sampler },
        { binding: 3, resource: { buffer: materialBuffer } },
      ],
    });
    verificationTarget = device.createTexture({
      label: 'strict and fail-closed verification target',
      size: { width: 64, height: 64, depthOrArrayLayers: 1 },
      format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    stagePixels = device.createBuffer({ label: 'verification pixels', size: 64 * 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    stageStatus = device.createBuffer({ label: 'verification skin status', size: 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    stageDrawArgs = device.createBuffer({ label: 'verification indexed indirect arguments', size: 20, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    buffers.push(stagePixels, stageStatus, stageDrawArgs);
    for (let i = 0; i < 3; i += 1) {
      const buffer = device.createBuffer({
        label: `asynchronous fail-closed status readback ${i}`,
        size: 4,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      buffers.push(buffer);
      statusPollBuffers.push({ buffer, busy: false });
    }
    errorScopeOpen = false;
    const validationError = await device.popErrorScope();
    if (validationError) throw new Error(`WebGPU setup validation failed: ${validationError.message}`);
  } catch (error) {
    if (errorScopeOpen) {
      errorScopeOpen = false;
      try { await device.popErrorScope(); } catch { /* Preserve the original error. */ }
    }
    for (const buffer of buffers) buffer.destroy();
    verificationTarget?.destroy();
    deformer?.dispose();
    indirectDeformer?.dispose();
    baseColorTexture?.destroy();
    disposeImageResolution();
    context.unconfigure();
    throw error;
  }

  const dispatchAndRead = async (
    selectedMode: SkinnedGlbSkinningMode,
    matrices: Float32Array,
  ): Promise<{
    positions: Float32Array;
    normals: Float32Array;
    pixels: Uint8Array;
    status: number;
    indexCount: number;
  }> => {
    const selectedDeformer = selectedMode === 'strict' ? deformer! : indirectDeformer!;
    const selectedPositions = selectedMode === 'strict' ? deformer!.positionsBuffer : indirectDeformer!.positionsBuffer;
    const selectedNormals = selectedMode === 'strict' ? deformer!.normalsBuffer : indirectDeformer!.normalsBuffer;
    selectedDeformer.updatePose(matrices);
    const mvp = matrixForNode(instance);
    device.queue.writeBuffer(mvpBuffer, 0, new Uint8Array(mvp.buffer as ArrayBuffer, mvp.byteOffset, mvp.byteLength));
    const encoder = device.createCommandEncoder({ label: `one-shot GLB ${selectedMode} skin verification` });
    if (selectedMode === 'strict') deformer!.encode(encoder);
    else indirectDeformer!.encodeFrame(encoder);
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: verificationTarget!.createView(),
        clearValue: { r: 0.035, g: 0.055, b: 0.09, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    pass.setPipeline(renderPipeline);
    pass.setBindGroup(0, renderBindGroup);
    pass.setVertexBuffer(0, selectedPositions);
    pass.setVertexBuffer(1, selectedNormals);
    pass.setVertexBuffer(2, texcoordBuffer);
    pass.setIndexBuffer(indexBuffer, 'uint32');
    if (selectedMode === 'strict') pass.drawIndexed(primitive.indices.length);
    else pass.drawIndexedIndirect(indirectDeformer!.drawIndirectBuffer, 0);
    pass.end();
    selectedDeformer.copyValidationStatus(encoder, stageStatus);
    if (selectedMode === 'fail-closed') {
      encoder.copyBufferToBuffer(indirectDeformer!.drawIndirectBuffer, 0, stageDrawArgs, 0, 20);
    }
    encoder.copyBufferToBuffer(selectedPositions, 0, stagePositions, 0, outputBytes);
    encoder.copyBufferToBuffer(selectedNormals, 0, stageNormals, 0, outputBytes);
    encoder.copyTextureToBuffer(
      { texture: verificationTarget! },
      { buffer: stagePixels, bytesPerRow: 256, rowsPerImage: 64 },
      { width: 64, height: 64, depthOrArrayLayers: 1 },
    );
    device.queue.submit([encoder.finish()]);
    const maps: Promise<void>[] = [
      stagePositions.mapAsync(GPUMapMode.READ),
      stageNormals.mapAsync(GPUMapMode.READ),
      stageStatus.mapAsync(GPUMapMode.READ),
      stagePixels.mapAsync(GPUMapMode.READ),
    ];
    if (selectedMode === 'fail-closed') maps.push(stageDrawArgs.mapAsync(GPUMapMode.READ));
    await Promise.all(maps);
    const packedPositions = new Float32Array(stagePositions.getMappedRange().slice(0));
    const packedNormals = new Float32Array(stageNormals.getMappedRange().slice(0));
    const pixels = new Uint8Array(stagePixels.getMappedRange().slice(0));
    const statusWord = new Uint32Array(stageStatus.getMappedRange().slice(0))[0]!;
    const args = selectedMode === 'fail-closed'
      ? new Uint32Array(stageDrawArgs.getMappedRange().slice(0))
      : new Uint32Array([primitive.indices.length, 1, 0, 0, 0]);
    for (const buffer of [stagePositions, stageNormals, stageStatus, stagePixels]) buffer.unmap();
    if (selectedMode === 'fail-closed') stageDrawArgs.unmap();
    const positions = new Float32Array(vertexCount * 3);
    const normals = new Float32Array(vertexCount * 3);
    for (let i = 0; i < vertexCount; i += 1) {
      positions[i * 3] = packedPositions[i * 4]!;
      positions[i * 3 + 1] = packedPositions[i * 4 + 1]!;
      positions[i * 3 + 2] = packedPositions[i * 4 + 2]!;
      normals[i * 3] = packedNormals[i * 4]!;
      normals[i * 3 + 1] = packedNormals[i * 4 + 1]!;
      normals[i * 3 + 2] = packedNormals[i * 4 + 2]!;
    }
    return { positions, normals, pixels, status: statusWord, indexCount: args[0]! };
  };

  let bindPoseMaxPositionError: number;
  let animatedPoseMaxPositionError: number;
  let bindPoseMaxNormalError: number;
  let animatedPoseMaxNormalError: number;
  let strictVsIndirectMaxPixelDifference: number;
  let animationPixelDifference: number;
  let failClosedStatus: number;
  let failClosedIndexCount: number;
  let recoveryIndexCount: number;
  let textureTexelDifference: number;
  let disabledTextureFactorError: number;
  try {
    const colorVerification = await verifyBaseColorTexture(device, baseColorTexture!, materialFactor);
    textureTexelDifference = colorVerification.texelDifference;
    disabledTextureFactorError = colorVerification.disabledFactorError;
    const clearOnlyPixels = async (): Promise<Uint8Array> => {
      const encoder = device.createCommandEncoder({ label: 'fail-closed clear-only pixel reference' });
      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: verificationTarget!.createView(),
          clearValue: { r: 0.035, g: 0.055, b: 0.09, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
      });
      pass.end();
      encoder.copyTextureToBuffer(
        { texture: verificationTarget! },
        { buffer: stagePixels, bytesPerRow: 256, rowsPerImage: 64 },
        { width: 64, height: 64, depthOrArrayLayers: 1 },
      );
      device.queue.submit([encoder.finish()]);
      await stagePixels.mapAsync(GPUMapMode.READ);
      const result = new Uint8Array(stagePixels.getMappedRange().slice(0));
      stagePixels.unmap();
      return result;
    };
    const runPose = async (seconds: number): Promise<{
      strict: Awaited<ReturnType<typeof dispatchAndRead>>;
      gated: Awaited<ReturnType<typeof dispatchAndRead>>;
      positionError: number;
      normalError: number;
    }> => {
      imported.animations[0]!.reset();
      imported.animations[0]!.update(seconds, { loop: false });
      const matrices = imported.computeJointMatrices(instance);
      const cpu = imported.skinPrimitiveCpu(instance, 0);
      if (cpu.normals === undefined) throw new Error('CPU reference did not produce normals');
      const strict = await dispatchAndRead('strict', matrices);
      const gated = await dispatchAndRead('fail-closed', matrices);
      if (strict.status !== 0 || gated.status !== 0) {
        throw new Error(`Valid pose was rejected (strict status=${strict.status}, fail-closed status=${gated.status})`);
      }
      if (gated.indexCount !== primitive.indices.length) {
        throw new Error(`Valid fail-closed pose produced ${gated.indexCount} indices; expected ${primitive.indices.length}`);
      }
      const positionError = Math.max(maximumDifference(strict.positions, cpu.positions), maximumDifference(gated.positions, cpu.positions));
      const normalError = Math.max(maximumDifference(strict.normals, cpu.normals), maximumDifference(gated.normals, cpu.normals));
      if (positionError > 5e-4 || normalError > 5e-4) {
        throw new Error(`GPU/CPU GLB skin mismatch at t=${seconds}: positions=${positionError}, normals=${normalError}`);
      }
      const pixelDifference = maximumByteDifference(strict.pixels, gated.pixels);
      if (pixelDifference > 1) {
        throw new Error(`Strict and fail-closed render pixels differ by ${pixelDifference} byte values at t=${seconds}`);
      }
      return { strict, gated, positionError, normalError };
    };
    const bind = await runPose(0);
    const animated = await runPose(1);
    bindPoseMaxPositionError = bind.positionError;
    animatedPoseMaxPositionError = animated.positionError;
    bindPoseMaxNormalError = bind.normalError;
    animatedPoseMaxNormalError = animated.normalError;
    strictVsIndirectMaxPixelDifference = Math.max(
      maximumByteDifference(bind.strict.pixels, bind.gated.pixels),
      maximumByteDifference(animated.strict.pixels, animated.gated.pixels),
    );
    animationPixelDifference = Math.max(
      maximumByteDifference(bind.strict.pixels, animated.strict.pixels),
      maximumByteDifference(bind.gated.pixels, animated.gated.pixels),
    );
    if (animationPixelDifference < 2) throw new Error('Animated pose did not produce a measurable rendered pixel change');

    imported.animations[0]!.reset();
    const singularBlend = imported.computeJointMatrices(instance).slice();
    singularBlend[0] = -1;
    let strictRejected = false;
    try { deformer!.updatePose(singularBlend); } catch { strictRejected = true; }
    if (!strictRejected) throw new Error('Strict skinning did not reject the singular blended vertex transform');
    const clearPixels = await clearOnlyPixels();
    const failed = await dispatchAndRead('fail-closed', singularBlend);
    failClosedStatus = failed.status;
    failClosedIndexCount = failed.indexCount;
    if (failed.status === 0 || failed.indexCount !== 0 || maximumByteDifference(failed.pixels, clearPixels) !== 0) {
      throw new Error(`Fail-closed singular pose did not suppress the same-frame draw (status=${failed.status}, indexCount=${failed.indexCount})`);
    }
    imported.animations[0]!.reset();
    const recoveryMatrices = imported.computeJointMatrices(instance);
    const recovery = await dispatchAndRead('fail-closed', recoveryMatrices);
    recoveryIndexCount = recovery.indexCount;
    if (recovery.status !== 0 || recovery.indexCount !== primitive.indices.length ||
        maximumByteDifference(recovery.pixels, bind.gated.pixels) > 1) {
      throw new Error('Fail-closed skinning did not recover on the next valid pose');
    }
  } catch (error) {
    for (const buffer of buffers) {
      if (buffer.mapState === 'mapped') buffer.unmap();
      buffer.destroy();
    }
    verificationTarget?.destroy();
    deformer?.dispose();
    indirectDeformer?.dispose();
    baseColorTexture?.destroy();
    disposeImageResolution();
    context.unconfigure();
    throw error;
  }
  imported.animations[0]!.reset();

  const resizeObserver = new ResizeObserver(() => {
    resize();
    depth?.destroy();
    depth = undefined;
  });
  resizeObserver.observe(canvas);

  const drawClear = (): void => {
    const encoder = device.createCommandEncoder({ label: 'clear invalid pose frame' });
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: context.getCurrentTexture().createView(), clearValue: { r: 0.035, g: 0.055, b: 0.09, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
    });
    pass.end();
    device.queue.submit([encoder.finish()]);
  };

  const pollAsyncStatus = (slot: { buffer: GPUBuffer; busy: boolean }, generation: number): void => {
    slot.busy = true;
    void slot.buffer.mapAsync(GPUMapMode.READ).then(() => {
      const statusWord = new Uint32Array(slot.buffer.getMappedRange().slice(0))[0]!;
      slot.buffer.unmap();
      if (disposed || generation !== modeGeneration || mode !== 'fail-closed') return;
      lastAsyncError = statusWord === 0 ? undefined : `GPU validation rejected a vertex (status=${statusWord}); indirect draw was suppressed`;
      onPoseStatus(lastAsyncError ?? 'fail-closed · asynchronous GPU validation status: valid');
    }).catch((error: unknown) => {
      if (!disposed && generation === modeGeneration) {
        onPoseStatus(`ASYNC STATUS READ FAILED: ${error instanceof Error ? error.message : String(error)}`);
      }
    }).finally(() => {
      slot.busy = false;
    });
  };

  const render = (timestamp: number): void => {
    if (disposed) return;
    if (playing) {
      if (lastTimestamp !== 0) elapsed += Math.max(0, (timestamp - lastTimestamp) / 1000);
      imported.animations[0]!.update(elapsed, { loop: true });
    }
    lastTimestamp = timestamp;

    try {
      const matrices = imported.computeJointMatrices(instance);
      const activeDeformer = mode === 'strict' ? deformer! : indirectDeformer!;
      activeDeformer.updatePose(matrices);
      const mvp = matrixForNode(instance);
      device.queue.writeBuffer(mvpBuffer, 0, new Uint8Array(mvp.buffer as ArrayBuffer, mvp.byteOffset, mvp.byteLength));

      const encoder = device.createCommandEncoder({ label: `GLB ${mode} compute skin and render frame` });
      if (mode === 'strict') deformer!.encode(encoder);
      else indirectDeformer!.encodeFrame(encoder);

      const pass = encoder.beginRenderPass({
        colorAttachments: [{
          view: context.getCurrentTexture().createView(),
          clearValue: { r: 0.035, g: 0.055, b: 0.09, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        }],
      });
      pass.setPipeline(renderPipeline);
      pass.setBindGroup(0, renderBindGroup);
      pass.setVertexBuffer(0, mode === 'strict' ? outputPositions : indirectDeformer!.positionsBuffer);
      pass.setVertexBuffer(1, mode === 'strict' ? outputNormals : indirectDeformer!.normalsBuffer);
      pass.setVertexBuffer(2, texcoordBuffer);
      pass.setIndexBuffer(indexBuffer, 'uint32');
      if (mode === 'strict') pass.drawIndexed(primitive.indices.length);
      else pass.drawIndexedIndirect(indirectDeformer!.drawIndirectBuffer, 0);
      pass.end();

      let statusSlot: { buffer: GPUBuffer; busy: boolean } | undefined;
      if (mode === 'fail-closed' && frameNumber % 30 === 0) {
        statusSlot = statusPollBuffers.find((slot) => !slot.busy);
        if (statusSlot) indirectDeformer!.copyValidationStatus(encoder, statusSlot.buffer);
      }
      frameNumber += 1;
      device.queue.submit([encoder.finish()]);
      if (statusSlot) pollAsyncStatus(statusSlot, modeGeneration);
      const pose = playing ? `playing · t=${imported.animations[0]!.duration ? (elapsed % imported.animations[0]!.duration).toFixed(2) : '0.00'} s` : 'paused';
      onPoseStatus(`${mode} · ${pose}${mode === 'fail-closed' && lastAsyncError ? ` · ${lastAsyncError}` : ''}`);
    } catch (error) {
      drawClear();
      playing = false;
      onPoseStatus(`POSE SKIPPED (${mode}): ${error instanceof Error ? error.message : String(error)}`);
    }
    raf = requestAnimationFrame(render);
  };

  return {
    imported,
    instance,
    primitive,
    verification: {
      bindPoseMaxPositionError,
      animatedPoseMaxPositionError,
      bindPoseMaxNormalError,
      animatedPoseMaxNormalError,
      verificationReadbacks: 31,
      frameReadbacks: 0,
      textureTexelDifference,
      disabledTextureFactorError,
      strictVsIndirectMaxPixelDifference,
      animationPixelDifference,
      failClosedStatus,
      failClosedIndexCount,
      recoveryIndexCount,
    },
    vertexCount,
    triangleCount,
    get mode(): SkinnedGlbSkinningMode { return mode; },
    setMode(nextMode: SkinnedGlbSkinningMode): void {
      if (disposed || nextMode === mode) return;
      mode = nextMode;
      modeGeneration += 1;
      lastAsyncError = undefined;
      onPoseStatus(`${mode} · ${playing ? 'playing' : 'paused'}`);
    },
    play(): void {
      if (disposed) return;
      playing = true;
      lastTimestamp = 0;
    },
    pause(): void {
      playing = false;
    },
    reset(): void {
      elapsed = 0;
      lastTimestamp = 0;
      imported.animations[0]!.reset();
      playing = false;
    },
    start: () => {
      if (!disposed && raf === 0) raf = requestAnimationFrame(render);
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      if (raf !== 0) cancelAnimationFrame(raf);
      raf = 0;
      resizeObserver.disconnect();
      depth?.destroy();
      verificationTarget?.destroy();
      for (const buffer of buffers) buffer.destroy();
      deformer?.dispose();
      indirectDeformer?.dispose();
      baseColorTexture?.destroy();
      disposeImageResolution();
      context.unconfigure();
    },
  };
}
