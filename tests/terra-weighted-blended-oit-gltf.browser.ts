import { parseTexturedSceneGLB } from '../src/terra/gltf/gltf-textured-scene.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { prepareGltfMaterialDrawPlan } from '../src/terra/gltf/materials/gltf-material-pipeline.ts';
import { uploadImageBitmap } from '../src/terra/materials/texture.ts';
import { createInterleavedGeometry } from '../src/terra/viewer/viewer-geometry.ts';
import { terraViewerShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import { withGltfUnlitViewerShader } from '../src/terra/gltf/materials/gltf-unlit-viewer-shader.ts';
import { resolveGltfUnlitMaterialDescriptors } from '../src/terra/gltf/materials/gltf-unlit-materials.ts';
import { createTerraWeightedBlendedOit, TERRA_WEIGHTED_OIT_WGSL } from '../src/terra/materials/weighted-blended-oit.ts';

const output = document.querySelector<HTMLPreElement>('#result');
const canvas = document.querySelector<HTMLCanvasElement>('#output');
if (!output || !canvas) throw new Error('Missing WBOIT GLB demo elements.');
const WIDTH = 96;
const HEIGHT = 96;
const COLOR_FORMAT: GPUTextureFormat = 'rgba16float';
const RESOLVE_FORMAT: GPUTextureFormat = 'rgba8unorm-srgb';

function assert(condition: boolean, message: string): asserts condition {
  if (!condition) throw new Error(message);
}
function align4(value: number): number { return Math.ceil(value / 4) * 4; }
function pngCrc32(bytes: Uint8Array): number {
  let crc = 0xffffffff;
  for (const byte of bytes) {
    crc ^= byte;
    for (let bit = 0; bit < 8; bit += 1) crc = (crc >>> 1) ^ ((crc & 1) ? 0xedb88320 : 0);
  }
  return (crc ^ 0xffffffff) >>> 0;
}
function pngChunk(type: string, data: Uint8Array): Uint8Array {
  const typeBytes = new TextEncoder().encode(type);
  const chunk = new Uint8Array(12 + data.byteLength);
  const view = new DataView(chunk.buffer);
  view.setUint32(0, data.byteLength, false);
  chunk.set(typeBytes, 4);
  chunk.set(data, 8);
  const crcInput = new Uint8Array(typeBytes.byteLength + data.byteLength);
  crcInput.set(typeBytes);
  crcInput.set(data, typeBytes.byteLength);
  view.setUint32(8 + data.byteLength, pngCrc32(crcInput), false);
  return chunk;
}
function encodeRgbaPng(pixel: readonly [number, number, number, number]): Uint8Array {
  const signature = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const header = new Uint8Array(13);
  const headerView = new DataView(header.buffer);
  headerView.setUint32(0, 1, false);
  headerView.setUint32(4, 1, false);
  header[8] = 8;
  header[9] = 6;
  const raw = new Uint8Array([0, ...pixel]);
  const zlib = new Uint8Array(2 + 5 + raw.byteLength + 4);
  zlib.set([0x78, 0x01, 0x01, raw.byteLength, 0], 0);
  const inverseLength = (~raw.byteLength) & 0xffff;
  zlib[5] = inverseLength & 255;
  zlib[6] = inverseLength >>> 8;
  zlib.set(raw, 7);
  let a = 1;
  let b = 0;
  for (const value of raw) { a = (a + value) % 65521; b = (b + a) % 65521; }
  new DataView(zlib.buffer).setUint32(7 + raw.byteLength, ((b << 16) | a) >>> 0, false);
  const chunks = [pngChunk('IHDR', header), pngChunk('IDAT', zlib), pngChunk('IEND', new Uint8Array(0))];
  const result = new Uint8Array(signature.byteLength + chunks.reduce((sum, part) => sum + part.byteLength, 0));
  let offset = 0;
  result.set(signature, offset); offset += signature.byteLength;
  for (const chunk of chunks) { result.set(chunk, offset); offset += chunk.byteLength; }
  return result;
}
function glbFrom(document: Record<string, unknown>, binary: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = align4(json.byteLength);
  const binLength = align4(binary.byteLength);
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
  const header = 20 + jsonLength;
  view.setUint32(header, binLength, true);
  view.setUint32(header + 4, 0x004e4942, true);
  bytes.set(binary, header + 8);
  return bytes;
}
interface PrimitiveSource {
  positions: Float32Array;
  color: Uint8Array;
  material: number;
}
function buildMaterialGlb(): Uint8Array {
  const image = encodeRgbaPng([220, 238, 255, 153]);
  const views: Record<string, number>[] = [];
  const accessors: Record<string, unknown>[] = [];
  const pieces: Uint8Array[] = [];
  let cursor = 0;
  const append = (data: Uint8Array, target?: number): number => {
    const aligned = align4(cursor);
    if (aligned > cursor) pieces.push(new Uint8Array(aligned - cursor));
    cursor = aligned;
    const index = views.length;
    views.push({ buffer: 0, byteOffset: cursor, byteLength: data.byteLength, ...(target ? { target } : {}) });
    pieces.push(data);
    cursor += data.byteLength;
    return index;
  };
  const accessor = (bufferView: number, componentType: number, count: number, type: string, extra: Record<string, unknown> = {}): number => {
    const index = accessors.length;
    accessors.push({ bufferView, componentType, count, type, ...extra });
    return index;
  };
  const primitives: PrimitiveSource[] = [
    { positions: new Float32Array([-1, -1, 0.88, 3, -1, 0.88, -1, 3, 0.88]), color: new Uint8Array([255,255,255,255, 255,255,255,255, 255,255,255,255]), material: 0 },
    { positions: new Float32Array([-0.84, -0.82, 0.26, 0.84, -0.82, 0.74, 0, 0.86, 0.50]), color: new Uint8Array([255,255,255,232, 255,224,208,204, 255,255,255,216]), material: 1 },
    { positions: new Float32Array([-0.84, -0.82, 0.74, 0.84, -0.82, 0.26, 0, 0.86, 0.50]), color: new Uint8Array([210,255,255,208, 220,255,236,232, 255,255,255,220]), material: 2 },
  ];
  const meshPrimitives: Record<string, unknown>[] = [];
  for (const [primitiveIndex, source] of primitives.entries()) {
    const min = [Infinity, Infinity, Infinity];
    const max = [-Infinity, -Infinity, -Infinity];
    for (let vertex = 0; vertex < source.positions.length / 3; vertex += 1) {
      for (let c = 0; c < 3; c += 1) {
        const value = source.positions[vertex * 3 + c]!;
        min[c] = Math.min(min[c]!, value);
        max[c] = Math.max(max[c]!, value);
      }
    }
    const positionAccessor = accessor(append(new Uint8Array(source.positions.buffer), 34962), 5126, 3, 'VEC3', { min, max });
    const normals = new Float32Array([0,0,1, 0,0,1, 0,0,1]);
    const normalAccessor = accessor(append(new Uint8Array(normals.buffer), 34962), 5126, 3, 'VEC3');
    const uvs = new Float32Array([0.5,0.5, 0.5,0.5, 0.5,0.5]);
    const uvAccessor = accessor(append(new Uint8Array(uvs.buffer), 34962), 5126, 3, 'VEC2');
    const tangents = new Float32Array([1,0,0,1, 1,0,0,1, 1,0,0,1]);
    const tangentAccessor = accessor(append(new Uint8Array(tangents.buffer), 34962), 5126, 3, 'VEC4');
    const colorAccessor = accessor(append(source.color, 34962), 5121, 3, 'VEC4', { normalized: true });
    const indices = new Uint16Array([0,1,2]);
    const indexAccessor = accessor(append(new Uint8Array(indices.buffer), 34963), 5123, 3, 'SCALAR');
    meshPrimitives.push({
      attributes: { POSITION: positionAccessor, NORMAL: normalAccessor, TANGENT: tangentAccessor, TEXCOORD_0: uvAccessor, COLOR_0: colorAccessor },
      indices: indexAccessor,
      material: source.material,
      mode: 4,
      extras: { fixturePrimitive: primitiveIndex },
    });
  }
  const imageView = append(image);
  const binary = new Uint8Array(cursor);
  let binaryOffset = 0;
  for (const piece of pieces) { binary.set(piece, binaryOffset); binaryOffset += piece.byteLength; }
  const json = {
    asset: { version: '2.0', generator: 'Terra WBOIT mixed PBR/unlit material fixture' },
    extensionsUsed: ['KHR_materials_unlit'],
    buffers: [{ byteLength: binary.byteLength }],
    bufferViews: views,
    accessors,
    images: [{ bufferView: imageView, mimeType: 'image/png' }],
    textures: [{ source: 0 }],
    materials: [
      { name: 'Opaque background', pbrMetallicRoughness: { baseColorFactor: [0.045,0.075,0.12,1], metallicFactor: 0, roughnessFactor: 0.78 } },
      { name: 'Blend warm unlit', alphaMode: 'BLEND', extensions: { KHR_materials_unlit: {} }, pbrMetallicRoughness: { baseColorFactor: [1,0.14,0.035,0.68], metallicFactor: 0.15, roughnessFactor: 0.42, baseColorTexture: { index: 0 } } },
      { name: 'Blend cool', alphaMode: 'BLEND', pbrMetallicRoughness: { baseColorFactor: [0.035,0.35,1,0.55], metallicFactor: 0.05, roughnessFactor: 0.34, baseColorTexture: { index: 0 } } },
    ],
    meshes: [{ primitives: meshPrimitives }],
    nodes: [{ mesh: 0 }],
    scenes: [{ nodes: [0] }],
    scene: 0,
  };
  return glbFrom(json, binary);
}
function writeBuffer(device: GPUDevice, buffer: GPUBuffer, data: Float32Array | Uint32Array): void {
  device.queue.writeBuffer(buffer, 0, data.buffer as ArrayBuffer, data.byteOffset, data.byteLength);
}
function makeModelUniforms(): Float32Array {
  const values = new Float32Array(36);
  for (const offset of [0, 16]) {
    values[offset] = 1; values[offset + 5] = 1; values[offset + 10] = 1; values[offset + 15] = 1;
  }
  values[32] = 1;
  return values;
}
function makeSceneUniforms(lightDirection: readonly [number, number, number] = [0, 0, 2]): Float32Array {
  const values = new Float32Array(28);
  values[0] = 1; values[5] = 1; values[10] = 1; values[15] = 1;
  values.set([0,0,2,1], 16);
  values.set([...lightDirection, 12], 20);
  values.set([8,7,6,0], 24);
  return values;
}
function makeDiffuseUniforms(): Float32Array {
  const values = new Float32Array(40);
  values[36] = 0;
  return values;
}
function makeMaterialUniforms(material: ReturnType<typeof parseTexturedSceneGLB> extends Promise<infer T> ? T['materialDescriptors']['defaultMaterial'] : never): Float32Array {
  const p = material.parameters;
  const base = p.pbrMetallicRoughness.baseColorFactor;
  const emissive = p.emissiveFactor;
  const values = new Float32Array(40);
  values.set(base, 0);
  values.set([...emissive, 0], 4);
  values.set([p.pbrMetallicRoughness.metallicFactor, p.pbrMetallicRoughness.roughnessFactor, p.doubleSided ? 1 : 0, 0], 8);
  const alphaMode = p.alphaMode === 'BLEND' ? 2 : p.alphaMode === 'MASK' ? 1 : 0;
  values.set([alphaMode, p.alphaCutoff, 0, 0], 12);
  values.set([1,0,0,0, 0,1,0,0], 16);
  values.set([1,0,0,0, 0,1,0,0], 24);
  values.set([1,0,0,0, 0,1,0,0], 32);
  return values;
}
function makeFallback(device: GPUDevice, rgba: readonly [number,number,number,number]) {
  const texture = device.createTexture({
    size: [1,1,1], format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture({ texture }, new Uint8Array(rgba), { bytesPerRow: 4 }, [1,1,1]);
  return {
    texture,
    view: texture.createView(),
    sampler: device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat' }),
  };
}
async function makePipelines(device: GPUDevice, oit: Awaited<ReturnType<typeof createTerraWeightedBlendedOit>>, groups: GPUPipelineLayout[]): Promise<{ opaque: GPURenderPipeline; blendedPbr: GPURenderPipeline; blendedUnlit: GPURenderPipeline }> {
  const blendedSource = terraViewerShader
    .replace('struct VertexInput {', TERRA_WEIGHTED_OIT_WGSL + '\nstruct VertexInput {')
    .replace(') -> @location(0) vec4<f32> {', ') -> TerraWeightedOitFragmentOutput {')
    .replace('return vec4<f32>(linearColor, outputAlpha);', 'return terraWeightedOitOutput(linearColor, outputAlpha, input.clipPosition.z);');
  const unlitBlendedSource = withGltfUnlitViewerShader(terraViewerShader)
    .replace('struct VertexInput {', TERRA_WEIGHTED_OIT_WGSL + '\nstruct VertexInput {')
    .replace(') -> @location(0) vec4<f32> {', ') -> TerraWeightedOitFragmentOutput {')
    .replace('return vec4<f32>(linearColor, outputAlpha);', 'return terraWeightedOitOutput(linearColor, outputAlpha, input.clipPosition.z);');
  const moduleOpaque = device.createShaderModule({ label: 'WBOIT GLB production PBR opaque shader', code: terraViewerShader });
  const moduleBlendPbr = device.createShaderModule({ label: 'WBOIT GLB production PBR blended shader', code: blendedSource });
  const moduleBlendUnlit = device.createShaderModule({ label: 'WBOIT GLB production unlit blended shader', code: unlitBlendedSource });
  const [opaqueInfo, blendPbrInfo, blendUnlitInfo] = await Promise.all([
    moduleOpaque.getCompilationInfo(), moduleBlendPbr.getCompilationInfo(), moduleBlendUnlit.getCompilationInfo(),
  ]);
  const shaderErrors = [...opaqueInfo.messages, ...blendPbrInfo.messages, ...blendUnlitInfo.messages]
    .filter((message) => message.type === 'error');
  assert(shaderErrors.length === 0, 'Production PBR/unlit WBOIT shader compilation failed: ' + shaderErrors.map((message) => message.message).join('; '));
  return {
    opaque: device.createRenderPipeline({
      label: 'WBOIT GLB opaque PBR pipeline', layout: device.createPipelineLayout({ bindGroupLayouts: groups }),
      vertex: { module: moduleOpaque, entryPoint: 'vertexMain', buffers: [{ arrayStride: 64, attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x3' },
        { shaderLocation: 2, offset: 24, format: 'float32x2' }, { shaderLocation: 3, offset: 32, format: 'float32x4' },
        { shaderLocation: 4, offset: 48, format: 'float32x4' },
      ] }] },
      fragment: { module: moduleOpaque, entryPoint: 'fragmentMain', targets: [{ format: COLOR_FORMAT }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    }),
    blendedPbr: device.createRenderPipeline({
      label: 'WBOIT GLB production PBR blended pipeline', layout: device.createPipelineLayout({ bindGroupLayouts: groups }),
      vertex: { module: moduleBlendPbr, entryPoint: 'vertexMain', buffers: [{ arrayStride: 64, attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x3' },
        { shaderLocation: 2, offset: 24, format: 'float32x2' }, { shaderLocation: 3, offset: 32, format: 'float32x4' },
        { shaderLocation: 4, offset: 48, format: 'float32x4' },
      ] }] },
      fragment: { module: moduleBlendPbr, entryPoint: 'fragmentMain', targets: oit.colorTargetStates() },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less' },
    }),
    blendedUnlit: device.createRenderPipeline({
      label: 'WBOIT GLB production KHR_materials_unlit blended pipeline', layout: device.createPipelineLayout({ bindGroupLayouts: groups }),
      vertex: { module: moduleBlendUnlit, entryPoint: 'vertexMain', buffers: [{ arrayStride: 64, attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x3' },
        { shaderLocation: 2, offset: 24, format: 'float32x2' }, { shaderLocation: 3, offset: 32, format: 'float32x4' },
        { shaderLocation: 4, offset: 48, format: 'float32x4' },
      ] }] },
      fragment: { module: moduleBlendUnlit, entryPoint: 'fragmentMain', targets: oit.colorTargetStates() },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less' },
    }),
  };
}
async function readOutput(device: GPUDevice, texture: GPUTexture): Promise<{ bytes: Uint8ClampedArray; center: number[] }> {
  const bytesPerRow = align4(Math.ceil(WIDTH * 4 / 256) * 256);
  const buffer = device.createBuffer({ size: bytesPerRow * HEIGHT, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const encoder = device.createCommandEncoder({ label: 'WBOIT GLB readback' });
    encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow, rowsPerImage: HEIGHT }, [WIDTH, HEIGHT, 1]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const source = new Uint8Array(buffer.getMappedRange());
    const bytes = new Uint8ClampedArray(WIDTH * HEIGHT * 4);
    for (let y = 0; y < HEIGHT; y += 1) bytes.set(source.subarray(y * bytesPerRow, y * bytesPerRow + WIDTH * 4), y * WIDTH * 4);
    const index = (Math.floor(HEIGHT / 2) * WIDTH + Math.floor(WIDTH / 2)) * 4;
    return { bytes, center: Array.from(bytes.subarray(index, index + 4)) };
  } finally {
    if (buffer.mapState === 'mapped') buffer.unmap();
    buffer.destroy();
  }
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable.');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available.');
  const device = await adapter.requestDevice();
  const uncaptured: GPUError[] = [];
  device.addEventListener('uncapturederror', (event) => uncaptured.push((event as GPUUncapturedErrorEvent).error));
  const glbBytes = buildMaterialGlb();
  const sourceDocument = parseGLB(glbBytes).json;
  const glb = await parseTexturedSceneGLB(glbBytes, { unlitHandling: 'external' });
  const staticMesh = parseStaticGLB(glbBytes, { unlitHandling: 'external' });
  const unlitDescriptors = resolveGltfUnlitMaterialDescriptors(sourceDocument);
  const materialDrawPlan = prepareGltfMaterialDrawPlan(sourceDocument, staticMesh, unlitDescriptors);
  const owned: Array<{ destroy(): void }> = [];
  let oit: Awaited<ReturnType<typeof createTerraWeightedBlendedOit>> | undefined;
  let fallbackColor: ReturnType<typeof makeFallback> | undefined;
  let fallbackNormal: ReturnType<typeof makeFallback> | undefined;
  try {
    oit = await createTerraWeightedBlendedOit(device, { width: WIDTH, height: HEIGHT, outputFormat: RESOLVE_FORMAT });
    fallbackColor = makeFallback(device, [255,255,255,255]);
    fallbackNormal = makeFallback(device, [128,128,255,255]);
    owned.push(fallbackColor, fallbackNormal);
    const sampled = glb.textureImages.textures[0];
    assert(sampled, 'The generated GLB must expose texture index 0.');
    const baseColorGpu = uploadImageBitmap(device, sampled.image, {
      colorSpace: 'srgb',
      sampler: { magFilter: 9729, minFilter: 9729, wrapS: 10497, wrapT: 10497 },
    });
    owned.push(baseColorGpu);

    const sceneBgl = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 112 } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 160 } },
    ] });
    const materialBgl = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 160 } },
      ...[1,3,5,7,9].map((binding) => ({ binding, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' as GPUTextureSampleType, viewDimension: '2d' as GPUTextureViewDimension } })),
      ...[2,4,6,8,10].map((binding) => ({ binding, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' as GPUSamplerBindingType } })),
    ] });
    const modelBgl = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform', minBindingSize: 144 } },
    ] });
    const sceneBuffer = device.createBuffer({ size: 112, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const shBuffer = device.createBuffer({ size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const modelBuffer = device.createBuffer({ size: 144, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    owned.push(sceneBuffer, shBuffer, modelBuffer);
    writeBuffer(device, sceneBuffer, makeSceneUniforms());
    writeBuffer(device, shBuffer, makeDiffuseUniforms());
    writeBuffer(device, modelBuffer, makeModelUniforms());
    const sceneGroup = device.createBindGroup({ layout: sceneBgl, entries: [
      { binding: 0, resource: { buffer: sceneBuffer } }, { binding: 1, resource: { buffer: shBuffer } },
    ] });
    const modelGroup = device.createBindGroup({ layout: modelBgl, entries: [{ binding: 0, resource: { buffer: modelBuffer } }] });
    const groupLayouts = [sceneBgl, materialBgl, modelBgl];
    const pipelines = await makePipelines(device, oit, groupLayouts);
    const materialGroups = new Map<number, GPUBindGroup>();
    const items = glb.primitives.map((primitive, primitiveIndex) => {
      const material = primitive.materialIndex === undefined
        ? glb.materialDescriptors.defaultMaterial
        : glb.materialDescriptors.materials[primitive.materialIndex]!;
      const p = material.parameters;
      if (p.alphaMode === 'MASK') throw new Error('Fixture intentionally requires only OPAQUE and BLEND materials.');
      const base = material.textures.baseColor ? baseColorGpu : fallbackColor!;
      const values = makeMaterialUniforms(material);
      const buffer = device.createBuffer({ size: values.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      owned.push(buffer);
      writeBuffer(device, buffer, values);
      const group = device.createBindGroup({ layout: materialBgl, entries: [
        { binding: 0, resource: { buffer } },
        { binding: 1, resource: base.view }, { binding: 2, resource: base.sampler },
        { binding: 3, resource: fallbackColor!.view }, { binding: 4, resource: fallbackColor!.sampler },
        { binding: 5, resource: fallbackColor!.view }, { binding: 6, resource: fallbackColor!.sampler },
        { binding: 7, resource: fallbackNormal!.view }, { binding: 8, resource: fallbackNormal!.sampler },
        { binding: 9, resource: fallbackColor!.view }, { binding: 10, resource: fallbackColor!.sampler },
      ] });
      materialGroups.set(primitive.materialIndex ?? -1, group);
      const geometry = createInterleavedGeometry(primitive);
      const vertices = device.createBuffer({ size: geometry.vertices.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
      const indices = device.createBuffer({ size: geometry.indices.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
      owned.push(vertices, indices);
      writeBuffer(device, vertices, geometry.vertices);
      writeBuffer(device, indices, geometry.indices);
      const isUnlit = materialDrawPlan[primitiveIndex]?.pipeline === 'unlit';
      return { primitive, material, isUnlit, vertices, indices, indexCount: geometry.indices.length };
    });
    const opaque = items.filter((item) => item.material.parameters.alphaMode === 'OPAQUE');
    const blended = items.filter((item) => item.material.parameters.alphaMode === 'BLEND');
    assert(opaque.length === 1 && blended.length === 2, 'GLB must import 1 OPAQUE and 2 BLEND primitives.');
    assert(blended.filter((item) => item.isUnlit).length === 1 && blended.filter((item) => !item.isUnlit).length === 1,
      'GLB must import one KHR_materials_unlit BLEND and one PBR BLEND primitive.');
    const depth = device.createTexture({ size: [WIDTH, HEIGHT, 1], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT });
    const opaqueColor = device.createTexture({ size: [WIDTH, HEIGHT, 1], format: COLOR_FORMAT, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    const resolved = device.createTexture({ size: [WIDTH, HEIGHT, 1], format: RESOLVE_FORMAT, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    owned.push(depth, opaqueColor, resolved);
    const compositeGroup = oit.createCompositeBindGroup(opaqueColor.createView());

    const render = async (
      reverse: boolean,
      lightDirection: readonly [number, number, number] = [0, 0, 2],
      transparentKind: 'all' | 'unlit' | 'pbr' = 'all',
    ) => {
      writeBuffer(device, sceneBuffer, makeSceneUniforms(lightDirection));
      const encoder = device.createCommandEncoder({ label: reverse ? 'GLB WBOIT reverse transparent order' : 'GLB WBOIT source transparent order' });
      const opaquePass = encoder.beginRenderPass({
        colorAttachments: [{ view: opaqueColor.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0.015, g: 0.02, b: 0.03, a: 1 } }],
        depthStencilAttachment: { view: depth.createView(), depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: 1 },
      });
      opaquePass.setPipeline(pipelines.opaque);
      opaquePass.setBindGroup(0, sceneGroup);
      for (const item of transparentKind === 'all' ? opaque : []) {
        opaquePass.setBindGroup(1, materialGroups.get(item.primitive.materialIndex ?? -1)!);
        opaquePass.setBindGroup(2, modelGroup);
        opaquePass.setVertexBuffer(0, item.vertices);
        opaquePass.setIndexBuffer(item.indices, 'uint32');
        opaquePass.drawIndexed(item.indexCount);
      }
      opaquePass.end();
      const blendPass = oit!.beginTransparentPass(encoder, depth.createView());
      blendPass.setBindGroup(0, sceneGroup);
      const selectedBlend = transparentKind === 'all'
        ? blended
        : blended.filter((item) => transparentKind === 'unlit' ? item.isUnlit : !item.isUnlit);
      for (const item of reverse ? [...selectedBlend].reverse() : selectedBlend) {
        blendPass.setPipeline(item.isUnlit ? pipelines.blendedUnlit : pipelines.blendedPbr);
        blendPass.setBindGroup(1, materialGroups.get(item.primitive.materialIndex ?? -1)!);
        blendPass.setBindGroup(2, modelGroup);
        blendPass.setVertexBuffer(0, item.vertices);
        blendPass.setIndexBuffer(item.indices, 'uint32');
        blendPass.drawIndexed(item.indexCount);
      }
      blendPass.end();
      oit!.encodeComposite(encoder, compositeGroup, resolved.createView());
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
      return readOutput(device, resolved);
    };
    const forward = await render(false);
    const reverse = await render(true);
    const unlitPositive = await render(false, [0, 0, 2], 'unlit');
    const unlitNegative = await render(false, [0, 0, -2], 'unlit');
    const pbrPositive = await render(false, [0, 0, 2], 'pbr');
    const pbrNegative = await render(false, [0, 0, -2], 'pbr');
    let changedPixels = 0;
    for (let i = 0; i < forward.bytes.length; i += 4) {
      const error = Math.max(
        Math.abs(forward.bytes[i]! - reverse.bytes[i]!),
        Math.abs(forward.bytes[i + 1]! - reverse.bytes[i + 1]!),
        Math.abs(forward.bytes[i + 2]! - reverse.bytes[i + 2]!),
      );
      if (error > 1) changedPixels += 1;
    }
    assert(changedPixels === 0, 'WBOIT mixed PBR/unlit output changed under reversed BLEND draw order at ' + changedPixels + ' pixels.');
    assert(forward.center[3] === 255, 'Opaque backdrop should keep resolved alpha at 1.');
    assert(unlitPositive.bytes.every((value, index) => value === unlitNegative.bytes[index]),
      'WBOIT unlit-only output changed under opposite light directions.');
    assert(Math.max(...pbrPositive.center.slice(0, 3).map((value, index) => Math.abs(value - pbrNegative.center[index]!))) > 2,
      'WBOIT PBR-only output did not respond to opposite light directions.');
    const context = canvas.getContext('2d');
    assert(context, 'Canvas 2D context unavailable for result preview.');
    canvas.width = WIDTH; canvas.height = HEIGHT;
    context.putImageData(new ImageData(forward.bytes, WIDTH, HEIGHT), 0, 0);
    assert(uncaptured.length === 0, 'Uncaptured GPU error: ' + uncaptured.map((error) => error.message).join('; '));
    output.textContent = JSON.stringify({
      status: 'PASS',
      input: 'generated self-contained GLB parsed with parseTexturedSceneGLB',
      productionPbrShader: true,
      productionUnlitShader: true,
      mixedBlendRouting: true,
      importedMaterials: items.map((item) => ({
        name: item.material.name,
        alphaMode: item.material.parameters.alphaMode,
        baseColorFactor: item.material.parameters.pbrMetallicRoughness.baseColorFactor,
        baseColorTexture: item.material.textures.baseColor?.index ?? null,
        normalizedColor0: item.primitive.attributes.COLOR_0?.normalized ?? false,
        shading: item.isUnlit ? 'KHR_materials_unlit' : 'PBR',
      })),
      rendered: { opaquePrimitives: opaque.length, blendPrimitives: blended.length, resolution: [WIDTH, HEIGHT] },
      sourceOrderCenterRgba: forward.center,
      reversedOrderCenterRgba: reverse.center,
      unlitPositiveLightCenterRgba: unlitPositive.center,
      unlitNegativeLightCenterRgba: unlitNegative.center,
      pbrPositiveLightCenterRgba: pbrPositive.center,
      pbrNegativeLightCenterRgba: pbrNegative.center,
      differingPixelsOverOneByte: changedPixels,
      contract: [
        'WBOIT is an approximate order-independent blend, not exact depth sorting or physically exact transparency.',
        'The transparent pass depth-tests against the opaque depth attachment and does not write depth.',
        'PBR and KHR_materials_unlit colors use their production viewer WGSL variants, routed per imported material; both combine factor, embedded sRGB base-color texture, and normalized COLOR_0.',
        'No refraction, transmission, MASK pass, viewer integration, or performance claim.',
      ],
    }, null, 2);
  } finally {
    oit?.destroy();
    for (const resource of owned.reverse()) resource.destroy();
    glb.dispose();
    device.destroy();
  }
}

run().catch((error: unknown) => {
  output.dataset.state = 'error';
  output.textContent = 'FAIL: ' + (error instanceof Error ? error.stack ?? error.message : String(error));
});
