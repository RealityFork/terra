import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { projectDiffuseEnvironmentSH } from '../src/terra/lighting/environment/diffuse-ibl.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { prepareViewerPatchGiScene } from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';
import { prepareViewerPatchGiSceneWithColor0 } from '../src/terra/viewer/viewer-patch-gi-color0.ts';
import { buildStaticRendererGlb } from './terra-static-glb-renderer-fixture.ts';
import { selectedScenesLodFixture } from './terra-public-selected-scenes-lod-fixture.ts';
import { quantizedStaticFixture } from './terra-quantized-static-fixture.ts';
import { quantizedTexturedFixture } from './terra-quantized-textured-fixture.ts';
import { quantizedGridGlb } from './terra-quantized-lod-fixture.ts';
import { quantizedTangentGpuFixture } from './terra-public-quantized-tangent-fixture.ts';
import { buildMixedSmallPrimitiveGlb } from './terra-attribute-aware-lod-multi-primitive-fixture.ts';
import { buildSharedAttributeAwareLodGlb } from './terra-attribute-aware-lod-import-fixture.ts';
import { buildGltfPbrTextureGlb } from './terra-gltf-pbr-texture-fixture.ts';
import { buildMorphSkinPntAnimatedGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-animation-fixture.ts';
import { buildTerraPunctualLightAnimatedDemoGlb } from './support/terra/fixtures/gltf-punctual-light-demo-fixture.ts';
import { buildViewerAlphaPickingFixtureGlb } from './support/terra/fixtures/viewer-alpha-picking-fixture.ts';
import { buildViewerNormalOcclusionTextureUvFixtureGlb } from './support/terra/fixtures/viewer-normal-occlusion-texture-uv-fixture.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { repackAttributeAwareLodSetForViewer } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-repack.ts';
import { repackAttributeAwareMultiUvLodSet } from '../src/terra/geometry/attribute-aware-multi-uv-lod.ts';
import {
  createTerraStaticGlbRenderer,
  terraStaticRendererLinearToSrgbCpu,
  type TerraStaticGlbRenderer,
  type TerraStaticGlbRendererFormat,
} from '../src/terra/renderer/static/static-glb-renderer.ts';

type MockBuffer = GPUBuffer & {
  readonly label: string;
  readonly data: Uint8Array;
  destroyCount: number;
};
type MockBindGroup = GPUBindGroup & { readonly label: string; readonly entries: GPUBindGroupEntry[] };
type MockPipeline = GPURenderPipeline & { readonly descriptor: GPURenderPipelineDescriptor };

function rebuildGlb(document: Record<string, unknown>, bin: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = Math.ceil(json.length / 4) * 4;
  const binLength = Math.ceil(bin.length / 4) * 4;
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
  result.set(bin, binOffset + 8);
  return result;
}

function buildManyInstanceLodGlb(count: number, dense = false): Uint8Array {
  const source = parseGLB(buildSharedAttributeAwareLodGlb());
  assert.ok(source.bin);
  const document = structuredClone(source.json) as Record<string, any>;
  document.nodes = Array.from({ length: count }, (_, index) => ({
    mesh: 0, translation: [index % 16, 0, -20 - Math.floor(index / 16)],
  }));
  document.scenes = [{ nodes: Array.from({ length: count }, (_, index) => index) }];
  document.scene = 0;
  let bin = source.bin;
  if (dense) {
    const offset = Math.ceil(source.bin.length / 4) * 4;
    const indices = new Uint32Array(4200 * 3);
    for (let index = 0; index < indices.length; index += 3) {
      indices[index] = 0; indices[index + 1] = 1; indices[index + 2] = 2;
    }
    bin = new Uint8Array(offset + indices.byteLength);
    bin.set(source.bin);
    bin.set(new Uint8Array(indices.buffer), offset);
    document.bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: indices.byteLength });
    document.accessors.push({ bufferView: document.bufferViews.length - 1, componentType: 5125, count: indices.length, type: 'SCALAR' });
    document.meshes[0].primitives[0].indices = document.accessors.length - 1;
    document.buffers[0].byteLength = bin.length;
  }
  return rebuildGlb(document, bin);
}

function buildTransformedMixedLodGlb(): Uint8Array {
  const source = parseGLB(buildMixedSmallPrimitiveGlb());
  const imageSource = parseGLB(buildGltfPbrTextureGlb({ baseColorSharesMrTexture: true }));
  assert.ok(source.bin && imageSource.bin);
  const document = structuredClone(source.json) as Record<string, any>;
  const imageDocument = imageSource.json as Record<string, any>;
  const image = imageDocument.images[0];
  const imageView = imageDocument.bufferViews[image.bufferView];
  const offset = Math.ceil(source.bin.length / 4) * 4;
  const bin = new Uint8Array(offset + imageView.byteLength);
  bin.set(source.bin);
  bin.set(imageSource.bin.subarray(imageView.byteOffset ?? 0, (imageView.byteOffset ?? 0) + imageView.byteLength), offset);
  document.bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: imageView.byteLength });
  document.buffers[0].byteLength = bin.length;
  document.images = [{ bufferView: document.bufferViews.length - 1, mimeType: image.mimeType }];
  document.textures = [{ source: 0 }];
  document.extensionsUsed = ['KHR_texture_transform'];
  const pbr = document.materials[0].pbrMetallicRoughness;
  pbr.baseColorTexture = { index: 0, extensions: { KHR_texture_transform: {
    offset: [0.25, 0.5], scale: [2, 3], rotation: Math.PI / 2,
  } } };
  pbr.metallicRoughnessTexture = { index: 0, extensions: { KHR_texture_transform: {
    offset: [-0.125, 0.75], scale: [-1, 0.5],
  } } };
  return rebuildGlb(document, bin);
}

async function makeSceneFixtures(): Promise<{ bothScenes: Uint8Array; animated: Uint8Array; blended: Uint8Array; masked: Uint8Array; doubleSided: Uint8Array; mirrored: Uint8Array; defaultMaterial: Uint8Array }> {
  const file = await readFile(new URL('./fixtures/public/terra-test.glb', import.meta.url));
  const parsed = parseGLB(file);
  assert.ok(parsed.bin);
  const sourceMesh = (parsed.json.meshes as Array<{ primitives: Array<Record<string, unknown>> }>)[0]!;
  const primitive = sourceMesh.primitives[0]!;
  const document = structuredClone(parsed.json) as Record<string, unknown>;
  document.materials = [
    { name: 'acceptance red', pbrMetallicRoughness: { baseColorFactor: [0.9, 0.1, 0.2, 1], metallicFactor: 0.1, roughnessFactor: 0.8 } },
    { name: 'acceptance green', pbrMetallicRoughness: { baseColorFactor: [0.1, 0.8, 0.2, 1], metallicFactor: 0.7, roughnessFactor: 0.25 } },
  ];
  document.meshes = [
    { primitives: sourceMesh.primitives.map((item) => ({ ...item, material: 0 })) },
    { primitives: sourceMesh.primitives.map((item) => ({ ...item, material: 1 })) },
  ];
  document.nodes = [
    { mesh: 0, translation: [3, 0, 0] },
    { mesh: 0, translation: [-4, 0, 0] },
    { mesh: 1, translation: [0, 5, 0] },
    { mesh: 1, translation: [9, 0, 0] },
  ];
  document.scenes = [{ nodes: [0, 1, 2] }, { nodes: [3] }, { nodes: [0] }];
  document.scene = 0;
  const bothScenes = rebuildGlb(document, parsed.bin);
  const animatedDoc = structuredClone(document);
  animatedDoc.animations = [{}];
  const animated = rebuildGlb(animatedDoc, parsed.bin);
  const blendedDoc = structuredClone(document) as Record<string, unknown>;
  (blendedDoc.materials as Array<Record<string, unknown>>)[1]!.alphaMode = 'BLEND';
  const blended = rebuildGlb(blendedDoc, parsed.bin);
  const maskedDoc = structuredClone(document) as Record<string, unknown>;
  const maskedMaterial = (maskedDoc.materials as Array<Record<string, unknown>>)[1]!;
  maskedMaterial.alphaMode = 'MASK';
  maskedMaterial.alphaCutoff = 0.35;
  (maskedMaterial.pbrMetallicRoughness as Record<string, unknown>).baseColorFactor = [0.1, 0.8, 0.2, 0.4];
  const masked = rebuildGlb(maskedDoc, parsed.bin);
  const doubleDoc = structuredClone(document) as Record<string, unknown>;
  (doubleDoc.materials as Array<Record<string, unknown>>)[1]!.doubleSided = true;
  (doubleDoc.nodes as Array<Record<string, unknown>>)[3]!.scale = [-1, 1, 1];
  const doubleSided = rebuildGlb(doubleDoc, parsed.bin);
  const mirroredDoc = structuredClone(document) as Record<string, unknown>;
  (mirroredDoc.nodes as Array<Record<string, unknown>>)[3]!.scale = [-1, 1, 1];
  const mirrored = rebuildGlb(mirroredDoc, parsed.bin);
  const defaultDoc = structuredClone(document) as Record<string, unknown>;
  defaultDoc.materials = [];
  defaultDoc.meshes = sourceMesh.primitives.map((item) => {
    const copy = { ...item };
    delete copy.material;
    return { primitives: [copy] };
  });
  defaultDoc.nodes = [{ mesh: 0 }];
  defaultDoc.scenes = [{ nodes: [0] }];
  defaultDoc.scene = 0;
  const defaultMaterial = rebuildGlb(defaultDoc, parsed.bin);
  return { bothScenes, animated, blended, masked, doubleSided, mirrored, defaultMaterial };
}

function addColor0Accessor(glb: Uint8Array): Uint8Array {
  const parsed = parseGLB(glb);
  assert.ok(parsed.bin);
  const document = structuredClone(parsed.json) as Record<string, unknown>;
  const bufferViews = document.bufferViews as Array<Record<string, unknown>>;
  const accessors = document.accessors as Array<Record<string, unknown>>;
  const meshes = document.meshes as Array<{ primitives: Array<{ attributes: Record<string, number> }> }>;
  const primitive = meshes[0]!.primitives[0]!;
  const positionAccessor = accessors[primitive.attributes.POSITION]!;
  const count = positionAccessor.count as number;
  const byteOffset = Math.ceil(parsed.bin.length / 4) * 4;
  const colors = new Float32Array(count * 3);
  for (let vertex = 0; vertex < count; vertex += 1) {
    colors[vertex * 3] = 0.15 + 0.1 * (vertex % 4);
    colors[vertex * 3 + 1] = 0.35 + 0.1 * (vertex % 3);
    colors[vertex * 3 + 2] = 0.55 + 0.05 * (vertex % 4);
  }
  const bin = new Uint8Array(byteOffset + colors.byteLength);
  bin.set(parsed.bin);
  bin.set(new Uint8Array(colors.buffer), byteOffset);
  bufferViews.push({ buffer: 0, byteOffset, byteLength: colors.byteLength, target: 34962 });
  const colorAccessor = accessors.length;
  accessors.push({ bufferView: bufferViews.length - 1, componentType: 5126, count, type: 'VEC3' });
  primitive.attributes.COLOR_0 = colorAccessor;
  const buffers = document.buffers as Array<Record<string, unknown>>;
  buffers[0]!.byteLength = bin.length;
  return rebuildGlb(document, bin);
}

function makeMockGpu(): {
  device: GPUDevice;
  context: GPUCanvasContext;
  canvas: HTMLCanvasElement;
  buffers: MockBuffer[];
  shadowCalls: Array<{ count: number; firstVertex: number; vertex?: MockBuffer; pipeline?: MockPipeline; pass: string }>;
  drawCalls: Array<{ indexCount: number; vertex?: MockBuffer; secondVertex?: MockBuffer; material?: MockBindGroup; model?: MockBindGroup; gi?: MockBindGroup; pipeline?: MockPipeline }>;
  contextState: { configureCount: number; last?: GPUCanvasConfiguration };
  indirectCalls: Array<{ pass: string; offset: number; commands: MockBuffer; vertex?: MockBuffer; sourceVertex?: MockBuffer; material?: MockBindGroup; model?: MockBindGroup }>;
  submissionCount(): number;
  resolveLost(): void;
} {
  Object.defineProperties(globalThis, {
    GPUBufferUsage: { configurable: true, value: { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256 } },
    GPUTextureUsage: { configurable: true, value: { COPY_DST: 2, TEXTURE_BINDING: 4, RENDER_ATTACHMENT: 16 } },
    GPUShaderStage: { configurable: true, value: { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 } },
  });
  const buffers: MockBuffer[] = [];
  const shadowCalls: Array<{ count: number; firstVertex: number; vertex?: MockBuffer; pipeline?: MockPipeline; pass: string }> = [];
  const drawCalls: Array<{ indexCount: number; vertex?: MockBuffer; secondVertex?: MockBuffer; material?: MockBindGroup; model?: MockBindGroup; gi?: MockBindGroup; pipeline?: MockPipeline }> = [];
  const indirectCalls: Array<{ pass: string; offset: number; commands: MockBuffer; vertex?: MockBuffer; sourceVertex?: MockBuffer; material?: MockBindGroup; model?: MockBindGroup }> = [];
  const dataFor = (value: ArrayBuffer | ArrayBufferView, dataOffset = 0, size?: number): Uint8Array => {
    if (value instanceof ArrayBuffer) return new Uint8Array(value, dataOffset, size ?? value.byteLength - dataOffset).slice();
    const bytes = new Uint8Array(value.buffer, value.byteOffset + dataOffset, size ?? value.byteLength - dataOffset);
    return bytes.slice();
  };
  let nextBufferId = 0;
  let submittedCommandBufferCount = 0;
  let failNextPatchGiLightUpload = false;
  let resolveLost!: () => void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => { resolveLost = () => resolve({ message: 'test teardown' } as GPUDeviceLostInfo); });
  const queue = {
    writeBuffer(buffer: MockBuffer, offset: number, value: ArrayBuffer | ArrayBufferView, dataOffset = 0, size?: number) {
      if (failNextPatchGiLightUpload && buffer.label === 'Terra static GI direct-light snapshot') {
        failNextPatchGiLightUpload = false;
        throw new Error('simulated transient GI light upload failure');
      }
      const bytes = dataFor(value, dataOffset, size);
      buffer.data.set(bytes, offset);
    },
    writeTexture() {},
    copyExternalImageToTexture() {},
    submit() { submittedCommandBufferCount += 1; },
    async onSubmittedWorkDone() {},
  };
  const device = {
    features: new Set<string>(),
    limits: {
      maxBufferSize: 1 << 24,
      maxStorageBufferBindingSize: 1 << 23,
      maxUniformBufferBindingSize: 1 << 16,
      maxVertexBuffers: 8,
      maxVertexAttributes: 16,
      maxVertexBufferArrayStride: 2048,
      maxColorAttachments: 8,
      maxBindGroups: 4,
      maxStorageBuffersPerShaderStage: 8,
      minUniformBufferOffsetAlignment: 256, minStorageBufferOffsetAlignment: 256, maxDynamicUniformBuffersPerPipelineLayout: 8,
      maxUniformBuffersPerShaderStage: 12, maxSampledTexturesPerShaderStage: 16,
      maxSamplersPerShaderStage: 16, maxBindingsPerBindGroup: 1000,
      maxComputeWorkgroupsPerDimension: 65535,
      maxTextureDimension2D: 4096,
    },
    lost,
    queue,
    pushErrorScope() {},
    async popErrorScope() { return null; },
    createBuffer(descriptor: GPUBufferDescriptor) {
      const buffer = {
        label: descriptor.label ?? 'buffer-' + nextBufferId++,
        size: descriptor.size,
        usage: descriptor.usage ?? 0,
        data: new Uint8Array(descriptor.size),
        destroyCount: 0,
        mapState: descriptor.mappedAtCreation ? 'mapped' : 'unmapped',
        getMappedRange() { return this.data.buffer; },
        unmap() { this.mapState = 'unmapped'; },
        destroy() { this.destroyCount += 1; },
      };
      buffers.push(buffer as MockBuffer);
      return buffer;
    },
    createTexture(descriptor: GPUTextureDescriptor) {
      return {
        format: descriptor.format,
        width: Array.isArray(descriptor.size) ? descriptor.size[0] : descriptor.size.width,
        height: Array.isArray(descriptor.size) ? descriptor.size[1] : descriptor.size.height,
        createView() { return { texture: this }; },
        destroy() {},
      };
    },
    createSampler() { return {}; },
    createShaderModule(descriptor: GPUShaderModuleDescriptor) { return { code: descriptor.code, async getCompilationInfo() { return { messages: [] }; } }; },
    createBindGroupLayout() { return {}; },
    createPipelineLayout() { return {}; },
    createBindGroup(descriptor: GPUBindGroupDescriptor) {
      return { label: descriptor.label ?? 'bindgroup', entries: descriptor.entries } as MockBindGroup;
    },
    createRenderPipeline(descriptor: GPURenderPipelineDescriptor) { return { descriptor } as MockPipeline; },
    createComputePipeline() { return { getBindGroupLayout() { return {}; } }; },
    async createComputePipelineAsync() { return { getBindGroupLayout() { return {}; } }; },
    createCommandEncoder() {
      const state: { vertex?: MockBuffer; secondVertex?: MockBuffer; sourceVertex?: MockBuffer; material?: MockBindGroup; model?: MockBindGroup; gi?: MockBindGroup; pipeline?: MockPipeline } = {};
      return {
        clearBuffer(buffer: MockBuffer, offset = 0, size = buffer.size - offset) {
          if (!(buffer.usage & GPUBufferUsage.COPY_DST)) throw new Error('clearBuffer requires COPY_DST');
          buffer.data.fill(0, offset, offset + size);
        },
        copyBufferToBuffer(source: MockBuffer, sourceOffset: number, target: MockBuffer, targetOffset: number, size: number) {
          target.data.set(source.data.subarray(sourceOffset, sourceOffset + size), targetOffset);
        },
        beginComputePass() { return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }; },
        beginRenderPass(descriptor: GPURenderPassDescriptor) {
          return {
            setPipeline(pipeline: MockPipeline) { state.pipeline = pipeline; },
            setBindGroup(index: number, bindGroup: MockBindGroup) {
              if (index === 1) state.material = bindGroup;
              if (index === 2) state.model = bindGroup;
              if (index === 3) state.gi = bindGroup;
            },
            setVertexBuffer(slot: number, buffer: MockBuffer) {
              if (slot === 0) state.vertex = buffer;
              else if (slot === 1) state.secondVertex = buffer;
              else if (slot === 2) state.sourceVertex = buffer;
            },
            setIndexBuffer() {},
            draw(count: number, _instanceCount?: number, firstVertex = 0) { shadowCalls.push({ count, firstVertex, vertex: state.vertex, pipeline: state.pipeline, pass: descriptor.label ?? '' }); },
            drawIndexed(indexCount: number) { drawCalls.push({ indexCount, ...state }); },
            drawIndexedIndirect(commands: MockBuffer, offset: number) {
              indirectCalls.push({ pass: descriptor.label ?? '', offset, commands, ...state });
            },
            end() {},
          };
        },
        finish() { return {}; },
      };
    },
  } as unknown as GPUDevice;
  const contextState: { configureCount: number; last?: GPUCanvasConfiguration } = { configureCount: 0 };
  const context = {
    configure(configuration: GPUCanvasConfiguration) {
      contextState.configureCount += 1;
      contextState.last = configuration;
    },
    unconfigure() {},
    getCurrentTexture() { return { createView() { return {}; } }; },
  } as unknown as GPUCanvasContext;
  const canvas = {
    clientWidth: 64,
    clientHeight: 64,
    width: 64,
    height: 64,
    getContext() { return context; },
  } as unknown as HTMLCanvasElement;
  return {
    device, context, canvas, buffers, shadowCalls, drawCalls, indirectCalls, contextState, resolveLost,
    submissionCount: () => submittedCommandBufferCount,
    failNextPatchGiLightUpload() { failNextPatchGiLightUpload = true; },
  };
}

function f32At(buffer: MockBuffer, index: number): number {
  return new DataView(buffer.data.buffer, buffer.data.byteOffset, buffer.data.byteLength).getFloat32(index * 4, true);
}

function modelBuffer(group: MockBindGroup | undefined): MockBuffer {
  assert.ok(group);
  const entry = group.entries.find((item) => item.binding === 0)!;
  return (entry.resource as GPUBufferBinding).buffer as MockBuffer;
}

function materialBuffer(group: MockBindGroup | undefined): MockBuffer {
  return modelBuffer(group);
}

const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

test('selected scene allocates only its indexed materials and primitive geometry atomically', async () => {
  const source = parseGLB(buildStaticRendererGlb());
  assert.ok(source.bin);
  const document = structuredClone(source.json) as Record<string, any>;
  const primitive = document.meshes[0].primitives[0];
  document.materials = [
    { pbrMetallicRoughness: { baseColorFactor: [0.8, 0.1, 0.1, 1] } },
    { pbrMetallicRoughness: { baseColorFactor: [0.1, 0.8, 0.1, 1] } },
    { pbrMetallicRoughness: { baseColorFactor: [0.1, 0.1, 0.8, 1] } },
  ];
  const defaultPrimitive = structuredClone(primitive);
  delete defaultPrimitive.material;
  document.meshes = [
    { primitives: [{ ...primitive, material: 0 }, { ...primitive, material: 2 }, defaultPrimitive] },
    { primitives: [{ ...primitive, material: 1 }] },
  ];
  document.nodes = [
    { mesh: 0, translation: [-2, 0, 0] },
    { mesh: 0, translation: [3, 0, 0], scale: [-1, 1, 1] },
    { mesh: 1, translation: [7, 0, 0] },
  ];
  document.scenes = [{ nodes: [0, 1] }, { nodes: [2] }];
  const valid = rebuildGlb(document, source.bin);
  const invalid = structuredClone(document);
  invalid.meshes[1].primitives[0].material = 99;
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context, format: 'rgba8unorm' });
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
  try {
    const firstStart = mock.buffers.length;
    await renderer.setScene(valid, 0);
    const firstBuffers = mock.buffers.slice(firstStart);
    const byLabel = (items: MockBuffer[], label: string) => items.filter(item => item.label === label);
    assert.equal(byLabel(firstBuffers, 'Terra static mesh vertices').length, 3, 'only three selected primitives upload vertices');
    assert.equal(byLabel(firstBuffers, 'Terra static mesh indices').length, 3, 'only three selected primitives upload indices');
    assert.deepEqual(firstBuffers.filter(item => item.label.startsWith('Terra static material ')).map(item => item.label),
      ['Terra static material 0', 'Terra static material 2']);
    assert.equal(byLabel(firstBuffers, 'Terra static instance model uniform').length, 6);
    renderer.render(frame);
    const firstDraws = mock.drawCalls.slice();
    assert.equal(firstDraws.length, 6);
    assert.deepEqual(firstDraws.map(draw => draw.material!.label), [
      'Terra static material bind group 0', 'Terra static material bind group 2', firstDraws[2]!.material!.label,
      'Terra static material bind group 0', 'Terra static material bind group 2', firstDraws[2]!.material!.label,
    ]);
    assert.equal(materialBuffer(firstDraws[2]!.material).label, 'Terra default material uniform');
    for (let index = 0; index < 3; index++) {
      assert.equal(firstDraws[index]!.vertex, firstDraws[index + 3]!.vertex, 'instances share each source geometry');
      assert.notEqual(firstDraws[index]!.model, firstDraws[index + 3]!.model, 'instances have distinct model groups');
      assert.equal(f32At(modelBuffer(firstDraws[index]!.model), 12), -2);
      assert.equal(f32At(modelBuffer(firstDraws[index + 3]!.model), 12), 3);
    }
    assert.deepEqual(firstDraws.map(draw => draw.pipeline!.descriptor.primitive!.frontFace), ['ccw','ccw','ccw','cw','cw','cw']);

    mock.drawCalls.length = 0;
    const secondStart = mock.buffers.length;
    await renderer.setScene(valid, 1);
    const secondBuffers = mock.buffers.slice(secondStart);
    assert.equal(byLabel(secondBuffers, 'Terra static mesh vertices').length, 1);
    assert.equal(byLabel(secondBuffers, 'Terra static mesh indices').length, 1);
    assert.deepEqual(secondBuffers.filter(item => item.label.startsWith('Terra static material ')).map(item => item.label), ['Terra static material 1']);
    assert.equal(byLabel(secondBuffers, 'Terra static instance model uniform').length, 1);
    renderer.render(frame);
    const secondDraw = mock.drawCalls[0]!;
    assert.equal(mock.drawCalls.length, 1);
    assert.equal(secondDraw.material!.label, 'Terra static material bind group 1');
    assert.equal(f32At(modelBuffer(secondDraw.model), 12), 7);
    assert.ok(firstBuffers.every(buffer => buffer.destroyCount === 1), 'old selected scene resources retire once after swap');

    const beforeInvalid = mock.buffers.length;
    await assert.rejects(renderer.setScene(rebuildGlb(invalid, source.bin), 0), /material/i);
    assert.equal(mock.buffers.length, beforeInvalid, 'strict validation rejects even an unselected invalid material index before allocation');
    mock.drawCalls.length = 0;
    renderer.render(frame);
    assert.equal(mock.drawCalls.length, 1);
    assert.equal(mock.drawCalls[0]!.vertex, secondDraw.vertex);
    assert.equal(mock.drawCalls[0]!.material, secondDraw.material);
    assert.equal(mock.drawCalls[0]!.model, secondDraw.model);
    assert.ok(secondBuffers.every(buffer => buffer.destroyCount === 0), 'failed replacement retains active scene resources');
  } finally { mock.resolveLost(); await renderer.dispose(); }
});

test('selected scene uploads only its base-color image while retaining document validation', async (t) => {
  const previousBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => ({ width: 2, height: 2, close() {} }) });
  t.after(() => { if (previousBitmap) Object.defineProperty(globalThis, 'createImageBitmap', previousBitmap); else Reflect.deleteProperty(globalThis, 'createImageBitmap'); });
  const source = parseGLB(buildStaticRendererGlb({ texture: true }));
  assert.ok(source.bin);
  const document = structuredClone(source.json) as Record<string, any>;
  document.images.push(structuredClone(document.images[0]));
  document.textures.push({ source: 1 });
  const secondMaterial = structuredClone(document.materials[0]);
  secondMaterial.pbrMetallicRoughness.baseColorTexture.index = 1;
  document.materials.push(secondMaterial);
  document.meshes.push({ primitives: [{ ...structuredClone(document.meshes[0].primitives[0]), material: 1 }] });
  document.nodes.push({ mesh: 1 });
  document.scenes = [{ nodes: [0] }, { nodes: [2] }];
  const mock = makeMockGpu(), device = mock.device as any;
  const createTexture = device.createTexture.bind(device);
  const textureLabels: string[] = [];
  device.createTexture = (descriptor: GPUTextureDescriptor) => {
    textureLabels.push(descriptor.label ?? '');
    return createTexture(descriptor);
  };
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context, format: 'rgba8unorm' });
  try {
    textureLabels.length = 0;
    await renderer.setScene(rebuildGlb(document, source.bin), 0);
    assert.equal(textureLabels.filter(label => label === 'Terra ImageBitmap Texture').length, 1);
    renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] });
    assert.equal(mock.drawCalls.at(-1)!.material!.label, 'Terra static material bind group 0');
    textureLabels.length = 0;
    await renderer.setScene(rebuildGlb(document, source.bin), 1);
    assert.equal(textureLabels.filter(label => label === 'Terra ImageBitmap Texture').length, 1);
    renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] });
    assert.equal(mock.drawCalls.at(-1)!.material!.label, 'Terra static material bind group 1');
  } finally { mock.resolveLost(); await renderer.dispose(); }
});

test('unused structurally valid UV2 is retained while selected UV2 fails atomically', async (t) => {
  const previousBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => ({ width: 2, height: 2, close() {} }) });
  t.after(() => { if (previousBitmap) Object.defineProperty(globalThis, 'createImageBitmap', previousBitmap); else Reflect.deleteProperty(globalThis, 'createImageBitmap'); });
  const source = parseGLB(buildStaticRendererGlb({ texture: true }));
  assert.ok(source.bin);
  const doc = structuredClone(source.json) as Record<string, any>;
  const secondMaterial = structuredClone(doc.materials[0]);
  secondMaterial.pbrMetallicRoughness.baseColorTexture.texCoord = 2;
  doc.materials.push(secondMaterial);
  doc.meshes.push({ primitives: [{ ...structuredClone(doc.meshes[0].primitives[0]), material: 1 }] });
  doc.nodes.push({ mesh: 1 }); doc.scenes = [{ nodes: [0] }, { nodes: [2] }];
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context, format: 'rgba8unorm' });
  try {
    await renderer.setScene(rebuildGlb(doc, source.bin), 0);
    const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
    renderer.render(frame);
    const before = mock.drawCalls.at(-1)!;
    const allocated = mock.buffers.length;
    await assert.rejects(renderer.setScene(rebuildGlb(doc, source.bin), 1), /TEXCOORD_0|texCoord/i);
    assert.equal(mock.buffers.length, allocated);
    renderer.render(frame);
    assert.equal(mock.drawCalls.at(-1)!.vertex, before.vertex);
    assert.equal(mock.drawCalls.at(-1)!.material, before.material);
    for (const invalid of [-1, 1.5]) {
      secondMaterial.pbrMetallicRoughness.baseColorTexture.texCoord = invalid;
      await assert.rejects(renderer.setScene(rebuildGlb(doc, source.bin), 0), /texCoord/i);
      assert.equal(mock.buffers.length, allocated);
    }
    secondMaterial.pbrMetallicRoughness.baseColorTexture.texCoord = 2;
    secondMaterial.pbrMetallicRoughness.baseColorTexture.index = 999;
    await assert.rejects(renderer.setScene(rebuildGlb(doc, source.bin), 0), /texture/i);
    assert.equal(mock.buffers.length, allocated);
  } finally { mock.resolveLost(); await renderer.dispose(); }
});

test('unused UV2 is structurally checked for every core texture slot', async (t) => {
  const previousBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => ({ width: 2, height: 2, close() {} }) });
  t.after(() => { if (previousBitmap) Object.defineProperty(globalThis, 'createImageBitmap', previousBitmap); else Reflect.deleteProperty(globalThis, 'createImageBitmap'); });
  for (const slot of ['baseColor', 'metallicRoughness', 'normal', 'occlusion', 'emissive'] as const) {
    const source = parseGLB(buildStaticRendererGlb({ texture: true }));
    assert.ok(source.bin);
    const doc = structuredClone(source.json) as Record<string, any>;
    const unused = structuredClone(doc.materials[0]);
    delete unused.pbrMetallicRoughness.baseColorTexture;
    if (slot === 'baseColor') unused.pbrMetallicRoughness.baseColorTexture = { index: 0, texCoord: 2 };
    else if (slot === 'metallicRoughness') unused.pbrMetallicRoughness.metallicRoughnessTexture = { index: 0, texCoord: 2 };
    else unused[slot + 'Texture'] = { index: 0, texCoord: 2 };
    doc.materials.push(unused);
    doc.meshes.push({ primitives: [{ ...structuredClone(doc.meshes[0].primitives[0]), material: 1 }] });
    doc.nodes.push({ mesh: 1 }); doc.scenes = [{ nodes: [0] }, { nodes: [2] }];
    const mock = makeMockGpu();
    const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context, format: 'rgba8unorm' });
    try {
      await renderer.setScene(rebuildGlb(doc, source.bin), 0);
      await assert.rejects(renderer.setScene(rebuildGlb(doc, source.bin), 1), /TEXCOORD_0|texCoord/i, slot);
    } finally { mock.resolveLost(); await renderer.dispose(); }
  }
});

test('selected UV validation honors KHR texture-transform texCoord override', async (t) => {
  const previousBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => ({ width: 2, height: 2, close() {} }) });
  t.after(() => { if (previousBitmap) Object.defineProperty(globalThis, 'createImageBitmap', previousBitmap); else Reflect.deleteProperty(globalThis, 'createImageBitmap'); });
  const source = parseGLB(buildStaticRendererGlb({ texture: true }));
  assert.ok(source.bin);
  const doc = structuredClone(source.json) as Record<string, any>;
  doc.extensionsUsed = ['KHR_texture_transform'];
  const info = doc.materials[0].pbrMetallicRoughness.baseColorTexture;
  info.texCoord = 2; info.extensions = { KHR_texture_transform: { texCoord: 0, offset: [0.1, 0] } };
  const mock = makeMockGpu(), renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device,
    context: mock.context, format: 'rgba8unorm', textureTransform: 'base-mr-uv0' });
  try {
    await renderer.setScene(rebuildGlb(doc, source.bin));
    renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0,0,5] });
    const before = mock.drawCalls.at(-1)!;
    info.texCoord = 0; info.extensions.KHR_texture_transform.texCoord = 2;
    const count = mock.buffers.length;
    await assert.rejects(renderer.setScene(rebuildGlb(doc, source.bin)), /TEXCOORD_0|texCoord/i);
    assert.equal(mock.buffers.length, count);
    renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0,0,5] });
    assert.equal(mock.drawCalls.at(-1)!.vertex, before.vertex);
  } finally { mock.resolveLost(); await renderer.dispose(); }
});

test('public pbr-uv0 transforms normal and occlusion with bounded direct fallbacks', async (t) => {
  const bitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => ({ width: 2, height: 2, close() {} }) });
  t.after(() => { if (bitmap) Object.defineProperty(globalThis, 'createImageBitmap', bitmap); else Reflect.deleteProperty(globalThis, 'createImageBitmap'); });
  const original = parseGLB(buildViewerNormalOcclusionTextureUvFixtureGlb());
  assert.ok(original.bin);
  const document = structuredClone(original.json) as Record<string, any>;
  delete document.materials[0].emissiveTexture.extensions;
  const bytes = rebuildGlb(document, original.bin);
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm',
    textureTransform: 'pbr-uv0', directLighting: 'bounded', gpuLod: true, directionalShadow: { mapSize: 64 },
  });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(bytes);
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
  renderer.render(frame, { directLights: [] });
  const draw = mock.drawCalls.at(-1)!;
  const rows = materialBuffer(draw.material);
  assert.equal(rows.size, 224);
  assert.ok(Math.abs(f32At(rows, 40) - Math.cos(Math.PI / 6) * 1.5) < 1e-6);
  assert.equal(f32At(rows, 42), 0.25);
  assert.equal(f32At(rows, 50), -0.125);
  const normalView = draw.material!.entries.find(entry => entry.binding === 7)!.resource as any;
  const occlusionView = draw.material!.entries.find(entry => entry.binding === 9)!.resource as any;
  assert.ok(normalView.texture && occlusionView.texture, 'normal and occlusion bind uploaded textures');
  assert.notEqual(normalView.texture, occlusionView.texture);
  const shader = draw.pipeline!.descriptor.fragment!.module as GPUShaderModule & { code: string };
  assert.match(shader.code, /normalUvRow0/);
  assert.match(shader.code, /occlusionUvRow0/);
  const before = draw.material;
  const shadow = await renderer.renderWithDirectionalShadow(frame, { direction: [1, 1, 1], radiance: [1, 1, 1] });
  assert.equal(shadow.mode, 'shadow', shadow.reason ?? '');
  assert.equal(mock.drawCalls.at(-1)!.material, before);
  const f = 1 / Math.tan(0.5);
  const projection = new Float32Array([f, 0, 0, 0, 0, f, 0, 0, 0, 0, -1.001001, -1, 0, 0, -0.1001001, 0]);
  const lod = await renderer.renderWithGpuLod({ viewFromWorld: identity, projectionFromView: projection,
    cameraPosition: [0, 0, 5], timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2 });
  assert.equal(lod.mode, 'direct-fallback');
  assert.equal(mock.drawCalls.at(-1)!.material, before);
  const mixedBlend = structuredClone(document);
  mixedBlend.materials.push({ alphaMode: 'BLEND' });
  mixedBlend.meshes[0].primitives.push({ ...mixedBlend.meshes[0].primitives[0], material: 1 });
  await assert.rejects(renderer.setScene(rebuildGlb(mixedBlend, original.bin)), /BLEND.*normal\/occlusion/);
  renderer.render(frame, { directLights: [] });
  assert.equal(renderer.activeDrawCount, 1, 'rejected mixed scene keeps the previous scene');
  assert.equal(mock.drawCalls.at(-1)!.material, before, 'rejected mixed scene retains transformed material bindings');
  document.materials[0].alphaMode = 'MASK';
  await assert.rejects(renderer.setScene(rebuildGlb(document, original.bin)), /OPAQUE/);
  delete document.materials[0].alphaMode;
  document.materials[0].normalTexture.extensions.KHR_texture_transform.texCoord = 1;
  await assert.rejects(renderer.setScene(rebuildGlb(document, original.bin)), /TEXCOORD_0|TEXCOORD_1/);
  assert.equal(renderer.activeDrawCount, 1, 'invalid scene preserves the active candidate');
  await assert.rejects(createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm', textureTransform: 'pbr-uv0', patchGi: { radius: 1 },
  }), /cannot be combined/);
});

test('public base-color UV1 binds effective selector and rejects invalid replacements', async (t) => {
  const bitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => ({ width: 2, height: 2, close() {} }) });
  t.after(() => { if (bitmap) Object.defineProperty(globalThis, 'createImageBitmap', bitmap); else Reflect.deleteProperty(globalThis, 'createImageBitmap'); });
  const { baseUv1Fixture } = await import('./terra-public-base-uv1-fixture.ts');
  const source = parseGLB(baseUv1Fixture('uv1'));
  assert.ok(source.bin);
  const doc = structuredClone(source.json) as Record<string, any>;
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', textureTransform: 'pbr-uv1', directLighting: 'bounded', gpuLod: true, directionalShadow: { mapSize: 64 } });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(baseUv1Fixture('uv1'));
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
  renderer.render(frame, { directLights: [] });
  let draw = mock.drawCalls.at(-1)!;
  assert.ok(draw.secondVertex);
  assert.equal(f32At(materialBuffer(draw.material), 19), 1);
  assert.match((draw.pipeline!.descriptor.vertex.module as any).code, /baseColorSourceUv = select\(input.uv, input.uv1/);

  const plain = structuredClone(doc);
  plain.materials[0].pbrMetallicRoughness.baseColorTexture = { index: 1, texCoord: 1 };
  await renderer.setScene(rebuildGlb(plain, source.bin));
  renderer.render(frame); draw = mock.drawCalls.at(-1)!;
  assert.equal(f32At(materialBuffer(draw.material), 19), 1, 'core texCoord 1 without extension');
  const uv1Only = structuredClone(plain);
  delete uv1Only.meshes[0].primitives[0].attributes.TEXCOORD_0;
  await renderer.setScene(rebuildGlb(uv1Only, source.bin));
  renderer.render(frame);
  assert.equal(f32At(materialBuffer(mock.drawCalls.at(-1)!.material), 19), 1, 'UV1-only base-color scene needs no UV0');
  const override = structuredClone(doc);
  override.materials[0].pbrMetallicRoughness.baseColorTexture = { index: 1, texCoord: 1,
    extensions: { KHR_texture_transform: { texCoord: 0 } } };
  await renderer.setScene(rebuildGlb(override, source.bin));
  renderer.render(frame); draw = mock.drawCalls.at(-1)!;
  assert.equal(f32At(materialBuffer(draw.material), 19), 0, 'extension override selects UV0');
  delete override.meshes[0].primitives[0].attributes.TEXCOORD_1;
  await renderer.setScene(rebuildGlb(override, source.bin));
  const flat = structuredClone(doc);
  delete flat.meshes[0].primitives[0].attributes.NORMAL;
  await renderer.setScene(rebuildGlb(flat, source.bin));
  renderer.render(frame);
  assert.ok(mock.drawCalls.at(-1)!.secondVertex, 'flat-shaded geometry retains a matching UV1 stream');

  const before = renderer.activeDrawCount;
  await assert.rejects(renderer.setScene(baseUv1Fixture('missing-uv1')), /TEXCOORD_1/);
  assert.equal(renderer.activeDrawCount, before);
  const masked = structuredClone(doc);
  masked.materials[0].alphaMode = 'MASK';
  await assert.rejects(renderer.setScene(rebuildGlb(masked, source.bin)), /OPAQUE|MASK/);
  const mixed = structuredClone(doc);
  mixed.materials.push({ alphaMode: 'BLEND' });
  mixed.meshes[0].primitives.push({ ...mixed.meshes[0].primitives[0], material: 1 });
  await assert.rejects(renderer.setScene(rebuildGlb(mixed, source.bin)), /BLEND/);
  const mr = structuredClone(doc);
  mr.materials[0].pbrMetallicRoughness.metallicRoughnessTexture = { index: 1, texCoord: 1 };
  await assert.rejects(renderer.setScene(rebuildGlb(mr, source.bin)), /TEXCOORD_0/);
  const emissive = structuredClone(doc);
  emissive.materials[0].emissiveTexture = { index: 1, texCoord: 1 };
  await assert.rejects(renderer.setScene(rebuildGlb(emissive, source.bin)), /TEXCOORD_0/);
  const f = 1 / Math.tan(.5);
  const lod = await renderer.renderWithGpuLod({ viewFromWorld: identity, projectionFromView: new Float32Array([f,0,0,0,0,f,0,0,0,0,-1.001001,-1,0,0,-.1001001,0]),
    cameraPosition: [0,0,5], timestampSeconds: 1, verticalFovRadians: 1, nearPlane: .1, pixelTolerance: 2 });
  assert.equal(lod.mode, 'direct-fallback');
  const casterCount = mock.shadowCalls.length;
  const shadow = await renderer.renderWithDirectionalShadow(frame, { direction: [1,1,1], radiance: [1,1,1] });
  assert.equal(shadow.mode, 'shadow');
  assert.ok(mock.shadowCalls.length > casterCount, 'source shadow casters are encoded');
  const shadowDraw = mock.drawCalls.at(-1)!;
  assert.ok(shadowDraw.secondVertex, 'shadow receiver binds the UV1 stream');
  assert.match((shadowDraw.pipeline!.descriptor.vertex.module as any).code, /@location\(5\) uv1/);
});

test('public base-color UV1 survives HDR bloom, LOD fallback and shadows', async (t) => {
  const bitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => ({ width: 2, height: 2, close() {} }) });
  t.after(() => { if (bitmap) Object.defineProperty(globalThis, 'createImageBitmap', bitmap); else Reflect.deleteProperty(globalThis, 'createImageBitmap'); });
  const { baseUv1Fixture } = await import('./terra-public-base-uv1-fixture.ts');
  const mock = makeMockGpu(), device = mock.device as any, passes: GPURenderPassDescriptor[] = [];
  const makeTexture = device.createTexture.bind(device);
  device.createTexture = (descriptor: GPUTextureDescriptor) => { const texture = makeTexture(descriptor); texture.usage = descriptor.usage; return texture; };
  const makeEncoder = device.createCommandEncoder.bind(device);
  device.createCommandEncoder = (descriptor?: GPUCommandEncoderDescriptor) => {
    const encoder = makeEncoder(descriptor), begin = encoder.beginRenderPass.bind(encoder);
    encoder.beginRenderPass = (pass: GPURenderPassDescriptor) => { passes.push(pass); return begin(pass); };
    return encoder;
  };
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context, format: 'rgba8unorm',
    textureTransform: 'pbr-uv1', outputColor: 'hdr-reinhard', hdrBloom: { threshold: 1, knee: .5, radius: 2, intensity: .7 },
    gpuLod: true, directionalShadow: { mapSize: 64 } });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(baseUv1Fixture('uv1'));
  await renderer.setHdrExposure(2);
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0,0,5] as const };
  const verify = () => {
    const draw = mock.drawCalls.at(-1)!;
    assert.equal(f32At(materialBuffer(draw.material), 19), 1);
    assert.ok(draw.secondVertex);
    assert.equal(passes.filter(pass => pass.label === 'Terra bloom additive HDR composite').length, 1);
    assert.equal(passes.filter(pass => pass.label === 'Terra HDR Reinhard output').length, 1);
  };
  renderer.render(frame); verify();
  passes.length = 0;
  const f = 1 / Math.tan(.5);
  const lod = await renderer.renderWithGpuLod({ viewFromWorld: identity, projectionFromView: new Float32Array([f,0,0,0,0,f,0,0,0,0,-1.001001,-1,0,0,-.1001001,0]),
    cameraPosition: [0,0,5], timestampSeconds: 1, verticalFovRadians: 1, nearPlane: .1, pixelTolerance: 2 });
  assert.equal(lod.mode, 'direct-fallback'); verify();
  passes.length = 0;
  const casterCount = mock.shadowCalls.length;
  const shadow = await renderer.renderWithDirectionalShadow(frame, { direction: [1,1,1], radiance: [1,1,1] });
  assert.equal(shadow.mode, 'shadow');
  assert.ok(mock.shadowCalls.length > casterCount, 'HDR shadow frame encodes source casters');
  assert.match((mock.drawCalls.at(-1)!.pipeline!.descriptor.vertex.module as any).code, /@location\(5\) uv1/);
  verify();
});

test('AO-only UV1 material works without UV0 and rejects invalid selected primitives', async (t) => {
  const oldBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => ({ width: 2, height: 2, close() {} }) });
  t.after(() => { if (oldBitmap) Object.defineProperty(globalThis, 'createImageBitmap', oldBitmap); else Reflect.deleteProperty(globalThis, 'createImageBitmap'); });
  const source = parseGLB(buildViewerNormalOcclusionTextureUvFixtureGlb({ occlusionUv1: true }));
  assert.ok(source.bin);
  const doc = structuredClone(source.json) as Record<string, any>;
  const material = doc.materials[0];
  delete material.pbrMetallicRoughness.baseColorTexture;
  delete material.pbrMetallicRoughness.metallicRoughnessTexture;
  delete material.normalTexture; delete material.emissiveTexture;
  const ao = material.occlusionTexture;
  ao.texCoord = 0; ao.extensions.KHR_texture_transform.texCoord = 1;
  const primitive = doc.meshes[0].primitives[0];
  delete primitive.attributes.TEXCOORD_0;
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', textureTransform: 'pbr-uv1', gpuLod: true });
  try {
    await renderer.setScene(rebuildGlb(doc, source.bin));
    const sh = new Float32Array(27); sh[0] = sh[1] = sh[2] = 2; await renderer.setDiffuseEnvironmentSH(sh);
    const direct = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
    renderer.render(direct);
    const before = mock.drawCalls.at(-1)!;
    assert.ok(before.secondVertex);
    assert.equal(f32At(materialBuffer(before.material), 51), 1);
    const focal = 1 / Math.tan(.5);
    const lod = await renderer.renderWithGpuLod({ viewFromWorld: identity,
      projectionFromView: new Float32Array([focal,0,0,0,0,focal,0,0,0,0,-1.001001,-1,0,0,-.1001001,0]),
      cameraPosition:[0,0,0], timestampSeconds:1, verticalFovRadians:1, nearPlane:.1, pixelTolerance:2 });
    assert.equal(lod.mode, 'direct-fallback');
    assert.match(lod.reason ?? '', /texcoord0|reduced LODs/i);
    const missing = structuredClone(doc);
    const second = structuredClone(missing.meshes[0].primitives[0]); delete second.attributes.TEXCOORD_1;
    missing.meshes[0].primitives.push(second);
    const count = mock.buffers.length;
    await assert.rejects(renderer.setScene(rebuildGlb(missing, source.bin)), /TEXCOORD_1/i);
    assert.equal(mock.buffers.length, count);
    const overridden = structuredClone(doc);
    overridden.materials[0].occlusionTexture.texCoord = 1;
    overridden.materials[0].occlusionTexture.extensions.KHR_texture_transform.texCoord = 0;
    await assert.rejects(renderer.setScene(rebuildGlb(overridden, source.bin)), /TEXCOORD_0/i);
    const normal = structuredClone(doc);
    normal.materials[0].normalTexture = { index: ao.index, texCoord: 0 };
    await assert.rejects(renderer.setScene(rebuildGlb(normal, source.bin)), /TEXCOORD_0/i);
    renderer.render(direct);
    assert.equal(mock.drawCalls.at(-1)!.material, before.material);
    assert.equal(mock.drawCalls.at(-1)!.secondVertex, before.secondVertex);
  } finally { mock.resolveLost(); await renderer.dispose(); }
});

test('public pbr-uv1 uses normal and occlusion UV1 and retains direct fallback', async (t) => {
  const bitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => ({ width: 2, height: 2, close() {} }) });
  t.after(() => { if (bitmap) Object.defineProperty(globalThis, 'createImageBitmap', bitmap); else Reflect.deleteProperty(globalThis, 'createImageBitmap'); });
  const source = parseGLB(buildViewerNormalOcclusionTextureUvFixtureGlb({ normalUv1: true, occlusionUv1: true }));
  assert.ok(source.bin);
  const doc = structuredClone(source.json) as Record<string, any>;
  delete doc.materials[0].emissiveTexture.extensions;
  const primitive = doc.meshes[0].primitives[0];
  const vertexCount = doc.accessors[primitive.attributes.POSITION].count;
  const tangent = new Float32Array(vertexCount * 4);
  for (let i = 0; i < vertexCount; i++) { tangent[i * 4] = 1; tangent[i * 4 + 3] = 1; }
  const tangentOffset = Math.ceil(source.bin.length / 4) * 4;
  const normal = new Float32Array(vertexCount * 3);
  for (let i = 0; i < vertexCount; i++) normal[i * 3 + 2] = 1;
  const normalOffset = tangentOffset + tangent.byteLength;
  const bin = new Uint8Array(normalOffset + normal.byteLength);
  bin.set(source.bin); bin.set(new Uint8Array(tangent.buffer), tangentOffset); bin.set(new Uint8Array(normal.buffer), normalOffset);
  doc.bufferViews.push({ buffer: 0, byteOffset: tangentOffset, byteLength: tangent.byteLength });
  doc.accessors.push({ bufferView: doc.bufferViews.length - 1, componentType: 5126, count: vertexCount, type: 'VEC4' });
  primitive.attributes.TANGENT = doc.accessors.length - 1;
  doc.bufferViews.push({ buffer: 0, byteOffset: normalOffset, byteLength: normal.byteLength });
  doc.accessors.push({ bufferView: doc.bufferViews.length - 1, componentType: 5126, count: vertexCount, type: 'VEC3' });
  primitive.attributes.NORMAL = doc.accessors.length - 1;
  doc.buffers[0].byteLength = bin.length;
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm',
    textureTransform: 'pbr-uv1', directLighting: 'bounded', gpuLod: true, gpuLodCompaction: true,
    directionalShadow: { mapSize: 64 },
  });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(rebuildGlb(doc, bin));
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
  renderer.render(frame, { directLights: [] });
  const draw = mock.drawCalls.at(-1)!;
  assert.ok(draw.secondVertex, 'UV1 stream is bound at slot 1');
  const imported = parseStaticSceneGLB(rebuildGlb(doc, bin), undefined, { textureHandling: 'external', textureTransformHandling: 'external' });
  const expectedUv = imported.primitives[0]!.attributes.TEXCOORD_1!.values;
  assert.deepEqual(Array.from(new Float32Array(draw.secondVertex!.data.buffer)), Array.from(expectedUv, value => Math.fround(value)), 'UV1 stream preserves source vertex indexing');
  assert.equal(f32At(materialBuffer(draw.material), 43), 1);
  assert.equal(f32At(materialBuffer(draw.material), 51), 1);
  assert.match((draw.pipeline!.descriptor.vertex.module as any).code, /normalSourceUv = select\(input.uv, input.uv1/);
  assert.equal(draw.pipeline!.descriptor.vertex.buffers!.length, 2);
  const f = 1 / Math.tan(0.5);
  const projection = new Float32Array([f, 0, 0, 0, 0, f, 0, 0, 0, 0, -1.001001, -1, 0, 0, -0.1001001, 0]);
  const lod = await renderer.renderWithGpuLod({ viewFromWorld: identity, projectionFromView: projection,
    cameraPosition: [0, 0, 5], timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2 });
  assert.equal(lod.mode, 'direct-fallback');
  assert.equal(mock.drawCalls.at(-1)!.secondVertex, draw.secondVertex);
  const shadow = await renderer.renderWithDirectionalShadow(frame, { direction: [1, 1, 1], radiance: [1, 1, 1] });
  assert.equal(shadow.mode, 'shadow');
  assert.equal(mock.drawCalls.at(-1)!.material, draw.material);
  assert.equal(mock.drawCalls.at(-1)!.secondVertex, draw.secondVertex);
  assert.match((mock.drawCalls.at(-1)!.pipeline!.descriptor.vertex.module as any).code, /@location\(5\) uv1/);
  assert.ok(mock.shadowCalls.some(call => call.pass === 'Terra directional shadow depth pass'));
  const missing = structuredClone(doc);
  delete missing.meshes[0].primitives[0].attributes.TEXCOORD_1;
  await assert.rejects(renderer.setScene(rebuildGlb(missing, bin)), /TEXCOORD_1/);
  const noTangent = structuredClone(doc);
  delete noTangent.meshes[0].primitives[0].attributes.TANGENT;
  await assert.rejects(renderer.setScene(rebuildGlb(noTangent, bin)), /TANGENT/);
  const mr = structuredClone(doc);
  mr.materials[0].pbrMetallicRoughness.metallicRoughnessTexture.texCoord = 1;
  await assert.rejects(renderer.setScene(rebuildGlb(mr, bin)), /TEXCOORD_0/);
  const emissive = structuredClone(doc);
  emissive.materials[0].emissiveTexture.texCoord = 1;
  await assert.rejects(renderer.setScene(rebuildGlb(emissive, bin)), /TEXCOORD_0/);
  const mixed = structuredClone(doc);
  mixed.materials.push({ alphaMode: 'BLEND' });
  mixed.meshes[0].primitives.push({ ...mixed.meshes[0].primitives[0], material: 1 });
  await assert.rejects(renderer.setScene(rebuildGlb(mixed, bin)), /BLEND/);
  renderer.render(frame, { directLights: [] });
  assert.equal(mock.drawCalls.at(-1)!.secondVertex, draw.secondVertex, 'invalid replacement preserves scene');
  const limitedMock = makeMockGpu();
  const limited = await createTerraStaticGlbRenderer(limitedMock.canvas, { device: limitedMock.device, context: limitedMock.context,
    format: 'rgba8unorm', textureTransform: 'pbr-uv1', directionalShadow: { mapSize: 64, maxCasterBytes: 36 } });
  try {
    await limited.setScene(rebuildGlb(doc, bin));
    const fallback = await limited.renderWithDirectionalShadow(frame, { direction: [1,1,1], radiance: [1,1,1] });
    assert.equal(fallback.mode, 'direct-fallback');
    assert.match(fallback.reason ?? '', /budget|limit|bytes/i);
    assert.ok(limitedMock.drawCalls.at(-1)!.secondVertex, 'caster budget fallback keeps the source UV1 stream');
    assert.equal(limitedMock.shadowCalls.filter(call => call.pass === 'Terra directional shadow depth pass').length, 0);
  } finally { limitedMock.resolveLost(); await limited.dispose(); }
});

test('public diffuse SH is validated, renderer-owned and survives scene replacement', async () => {
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm', directLighting: 'bounded',
  });
  const sh = mock.buffers.find(buffer => buffer.label === 'Terra static zero SH uniforms')!;
  assert.equal(sh.size, 160);
  const coefficients = new Float32Array(27); coefficients[0] = 2; coefficients[4] = -0.5; coefficients[26] = 3;
  const pending = renderer.setDiffuseEnvironmentSH(coefficients);
  coefficients[0] = 7;
  await pending;
  assert.equal(f32At(sh, 0), 2); assert.equal(f32At(sh, 5), -0.5);
  assert.equal(f32At(sh, 34), 3); assert.equal(f32At(sh, 36), 1);
  assert.equal(f32At(sh, 0), 2, 'caller mutation cannot change uploaded snapshot');
  assert.equal(f32At(sh, 37), 0);
  const constant = new Float32Array(27);
  constant.set([1, 0.25, 0.125]);
  await renderer.setDiffuseEnvironmentSH(constant);
  assert.equal(f32At(sh, 37), 1);
  constant[26] = 1e-8;
  await renderer.setDiffuseEnvironmentSH(constant);
  assert.equal(f32At(sh, 37), 0, 'even small directional components use all bands');
  const old = sh.data.slice();
  await assert.rejects(renderer.setDiffuseEnvironmentSH(new Float32Array(26)), /27/);
  const invalid = new Float32Array(27); invalid[0] = Infinity;
  await assert.rejects(renderer.setDiffuseEnvironmentSH(invalid), /finite|65504/);
  assert.deepEqual(sh.data, old, 'invalid input does not mutate GPU state');
  const projected = projectDiffuseEnvironmentSH(new Float32Array([0.25, 0.5, 0.75]), 1, 1);
  assert.ok(projected.coefficients instanceof Float64Array);
  await renderer.setDiffuseEnvironmentSH(projected.coefficients);
  assert.equal(f32At(sh, 0), Math.fround(projected.coefficients[0]!));
  const tooLarge = new Float64Array(27); tooLarge[0] = 65504 + 1e-7;
  const projectedSnapshot = sh.data.slice();
  await assert.rejects(renderer.setDiffuseEnvironmentSH(tooLarge), /65504/);
  assert.deepEqual(sh.data, projectedSnapshot, 'Float64 range validation precedes rounding and upload');
  await renderer.setScene(buildStaticRendererGlb());
  renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] }, { directLights: [] });
  await renderer.setScene(undefined);
  assert.equal(f32At(sh, 36), 1, 'scene unload leaves renderer environment intact');
  await renderer.setDiffuseEnvironmentSH(null);
  assert.ok(sh.data.every(value => value === 0));
  mock.resolveLost(); await renderer.dispose();
  await assert.rejects(renderer.setDiffuseEnvironmentSH(new Float32Array(27)), /disposed|disposing|lost/);

  const other = makeMockGpu();
  const restricted = await createTerraStaticGlbRenderer(other.canvas, {
    device: other.device, context: other.context, format: 'rgba8unorm', patchGi: { radius: 1 },
  });
  try {
    await restricted.setDiffuseEnvironmentSH(new Float32Array(27));
    await restricted.setDiffuseEnvironmentSH(null);
  } finally { other.resolveLost(); await restricted.dispose(); }
});

test('diffuse SH update is ordered after an in-flight scene load', async (t) => {
  const original = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  let started!: () => void, release!: () => void;
  const entered = new Promise<void>(resolve => { started = resolve; });
  const gate = new Promise<void>(resolve => { release = resolve; });
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => {
    started(); await gate; return { width: 2, height: 2, close() {} };
  } });
  t.after(() => { if (original) Object.defineProperty(globalThis, 'createImageBitmap', original); else Reflect.deleteProperty(globalThis, 'createImageBitmap'); });
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context, format: 'rgba8unorm' });
  try {
    const load = renderer.setScene(buildStaticRendererGlb({ texture: true }));
    await entered;
    const sh = mock.buffers.find(buffer => buffer.label === 'Terra static zero SH uniforms')!;
    const coefficients = new Float64Array(27); coefficients[0] = 4;
    const update = renderer.setDiffuseEnvironmentSH(coefficients);
    coefficients[0] = 9;
    assert.equal(f32At(sh, 36), 0, 'SH write waits for the earlier scene operation');
    release(); await load; await update;
    assert.equal(f32At(sh, 0), 4);
    assert.equal(f32At(sh, 36), 1);
  } finally { release(); mock.resolveLost(); await renderer.dispose(); }
});

test('public direct GPU timing samples pass boundaries without blocking and invalidates on scene swap', async (t) => {
  const mock = makeMockGpu();
  const device = mock.device as any;
  device.features.add('timestamp-query');
  let timestamps = 0, resolves = 0, releaseMap!: () => void;
  let mapGate = new Promise<void>(resolve => { releaseMap = resolve; });
  device.createQuerySet = () => ({ destroy() {} });
  const originalBuffer = device.createBuffer.bind(device);
  device.createBuffer = (descriptor: GPUBufferDescriptor) => {
    const buffer = originalBuffer(descriptor);
    if (descriptor.label === 'Terra timestamp readback') {
      buffer.mapState = 'unmapped';
      buffer.mapAsync = async () => { await mapGate; buffer.mapState = 'mapped'; };
      buffer.unmap = () => { buffer.mapState = 'unmapped'; };
    }
    return buffer;
  };
  const originalEncoder = device.createCommandEncoder.bind(device);
  device.createCommandEncoder = () => {
    const encoder = originalEncoder();
    const originalRenderPass = encoder.beginRenderPass;
    encoder.beginRenderPass = (descriptor: GPURenderPassDescriptor) => {
      if (descriptor.timestampWrites) timestamps++;
      return originalRenderPass(descriptor);
    };
    encoder.resolveQuerySet = (_queries: unknown, _start: number, _count: number, buffer: MockBuffer) => {
      resolves++;
      const values = new DataView(buffer.data.buffer); values.setBigUint64(0, 100n, true); values.setBigUint64(8, 145n, true);
    };
    return encoder;
  };
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', gpuTiming: { sampleEvery: 1 } });
  t.after(async () => { releaseMap(); mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(buildStaticRendererGlb());
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
  renderer.render(frame);
  assert.equal(timestamps, 1); assert.equal(resolves, 1);
  assert.equal(renderer.gpuTimingStatus.state, 'pending');
  const firstFrame = renderer.lastFrameDiagnostics!.frameId;
  releaseMap();
  await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(renderer.gpuTimingStatus.sample?.frameId, firstFrame);
  assert.equal(renderer.gpuTimingStatus.sample?.duration, 45);
  assert.equal(renderer.gpuTimingStatus.sample?.coverage, 'color-pass');
  mapGate = new Promise<void>(resolve => { releaseMap = resolve; });
  renderer.render(frame);
  const moved = new Float32Array(renderer.getInstances()[0]!.worldMatrix); moved[12] += 1;
  await renderer.setInstanceWorldTransform(0, moved);
  assert.equal(renderer.gpuTimingStatus.sample, null, 'transform change invalidates existing sample');
  releaseMap(); await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(renderer.gpuTimingStatus.sample, null, 'late pre-transform sample is discarded');
  mapGate = new Promise<void>(resolve => { releaseMap = resolve; });
  renderer.render(frame);
  await renderer.setScene(buildStaticRendererGlb());
  releaseMap(); await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(renderer.gpuTimingStatus.sample, null, 'late prior-scene sample is discarded');
});

test('public GPU timing negotiates features only for owned device and reports unavailable when absent', async (t) => {
  const previousNavigator = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  t.after(() => { if (previousNavigator) Object.defineProperty(globalThis, 'navigator', previousNavigator); else Reflect.deleteProperty(globalThis, 'navigator'); });
  const mock = makeMockGpu();
  let request: GPUDeviceDescriptor | undefined, calls = 0, destroyed = 0;
  mock.device.destroy = () => { destroyed++; };
  Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { gpu: {
    async requestAdapter() { return { features: new Set(['timestamp-query']), async requestDevice(options: GPUDeviceDescriptor) {
      calls++; request = options; return mock.device;
    } }; },
  } } });
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { context: mock.context, format: 'rgba8unorm', gpuTiming: { sampleEvery: 1 } });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  assert.deepEqual(request?.requiredFeatures, ['timestamp-query']);
  assert.equal(renderer.gpuTimingStatus.state, 'unavailable', 'requested feature must actually exist on returned device');
  await renderer.setScene(buildStaticRendererGlb());
  const before = mock.submissionCount();
  renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] });
  assert.equal(mock.submissionCount(), before + 1);
  const injectedHost = makeMockGpu();
  const injected = await createTerraStaticGlbRenderer(injectedHost.canvas, { device: injectedHost.device, context: injectedHost.context,
    format: 'rgba8unorm', gpuTiming: {} });
  t.after(async () => injected.dispose());
  assert.equal(calls, 1, 'injected device must not be replaced or request adapter/device');
  assert.equal(injected.gpuTimingStatus.state, 'unavailable');
  const fallbackHost = makeMockGpu();
  fallbackHost.device.destroy = () => fallbackHost.resolveLost();
  let adapters = 0;
  Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { gpu: {
    async requestAdapter() { adapters++; return { features: new Set(['timestamp-query']), async requestDevice(options?: GPUDeviceDescriptor) {
      if (options?.requiredFeatures?.includes('timestamp-query')) throw new Error('feature request failed');
      return fallbackHost.device;
    } }; },
  } } });
  await renderer.dispose();
  assert.equal(destroyed, 1);
  const fallback = await createTerraStaticGlbRenderer(fallbackHost.canvas, { context: fallbackHost.context, format: 'rgba8unorm', gpuTiming: {} });
  t.after(async () => fallback.dispose());
  assert.equal(adapters, 2, 'retry optional feature rejection with a fresh adapter');
  assert.equal(fallback.gpuTimingStatus.state, 'unavailable');
  await assert.rejects(createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', gpuTiming: { sampleEvery: 0 } }), /sampleEvery/);
  await assert.rejects(createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', gpuTiming: { coverage: 'lod-passes' } }), /requires gpuLod/);
  await assert.rejects(createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', gpuLod: true, gpuTiming: { coverage: 'unknown' as never } }), /coverage/);
});

test('canvas sizing keeps intrinsic dimensions stable and supports explicit responsive CSS', async (t) => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'devicePixelRatio');
  let dpr = 2;
  Object.defineProperty(globalThis, 'devicePixelRatio', { configurable: true, get: () => dpr });
  t.after(() => { if (previous) Object.defineProperty(globalThis, 'devicePixelRatio', previous); else Reflect.deleteProperty(globalThis, 'devicePixelRatio'); });
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
  const intrinsic = makeMockGpu();
  Object.defineProperty(intrinsic.canvas, 'clientWidth', { get: () => intrinsic.canvas.width });
  Object.defineProperty(intrinsic.canvas, 'clientHeight', { get: () => intrinsic.canvas.height });
  const style = Object.freeze({ width: '', height: '' });
  Object.defineProperty(intrinsic.canvas, 'style', { value: style });
  const renderer = await createTerraStaticGlbRenderer(intrinsic.canvas, {
    device: intrinsic.device, context: intrinsic.context, format: 'rgba8unorm', patchGi: { radius: 4 },
  });
  t.after(async () => { intrinsic.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(buildStaticRendererGlb());
  renderer.render(frame);
  renderer.render(frame);
  await renderer.renderWithPatchGi(frame);
  const f = 1 / Math.tan(0.5);
  const projection = new Float32Array([f, 0, 0, 0, 0, f, 0, 0, 0, 0, -1.001001, -1, 0, 0, -0.1001001, 0]);
  const lod = makeMockGpu();
  Object.defineProperty(lod.canvas, 'clientWidth', { get: () => lod.canvas.width });
  Object.defineProperty(lod.canvas, 'clientHeight', { get: () => lod.canvas.height });
  const lodRenderer = await createTerraStaticGlbRenderer(lod.canvas, {
    device: lod.device, context: lod.context, format: 'rgba8unorm', gpuLod: true,
  });
  t.after(async () => { lod.resolveLost(); await lodRenderer.dispose(); });
  await lodRenderer.setScene(buildStaticRendererGlb());
  const lodResult = await lodRenderer.renderWithGpuLod({ viewFromWorld: identity, projectionFromView: projection,
    cameraPosition: [0, 0, 5], timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2 });
  assert.doesNotMatch(lodResult.reason ?? '', /viewport|stale/i);
  assert.deepEqual([lod.canvas.width, lod.canvas.height], [64, 64]);
  assert.deepEqual([intrinsic.canvas.width, intrinsic.canvas.height], [64, 64]);
  assert.equal(intrinsic.canvas.style, style);
  assert.equal(intrinsic.contextState.configureCount, 1);

  const responsive = makeMockGpu();
  let cssWidth = 100, cssHeight = 50;
  Object.defineProperty(responsive.canvas, 'clientWidth', { get: () => cssWidth });
  Object.defineProperty(responsive.canvas, 'clientHeight', { get: () => cssHeight });
  Object.defineProperty(responsive.canvas, 'style', { value: style });
  const cssRenderer = await createTerraStaticGlbRenderer(responsive.canvas, {
    device: responsive.device, context: responsive.context, format: 'rgba8unorm', canvasSizing: 'css-pixels',
  });
  t.after(async () => { responsive.resolveLost(); await cssRenderer.dispose(); });
  await cssRenderer.setScene(buildStaticRendererGlb());
  cssRenderer.render(frame);
  assert.deepEqual([responsive.canvas.width, responsive.canvas.height], [200, 100]);
  cssWidth = 120; cssHeight = 60; dpr = 1.5;
  cssRenderer.render(frame);
  assert.deepEqual([responsive.canvas.width, responsive.canvas.height], [180, 90]);
  assert.equal(responsive.canvas.style, style);
  assert.equal(responsive.contextState.configureCount, 1);
  await assert.rejects(createTerraStaticGlbRenderer(responsive.canvas, {
    device: responsive.device, context: responsive.context, format: 'rgba8unorm', canvasSizing: 'invalid' as never,
  }), /canvasSizing/);
});

test('public renderer loads bounded local glTF resources in scene operation order', async (t) => {
  const previousBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => ({ width: 1, height: 1, close() {} }) });
  t.after(() => { if (previousBitmap) Object.defineProperty(globalThis, 'createImageBitmap', previousBitmap); else Reflect.deleteProperty(globalThis, 'createImageBitmap'); });
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context, format: 'rgba8unorm' });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(buildStaticRendererGlb());

  const source = parseGLB(buildGltfPbrTextureGlb({ baseColorSharesMrTexture: true }));
  assert.ok(source.bin);
  const document = structuredClone(source.json) as Record<string, any>;
  const image = document.images[0];
  const view = document.bufferViews[image.bufferView];
  const imageBytes = source.bin.slice(view.byteOffset ?? 0, (view.byteOffset ?? 0) + view.byteLength);
  document.buffers[0].uri = 'mesh.bin';
  delete image.bufferView; delete image.mimeType; image.uri = 'textures/albedo.png';
  const gltf = new Blob([JSON.stringify(document)]);
  const resources = [
    { path: 'assets/mesh.bin', blob: new Blob([source.bin]) },
    { path: 'assets/textures/albedo.png', blob: new Blob([imageBytes], { type: 'image/png' }) },
  ];
  let reads = 0;
  class CountingBlob extends Blob {
    override async arrayBuffer(): Promise<ArrayBuffer> { reads += 1; return super.arrayBuffer(); }
  }
  const counted = new CountingBlob([JSON.stringify(document)]);
  await assert.rejects(renderer.setSceneFromGltf(counted, resources, { gltfPath: 'assets/model.gltf', maxWorkspaceBytes: 1 }), /workspace/);
  assert.equal(reads, 0, 'workspace is admitted before reading any Blob');
  await renderer.setSceneFromGltf(counted, resources, { gltfPath: 'assets/model.gltf' });
  assert.equal(reads, 1, 'a rejected workspace admission leaves the queue usable');
  assert.ok(renderer.getInstances().length > 0);
  renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 2] });
  const previous = renderer.getInstances().length;
  await assert.rejects(renderer.setSceneFromGltf(gltf, resources.slice(0, 1), { gltfPath: 'assets/model.gltf' }), /not supplied/);
  assert.equal(renderer.getInstances().length, previous, 'failed resolution preserves the active scene');
  await assert.rejects(renderer.setSceneFromGltf(gltf, resources, { gltfPath: 'assets/model.gltf', maxTotalResourceBytes: 1 }), /exceed/);
  assert.equal(renderer.getInstances().length, previous);

  let release!: () => void;
  const gate = new Promise<void>((resolve) => { release = resolve; });
  class DelayedBlob extends Blob {
    override async arrayBuffer(): Promise<ArrayBuffer> { await gate; return super.arrayBuffer(); }
  }
  const delayed = new DelayedBlob([JSON.stringify(document)]);
  const localLoad = renderer.setSceneFromGltf(delayed, resources, { gltfPath: 'assets/model.gltf' });
  const replacement = renderer.setScene(buildStaticRendererGlb());
  release();
  await Promise.all([localLoad, replacement]);
  assert.equal(renderer.getInstances().length, 2, 'later scene replacement follows local resolution');

  let releaseLoss!: () => void;
  const lossGate = new Promise<void>((resolve) => { releaseLoss = resolve; });
  class LossDelayedBlob extends Blob {
    override async arrayBuffer(): Promise<ArrayBuffer> { await lossGate; return super.arrayBuffer(); }
  }
  const beforeLoss = mock.submissionCount();
  const pending = renderer.setSceneFromGltf(new LossDelayedBlob([JSON.stringify(document)]), resources, { gltfPath: 'assets/model.gltf' });
  const rejected = assert.rejects(pending, /lost/);
  await Promise.resolve();
  mock.resolveLost();
  await Promise.resolve();
  releaseLoss();
  await rejected;
  assert.equal(mock.submissionCount(), beforeLoss, 'device loss does not submit a resolved candidate');
});

test('per-image encoded byte limit is opt-in and rejects replacements atomically', async (t) => {
  const previous=Object.getOwnPropertyDescriptor(globalThis,'createImageBitmap');
  let decodes=0;
  Object.defineProperty(globalThis,'createImageBitmap',{configurable:true,value:async()=>{decodes++;return {width:2,height:2,close(){}};}});
  t.after(()=>{if(previous)Object.defineProperty(globalThis,'createImageBitmap',previous);else Reflect.deleteProperty(globalThis,'createImageBitmap');});
  const source=parseGLB(buildStaticRendererGlb({texture:true})),doc=source.json as Record<string,any>;
  const imageBytes=doc.bufferViews[doc.images[0].bufferView].byteLength;
  const tinyMock=makeMockGpu(), tiny=await createTerraStaticGlbRenderer(tinyMock.canvas,{device:tinyMock.device,context:tinyMock.context,
    format:'rgba8unorm',maxSceneImageBytes:imageBytes-1});
  try {
    await tiny.setScene(buildStaticRendererGlb());
    const before=tiny.activeDrawCount;
    await assert.rejects(tiny.setScene(buildStaticRendererGlb({texture:true})),/maxImageBytes/);
    assert.equal(decodes,0,'oversized encoded image is rejected before decoding');
    assert.equal(tiny.activeDrawCount,before,'failed replacement preserves the active scene');
  } finally {tinyMock.resolveLost();await tiny.dispose();}
  const exactMock=makeMockGpu(), exact=await createTerraStaticGlbRenderer(exactMock.canvas,{device:exactMock.device,context:exactMock.context,
    format:'rgba8unorm',maxSceneImageBytes:imageBytes});
  try {
    await exact.setScene(buildStaticRendererGlb({texture:true}));
    assert.equal(decodes,1,'exact configured boundary accepts the encoded PNG');
    assert.equal(exact.activeDrawCount,2);
  } finally {exactMock.resolveLost();await exact.dispose();}
  for(const invalid of [0,-1,1.5,NaN,Infinity,Number.MAX_SAFE_INTEGER+1,null] as number[]) {
    const mock=makeMockGpu();
    await assert.rejects(createTerraStaticGlbRenderer(mock.canvas,{device:mock.device,context:mock.context,format:'rgba8unorm',maxSceneImageBytes:invalid}),/maxSceneImageBytes/);
    mock.resolveLost();
  }
  const api=await import('../src/terra/index.ts');
  assert.equal(api.TERRA_STATIC_GLB_RENDERER_MAX_SCENE_IMAGE_BYTES,32*1024*1024);
});

test('public renderer binds sRGB emissive textures with factors and shared base-color storage', async (t) => {
  const previousBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  let decodes = 0;
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => {
    decodes += 1; return { width: 2, height: 2, close() {} };
  } });
  t.after(() => { if (previousBitmap) Object.defineProperty(globalThis, 'createImageBitmap', previousBitmap); else Reflect.deleteProperty(globalThis, 'createImageBitmap'); });
  const source = parseGLB(buildStaticRendererGlb({ texture: true, textureSlot: 'emissive' }));
  assert.ok(source.bin);
  const document = structuredClone(source.json) as Record<string, any>;
  document.materials[0].emissiveFactor = [0.2, 0.3, 0.4];
  document.materials[0].pbrMetallicRoughness.baseColorTexture = { index: 0 };
  document.samplers = [{ minFilter: 9729, magFilter: 9729 }];
  document.textures.push({ source: 0, sampler: 0 });
  document.materials[0].emissiveTexture.index = 1;
  document.materials[0].extensions = { KHR_materials_emissive_strength: { emissiveStrength: 2 } };
  document.extensionsUsed = ['KHR_materials_emissive_strength'];
  document.extensionsRequired = ['KHR_materials_emissive_strength'];
  const bytes = rebuildGlb(document, source.bin);
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context, format: 'rgba8unorm', patchGi: { radius: 1 } });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(bytes);
  assert.equal(decodes, 1);
  assert.equal(renderer.patchGiStatus.state, 'unsupported');
  renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] });
  const group = mock.drawCalls.at(-1)!.material!;
  const baseView = group.entries.find(entry => entry.binding === 1)!.resource as any;
  const emissiveView = group.entries.find(entry => entry.binding === 5)!.resource as any;
  assert.equal(emissiveView.texture, baseView.texture, 'sRGB storage is shared for a reused image');
  assert.equal(emissiveView.texture.format, 'rgba8unorm-srgb');
  assert.notEqual(group.entries.find(entry => entry.binding === 2)!.resource,
    group.entries.find(entry => entry.binding === 6)!.resource, 'distinct glTF textures retain their samplers');
  const rows = materialBuffer(group);
  assert.deepEqual(Array.from({ length: 4 }, (_, i) => f32At(rows, 4 + i)), [Math.fround(0.2), Math.fround(0.3), Math.fround(0.4), 2]);

  delete document.meshes[0].primitives[0].attributes.TEXCOORD_0;
  await assert.rejects(renderer.setScene(rebuildGlb(document, source.bin)), /TEXCOORD_0/);
  assert.equal(renderer.activeDrawCount, 2, 'invalid replacement preserves the emissive scene');
  document.meshes[0].primitives[0].attributes.TEXCOORD_0 = 2;
  document.materials[0].emissiveTexture.extensions = { KHR_texture_transform: { offset: [0.1, 0.2] } };
  document.extensionsUsed.push('KHR_texture_transform');
  await assert.rejects(renderer.setScene(rebuildGlb(document, source.bin)), /emissive.*texture.*unsupported/i);
  assert.equal(renderer.activeDrawCount, 2);

  const transformedMock = makeMockGpu();
  const transformed = await createTerraStaticGlbRenderer(transformedMock.canvas, {
    device: transformedMock.device, context: transformedMock.context, format: 'rgba8unorm',
    textureTransform: 'base-mr-uv0', directLighting: 'bounded', gpuLod: true,
    directionalShadow: { mapSize: 64 },
  });
  t.after(async () => { transformedMock.resolveLost(); await transformed.dispose(); });
  const transformedDocument = structuredClone(document);
  delete transformedDocument.extensionsRequired;
  await transformed.setScene(rebuildGlb(transformedDocument, source.bin));
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
  transformed.render(frame, { directLights: [] });
  const transformedDraw = transformedMock.drawCalls.at(-1)!;
  const transformedRows = materialBuffer(transformedDraw.material);
  assert.ok(Math.abs(f32At(transformedRows, 34) - 0.1) < 1e-6);
  assert.ok(Math.abs(f32At(transformedRows, 38) - 0.2) < 1e-6);
  const transformedView = transformedDraw.material!.entries.find(entry => entry.binding === 5)!.resource as any;
  assert.equal(transformedView.texture.format, 'rgba8unorm-srgb');
  const invalidUv = structuredClone(transformedDocument);
  invalidUv.materials[0].emissiveTexture.extensions.KHR_texture_transform.texCoord = 1;
  await assert.rejects(transformed.setScene(rebuildGlb(invalidUv, source.bin)), /TEXCOORD_0/);
  transformed.render(frame, { directLights: [] });
  assert.equal(transformedMock.drawCalls.at(-1)!.material, transformedDraw.material, 'invalid replacement preserves emissive material');
  const fovScale = 1 / Math.tan(0.5);
  const lodProjection = new Float32Array([fovScale, 0, 0, 0, 0, fovScale, 0, 0, 0, 0, -1.001001, -1, 0, 0, -0.1001001, 0]);
  const transformedLod = await transformed.renderWithGpuLod({ viewFromWorld: identity, projectionFromView: lodProjection,
    cameraPosition: [0, 0, 5], timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2 });
  assert.equal(transformedLod.mode, 'direct-fallback');
  assert.equal(transformedMock.drawCalls.at(-1)!.material, transformedDraw.material);
  const blended = structuredClone(transformedDocument);
  blended.materials[0].alphaMode = 'BLEND';
  await transformed.setScene(rebuildGlb(blended, source.bin));
  transformed.render(frame, { directLights: [] });
  const blendDraw = transformedMock.drawCalls.at(-1)!;
  assert.ok(Math.abs(f32At(materialBuffer(blendDraw.material), 34) - 0.1) < 1e-6, 'BLEND retains emissive transform');
  assert.match((blendDraw.pipeline!.descriptor.fragment!.module as any).code, /emissiveUvRow0/);

  const lodMock = makeMockGpu();
  const lodRenderer = await createTerraStaticGlbRenderer(lodMock.canvas, { device: lodMock.device, context: lodMock.context, format: 'rgba8unorm', gpuLod: true });
  t.after(async () => { lodMock.resolveLost(); await lodRenderer.dispose(); });
  await lodRenderer.setScene(bytes);
  const f = 1 / Math.tan(0.5);
  const projection = new Float32Array([f, 0, 0, 0, 0, f, 0, 0, 0, 0, -1.001001, -1, 0, 0, -0.1001001, 0]);
  const lodResult = await lodRenderer.renderWithGpuLod({ viewFromWorld: identity, projectionFromView: projection,
    cameraPosition: [0, 0, 5], timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2 });
  assert.equal(lodResult.mode, 'direct-fallback');
  const fallbackEmissive = lodMock.drawCalls.at(-1)!.material!.entries.find(entry => entry.binding === 5)!.resource as any;
  assert.equal(fallbackEmissive.texture.format, 'rgba8unorm-srgb');

  const limitedMock = makeMockGpu();
  const limited = await createTerraStaticGlbRenderer(limitedMock.canvas, { device: limitedMock.device, context: limitedMock.context, format: 'rgba8unorm', maxSceneTextureBytes: 4 });
  t.after(async () => { limitedMock.resolveLost(); await limited.dispose(); });
  await limited.setScene(buildStaticRendererGlb());
  await assert.rejects(limited.setScene(bytes), /budget|pixel|texture/i);
  assert.equal(limited.activeDrawCount, 2, 'texture budget failure preserves the prior scene');
});

test('public pickRay queries current opaque instances and rejects alpha-dependent visibility', async (t) => {
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context, format: 'rgba8unorm' });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  assert.equal(renderer.pickRay([0, 0, 1], [0, 0, -1]), null);
  assert.equal(renderer.getSceneWorldBounds(), null);
  assert.throws(() => renderer.pickRay([0, 0, 1], [0, 0, 0]), /nonzero/);
  await renderer.setScene(buildStaticRendererGlb());
  const submitted = mock.submissionCount();
  const hit = renderer.pickRay([0.7, 0, 2], [0, 0, -2]);
  assert.ok(hit); assert.equal(hit.instanceIndex, 1); assert.equal(hit.nodeIndex, 1);
  assert.equal(hit.meshIndex, 0); assert.equal(hit.primitiveIndex, 0); assert.equal(hit.triangleIndex, 0);
  assert.equal(hit.distance, 2); assert.ok(Math.abs(hit.point[0] - 0.7) < 1e-6); assert.deepEqual(hit.point.slice(1), [0, 0]);
  assert.ok(Object.isFrozen(hit) && Object.isFrozen(hit.barycentric));
  assert.equal(renderer.pickRay([0.7, 0, -2], [0, 0, 1]), null, 'single-sided mirrored draw culls its back face');
  const translated = new Float32Array(identity); translated[12] = 4;
  await renderer.setInstanceWorldTransform(1, translated);
  const movedBounds = renderer.getSceneWorldBounds()!;
  assert.ok(movedBounds.min[0] <= -1.15 && movedBounds.max[0] >= 4.8);
  assert.equal(renderer.pickRay([0.7, 0, 2], [0, 0, -1]), null);
  assert.equal(renderer.pickRay([4, 0, 2], [0, 0, -1])?.instanceIndex, 1);
  assert.equal(mock.submissionCount(), submitted, 'CPU picking submits no GPU work');
  await renderer.setScene(buildStaticRendererGlb({ alphaMode: 'MASK' }));
  assert.throws(() => renderer.pickRay([0, 0, 1], [0, 0, -1]), /OPAQUE/);
  await renderer.setScene(buildStaticRendererGlb({ alphaMode: 'BLEND' }));
  assert.throws(() => renderer.pickRay([0, 0, 1], [0, 0, -1]), /OPAQUE/);
  await renderer.setScene(buildStaticRendererGlb({ doubleSided: true }));
  assert.ok(renderer.pickRay([0.7, 0, -2], [0, 0, 1]), 'double-sided draw can be hit from behind');
});

test('queued TRS sample cannot mutate the scene after disposal begins', async () => {
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', animation: 'trs' });
  await renderer.setScene(new Uint8Array(await readFile('tests/fixtures/public/terra-test-animation.glb')));
  await renderer.selectAnimation(0);
  const pending = renderer.sampleAnimation(0.5);
  const disposal = renderer.dispose();
  await assert.rejects(pending, /disposing|disposed/);
  await disposal;
  assert.equal(renderer.status, 'disposed');
  mock.resolveLost();
});

test('TRS animation rejects unsupported scene combinations without replacing the active scene', async (t) => {
  const source = parseGLB(new Uint8Array(await readFile('tests/fixtures/public/terra-test-animation.glb')));
  assert.ok(source.bin);
  const document = structuredClone(source.json) as Record<string, any>;
  document.materials[0].alphaMode = 'BLEND';
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', animation: 'trs' });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(new Uint8Array(await readFile('tests/fixtures/public/terra-test.glb')));
  const before = renderer.activeDrawCount;
  await assert.rejects(renderer.setScene(rebuildGlb(document, source.bin)), /BLEND/);
  await assert.rejects(renderer.setScene(new Uint8Array(await readFile('tests/fixtures/public/terra-test-morph-animation.glb'))), /morph|weight/i);
  assert.equal(renderer.activeDrawCount, before);
  assert.equal(renderer.animations.length, 0);
});

test('bounded morph+skin draws multiple materials and instances using one deformed frame', async (t) => {
  const source = parseGLB(buildMorphSkinPntAnimatedGlb({ normalMap: true }));
  assert.ok(source.bin);
  const doc = structuredClone(source.json) as Record<string, any>;
  doc.materials.push(structuredClone(doc.materials[0]));
  doc.meshes[0].primitives.push({ ...structuredClone(doc.meshes[0].primitives[0]), material: 1 });
  doc.nodes.push({ mesh: 0, skin: 0, weights: [0, 0], translation: [2, 0, 0] });
  doc.scenes[0].nodes.push(2);
  for (const animation of doc.animations) animation.channels.push({ sampler: 0, target: { node: 2, path: 'weights' } });
  const bytes = rebuildGlb(doc, source.bin);
  const previousBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => ({ width: 1, height: 1, close() {} }) });
  t.after(() => { if (previousBitmap) Object.defineProperty(globalThis, 'createImageBitmap', previousBitmap); else Reflect.deleteProperty(globalThis, 'createImageBitmap'); });
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', morphSkinPnt: 'bounded-draws', directionalShadow: {}, gpuLod: true, directLighting: 'bounded' });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  const singleMock = makeMockGpu();
  const single = await createTerraStaticGlbRenderer(singleMock.canvas, { device: singleMock.device, context: singleMock.context,
    format: 'rgba8unorm', morphSkinPnt: 'single-draw' });
  t.after(async () => { singleMock.resolveLost(); await single.dispose(); });
  await assert.rejects(single.setScene(bytes), /draw count/);
  await renderer.setScene(bytes); assert.equal(renderer.activeDrawCount, 4);
  assert.throws(() => renderer.getSceneWorldBounds(), /morph\+skin/);
  const overLimit = structuredClone(doc);
  for (let i = 0; i < 7; i++) {
    const nodeIndex = overLimit.nodes.length;
    overLimit.nodes.push({ mesh: 0, skin: 0, weights: [0, 0], translation: [i + 3, 0, 0] });
    overLimit.scenes[0].nodes.push(nodeIndex);
    for (const animation of overLimit.animations) animation.channels.push({ sampler: 0, target: { node: nodeIndex, path: 'weights' } });
  }
  const beforeBuffers = mock.buffers.length;
  await assert.rejects(renderer.setScene(rebuildGlb(overLimit, source.bin)), /draw count/);
  assert.equal(renderer.activeDrawCount, 4);
  assert.equal(mock.buffers.length, beforeBuffers, 'over-limit candidate does not allocate scene GPU buffers');
  for (const alphaMode of ['MASK', 'BLEND']) {
    const unsupported = structuredClone(doc);
    unsupported.materials[1].alphaMode = alphaMode;
    await assert.rejects(renderer.setScene(rebuildGlb(unsupported, source.bin)), /OPAQUE/);
    assert.equal(renderer.activeDrawCount, 4);
    assert.equal(mock.buffers.length, beforeBuffers, 'unsupported material does not allocate scene GPU buffers');
  }
  await renderer.setMorphSkinTime(0.5);
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
  const before = mock.submissionCount(); renderer.render(frame);
  assert.equal(mock.submissionCount(), before + 1);
  assert.equal(mock.drawCalls.length, 0);
  assert.equal(mock.indirectCalls.length, 4);
  assert.equal(new Set(mock.indirectCalls.map(draw => draw.vertex)).size, 4, 'each draw owns distinct deformed output');
  assert.equal(new Set(mock.indirectCalls.map(draw => draw.sourceVertex)).size, 2, 'source geometry is shared per primitive');
  assert.equal(new Set(mock.indirectCalls.map(draw => draw.material)).size, 2);
  const matrices = renderer.getInstances().map(instance => instance.worldMatrix);
  assert.equal(matrices.length, 2); assert.equal(matrices[1]![12]! - matrices[0]![12]!, 2);
  for (let i = 0; i < 4; i++) assert.equal(f32At(modelBuffer(mock.indirectCalls[i]!.model), 12), matrices[Math.floor(i / 2)]![12]);
  assert.equal(renderer.lastFrameDiagnostics?.colorDrawCalls, 4);
  const shadow = await renderer.renderWithDirectionalShadow(frame, { direction: [1, 1, 1], radiance: [1, 1, 1] });
  assert.equal(shadow.mode, 'direct-fallback'); assert.equal(mock.indirectCalls.length, 8);
  const focal = 1 / Math.tan(0.5);
  const projection = new Float32Array([focal, 0, 0, 0, 0, focal, 0, 0, 0, 0, -1.001001, -1, 0, 0, -0.1001001, 0]);
  const lod = await renderer.renderWithGpuLod({ viewFromWorld: identity, projectionFromView: projection,
    cameraPosition: [0, 0, 5], timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2 });
  assert.equal(lod.mode, 'direct-fallback'); assert.equal(mock.indirectCalls.length, 12);
  renderer.render(frame, { directLights: [] });
  assert.equal(mock.indirectCalls.length, 16); assert.equal(mock.drawCalls.length, 0);
});

test('public morph+skin renders TRS-only clips with imported default morph weights', async (t) => {
  const previousBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true,
    value: async () => ({ width: 1, height: 1, close() {} }) });
  t.after(() => { if (previousBitmap) Object.defineProperty(globalThis, 'createImageBitmap', previousBitmap); else Reflect.deleteProperty(globalThis, 'createImageBitmap'); });
  const source = parseGLB(buildMorphSkinPntAnimatedGlb({ normalMap: true }));
  assert.ok(source.bin);
  const document = structuredClone(source.json) as Record<string, any>;
  document.meshes[0].weights = [0.1, 0.2];
  document.nodes[0].weights = [0.25, 0.5];
  document.animations[1].channels = document.animations[1].channels.filter((channel: any) => channel.target.path !== 'weights');
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', morphSkinPnt: 'single-draw' });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(rebuildGlb(document, source.bin));
  await renderer.selectMorphSkinClip(1);
  await renderer.setMorphSkinTime(0.5);
  renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] });
  const weights = mock.buffers.find(buffer => buffer.label === 'morph target weights')!;
  assert.equal(f32At(weights, 0), 0.25);
  assert.equal(f32At(weights, 1), 0.5);
  assert.equal(mock.indirectCalls.length, 1);
  assert.equal(mock.drawCalls.length, 0, 'TRS-only clip remains on the deformed path');
});

test('public morph bounds read back one committed pose with bounded lifecycle', async (t) => {
  const oldBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  const oldMapMode = Object.getOwnPropertyDescriptor(globalThis, 'GPUMapMode');
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => ({ width: 1, height: 1, close() {} }) });
  Object.defineProperty(globalThis, 'GPUMapMode', { configurable: true, value: { READ: 1 } });
  t.after(() => {
    if (oldBitmap) Object.defineProperty(globalThis, 'createImageBitmap', oldBitmap); else Reflect.deleteProperty(globalThis, 'createImageBitmap');
    if (oldMapMode) Object.defineProperty(globalThis, 'GPUMapMode', oldMapMode); else Reflect.deleteProperty(globalThis, 'GPUMapMode');
  });
  const mock = makeMockGpu(), device = mock.device as any, originalBuffer = device.createBuffer.bind(device);
  device.createBuffer = (descriptor: GPUBufferDescriptor) => {
    const buffer = originalBuffer(descriptor);
    if (descriptor.label === 'Terra morph bounds readback') buffer.mapAsync = async () => {};
    return buffer;
  };
  const bytes = buildMorphSkinPntAnimatedGlb({ normalMap: true }), glb = parseGLB(bytes);
  const document = glb.json as Record<string, any>;
  const indexCount = document.accessors[document.meshes[0].primitives[0].indices].count;
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', morphSkinPnt: 'single-draw' });
  try {
    await renderer.setScene(bytes);
    assert.equal((await renderer.getMorphSkinWorldBounds()).state, 'unavailable');
    renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0,0,5] });
    const positions = mock.buffers.find(buffer => buffer.label === 'morph+skin output positions')!;
    const gate = mock.buffers.find(buffer => buffer.label === 'PNT fail-closed indexed indirect arguments')!;
    new Uint32Array(gate.data.buffer).set([indexCount, 1, 0, 0, 0]);
    new Float32Array(positions.data.buffer).set([1, 2, 3, 1]);
    const tooSmall = await renderer.getMorphSkinWorldBounds({ maxReadbackBytes: 1 });
    assert.equal(tooSmall.state, 'unavailable');
    let release!: () => void, signal!: () => void;
    const pendingFence = new Promise<void>(resolve => { release = resolve; });
    const started = new Promise<void>(resolve => { signal = resolve; });
    const queue = device.queue, originalFence = queue.onSubmittedWorkDone;
    queue.onSubmittedWorkDone = () => { signal(); return pendingFence; };
    const before = mock.submissionCount(), query = renderer.getMorphSkinWorldBounds();
    assert.equal(mock.submissionCount(), before + 1, 'copy submits before API returns');
    await started;
    const allocated = mock.buffers.filter(buffer => buffer.label === 'Terra morph bounds readback').length;
    assert.equal((await renderer.getMorphSkinWorldBounds()).state, 'unavailable', 'only one staging readback allowed');
    assert.equal(mock.buffers.filter(buffer => buffer.label === 'Terra morph bounds readback').length, allocated);
    renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0,0,5] });
    release(); const result = await query;
    assert.equal(result.state, 'ready', 'a rerender of the same pose does not stale the capture');
    if (result.state === 'ready') assert.ok(result.bounds.max[0] >= result.bounds.min[0]);
    queue.onSubmittedWorkDone = originalFence;
    new Uint32Array(gate.data.buffer)[1] = 0;
    const invalid = await renderer.getMorphSkinWorldBounds();
    assert.equal(invalid.state, 'unavailable');
    new Uint32Array(gate.data.buffer)[1] = 1;
    let releasePose!: () => void;
    const poseFence = new Promise<void>(resolve => { releasePose = resolve; });
    queue.onSubmittedWorkDone = () => poseFence;
    const oldPose = renderer.getMorphSkinWorldBounds();
    await renderer.setMorphSkinTime(.5);
    releasePose();
    assert.equal((await oldPose).state, 'stale');
    queue.onSubmittedWorkDone = originalFence;
    assert.equal((await renderer.getMorphSkinWorldBounds()).state, 'unavailable', 'new desired pose must first render');
    renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0,0,5] });
    let releaseSwap!: () => void;
    const swapFence = new Promise<void>(resolve => { releaseSwap = resolve; });
    queue.onSubmittedWorkDone = () => swapFence;
    const oldScene = renderer.getMorphSkinWorldBounds();
    const replacing = renderer.setScene(buildStaticRendererGlb());
    await new Promise<void>(resolve => setImmediate(resolve));
    releaseSwap();
    assert.equal((await oldScene).state, 'stale');
    await replacing; queue.onSubmittedWorkDone = originalFence;
    mock.resolveLost(); await new Promise<void>(resolve => setImmediate(resolve));
    assert.equal((await renderer.getMorphSkinWorldBounds()).state, 'unavailable');
  } finally { mock.resolveLost(); await renderer.dispose(); }
});

test('public morph pixel picking snapshots committed pose, camera and gates without deforming', async (t) => {
  const oldBitmap=Object.getOwnPropertyDescriptor(globalThis,'createImageBitmap');
  const oldMapMode=Object.getOwnPropertyDescriptor(globalThis,'GPUMapMode');
  Object.defineProperty(globalThis,'createImageBitmap',{configurable:true,value:async()=>({width:1,height:1,close(){}})});
  Object.defineProperty(globalThis,'GPUMapMode',{configurable:true,value:{READ:1}});
  t.after(()=>{if(oldBitmap)Object.defineProperty(globalThis,'createImageBitmap',oldBitmap);else Reflect.deleteProperty(globalThis,'createImageBitmap');
    if(oldMapMode)Object.defineProperty(globalThis,'GPUMapMode',oldMapMode);else Reflect.deleteProperty(globalThis,'GPUMapMode');});
  const mock=makeMockGpu(),device=mock.device as any, originalBuffer=device.createBuffer.bind(device);
  device.createBuffer=(descriptor:GPUBufferDescriptor)=>{
    const buffer=originalBuffer(descriptor);if(descriptor.label==='Terra morph pick readback')buffer.mapAsync=async()=>{};return buffer;
  };
  const makeEncoder=device.createCommandEncoder.bind(device);let pickSubmits=0, pickCompute=0, pixelId=1;
  device.createCommandEncoder=(descriptor?:GPUCommandEncoderDescriptor)=>{
    const encoder=makeEncoder(descriptor);
    if(descriptor?.label==='Terra committed morph pick') {
      pickSubmits++;
      const compute=encoder.beginComputePass.bind(encoder);
      encoder.beginComputePass=(...args:unknown[])=>{pickCompute++;return compute(...args);};
      encoder.copyTextureToBuffer=(_source:unknown,destination:{buffer:MockBuffer})=>new DataView(destination.buffer.data.buffer).setUint32(0,pixelId,true);
    }
    return encoder;
  };
  const bytes=buildMorphSkinPntAnimatedGlb({normalMap:true}), glb=parseGLB(bytes),doc=glb.json as Record<string,any>;
  const indexCount=doc.accessors[doc.meshes[0].primitives[0].indices].count;
  const renderer=await createTerraStaticGlbRenderer(mock.canvas,{device:mock.device,context:mock.context,format:'rgba8unorm',morphSkinPnt:'single-draw'});
  try {
    await renderer.setScene(bytes);
    assert.equal((await renderer.pickMorphSkinPixel({x:1,y:1})).state,'unavailable');
    renderer.render({viewProjectionMatrix:identity,cameraPosition:[0,0,5]});
    const gate=mock.buffers.find(buffer=>buffer.label==='PNT fail-closed indexed indirect arguments')!;
    new Uint32Array(gate.data.buffer).set([indexCount,1,0,0,0]);
    const originalFence=device.queue.onSubmittedWorkDone;let release!:()=>void, signal!:()=>void;
    const reached=new Promise<void>(resolve=>{signal=resolve;});
    device.queue.onSubmittedWorkDone=()=>{signal();return new Promise<void>(resolve=>{release=resolve;});};
    const query=renderer.pickMorphSkinPixel({x:5,y:7});
    assert.equal((await renderer.pickMorphSkinPixel({x:5,y:7})).state,'unavailable');
    await reached; assert.equal(pickSubmits,1); assert.equal(pickCompute,0,'pick records no deformation compute');
    renderer.render({viewProjectionMatrix:identity,cameraPosition:[0,0,5]});
    release(); const hit=await query;
    assert.equal(hit.state,'hit'); if(hit.state==='hit') {
      assert.equal(hit.instanceIndex,0);assert.equal(hit.nodeIndex,0);assert.equal(hit.meshIndex,0);assert.equal(hit.primitiveIndex,0);
      assert.equal(hit.poseRevision,0);assert.ok(hit.frameId>0);
    }
    device.queue.onSubmittedWorkDone=originalFence;
    new Uint32Array(gate.data.buffer)[1]=0; pixelId=0;
    assert.equal((await renderer.pickMorphSkinPixel({x:5,y:7})).state,'unavailable','invalid gate is not a miss');
    new Uint32Array(gate.data.buffer)[1]=1;
    assert.equal((await renderer.pickMorphSkinPixel({x:5,y:7})).state,'miss');
    assert.equal((await renderer.pickMorphSkinPixel({x:64,y:0})).state,'unavailable');
    let releaseCamera!:()=>void, markCamera!:()=>void;
    const cameraReached=new Promise<void>(resolve=>{markCamera=resolve;});
    device.queue.onSubmittedWorkDone=()=>{markCamera();return new Promise<void>(resolve=>{releaseCamera=resolve;});};
    const pending=renderer.pickMorphSkinPixel({x:1,y:1});await cameraReached;
    const changed=identity.slice();changed[12]=.25;
    renderer.render({viewProjectionMatrix:changed,cameraPosition:[0,0,5]});
    releaseCamera();assert.equal((await pending).state,'stale');
    device.queue.onSubmittedWorkDone=originalFence;
    await renderer.setMorphSkinTime(.5);
    assert.equal((await renderer.pickMorphSkinPixel({x:1,y:1})).state,'unavailable','desired pose must be rendered first');
    renderer.render({viewProjectionMatrix:identity,cameraPosition:[0,0,5]});
    let releaseResize!:()=>void, markResize!:()=>void;
    const resizeReached=new Promise<void>(resolve=>{markResize=resolve;});
    device.queue.onSubmittedWorkDone=()=>{markResize();return new Promise<void>(resolve=>{releaseResize=resolve;});};
    const resizing=renderer.pickMorphSkinPixel({x:1,y:1});await resizeReached;
    mock.canvas.width=65;releaseResize();assert.equal((await resizing).state,'stale');
    mock.canvas.width=64;device.queue.onSubmittedWorkDone=originalFence;
    let releaseSwap!:()=>void, markSwap!:()=>void;
    const swapReached=new Promise<void>(resolve=>{markSwap=resolve;});
    const swapFence=new Promise<void>(resolve=>{releaseSwap=resolve;});
    device.queue.onSubmittedWorkDone=()=>{markSwap();return swapFence;};
    const pendingSwap=renderer.pickMorphSkinPixel({x:1,y:1});await swapReached;
    const replacing=renderer.setScene(buildStaticRendererGlb());await new Promise<void>(resolve=>setImmediate(resolve));
    releaseSwap();assert.equal((await pendingSwap).state,'stale');
    device.queue.onSubmittedWorkDone=originalFence;await replacing;
    assert.equal((await renderer.pickMorphSkinPixel({x:1,y:1})).state,'unavailable');
    await renderer.setScene(bytes);renderer.render({viewProjectionMatrix:identity,cameraPosition:[0,0,5]});
    const latestGate=mock.buffers.filter(buffer=>buffer.label==='PNT fail-closed indexed indirect arguments').at(-1)!;
    new Uint32Array(latestGate.data.buffer).set([indexCount,1,0,0,0]);
    const borrowed=mock.buffers.filter(buffer=>buffer.destroyCount===0 &&
      (buffer.label==='morph+skin output positions' || buffer.label==='PNT fail-closed indexed indirect arguments' ||
       buffer.label==='Terra static mesh indices'));
    const targetSubmits=pickSubmits+1;
    device.queue.onSubmittedWorkDone=()=>Promise.reject(new Error('injected fence failure'));
    const pickWithRejectedFence=renderer.pickMorphSkinPixel({x:1,y:1});
    for(let i=0;i<30 && pickSubmits<targetSubmits;i++)await new Promise<void>(resolve=>setImmediate(resolve));
    assert.equal(pickSubmits,targetSubmits);
    const swapAfterRejectedFence=renderer.setScene(buildStaticRendererGlb());
    for(let i=0;i<5;i++)await new Promise<void>(resolve=>setImmediate(resolve));
    assert.ok(borrowed.length>0 && borrowed.every(buffer=>buffer.destroyCount===0),'rejected fence retains borrowed scene buffers until loss');
    mock.resolveLost();await pickWithRejectedFence;await swapAfterRejectedFence.catch(()=>undefined);
    assert.ok(borrowed.every(buffer=>buffer.destroyCount===1),'device loss permits retirement');
  } finally {mock.resolveLost();await renderer.dispose();}
});

test('morph pick keeps borrowed scene buffers through rejected disposal fence until loss', async (t) => {
  const oldBitmap=Object.getOwnPropertyDescriptor(globalThis,'createImageBitmap');
  const oldMap=Object.getOwnPropertyDescriptor(globalThis,'GPUMapMode');
  Object.defineProperty(globalThis,'createImageBitmap',{configurable:true,value:async()=>({width:1,height:1,close(){}})});
  Object.defineProperty(globalThis,'GPUMapMode',{configurable:true,value:{READ:1}});
  t.after(()=>{if(oldBitmap)Object.defineProperty(globalThis,'createImageBitmap',oldBitmap);else Reflect.deleteProperty(globalThis,'createImageBitmap');
    if(oldMap)Object.defineProperty(globalThis,'GPUMapMode',oldMap);else Reflect.deleteProperty(globalThis,'GPUMapMode');});
  const mock=makeMockGpu(),device=mock.device as any, originalBuffer=device.createBuffer.bind(device),makeEncoder=device.createCommandEncoder.bind(device);
  device.createBuffer=(descriptor:GPUBufferDescriptor)=>{const buffer=originalBuffer(descriptor);
    if(descriptor.label==='Terra morph pick readback')buffer.mapAsync=async()=>{};return buffer;};
  let encoded=false;
  device.createCommandEncoder=(descriptor?:GPUCommandEncoderDescriptor)=>{const encoder=makeEncoder(descriptor);
    if(descriptor?.label==='Terra committed morph pick'){encoded=true;encoder.copyTextureToBuffer=()=>{};}return encoder;};
  const bytes=buildMorphSkinPntAnimatedGlb({normalMap:true});
  const renderer=await createTerraStaticGlbRenderer(mock.canvas,{device:mock.device,context:mock.context,format:'rgba8unorm',morphSkinPnt:'single-draw'});
  await renderer.setScene(bytes);renderer.render({viewProjectionMatrix:identity,cameraPosition:[0,0,5]});
  const borrowed=mock.buffers.filter(buffer=>buffer.label==='morph+skin output positions' || buffer.label==='PNT fail-closed indexed indirect arguments');
  device.queue.onSubmittedWorkDone=()=>Promise.reject(new Error('disposal fence failure'));
  const query=renderer.pickMorphSkinPixel({x:1,y:1});
  for(let i=0;i<30 && !encoded;i++)await new Promise<void>(resolve=>setImmediate(resolve));
  assert.ok(encoded);
  const disposal=renderer.dispose();await new Promise<void>(resolve=>setImmediate(resolve));
  assert.ok(borrowed.length>0 && borrowed.every(buffer=>buffer.destroyCount===0),'disposal cannot retire borrowed buffers before loss');
  mock.resolveLost();assert.equal((await query).state,'unavailable');await disposal;
  assert.ok(borrowed.every(buffer=>buffer.destroyCount===1));
});

test('HDR morph+skin keeps deformer, linear color and tone in one submission with safe fallbacks', async (t) => {
  const previousBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => ({ width: 1, height: 1, close() {} }) });
  t.after(() => { if (previousBitmap) Object.defineProperty(globalThis, 'createImageBitmap', previousBitmap); else Reflect.deleteProperty(globalThis, 'createImageBitmap'); });
  const mock = makeMockGpu(), device = mock.device as any;
  const events: string[] = [];
  let injectResize = false, injectFailure = false;
  const createEncoder = device.createCommandEncoder.bind(device);
  device.createCommandEncoder = (descriptor?: GPUCommandEncoderDescriptor) => {
    const encoder = createEncoder(descriptor), compute = encoder.beginComputePass, render = encoder.beginRenderPass;
    encoder.beginComputePass = (desc?: GPUComputePassDescriptor) => { events.push('compute'); return compute(desc); };
    encoder.beginRenderPass = (desc: GPURenderPassDescriptor) => {
      events.push(desc.label === 'Terra HDR Reinhard output' ? 'tone' : 'color');
      if (injectFailure && desc.label === 'Terra HDR Reinhard output') { injectFailure = false; throw new Error('injected tone failure'); }
      if (injectResize && desc.label === 'Terra HDR Reinhard output') { injectResize = false; mock.canvas.width = 80; mock.canvas.height = 80; }
      return render(desc);
    };
    return encoder;
  };
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', outputColor: 'hdr-reinhard', morphSkinPnt: 'single-draw', gpuLod: true,
    directionalShadow: {}, directLighting: 'bounded' });
  try {
    await renderer.setScene(buildMorphSkinPntAnimatedGlb({ normalMap: true }));
    await renderer.setHdrExposure(2); await renderer.setMorphSkinTime(0.5);
    const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
    const before = mock.submissionCount(); events.length = 0;
    renderer.render(frame, { directLights: [] });
    assert.equal(mock.submissionCount(), before + 1);
    assert.ok(events.indexOf('compute') >= 0 && events.indexOf('compute') < events.indexOf('color'));
    assert.ok(events.indexOf('color') < events.indexOf('tone'));
    assert.equal(events.filter(event => event === 'tone').length, 1);
    const draw = mock.indirectCalls.at(-1)! as typeof mock.indirectCalls[number] & { pipeline: MockPipeline };
    assert.equal(draw.pipeline.descriptor.fragment!.targets[0]!.format, 'rgba16float');
    const code = (draw.pipeline.descriptor.fragment!.module as unknown as { code: string }).code;
    assert.doesNotMatch(code, /terraStaticLinearToSrgb\(linearColor\)/);
    const exposure = mock.buffers.find(buffer => buffer.label === 'Terra HDR exposure')!;
    assert.equal(f32At(exposure, 0), 2);
    const published = Array.from(renderer.getInstances()[0]!.worldMatrix);
    await renderer.setMorphSkinTime(0.75);
    injectFailure = true;
    const prior = mock.submissionCount();
    assert.throws(() => renderer.render(frame, { directLights: [] }), /injected tone failure/);
    assert.equal(mock.submissionCount(), prior);
    assert.deepEqual(Array.from(renderer.getInstances()[0]!.worldMatrix), published, 'encode error cancels pose commit');
    injectResize = true;
    assert.throws(() => renderer.render(frame, { directLights: [] }), /HDR target|prepareHdrTarget/i);
    assert.equal(mock.submissionCount(), prior);
    assert.deepEqual(Array.from(renderer.getInstances()[0]!.worldMatrix), published, 'stale target cancels pose commit');
    await renderer.prepareHdrTarget();
    const focal = 1 / Math.tan(0.5);
    const lod = await renderer.renderWithGpuLod({ viewFromWorld: identity,
      projectionFromView: new Float32Array([focal,0,0,0,0,focal,0,0,0,0,-1.001001,-1,0,0,-0.1001001,0]),
      cameraPosition: [0,0,5], timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2 });
    assert.equal(lod.mode, 'direct-fallback'); assert.match(lod.reason ?? '', /morph\+skin/);
    const shadow = await renderer.renderWithDirectionalShadow(frame, { direction: [1,1,1], radiance: [1,1,1] });
    assert.equal(shadow.mode, 'direct-fallback'); assert.match(shadow.reason ?? '', /morph\+skin/);
    assert.equal(mock.drawCalls.length, 0);
    mock.resolveLost(); await new Promise<void>(resolve => setImmediate(resolve));
    const submitted = mock.submissionCount();
    assert.throws(() => renderer.render(frame), /lost/i);
    assert.equal(mock.submissionCount(), submitted);
  } finally { mock.resolveLost(); await renderer.dispose(); }
});

test('public morph+skin uses one deformed frame and preserves it through feature fallbacks', async (t) => {
  const previousBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true,
    value: async () => ({ width: 1, height: 1, close() {} }) });
  t.after(() => { if (previousBitmap) Object.defineProperty(globalThis, 'createImageBitmap', previousBitmap);
    else Reflect.deleteProperty(globalThis, 'createImageBitmap'); });
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', morphSkinPnt: 'single-draw', gpuLod: true, directionalShadow: {}, directLighting: 'bounded' });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  const bytes = buildMorphSkinPntAnimatedGlb({ normalMap: true });
  await renderer.setScene(bytes);
  assert.equal(renderer.activeDrawCount, 1);
  assert.ok(renderer.morphSkinClip && renderer.morphSkinClip.duration > 0);
  await renderer.setMorphSkinTime(0.5, { loop: false });
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
  renderer.render(frame);
  assert.equal(mock.indirectCalls.length, 1);
  assert.equal(mock.drawCalls.length, 0, 'deformed mesh must not be drawn using the rigid source path');
  const draw = mock.indirectCalls[0]!;
  assert.ok(draw.vertex && draw.model && draw.material);
  assert.match(draw.vertex.label, /skin|morph/i);
  const published = renderer.getInstances()[0]!.worldMatrix;
  assert.deepEqual(Array.from(new Float32Array(modelBuffer(draw.model).data.buffer, 0, 16)), Array.from(published));
  const focal = 1 / Math.tan(0.5);
  const projection = new Float32Array([focal, 0, 0, 0, 0, focal, 0, 0, 0, 0, -1.001001, -1, 0, 0, -0.1001001, 0]);
  const lod = await renderer.renderWithGpuLod({ viewFromWorld: identity, projectionFromView: projection,
    cameraPosition: [0, 0, 5], timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2 });
  assert.equal(lod.mode, 'direct-fallback'); assert.match(lod.reason!, /morph\+skin/);
  const shadow = await renderer.renderWithDirectionalShadow(frame, { direction: [1, 1, 1], radiance: [1, 1, 1] });
  assert.equal(shadow.mode, 'direct-fallback'); assert.match(shadow.reason!, /morph\+skin/);
  assert.equal(mock.indirectCalls.length, 3, 'both fallbacks must render the deformed primitive');
  assert.equal(mock.drawCalls.length, 0);
  renderer.render(frame, { directLights: [] });
  const bounded = mock.indirectCalls.at(-1)! as typeof mock.indirectCalls[number] & { pipeline: MockPipeline; gi?: MockBindGroup };
  assert.match(bounded.pipeline.descriptor.label!, /bounded direct/);
  assert.ok(bounded.gi, 'bounded lighting group must be bound on the deformed draw');
  assert.deepEqual(renderer.morphSkinClips.map(clip => clip.index), [0, 1, 2]);
  const weightsBuffer = mock.buffers.find(buffer => buffer.label === 'morph target weights')!;
  const firstWeights = Array.from(weightsBuffer.data);
  await renderer.selectMorphSkinClip(1);
  assert.equal(renderer.morphSkinClip?.index, 1);
  await renderer.setMorphSkinTime(0.5);
  renderer.render(frame);
  assert.notDeepEqual(Array.from(weightsBuffer.data), firstWeights);
  const priorWeights = Array.from(weightsBuffer.data);
  await assert.rejects(renderer.selectMorphSkinClip(99), /out of range/);
  assert.equal(renderer.morphSkinClip?.index, 1);
  renderer.render(frame);
  assert.deepEqual(Array.from(weightsBuffer.data), priorWeights);
  await renderer.setScene(buildStaticRendererGlb());
  assert.deepEqual(renderer.morphSkinClips, []);
  const giMock = makeMockGpu();
  const gi = await createTerraStaticGlbRenderer(giMock.canvas, { device: giMock.device, context: giMock.context,
    format: 'rgba8unorm', morphSkinPnt: 'single-draw', patchGi: { radius: 1 } });
  t.after(async () => { giMock.resolveLost(); await gi.dispose(); });
  await gi.setScene(bytes);
  assert.equal(gi.patchGiStatus.state, 'unsupported');
  assert.match(gi.patchGiStatus.reason ?? '', /morph\+skin/);
  await assert.rejects(gi.renderWithPatchGi(frame), /morph\+skin/);
  gi.render(frame);
  assert.equal(giMock.indirectCalls.length, 1);
  assert.equal(giMock.drawCalls.length, 0);
});

test('morph+skin renderer budget rejects before allocating deformer buffers', async (t) => {
  const previousBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => ({ width: 1, height: 1, close() {} }) });
  t.after(() => { if (previousBitmap) Object.defineProperty(globalThis, 'createImageBitmap', previousBitmap); else Reflect.deleteProperty(globalThis, 'createImageBitmap'); });
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', morphSkinPnt: 'single-draw', maxSceneGpuBytes: 1024 });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await assert.rejects(renderer.setScene(buildMorphSkinPntAnimatedGlb({ normalMap: true })), /GPU.*estimate|GPU.*limit/i);
  assert.equal(renderer.activeDrawCount, 0);
  assert.equal(mock.buffers.some(buffer => buffer.label.includes('morph+skin output')), false);
});

test('morph+skin scene replacement waits for the GPU fence before destroying deformer buffers', async (t) => {
  const previousBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => ({ width: 1, height: 1, close() {} }) });
  t.after(() => { if (previousBitmap) Object.defineProperty(globalThis, 'createImageBitmap', previousBitmap); else Reflect.deleteProperty(globalThis, 'createImageBitmap'); });
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', morphSkinPnt: 'single-draw' });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(buildMorphSkinPntAnimatedGlb({ normalMap: true }));
  renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] });
  const deformer = mock.buffers.filter(buffer => buffer.label.includes('morph+skin output'));
  assert.ok(deformer.length > 0);
  let release!: () => void;
  const fence = new Promise<void>(resolve => { release = resolve; });
  const queue = mock.device.queue as GPUQueue & { onSubmittedWorkDone(): Promise<void> };
  const previousFence = queue.onSubmittedWorkDone;
  queue.onSubmittedWorkDone = () => fence;
  const replacing = renderer.setScene(new Uint8Array(await readFile('tests/fixtures/public/terra-test.glb')));
  await new Promise(resolve => setImmediate(resolve));
  assert.ok(deformer.every(buffer => buffer.destroyCount === 0));
  release(); await replacing;
  queue.onSubmittedWorkDone = previousFence;
  assert.ok(deformer.every(buffer => buffer.destroyCount === 1));
  assert.equal(renderer.morphSkinClip, null);
});

test('morph+skin rejects an invalid pose without submitting rigid fallback or publishing it', async (t) => {
  const previousBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => ({ width: 1, height: 1, close() {} }) });
  t.after(() => { if (previousBitmap) Object.defineProperty(globalThis, 'createImageBitmap', previousBitmap);
    else Reflect.deleteProperty(globalThis, 'createImageBitmap'); });
  const source = parseGLB(buildMorphSkinPntAnimatedGlb({ normalMap: true, singularEndpointOnly: true }));
  assert.ok(source.bin);
  const document = structuredClone(source.json) as Record<string, any>;
  document.animations = [document.animations[2]];
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', morphSkinPnt: 'single-draw' });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(rebuildGlb(document, source.bin));
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
  renderer.render(frame);
  const before = renderer.getInstances()[0]!.worldMatrix;
  const submitted = mock.submissionCount();
  const indirect = mock.indirectCalls.length;
  await renderer.setMorphSkinTime(1);
  assert.throws(() => renderer.render(frame), /singular|determinant|pose|condition/i);
  assert.equal(mock.submissionCount(), submitted);
  assert.equal(mock.indirectCalls.length, indirect);
  assert.equal(mock.drawCalls.length, 0);
  assert.deepEqual(renderer.getInstances()[0]!.worldMatrix, before);
});

test('animated parent updates shared multi-material instances with mirrored winding and safe fallbacks', async (t) => {
  const source = parseGLB(new Uint8Array(await readFile('tests/fixtures/public/terra-test-animation.glb')));
  assert.ok(source.bin);
  const document = structuredClone(source.json) as Record<string, any>;
  document.nodes = [{ children: [1, 2] }, { mesh: 0, translation: [3, 0, 0] },
    { mesh: 0, translation: [-3, 0, 0], scale: [-1, 1, 1] }];
  document.scenes = [{ nodes: [0] }]; document.scene = 0;
  document.materials.push(structuredClone(document.materials[0]));
  document.meshes[0].primitives.push({ ...structuredClone(document.meshes[0].primitives[0]), material: 1 });
  const bytes = rebuildGlb(document, source.bin);
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', animation: 'trs', gpuLod: true, directionalShadow: {} });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(bytes);
  await renderer.selectAnimation(0);
  const before = renderer.getInstances().map(instance => Array.from(instance.worldMatrix));
  await renderer.sampleAnimation(0.5);
  const after = renderer.getInstances().map(instance => Array.from(instance.worldMatrix));
  assert.equal(after.length, 2);
  const delta = after[0]![12]! - before[0]![12]!;
  assert.notEqual(delta, 0);
  assert.ok(Math.abs(after[1]![12]! - before[1]![12]! - delta) < 1e-6);
  renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] });
  assert.equal(mock.drawCalls.length, 4);
  assert.equal(mock.drawCalls.filter(draw => draw.pipeline?.descriptor.primitive?.frontFace === 'cw').length, 2);
  assert.equal(mock.drawCalls.filter(draw => draw.pipeline?.descriptor.primitive?.frontFace === 'ccw').length, 2);
  for (const draw of mock.drawCalls) {
    const mirrored = draw.pipeline?.descriptor.primitive?.frontFace === 'cw';
    assert.ok(Math.abs(f32At(modelBuffer(draw.model), 12) - after[mirrored ? 1 : 0]![12]!) < 1e-6);
  }
  const focal = 1 / Math.tan(0.5);
  const projection = new Float32Array([focal, 0, 0, 0, 0, focal, 0, 0, 0, 0, -1.001001, -1, 0, 0, -0.1001001, 0]);
  const lod = await renderer.renderWithGpuLod({ viewFromWorld: identity, projectionFromView: projection,
    cameraPosition: [0, 0, 5], timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2 });
  assert.equal(lod.mode, 'direct-fallback'); assert.match(lod.reason!, /animated/);
  const shadow = await renderer.renderWithDirectionalShadow({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] },
    { direction: [1, 1, 1], radiance: [1, 1, 1] });
  assert.equal(shadow.mode, 'direct-fallback'); assert.match(shadow.reason!, /animated/);
  const replacementBytes = new Uint8Array(await readFile('tests/fixtures/public/terra-test.glb'));
  const sample = renderer.sampleAnimation(1);
  const replacement = renderer.setScene(replacementBytes);
  await Promise.all([sample, replacement]);
  assert.equal(renderer.animations.length, 0);
  assert.equal(renderer.animationState.clipIndex, null);

  const giMock = makeMockGpu();
  const gi = await createTerraStaticGlbRenderer(giMock.canvas, { device: giMock.device, context: giMock.context,
    format: 'rgba8unorm', animation: 'trs', patchGi: { radius: 1 } });
  t.after(async () => { giMock.resolveLost(); await gi.dispose(); });
  await gi.setScene(bytes);
  assert.equal(gi.patchGiStatus.state, 'unsupported');
  assert.match(gi.patchGiStatus.reason ?? '', /animated/);
  await assert.rejects(gi.renderWithPatchGi({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] }), /animated/);
});

test('singular animated scale rolls back the pose and mirrored endpoints select the correct winding', async (t) => {
  const source = parseGLB(new Uint8Array(await readFile('tests/fixtures/public/terra-test-animation.glb')));
  assert.ok(source.bin);
  const document = structuredClone(source.json) as Record<string, any>;
  document.animations[0].channels[0].target.path = 'scale';
  const output = document.accessors[document.animations[0].samplers[0].output];
  const view = document.bufferViews[output.bufferView];
  const binary = new Uint8Array(source.bin);
  const data = new DataView(binary.buffer, binary.byteOffset, binary.byteLength);
  const start = (view.byteOffset ?? 0) + (output.byteOffset ?? 0);
  [1, 1, 1, 0, 1, 1, -1, 1, 1].forEach((value, i) => data.setFloat32(start + i * 4, value, true));
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', animation: 'trs' });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(rebuildGlb(document, binary));
  await renderer.selectAnimation(0);
  const before = Array.from(renderer.getInstances()[0]!.worldMatrix);
  const beforeState = renderer.animationState;
  await assert.rejects(renderer.sampleAnimation(1), /finite invertible/);
  assert.deepEqual(Array.from(renderer.getInstances()[0]!.worldMatrix), before);
  assert.deepEqual(renderer.animationState, beforeState);
  await renderer.sampleAnimation(2);
  renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] });
  assert.equal(mock.drawCalls[0]!.pipeline?.descriptor.primitive?.frontFace, 'cw');
  assert.equal(f32At(modelBuffer(mock.drawCalls[0]!.model), 0), -1);
});

test('public TRS renderer projects mixed-scene channels and retains no-op clip indices', async (t) => {
  const source = parseGLB(new Uint8Array(await readFile('tests/fixtures/public/terra-test-animation.glb')));
  assert.ok(source.bin);
  const document = structuredClone(source.json) as Record<string, any>;
  const outsideIndex = document.nodes.length;
  document.nodes.push({ name: 'other scene animated node' });
  document.scenes.push({ nodes: [outsideIndex] });
  const original = document.animations[0].channels[0];
  const outside = { ...structuredClone(original), target: { ...original.target, node: outsideIndex } };
  document.animations[0].channels.push(outside);
  document.animations.push({ samplers: structuredClone(document.animations[0].samplers), channels: [outside] });
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', animation: 'trs' });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(rebuildGlb(document, source.bin), 0);
  const clips = renderer.animations;
  assert.ok(clips.length >= 2);
  const noOpIndex = clips.length - 1;
  assert.equal(clips[noOpIndex]!.index, noOpIndex);
  assert.equal(clips[noOpIndex]!.startTime, 0);
  assert.equal(clips[noOpIndex]!.duration, 0);
  const baseline = renderer.getInstances().map(instance => Array.from(instance.worldMatrix));
  await renderer.selectAnimation(noOpIndex, { loop: true });
  await renderer.sampleAnimation(3);
  assert.deepEqual(renderer.getInstances().map(instance => Array.from(instance.worldMatrix)), baseline);
  await renderer.selectAnimation(0);
  const selectedStart = renderer.getInstances().map(instance => Array.from(instance.worldMatrix));
  await renderer.sampleAnimation(0.5);
  assert.notDeepEqual(renderer.getInstances().map(instance => Array.from(instance.worldMatrix)), selectedStart);
  renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] });
  assert.equal(mock.drawCalls.length, renderer.activeDrawCount);
});

test('HDR TRS preserves pose, animated lights, exposure and tone across fallbacks', async () => {
  const mock = makeMockGpu(), device = mock.device as any, passes: GPURenderPassDescriptor[] = [];
  const createEncoder = device.createCommandEncoder.bind(device);
  device.createCommandEncoder = (...args: unknown[]) => {
    const encoder = createEncoder(...args), begin = encoder.beginRenderPass;
    encoder.beginRenderPass = (descriptor: GPURenderPassDescriptor) => { passes.push(descriptor); return begin(descriptor); };
    return encoder;
  };
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', outputColor: 'hdr-reinhard', animation: 'trs', directLighting: 'bounded',
    gltfPunctualLights: true, gpuLod: true, directionalShadow: { mapSize: 64 } });
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
  try {
    await renderer.setScene(buildTerraPunctualLightAnimatedDemoGlb());
    await renderer.selectAnimation(0);
    const first = renderer.sampleAnimation(0.5), exposure = renderer.setHdrExposure(2);
    await Promise.all([first, exposure]);
    const packet = mock.buffers.find(buffer => buffer.label === 'Terra static bounded direct-light packet')!;
    const uniform = mock.buffers.find(buffer => buffer.label === 'Terra HDR exposure')!;
    passes.length = 0; renderer.render(frame);
    assert.equal(f32At(packet, 20), 1.25);
    assert.equal(f32At(uniform, 0), 2);
    assert.equal(passes.filter(pass => pass.label === 'Terra HDR Reinhard output').length, 1);
    const draw = mock.drawCalls.at(-1)!;
    assert.equal(draw.pipeline!.descriptor.fragment!.targets[0]!.format, 'rgba16float');
    const code = (draw.pipeline!.descriptor.fragment!.module as unknown as { code: string }).code;
    assert.doesNotMatch(code, /terraStaticLinearToSrgb\(linearColor\)/);
    const focal = 1 / Math.tan(0.5);
    const lodFrame = { viewFromWorld: identity, projectionFromView: new Float32Array([focal,0,0,0,0,focal,0,0,0,0,-1.001001,-1,0,0,-0.1001001,0]),
      cameraPosition: [0,0,5] as const, timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2 };
    passes.length = 0;
    const lod = await renderer.renderWithGpuLod(lodFrame);
    assert.equal(lod.mode, 'direct-fallback'); assert.match(lod.reason ?? '', /animated|imported glTF lights/i);
    assert.equal(f32At(packet, 20), 1.25);
    assert.equal(passes.filter(pass => pass.label === 'Terra HDR Reinhard output').length, 1);
    passes.length = 0;
    const shadow = await renderer.renderWithDirectionalShadow(frame, { direction: [0,1,0], radiance: [1,1,1] });
    assert.equal(shadow.mode, 'direct-fallback'); assert.match(shadow.reason ?? '', /animated/i);
    assert.equal(f32At(packet, 20), 1.25);
    assert.equal(passes.filter(pass => pass.label === 'Terra HDR Reinhard output').length, 1);
    passes.length = 0;
    const combined = await renderer.renderWithGpuLodAndDirectionalShadow(lodFrame, { direction: [0,1,0], radiance: [1,1,1] });
    assert.equal(combined.mode, 'direct-fallback'); assert.match(combined.reason ?? '', /static OPAQUE/i);
    assert.equal(passes.filter(pass => pass.label === 'Terra HDR Reinhard output').length, 1);
    const submitted = mock.submissionCount();
    mock.canvas.width = 80; mock.canvas.height = 80;
    assert.throws(() => renderer.render(frame), /prepareHdrTarget/i);
    assert.equal(mock.submissionCount(), submitted);
    await renderer.prepareHdrTarget();
    renderer.render(frame); assert.equal(f32At(uniform, 0), 2);
    await renderer.setScene(buildStaticRendererGlb()); assert.equal(f32At(uniform, 0), 2);
    mock.resolveLost(); await new Promise<void>(resolve => setImmediate(resolve));
    const lossCount = mock.submissionCount();
    await assert.rejects(renderer.sampleAnimation(0.25), /lost/i);
    assert.equal(mock.submissionCount(), lossCount);
  } finally { mock.resolveLost(); await renderer.dispose(); }
});

test('HDR TRS rejects singular samples atomically and draws mirrored poses with CW winding', async () => {
  const source = parseGLB(new Uint8Array(await readFile('tests/fixtures/public/terra-test-animation.glb')));
  const document = structuredClone(source.json) as Record<string, any>;
  document.animations[0].channels[0].target.path = 'scale';
  const output = document.accessors[document.animations[0].samplers[0].output];
  const view = document.bufferViews[output.bufferView], binary = new Uint8Array(source.bin!);
  const data = new DataView(binary.buffer, binary.byteOffset, binary.byteLength);
  const start = (view.byteOffset ?? 0) + (output.byteOffset ?? 0);
  [1,1,1, 0,1,1, -1,1,1].forEach((value, index) => data.setFloat32(start + index * 4, value, true));
  const mock = makeMockGpu(), renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm', outputColor: 'hdr-reinhard', animation: 'trs' });
  try {
    await renderer.setScene(rebuildGlb(document, binary)); await renderer.selectAnimation(0);
    const initial = renderer.getInstances().map(instance => Array.from(instance.worldMatrix));
    const state = renderer.animationState, submitted = mock.submissionCount();
    await assert.rejects(renderer.sampleAnimation(1), /finite invertible/);
    assert.deepEqual(renderer.getInstances().map(instance => Array.from(instance.worldMatrix)), initial);
    assert.deepEqual(renderer.animationState, state); assert.equal(mock.submissionCount(), submitted);
    await renderer.sampleAnimation(2);
    renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0,0,5] });
    assert.equal(mock.drawCalls[0]!.pipeline!.descriptor.primitive!.frontFace, 'cw');
    const before = renderer.getInstances().map(instance => Array.from(instance.worldMatrix));
    const blendDocument = structuredClone(document);
    blendDocument.materials[0].alphaMode = 'BLEND';
    await assert.rejects(renderer.setScene(rebuildGlb(blendDocument, binary)), /BLEND/i);
    assert.deepEqual(renderer.getInstances().map(instance => Array.from(instance.worldMatrix)), before);
  } finally { mock.resolveLost(); await renderer.dispose(); }
  const giMock = makeMockGpu(), gi = await createTerraStaticGlbRenderer(giMock.canvas, {
    device: giMock.device, context: giMock.context, format: 'rgba8unorm', outputColor: 'hdr-reinhard',
    animation: 'trs', patchGi: { radius: 1 } });
  try {
    await gi.setScene(rebuildGlb(document, binary));
    assert.equal(gi.patchGiStatus.state, 'unsupported');
    const submitted = giMock.submissionCount();
    await assert.rejects(gi.renderWithPatchGi({ viewProjectionMatrix: identity, cameraPosition: [0,0,5] }), /animated/i);
    assert.equal(giMock.submissionCount(), submitted);
  } finally { giMock.resolveLost(); await gi.dispose(); }
});

test('opt-in TRS animation samples the imported scene through the public renderer', async (t) => {
  const bytes = new Uint8Array(await readFile('tests/fixtures/public/terra-test-animation.glb'));
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', animation: 'trs', gpuLod: true, directionalShadow: {} });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(bytes);
  assert.ok(renderer.animations.length > 0);
  const imported = renderer.getInstances().map(instance => [...instance.worldMatrix]);
  await renderer.selectAnimation(0);
  const atStart = renderer.getInstances().map(instance => [...instance.worldMatrix]);
  const initialBounds = renderer.getSceneWorldBounds();
  await renderer.sampleAnimation(0.5);
  assert.notDeepEqual(renderer.getSceneWorldBounds(), initialBounds);
  const sampled = renderer.getInstances().map(instance => [...instance.worldMatrix]);
  assert.notDeepEqual(sampled, atStart);
  renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] });
  assert.equal(mock.drawCalls.length, renderer.activeDrawCount);
  await renderer.setAnimationPlaying(true);
  await renderer.advanceAnimation(0.25);
  assert.equal(renderer.animationState.elapsedSeconds, 0.75);
  await renderer.setAnimationPlaying(false);
  await renderer.advanceAnimation(0.5);
  assert.equal(renderer.animationState.elapsedSeconds, 0.75);
  await assert.rejects(renderer.sampleAnimation(NaN), /finite/);
  await assert.rejects(renderer.setInstanceWorldTransform(0, identity), /animated/);
  await renderer.selectAnimation(null);
  assert.deepEqual(renderer.getInstances().map(instance => [...instance.worldMatrix]), imported);
  assert.equal(renderer.animationState.clipIndex, null);
  const shadow = await renderer.renderWithDirectionalShadow({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] }, { direction: [1, 1, 1], radiance: [1, 1, 1] });
  assert.equal(shadow.mode, 'direct-fallback'); assert.match(shadow.reason!, /animated/);
});

test('public TRS renderer mixes imported clips, crossfades, and rolls back a rejected pose', async (t) => {
  const parsed = parseGLB(new Uint8Array(await readFile('tests/fixtures/public/terra-test-animation.glb')));
  assert.ok(parsed.bin);
  const document = structuredClone(parsed.json) as Record<string, any>;
  const first = document.animations[0];
  document.animations.push({
    name: 'Stepped side-to-side',
    channels: first.channels,
    samplers: [{ ...first.samplers[0], interpolation: 'STEP' }],
  });

  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm', animation: 'trs',
  });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(rebuildGlb(document, parsed.bin));
  assert.equal(renderer.animations.length, 2);
  const imported = renderer.getInstances()[0]!.worldMatrix;
  await renderer.selectAnimation(0);
  await renderer.setAnimationPlaying(true);

  const from = { clipIndex: 0, elapsedSeconds: 0.5, weight: 1 };
  const to = { clipIndex: 1, elapsedSeconds: 0.5, weight: 1 };
  await renderer.mixAnimations([{ ...from, weight: 0.25 }, { ...to, weight: 0.75 }]);
  assert.ok(Math.abs(renderer.getInstances()[0]!.worldMatrix[12]! + 1.05) < 1e-6);
  assert.equal(renderer.animationState.playing, false);
  assert.equal(renderer.animationState.clipIndex, null);

  await renderer.crossfadeAnimations([from], [to], 0.25);
  const faded = renderer.getInstances()[0]!.worldMatrix;
  assert.ok(Math.abs(faded[12]! + 0.21875) < 1e-6);
  renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] });
  assert.equal(mock.drawCalls.length, renderer.activeDrawCount);

  await assert.rejects(renderer.mixAnimations([{ ...from, clipIndex: 9 }]), /unknown clip/);
  assert.deepEqual(renderer.getInstances()[0]!.worldMatrix, faded);
  await assert.rejects(renderer.crossfadeAnimations([from], [to], 2), /progress/);
  assert.deepEqual(renderer.getInstances()[0]!.worldMatrix, faded);
  await renderer.mixAnimations([]);
  assert.deepEqual(renderer.getInstances()[0]!.worldMatrix, imported);
});

test('renders selected static scenes with per-instance transforms/materials and rejects unsupported scene replacement transactionally', async (t) => {
  const fixture = await makeSceneFixtures();
  const mock = makeMockGpu();
  const renderer: TerraStaticGlbRenderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device,
    context: mock.context,
    format: 'rgba8unorm',
  });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  try {
    const submittedSceneBytes = new Uint8Array(fixture.bothScenes);
    const sceneSet = renderer.setScene(submittedSceneBytes, 0);
    submittedSceneBytes.fill(0);
    await sceneSet;
    assert.equal(renderer.status, 'ready');
    const baselineFrame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
    const before = mock.submissionCount();
    assert.throws(() => renderer.render(baselineFrame, { directLights: [] }), /require directLighting/);
    assert.equal(mock.submissionCount(), before);
    renderer.render(baselineFrame);
    const sceneZeroDraws = [...mock.drawCalls];
    assert.equal(sceneZeroDraws.length, 3, 'setScene snapshots caller GLB bytes immediately and scene zero has two instances of mesh 0 plus one mesh 1 instance');
    assert.equal(renderer.activeDrawCount, 3);
    assert.ok(sceneZeroDraws.every((draw) => draw.indexCount > 0 && draw.indexCount % 3 === 0));
    assert.ok(sceneZeroDraws.every((draw) => draw.pipeline?.descriptor.primitive?.frontFace === 'ccw'),
      'positive-orientation instances use the CCW pipeline');
    const xTranslations = sceneZeroDraws.map((draw) => f32At(modelBuffer(draw.model), 12)).sort((a, b) => a - b);
    const yTranslations = sceneZeroDraws.map((draw) => f32At(modelBuffer(draw.model), 13)).sort((a, b) => a - b);
    assert.deepEqual(xTranslations, [-4, 0, 3]);
    assert.deepEqual(yTranslations, [0, 0, 5]);
    assert.equal(sceneZeroDraws.filter((draw) => draw.material?.label.includes('material bind group 0')).length, 2);
    assert.equal(sceneZeroDraws.filter((draw) => draw.material?.label.includes('material bind group 1')).length, 1);
    const redDraw = sceneZeroDraws.find((draw) => draw.material?.label.includes('material bind group 0'))!;
    const greenDraw = sceneZeroDraws.find((draw) => draw.material?.label.includes('material bind group 1'))!;
    assert.ok(Math.abs(f32At(materialBuffer(redDraw.material), 0) - 0.9) < 1e-6);
    assert.ok(Math.abs(f32At(materialBuffer(redDraw.material), 1) - 0.1) < 1e-6);
    assert.ok(Math.abs(f32At(materialBuffer(greenDraw.material), 0) - 0.1) < 1e-6);
    assert.ok(Math.abs(f32At(materialBuffer(greenDraw.material), 1) - 0.8) < 1e-6);
    assert.equal(sceneZeroDraws[0]!.vertex, sceneZeroDraws[1]!.vertex, 'two instances of mesh 0 share the primitive upload');
    assert.notEqual(sceneZeroDraws[0]!.vertex, sceneZeroDraws[2]!.vertex, 'mesh 1 has a distinct primitive upload');
  } catch (error) {
    // The assertions above intentionally surface independently of the clean teardown.
    throw error;
  }

  mock.drawCalls.length = 0;
  await renderer.setScene(fixture.bothScenes, 1);
  renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] });
  assert.equal(mock.drawCalls.length, 1, 'selected scene one contains a single instance');
  assert.equal(f32At(modelBuffer(mock.drawCalls[0]!.model), 12), 9);
  assert.ok(mock.drawCalls[0]!.material?.label.includes('material bind group 1'));
  assert.equal(mock.drawCalls[0]!.pipeline?.descriptor.primitive?.frontFace, 'ccw');

  const bufferCount = mock.buffers.length;
  await assert.rejects(renderer.setScene(fixture.animated, 1), /animation/i);
  assert.equal(mock.buffers.length, bufferCount, 'parser/validation rejection must happen before candidate GPU allocation');
  mock.drawCalls.length = 0;
  renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] });
  assert.equal(mock.drawCalls.length, 1, 'failed candidates leave scene one active');
  assert.equal(f32At(modelBuffer(mock.drawCalls[0]!.model), 12), 9);

  mock.drawCalls.length = 0;
  await renderer.setScene(fixture.mirrored, 1);
  renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] });
  assert.equal(mock.drawCalls.length, 1);
  assert.equal(mock.drawCalls[0]!.pipeline?.descriptor.primitive?.frontFace, 'cw',
    'negative-determinant instances need the CW front-face pipeline when back-face culling is enabled');

  mock.drawCalls.length = 0;
  await renderer.setScene(fixture.defaultMaterial, 0);
  renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] });
  assert.equal(mock.drawCalls.length, 1);
  assert.ok(mock.drawCalls[0]!.material?.label.includes('fallback material'));
  assert.equal(f32At(materialBuffer(mock.drawCalls[0]!.material), 8), 1,
    'the glTF default metallicFactor for a primitive without a material is 1');
  assert.equal(f32At(materialBuffer(mock.drawCalls[0]!.material), 9), 1,
    'the glTF default roughnessFactor for a primitive without a material is 1');

  await renderer.setScene(undefined);
  mock.drawCalls.length = 0;
  renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] });
  assert.equal(mock.drawCalls.length, 0, 'clearing the scene must stop draws');
  mock.resolveLost();
  await renderer.dispose();
  assert.equal(renderer.status, 'disposed');
  await renderer.dispose();
});

test('canvas format contract is limited to SDR linear UNORM targets', async (t) => {
  for (const format of ['rgba8unorm', 'bgra8unorm'] as const) {
    const mock = makeMockGpu();
    const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
      device: mock.device,
      context: mock.context,
      format,
    });
    assert.equal(renderer.status, 'ready');
    assert.equal(mock.contextState.configureCount, 1);
    assert.equal(mock.contextState.last?.colorSpace, 'srgb');
    mock.resolveLost();
    await renderer.dispose();
  }

  for (const format of ['rgba16float', 'rgba8unorm-srgb', 'bgra8unorm-srgb', 'rgba32float'] as const) {
    const mock = makeMockGpu();
    await assert.rejects(createTerraStaticGlbRenderer(mock.canvas, {
      device: mock.device,
      context: mock.context,
      format: format as unknown as TerraStaticGlbRendererFormat,
    }), /format|SDR|rgba8unorm|bgra8unorm/i);
    assert.equal(mock.buffers.length, 0, format + ' must fail before GPU allocations');
    assert.equal(mock.contextState.configureCount, 0, format + ' must fail before canvas configuration');
    mock.resolveLost();
  }
});

test('SDR output transfer clamps and follows the sRGB piecewise curve', () => {
  assert.equal(terraStaticRendererLinearToSrgbCpu(0), 0);
  assert.equal(terraStaticRendererLinearToSrgbCpu(-0.25), 0);
  assert.ok(Math.abs(terraStaticRendererLinearToSrgbCpu(0.0031308) - 0.040449936) < 1e-12);
  assert.ok(Math.abs(terraStaticRendererLinearToSrgbCpu(0.18) - 0.46135612950044164) < 1e-12);
  assert.ok(Math.abs(terraStaticRendererLinearToSrgbCpu(1) - 1) < 1e-15);
  assert.ok(Math.abs(terraStaticRendererLinearToSrgbCpu(1.5) - 1) < 1e-15);
  assert.throws(() => terraStaticRendererLinearToSrgbCpu(Number.NaN), /finite/);
});

test('double-sided materials choose no-cull pipelines with winding and safe GI/LOD fallback', async (t) => {
  const fixture = await makeSceneFixtures();
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm',
    directLighting: 'bounded', patchGi: { radius: 1 },
  });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
  await renderer.setScene(fixture.doubleSided, 2);
  assert.equal(renderer.patchGiStatus.state, 'ready', 'unselected double-sided material does not disable GI');
  await renderer.setScene(fixture.doubleSided, 0);
  assert.equal(renderer.patchGiStatus.state, 'unsupported');
  assert.match(renderer.patchGiStatus.reason ?? '', /double-sided/);
  renderer.render(frame);
  assert.deepEqual(mock.drawCalls.map(draw => draw.pipeline!.descriptor.primitive!.cullMode), ['back', 'back', 'none']);
  assert.deepEqual(mock.drawCalls.map(draw => f32At(materialBuffer(draw.material), 10)), [0, 0, 1]);
  mock.drawCalls.length = 0;
  renderer.render(frame, { directLights: [] });
  assert.deepEqual(mock.drawCalls.map(draw => draw.pipeline!.descriptor.primitive!.cullMode), ['back', 'back', 'none']);
  assert.match(mock.drawCalls[2]!.pipeline!.descriptor.label!, /bounded double-sided/);
  mock.drawCalls.length = 0;
  await renderer.setScene(fixture.doubleSided, 1);
  renderer.render(frame);
  assert.equal(mock.drawCalls[0]!.pipeline!.descriptor.primitive!.cullMode, 'none');
  assert.equal(mock.drawCalls[0]!.pipeline!.descriptor.primitive!.frontFace, 'cw');
  mock.drawCalls.length = 0;
  renderer.render(frame, { directLights: [] });
  assert.equal(mock.drawCalls[0]!.pipeline!.descriptor.primitive!.frontFace, 'cw');
  assert.equal(mock.drawCalls[0]!.pipeline!.descriptor.primitive!.cullMode, 'none');

  const lodMock = makeMockGpu();
  const lod = await createTerraStaticGlbRenderer(lodMock.canvas, {
    device: lodMock.device, context: lodMock.context, format: 'rgba8unorm',
    gpuLod: true, gpuLodSelectedDepth: true,
  });
  t.after(async () => { lodMock.resolveLost(); await lod.dispose(); });
  await lod.setScene(fixture.doubleSided, 1);
  const focal = 1 / Math.tan(0.5);
  const projection = new Float32Array([focal, 0, 0, 0, 0, focal, 0, 0, 0, 0, -1.001001, -1, 0, 0, -0.1001001, 0]);
  const result = await lod.renderWithGpuLod({
    viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0, 0, 5],
    timestampSeconds: 0, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2,
  });
  assert.equal(result.mode, 'direct-fallback');
  assert.match(result.reason ?? '', /scene has no reduced LODs/);
  assert.equal(lodMock.indirectCalls.length, 0);
  assert.equal(lodMock.drawCalls.length, 1, 'irreducible source geometry renders once through fallback');
  assert.equal(lodMock.drawCalls[0]!.pipeline!.descriptor.primitive!.frontFace, 'cw');
  assert.equal(lodMock.drawCalls[0]!.pipeline!.descriptor.primitive!.cullMode, 'none');
});

test('BLEND scene retains direct drawing while GI and GPU LOD fail closed', async (t) => {
  const fixture = await makeSceneFixtures();
  const giMock = makeMockGpu();
  const gi = await createTerraStaticGlbRenderer(giMock.canvas, {
    device: giMock.device, context: giMock.context, format: 'rgba8unorm', patchGi: { radius: 1 },
  });
  t.after(async () => { giMock.resolveLost(); await gi.dispose(); });
  await gi.setScene(fixture.blended, 1);
  assert.equal(gi.patchGiStatus.state, 'unsupported');
  assert.match(gi.patchGiStatus.reason ?? '', /BLEND/);
  gi.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] });
  assert.equal(giMock.drawCalls.length, 1);

  const lodMock = makeMockGpu();
  const lod = await createTerraStaticGlbRenderer(lodMock.canvas, {
    device: lodMock.device, context: lodMock.context, format: 'rgba8unorm', gpuLod: true,
  });
  t.after(async () => { lodMock.resolveLost(); await lod.dispose(); });
  await lod.setScene(fixture.blended, 1);
  const focal = 1 / Math.tan(0.5);
  const result = await lod.renderWithGpuLod({
    viewFromWorld: identity,
    projectionFromView: new Float32Array([focal, 0, 0, 0, 0, focal, 0, 0, 0, 0, -1.001001, -1, 0, 0, -0.1001001, 0]),
    cameraPosition: [0, 0, 5], timestampSeconds: 0, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2,
  });
  assert.equal(result.mode, 'direct-fallback');
  assert.match(result.reason ?? '', /BLEND/);
  assert.equal(lodMock.drawCalls.length, 1);
  assert.equal(lodMock.indirectCalls.length, 0);
});

test('public alpha picking opts in for static MASK and fails closed for unsupported states', async (t) => {
  const fixture = await makeSceneFixtures();
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm', alphaPicking: true,
  });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  const input = { cursor: [50, 50], viewport: { x: 0, y: 0, width: 100, height: 100 }, inverseViewProjection: identity };
  await renderer.setScene(fixture.masked, 1);
  const selected = await renderer.pickAlphaAtCursor(input);
  assert.notEqual(selected.state, 'unsupported', selected.state === 'unsupported' ? selected.reason : '');
  const invalid = await renderer.pickAlphaAtCursor({ ...input, cursor: [1] });
  assert.equal(invalid.state, 'unsupported');
  await renderer.setScene(fixture.blended, 1);
  const blend = await renderer.pickAlphaAtCursor(input);
  assert.equal(blend.state, 'unsupported');
  if (blend.state === 'unsupported') assert.match(blend.reason, /OPAQUE\/MASK/);
  await renderer.setScene(undefined);
  assert.equal((await renderer.pickAlphaAtCursor(input)).state, 'unsupported');
});

test('public alpha picking rejects a late image decode after scene replacement', async (t) => {
  const previousBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  const previousDocument = Object.getOwnPropertyDescriptor(globalThis, 'document');
  let release!: (image: ImageBitmap) => void;
  let started!: () => void;
  const decoding = new Promise<void>(resolve => { started = resolve; });
  let calls = 0, closes = 0;
  const bitmap = () => ({ width: 4, height: 4, close() { closes++; } }) as ImageBitmap;
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => {
    calls++;
    if (calls === 1) return bitmap();
    started();
    return new Promise<ImageBitmap>(resolve => { release = resolve; });
  } });
  Object.defineProperty(globalThis, 'document', { configurable: true, value: { createElement: () => ({
    width: 0, height: 0, getContext: () => ({ drawImage() {},
      getImageData: (_x: number, _y: number, width: number, height: number) =>
        ({ data: new Uint8ClampedArray(width * height * 4).fill(255) }) }),
  }) } });
  t.after(() => {
    if (previousBitmap) Object.defineProperty(globalThis, 'createImageBitmap', previousBitmap);
    else Reflect.deleteProperty(globalThis, 'createImageBitmap');
    if (previousDocument) Object.defineProperty(globalThis, 'document', previousDocument);
    else Reflect.deleteProperty(globalThis, 'document');
  });
  const fixture = await makeSceneFixtures();
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm', alphaPicking: true, textureTransform: 'base-mr-uv0',
  });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(buildViewerAlphaPickingFixtureGlb());
  const input = { cursor: [50, 50], viewport: { x: 0, y: 0, width: 100, height: 100 }, inverseViewProjection: identity };
  const pending = renderer.pickAlphaAtCursor(input);
  await decoding;
  assert.equal((await renderer.pickAlphaAtCursor(input)).state, 'unsupported', 'only one CPU decode may be in flight');
  try {
    await renderer.setScene(fixture.bothScenes, 0);
  } finally {
    release(bitmap());
  }
  const result = await pending;
  assert.equal(result.state, 'unsupported');
  if (result.state === 'unsupported') assert.match(result.reason, /changed|retired/);
  assert.equal(renderer.activeDrawCount, 3);
  assert.ok(closes >= 2, 'both render upload and stale CPU bitmap are closed');
});

test('MASK draw packs cutoff and alpha while GI and GPU LOD fail closed', async (t) => {
  const fixture = await makeSceneFixtures();
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm', patchGi: { radius: 1 },
  });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
  await renderer.setScene(fixture.masked, 2);
  assert.equal(renderer.patchGiStatus.state, 'ready', 'unselected MASK does not disable GI for an OPAQUE scene');
  await renderer.setScene(fixture.masked, 0);
  assert.equal(renderer.patchGiStatus.state, 'unsupported');
  assert.match(renderer.patchGiStatus.reason ?? '', /MASK/);
  renderer.render(frame);
  assert.equal(mock.drawCalls.length, 3);
  assert.deepEqual(mock.drawCalls.map(draw => f32At(materialBuffer(draw.material), 12)), [0, 0, 1],
    'mixed selected scene keeps OPAQUE and MASK material rows separate');
  mock.drawCalls.length = 0;
  await renderer.setScene(fixture.masked, 1);
  renderer.render(frame);
  assert.equal(mock.drawCalls.length, 1);
  const row = materialBuffer(mock.drawCalls[0]!.material);
  assert.equal(f32At(row, 3), Math.fround(0.4));
  assert.equal(f32At(row, 12), 1);
  assert.equal(f32At(row, 13), Math.fround(0.35));
  await assert.rejects(renderer.renderWithPatchGi(frame), /MASK/);
  renderer.render(frame);
  assert.equal(renderer.status, 'ready');

  const lodMock = makeMockGpu();
  const lod = await createTerraStaticGlbRenderer(lodMock.canvas, {
    device: lodMock.device, context: lodMock.context, format: 'rgba8unorm',
    gpuLod: true, gpuLodSelectedDepth: true,
  });
  t.after(async () => { lodMock.resolveLost(); await lod.dispose(); });
  await lod.setScene(fixture.masked, 1);
  const focal = 1 / Math.tan(0.5);
  const projection = new Float32Array([focal, 0, 0, 0, 0, focal, 0, 0, 0, 0, -1.001001, -1, 0, 0, -0.1001001, 0]);
  const result = await lod.renderWithGpuLod({
    viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0, 0, 5],
    timestampSeconds: 0, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2,
  });
  assert.equal(result.mode, 'direct-fallback');
  assert.match(result.reason ?? '', /MASK/);
  assert.equal(lodMock.drawCalls.length, 1);
  assert.equal(f32At(materialBuffer(lodMock.drawCalls[0]!.material), 12), 1);
});

test('public compact GPU LOD binds original model order, winding and materials and retires on scene replacement', async (t) => {
  const previousWorker = Object.getOwnPropertyDescriptor(globalThis, 'Worker');
  let workers = 0;
  class FakeWorker {
    constructor() { workers++; }
    onmessage: ((event: { data: unknown }) => void) | null = null;
    onerror = null; onmessageerror = null;
    postMessage(message: any) {
      const source = { positions: new Float32Array(message.positions), indices: new Uint32Array(message.indices),
        attributes: Object.fromEntries(Object.entries(message.attributes as Record<string, ArrayBuffer>)
          .map(([name, bytes]) => [name, new Float32Array(bytes)])) };
      const prepared = prepareAttributeAwareLods(source, { targetTriangleCounts: message.targetTriangleCounts });
      const repacked = repackAttributeAwareLodSetForViewer(prepared);
      queueMicrotask(() => this.onmessage?.({ data: structuredClone({ type: 'result', id: message.id, prepared, repacked }) }));
    }
    terminate() {}
  }
  Object.defineProperty(globalThis, 'Worker', { configurable: true, value: FakeWorker });
  t.after(() => { if (previousWorker) Object.defineProperty(globalThis, 'Worker', previousWorker); else Reflect.deleteProperty(globalThis, 'Worker'); });
  const original = parseGLB(buildMixedSmallPrimitiveGlb());
  assert.ok(original.bin);
  const doc = structuredClone(original.json) as Record<string, any>;
  doc.nodes[0].translation = [-2, 0, -18];
  doc.nodes[1].translation = [3, 0, -60];
  doc.nodes[1].scale = [-1, 1, 1];
  const mock = makeMockGpu();
  const timingDevice = mock.device as any;
  timingDevice.features.add('timestamp-query');
  timingDevice.createQuerySet = () => ({ destroy() {} });
  let selectorTimestamps = 0, colorTimestamps = 0;
  const originalCreateBuffer = timingDevice.createBuffer.bind(timingDevice);
  timingDevice.createBuffer = (descriptor: GPUBufferDescriptor) => {
    const buffer = originalCreateBuffer(descriptor);
    if (descriptor.label === 'Terra timestamp readback') {
      buffer.mapState = 'unmapped';
      buffer.mapAsync = async () => { buffer.mapState = 'mapped'; };
      buffer.unmap = () => { buffer.mapState = 'unmapped'; };
    }
    return buffer;
  };
  const originalEncoder = timingDevice.createCommandEncoder.bind(timingDevice);
  timingDevice.createCommandEncoder = () => {
    const encoder = originalEncoder();
    const compute = encoder.beginComputePass, render = encoder.beginRenderPass;
    encoder.beginComputePass = (descriptor?: GPUComputePassDescriptor) => {
      if (descriptor?.timestampWrites) selectorTimestamps++;
      return compute(descriptor);
    };
    encoder.beginRenderPass = (descriptor: GPURenderPassDescriptor) => {
      if (descriptor.timestampWrites) colorTimestamps++;
      return render(descriptor);
    };
    encoder.resolveQuerySet = (_query: unknown, _first: number, count: number, buffer: MockBuffer) => {
      const values = new DataView(buffer.data.buffer);
      for (let i = 0; i < count; i++) values.setBigUint64(i * 8, BigInt(100 + i * 10), true);
    };
    return encoder;
  };
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm', gpuLod: true, gpuLodCompaction: true,
    gpuTiming: { sampleEvery: 1, coverage: 'lod-passes' },
  });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(rebuildGlb(doc, original.bin));
  const focal = 1 / Math.tan(0.5);
  const projection = new Float32Array([focal, 0, 0, 0, 0, focal, 0, 0, 0, 0, -1.001001, -1, 0, 0, -0.1001001, 0]);
  const result = await renderer.renderWithGpuLod({ viewFromWorld: identity, projectionFromView: projection,
    cameraPosition: [0, 0, 0], timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2 });
  assert.equal(result.mode, 'gpu-indirect', result.reason ?? '');
  assert.equal(result.occluderDepthMode, 'disabled');
  assert.equal(result.compacted, true);
  await new Promise(resolve => setTimeout(resolve, 0));
  const timing = renderer.gpuTimingStatus.sample;
  assert.equal(timing?.coverage, 'lod-passes');
  assert.equal(timing?.frameId, renderer.lastFrameDiagnostics?.frameId);
  assert.equal(timing?.mode, 'gpu-indirect');
  if (timing?.coverage === 'lod-passes') {
    assert.equal(timing.selectorPassCount, 2); assert.equal(timing.selectorDuration, 20);
    assert.equal(timing.depthDuration, 10); assert.equal(timing.pyramidDuration, 10);
    assert.equal(timing.occlusionDuration, 10); assert.equal(timing.indirectDuration, 10);
    assert.equal(timing.composerDuration, 20); assert.equal(timing.compactionDuration, 20);
  }
  assert.equal(selectorTimestamps, 9); assert.equal(colorTimestamps, 2);
  const draws = mock.indirectCalls.filter(call => call.pass === '');
  assert.ok(draws.length >= 4);
  assert.equal(renderer.lastFrameDiagnostics?.colorDrawCalls, draws.length);
  assert.deepEqual(new Set(draws.map(draw => (draw as typeof draw & { pipeline: MockPipeline }).pipeline.descriptor.primitive!.frontFace)),
    new Set(['ccw', 'cw']));
  const materialGroups = new Set(draws.map(draw => draw.material));
  assert.equal(materialGroups.size, 2, 'both material groups use distinct bindings');
  const modelBindings = draws.map(draw => draw.model!);
  const modelBuffers = [...new Set(modelBindings.map(binding => (binding.entries[0]!.resource as GPUBufferBinding).buffer as MockBuffer))];
  assert.equal(modelBuffers.length, 2);
  for (const buffer of modelBuffers) {
    assert.equal(buffer.size, 2 * 144);
    assert.equal(new DataView(buffer.data.buffer).getFloat32(12 * 4, true), -2);
    assert.equal(new DataView(buffer.data.buffer).getFloat32(144 + 12 * 4, true), 3);
    assert.equal(new DataView(buffer.data.buffer).getFloat32(144, true), -1);
  }
  for (const binding of modelBindings) {
    const map = binding.entries[1]!.resource as GPUBufferBinding;
    assert.equal((map.offset ?? 0) % 256, 0);
    assert.equal(map.size, 8);
    assert.match((map.buffer as MockBuffer).label, /LOD compact instance maps/);
  }
  const compactorArgs = mock.buffers.filter(buffer => buffer.label === 'LOD compact indirect args');
  assert.equal(compactorArgs.length, 2);
  for (const args of compactorArgs) {
    const data = new DataView(args.data.buffer);
    for (let offset = 0; offset < data.byteLength; offset += 20) {
      assert.ok(data.getUint32(offset, true) > 0);
      assert.equal(data.getUint32(offset + 4, true), 0, 'mock compute does not fabricate GPU visibility');
      assert.equal(data.getUint32(offset + 16, true), 0, 'firstInstance is zero');
    }
  }
  await renderer.setScene(undefined);
  assert.ok(compactorArgs.every(buffer => buffer.destroyCount === 1));
  assert.ok(modelBuffers.every(buffer => buffer.destroyCount === 1));
  await renderer.dispose();
  const legacy = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', gpuLod: true, gpuTiming: { sampleEvery: 1, coverage: 'lod-passes' } });
  t.after(async () => legacy.dispose());
  await legacy.setScene(rebuildGlb(doc, original.bin));
  const legacyFrame = await legacy.renderWithGpuLod({ viewFromWorld: identity, projectionFromView: projection,
    cameraPosition: [0, 0, 0], timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2 });
  assert.equal(legacyFrame.mode, 'gpu-indirect');
  await new Promise(resolve => setTimeout(resolve, 0));
  const legacyTiming = legacy.gpuTimingStatus.sample;
  assert.equal(legacyTiming?.coverage, 'lod-passes');
  if (legacyTiming?.coverage === 'lod-passes') {
    assert.equal(legacyTiming.compactionDuration, null); assert.equal(legacyTiming.composerDuration, 20);
  }
  const tiny = makeMockGpu();
  const budgetRenderer = await createTerraStaticGlbRenderer(tiny.canvas, { device: tiny.device, context: tiny.context,
    format: 'rgba8unorm', gpuLod: true, gpuLodCompaction: true, maxGpuLodBytes: 1 });
  t.after(async () => { tiny.resolveLost(); await budgetRenderer.dispose(); });
  await budgetRenderer.setScene(rebuildGlb(doc, original.bin));
  const fallback = await budgetRenderer.renderWithGpuLod({ viewFromWorld: identity, projectionFromView: projection,
    cameraPosition: [0, 0, 0], timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2 });
  assert.equal(fallback.mode, 'direct-fallback');
  assert.equal(fallback.compacted, undefined);
  assert.ok(tiny.buffers.every(buffer => buffer.label !== 'LOD compact indirect args'));
  const cpuMock = makeMockGpu();
  const cpuLimited = await createTerraStaticGlbRenderer(cpuMock.canvas, { device: cpuMock.device, context: cpuMock.context,
    format: 'rgba8unorm', gpuLod: true, gpuLodCompaction: true, maxGpuLodCpuSnapshotBytes: 1 });
  t.after(async () => { cpuMock.resolveLost(); await cpuLimited.dispose(); });
  await cpuLimited.setScene(rebuildGlb(doc, original.bin));
  const workerCount = workers;
  const cpuFallback = await cpuLimited.renderWithGpuLod({ viewFromWorld: identity, projectionFromView: projection,
    cameraPosition: [0, 0, 0], timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2 });
  assert.equal(cpuFallback.mode, 'direct-fallback');
  assert.match(cpuFallback.reason ?? '', /snapshot.*CPU|CPU.*snapshot/i);
  assert.equal(workers, workerCount, 'snapshot budget is checked before worker setup');
  assert.ok(cpuMock.buffers.every(buffer => buffer.label !== 'LOD compact indirect args'));
  await assert.rejects(createTerraStaticGlbRenderer(cpuMock.canvas, { device: cpuMock.device, context: cpuMock.context,
    format: 'rgba8unorm', gpuLod: true, maxGpuLodCpuSnapshotBytes: 1 }), /requires gpuLodCompaction/);
});

test('public GPU LOD records mixed material instances with shared source geometry and source-only fallback', async (t) => {
  const previousWorker = Object.getOwnPropertyDescriptor(globalThis, 'Worker');
  const preparedVertices: Float32Array[] = [];
  let preparedTriangleCounts: number[] = [];
  class FakeWorker {
    onmessage: ((event: { data: unknown }) => void) | null = null;
    onerror: ((event: { message?: string }) => void) | null = null;
    onmessageerror: (() => void) | null = null;
    postMessage(message: unknown) {
      const request = message as {
        id: number; positions: ArrayBuffer; indices: ArrayBuffer; attributes: Record<string, ArrayBuffer>;
        targetTriangleCounts: number[];
      };
      const source = {
        positions: new Float32Array(request.positions), indices: new Uint32Array(request.indices),
        attributes: Object.fromEntries(Object.entries(request.attributes).map(([name, bytes]) => [name, new Float32Array(bytes)])),
      };
      const prepared = prepareAttributeAwareLods(source, { targetTriangleCounts: request.targetTriangleCounts });
      const repacked = repackAttributeAwareLodSetForViewer(prepared);
      preparedTriangleCounts = prepared.levels.map(level => level.triangleCount);
      preparedVertices.push(...repacked.map(level => level.vertices.slice()));
      const data = structuredClone({ type: 'result', id: request.id, prepared, repacked });
      queueMicrotask(() => this.onmessage?.({ data }));
    }
    terminate() {}
  }
  Object.defineProperty(globalThis, 'Worker', { configurable: true, value: FakeWorker });
  t.after(() => {
    if (previousWorker) Object.defineProperty(globalThis, 'Worker', previousWorker);
    else Reflect.deleteProperty(globalThis, 'Worker');
  });
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm', gpuLod: true, gpuLodSelectedDepth: true,
  });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  const mixedBytes = buildMixedSmallPrimitiveGlb();
  await renderer.setScene(mixedBytes);
  assert.equal(renderer.activeDrawCount, 4);
  assert.equal(renderer.lastFrameDiagnostics, null);
  const parsedMixed = parseStaticSceneGLB(mixedBytes);
  const sourceTriangles = 2 * parsedMixed.primitives.reduce((sum, primitive) => sum + primitive.indices.length / 3, 0);
  renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 0] });
  assert.equal(renderer.lastFrameDiagnostics?.mode, 'direct');
  assert.equal(renderer.lastFrameDiagnostics?.colorDrawCalls, 4);
  assert.equal(renderer.lastFrameDiagnostics?.sourceTriangleInstances, sourceTriangles);
  assert.equal(renderer.lastFrameDiagnostics?.submittedTriangleInstances, sourceTriangles);
  const directSnapshot = renderer.lastFrameDiagnostics!;
  assert.throws(() => renderer.render({ viewProjectionMatrix: identity, cameraPosition: [NaN, 0, 0] }), /finite/);
  assert.deepEqual(renderer.lastFrameDiagnostics, directSnapshot, 'invalid render preserves the last submitted frame');
  mock.drawCalls.length = 0;
  const focal = 1 / Math.tan(0.5);
  const projection = new Float32Array([focal, 0, 0, 0, 0, focal, 0, 0, 0, 0, -1.001001, -1, 0, 0, -0.1001001, 0]);
  const result = await renderer.renderWithGpuLod({
    viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0, 0, 0],
    timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2,
  });
  assert.equal(result.mode, 'gpu-indirect', result.reason ?? '');
  assert.equal(result.occluderDepthMode, 'disabled');
  const colors = mock.indirectCalls.filter(call => call.pass === '');
  const depths = mock.indirectCalls.filter(call => call.pass === 'Terra Hi-Z fresh static depth prepass');
  assert.ok(colors.length > 4);
  assert.equal(renderer.lastFrameDiagnostics?.mode, 'gpu-indirect');
  assert.ok(renderer.lastFrameDiagnostics!.frameId > directSnapshot.frameId);
  assert.equal(renderer.lastFrameDiagnostics?.colorDrawCalls, colors.length);
  assert.equal(renderer.lastFrameDiagnostics?.sourceTriangleInstances, sourceTriangles);
  assert.equal(renderer.lastFrameDiagnostics?.submittedTriangleInstances, null);
  assert.equal(renderer.lastFrameDiagnostics?.gpuLodSample, null);
  assert.equal(depths.length, 0, 'occluder depth draws are disabled while bounds lack a GPU rounding proof');
  assert.match(renderer.gpuLodStatus.reason ?? '', /occlusion is disabled/);
  const perMaterial = new Map<MockBindGroup, typeof colors>();
  for (const call of colors) {
    assert.ok(call.material);
    const draws = perMaterial.get(call.material) ?? [];
    draws.push(call);
    perMaterial.set(call.material, draws);
  }
  assert.equal(perMaterial.size, 2);
  const materialGroups = [...perMaterial.values()];
  const oneLevel = materialGroups.find(calls => calls[0]!.commands.size === 40)!;
  const reduced = materialGroups.find(calls => calls[0]!.commands.size > 40)!;
  assert.ok(oneLevel && reduced);
  assert.ok(Math.abs(f32At(materialBuffer(reduced[0]!.material), 1) - 0.3) < 1e-6);
  assert.ok(Math.abs(f32At(materialBuffer(oneLevel[0]!.material), 1) - 0.5) < 1e-6);
  for (const group of [oneLevel, reduced]) {
    const instanceStride = group[0]!.commands.size / 2;
    const first = group.find(call => call.offset === 0)!;
    const second = group.find(call => call.offset === instanceStride)!;
    assert.ok(first && second);
    assert.equal(first.vertex, second.vertex, 'both instances share the same source vertex buffer');
    assert.notEqual(first.model, second.model);
    assert.deepEqual([f32At(modelBuffer(first.model), 14), f32At(modelBuffer(second.model), 14)], [-18, -60]);
    assert.equal(first.commands, second.commands);
  }
  assert.notEqual(oneLevel[0]!.vertex, reduced[0]!.vertex, 'different primitives keep distinct geometry');
  assert.equal(oneLevel.length, 2, 'one-triangle primitive keeps source-only level for each instance');

  const initialInstances = renderer.getInstances();
  assert.equal(initialInstances.length, 2);
  const importedFirst = initialInstances[0]!.worldMatrix.slice();
  initialInstances[0]!.worldMatrix[12] = 999;
  assert.notEqual(renderer.getInstances()[0]!.worldMatrix[12], 999, 'instance snapshots cannot mutate the scene');
  const changed = importedFirst.slice();
  changed[0] = -2;
  changed[12] = 7;
  const oldLodCommands = colors[0]!.commands;
  const update = renderer.setInstanceWorldTransform(0, changed);
  changed[12] = 999;
  await update;
  assert.equal(oldLodCommands.destroyCount, 1, 'old LOD commands retire before transform commits');
  assert.equal(renderer.getInstances()[0]!.worldMatrix[12], 7, 'input matrix is snapshotted at invocation');
  assert.equal(renderer.getInstances()[1]!.worldMatrix[14], -60, 'other mesh instance is unchanged');
  assert.equal(renderer.gpuLodStatus.state, 'idle');
  mock.drawCalls.length = 0;
  mock.indirectCalls.length = 0;
  const transformedFrame = await renderer.renderWithGpuLod({
    viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0, 0, 0],
    timestampSeconds: 1.1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2,
  });
  assert.equal(transformedFrame.mode, 'gpu-indirect', transformedFrame.reason ?? '');
  assert.equal(transformedFrame.occluderDepthMode, 'disabled');
  const movedColors = mock.indirectCalls.filter(call => call.pass === '');
  const movedDepths = mock.indirectCalls.filter(call => call.pass === 'Terra Hi-Z fresh static depth prepass');
  assert.equal(movedColors.length, colors.length);
  assert.equal(movedDepths.length, 0);
  for (let index = 0; index < movedColors.length; index += 1) {
    const color = movedColors[index]!;
    const firstInstance = color.offset < color.commands.size / 2;
    assert.equal(f32At(modelBuffer(color.model), 12), firstInstance ? 7 : 0);
    assert.equal(f32At(modelBuffer(color.model), 0), firstInstance ? -2 : 1);
    assert.equal(color.pipeline!.descriptor.primitive!.frontFace, firstInstance ? 'cw' : 'ccw');
  }
  assert.notEqual(movedColors[0]!.commands, oldLodCommands, 'override builds a fresh LOD owner');

  const singular = identity.slice(); singular[0] = 0;
  const nonAffine = identity.slice(); nonAffine[3] = 1;
  const nonFinite = identity.slice(); nonFinite[12] = Number.NaN;
  await assert.rejects(renderer.setInstanceWorldTransform(0, singular), /invertible/);
  await assert.rejects(renderer.setInstanceWorldTransform(0, nonAffine), /affine/);
  await assert.rejects(renderer.setInstanceWorldTransform(0, nonFinite), /finite/);
  await assert.rejects(renderer.setInstanceWorldTransform(9, identity), /active selected scene/);
  assert.equal(renderer.getInstances()[0]!.worldMatrix[12], 7, 'rejected updates preserve the committed transform');
  const movedCommands = movedColors[0]!.commands;
  await renderer.setInstanceWorldTransform(0);
  assert.equal(movedCommands.destroyCount, 1, 'override LOD owner retires before reset');
  assert.deepEqual(renderer.getInstances()[0]!.worldMatrix, importedFirst);
  mock.indirectCalls.length = 0;
  const restored = await renderer.renderWithGpuLod({
    viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0, 0, 0],
    timestampSeconds: 1.2, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2,
  });
  assert.equal(restored.mode, 'gpu-indirect', restored.reason ?? '');
  assert.equal(restored.occluderDepthMode, 'disabled');
  const restoredColor = mock.indirectCalls.filter(call => call.pass === '');
  const restoredSource = restoredColor.find(call =>
    call.material === reduced[0]!.material && call.offset === 0);
  assert.equal(restoredSource?.vertex, reduced[0]!.vertex, 'source geometry survives LOD retirement/rebuild');

  const changedAgain = importedFirst.slice(); changedAgain[12] = 11;
  const queuedUpdate = renderer.setInstanceWorldTransform(0, changedAgain);
  const queuedReplacement = renderer.setScene(buildMixedSmallPrimitiveGlb());
  await Promise.all([queuedUpdate, queuedReplacement]);
  assert.deepEqual(renderer.getInstances()[0]!.worldMatrix, importedFirst, 'scene replacement discards old overrides');
  assert.equal(renderer.gpuLodStatus.state, 'idle');
  assert.equal(renderer.lastFrameDiagnostics, null, 'scene replacement invalidates the previous frame sample');
  assert.equal(reduced[0]!.vertex!.destroyCount, 1, 'old source geometry retires on scene replacement');
  mock.indirectCalls.length = 0;
  const replaced = await renderer.renderWithGpuLod({
    viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0, 0, 0],
    timestampSeconds: 1.3, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2,
  });
  assert.equal(replaced.mode, 'gpu-indirect', replaced.reason ?? '');
  const newSource = mock.indirectCalls.find(call => call.pass === '' && call.offset === 0)!.vertex!;
  assert.notEqual(newSource, reduced[0]!.vertex);
  await renderer.setScene(undefined);
  assert.equal(renderer.getInstances().length, 0);
  assert.equal(renderer.lastFrameDiagnostics, null, 'scene unload clears diagnostics');
  assert.equal(newSource.destroyCount, 1, 'unloading the scene releases the rebuilt source geometry');
  await renderer.dispose();
  assert.equal(renderer.status, 'disposed');
  assert.equal(renderer.lastFrameDiagnostics, null);

  mock.indirectCalls.length = 0;
  mock.drawCalls.length = 0;
  const noSelected = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm', gpuLod: true,
  });
  t.after(async () => noSelected.dispose());
  await noSelected.setScene(buildMixedSmallPrimitiveGlb());
  const sourceOnlyFrame = await noSelected.renderWithGpuLod({
    viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0, 0, 0],
    timestampSeconds: 2, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2,
  });
  assert.equal(sourceOnlyFrame.mode, 'gpu-indirect', sourceOnlyFrame.reason ?? '');
  assert.equal(sourceOnlyFrame.occluderDepthMode, 'disabled');
  assert.equal(mock.indirectCalls.filter(call => call.pass === 'Terra Hi-Z fresh static depth prepass').length, 0);
  assert.equal(mock.drawCalls.length, 0, 'source-only occluder draws are also disabled');

  // This mock supplies explicit indirect bytes; no GPU execution is claimed.
  const diagnosticMock = makeMockGpu();
  const oldMapMode = Object.getOwnPropertyDescriptor(globalThis, 'GPUMapMode');
  Object.defineProperty(globalThis, 'GPUMapMode', { configurable: true, value: { READ: 1 } });
  t.after(() => {
    if (oldMapMode) Object.defineProperty(globalThis, 'GPUMapMode', oldMapMode);
    else Reflect.deleteProperty(globalThis, 'GPUMapMode');
  });
  let releaseMap!: () => void;
  let notifyMap!: () => void;
  let mapGate: Promise<void>;
  let mapped: Promise<void>;
  const resetMapGate = () => {
    mapGate = new Promise<void>(resolve => { releaseMap = resolve; });
    mapped = new Promise<void>(resolve => { notifyMap = resolve; });
  };
  resetMapGate();
  const diagnosticDevice = diagnosticMock.device as any;
  const originalCreateBuffer = diagnosticDevice.createBuffer.bind(diagnosticDevice);
  diagnosticDevice.createBuffer = (descriptor: GPUBufferDescriptor) => {
    const buffer = originalCreateBuffer(descriptor);
    buffer.mapAsync = async () => { notifyMap(); await mapGate; };
    buffer.getMappedRange = () => buffer.data.buffer.slice(0);
    buffer.unmap = () => {};
    return buffer;
  };
  const originalCreateEncoder = diagnosticDevice.createCommandEncoder.bind(diagnosticDevice);
  diagnosticDevice.createCommandEncoder = (descriptor?: GPUCommandEncoderDescriptor) => {
    const encoder = originalCreateEncoder(descriptor);
    encoder.copyBufferToBuffer = (_source: GPUBuffer, _offset: number, destination: MockBuffer) => {
      const view = new DataView(destination.data.buffer);
      assert.ok(preparedTriangleCounts.length >= 2);
      assert.equal(destination.size, 2 * preparedTriangleCounts.length * 20);
      for (let instance = 0; instance < 2; instance += 1) {
        for (let level = 0; level < preparedTriangleCounts.length; level += 1) {
          const offset = (instance * preparedTriangleCounts.length + level) * 20;
          view.setUint32(offset, preparedTriangleCounts[level]! * 3, true);
          view.setUint32(offset + 4, level === (instance === 0 ? 1 : 0) ? 1 : 0, true);
        }
      }
    };
    return encoder;
  };
  const diagnosticRenderer = await createTerraStaticGlbRenderer(diagnosticMock.canvas, {
    device: diagnosticMock.device, context: diagnosticMock.context, format: 'rgba8unorm', gpuLod: true,
  });
  t.after(async () => { releaseMap(); diagnosticMock.resolveLost(); await diagnosticRenderer.dispose(); });
  await diagnosticRenderer.setScene(buildSharedAttributeAwareLodGlb());
  const diagnosticFrame = {
    viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0, 0, 0] as const,
    timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2,
  };
  for (let index = 0; index < 30; index += 1) {
    const frame = await diagnosticRenderer.renderWithGpuLod(diagnosticFrame);
    assert.equal(frame.mode, 'gpu-indirect', frame.reason ?? '');
    await new Promise<void>(resolve => setImmediate(resolve));
  }
  await mapped;
  releaseMap();
  await new Promise<void>(resolve => setImmediate(resolve));
  const sampled = diagnosticRenderer.gpuLodDiagnostics;
  assert.equal(sampled?.state, 'available');
  assert.equal(sampled?.submittedTriangleInstances, preparedTriangleCounts[0]! + preparedTriangleCounts[1]!);
  assert.equal(sampled?.visibleInstanceCount, 2);
  assert.equal(sampled?.frameId, 30);
  assert.deepEqual(diagnosticRenderer.lastFrameDiagnostics?.gpuLodSample, sampled);
  assert.throws(() => diagnosticRenderer.render({ viewProjectionMatrix: identity, cameraPosition: [NaN, 0, 0] }), /finite/);
  assert.deepEqual(diagnosticRenderer.gpuLodDiagnostics, sampled, 'invalid draw preserves the available sample');
  diagnosticRenderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 0] });
  assert.equal(diagnosticRenderer.gpuLodDiagnostics, null, 'successful direct draw clears the prior sample');
  resetMapGate();
  for (let index = 0; index < 30; index += 1) {
    await diagnosticRenderer.renderWithGpuLod(diagnosticFrame);
    await new Promise<void>(resolve => setImmediate(resolve));
  }
  await mapped;
  const offAxis = projection.slice();
  offAxis[8] = 0.1;
  const rejectedProjection = await diagnosticRenderer.renderWithGpuLod({ ...diagnosticFrame, projectionFromView: offAxis });
  assert.equal(rejectedProjection.mode, 'direct-fallback');
  releaseMap();
  await new Promise<void>(resolve => setImmediate(resolve));
  assert.equal(diagnosticRenderer.gpuLodDiagnostics, null, 'late indirect sample cannot replace a fallback frame');
  resetMapGate();
  for (let index = 0; index < 30; index += 1) {
    await diagnosticRenderer.renderWithGpuLod(diagnosticFrame);
    await new Promise<void>(resolve => setImmediate(resolve));
  }
  await mapped;
  const replacing = diagnosticRenderer.setScene(buildSharedAttributeAwareLodGlb());
  releaseMap();
  await replacing;
  assert.equal(diagnosticRenderer.gpuLodDiagnostics, null, 'old sample cannot survive scene replacement');
  assert.equal(diagnosticRenderer.lastFrameDiagnostics, null);

  const previousBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true,
    value: async () => ({ width: 1, height: 1, close() {} }) });
  t.after(() => {
    if (previousBitmap) Object.defineProperty(globalThis, 'createImageBitmap', previousBitmap);
    else Reflect.deleteProperty(globalThis, 'createImageBitmap');
  });
  preparedVertices.length = 0;
  const texturedMock = makeMockGpu();
  const textured = await createTerraStaticGlbRenderer(texturedMock.canvas, {
    device: texturedMock.device, context: texturedMock.context, format: 'rgba8unorm',
    gpuLod: true, gpuLodSelectedDepth: true, textureTransform: 'base-mr-uv0',
  });
  t.after(async () => { texturedMock.resolveLost(); await textured.dispose(); });
  await textured.setScene(buildTransformedMixedLodGlb());
  const texturedFrame = await textured.renderWithGpuLod({
    viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0, 0, 0],
    timestampSeconds: 2.5, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2,
  });
  assert.equal(texturedFrame.mode, 'gpu-indirect', texturedFrame.reason ?? '');
  assert.equal(texturedFrame.occluderDepthMode, 'disabled');
  const texturedColors = texturedMock.indirectCalls.filter(call => call.pass === '');
  const texturedDepths = texturedMock.indirectCalls.filter(call => call.pass === 'Terra Hi-Z fresh static depth prepass');
  assert.equal(texturedDepths.length, 0);
  const texturedMaterials = new Set(texturedColors.map(call => call.material));
  assert.equal(texturedMaterials.size, 2, 'each primitive retains its material');
  const transformed = texturedColors.find(call => Math.abs(f32At(materialBuffer(call.material), 1) - 0.3) < 1e-6)!;
  const transformedRows = [0, -3, 0.25, 0, 2, 0, 0.5, 0, -1, 0, -0.125, 0, 0, 0.5, 0.75, 0];
  for (let index = 0; index < transformedRows.length; index += 1) {
    assert.ok(Math.abs(f32At(materialBuffer(transformed.material), 16 + index) - transformedRows[index]!) < 1e-6);
  }
  let checkedReducedLevels = 0;
  for (let index = 0; index < texturedColors.length; index += 1) {
    const color = texturedColors[index]!;
    if (color.material !== transformed.material) continue;
    if (color.offset % (color.commands.size / 2) !== 0) checkedReducedLevels += 1;
    const gpuValues = new Float32Array(color.vertex!.data.buffer, color.vertex!.data.byteOffset, color.vertex!.data.byteLength / 4);
    assert.ok(preparedVertices.some(values => values.length === gpuValues.length &&
      values.every((value, component) => component % 16 !== 6 && component % 16 !== 7 || value === gpuValues[component])),
      'uploaded source or reduced level preserves its prepared TEXCOORD_0');
  }
  assert.ok(checkedReducedLevels > 0, 'fixture actually submitted reduced LOD levels');

  const budgetMock = makeMockGpu();
  const budgetRenderer = await createTerraStaticGlbRenderer(budgetMock.canvas, {
    device: budgetMock.device, context: budgetMock.context, format: 'rgba8unorm',
    gpuLod: true, maxGpuLodBytes: 1, textureTransform: 'base-mr-uv0',
  });
  t.after(async () => { budgetMock.resolveLost(); await budgetRenderer.dispose(); });
  await budgetRenderer.setScene(buildTransformedMixedLodGlb());
  const budgetFrame = await budgetRenderer.renderWithGpuLod({
    viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0, 0, 0],
    timestampSeconds: 2.6, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2,
  });
  assert.equal(budgetFrame.mode, 'direct-fallback');
  assert.equal(budgetMock.drawCalls.length, 4);
  assert.equal(budgetMock.indirectCalls.length, 0);
  assert.equal(budgetRenderer.lastFrameDiagnostics?.mode, 'direct-fallback');
  assert.equal(budgetRenderer.lastFrameDiagnostics?.colorDrawCalls, 4);
  assert.equal(budgetRenderer.lastFrameDiagnostics?.sourceTriangleInstances, sourceTriangles);
  assert.equal(budgetRenderer.lastFrameDiagnostics?.submittedTriangleInstances, sourceTriangles);
  assert.equal(budgetRenderer.lastFrameDiagnostics?.gpuLodSample, null);

  Object.defineProperty(globalThis, 'Worker', { configurable: true, value: undefined });
  const fallbackMock = makeMockGpu();
  const fallbackRenderer = await createTerraStaticGlbRenderer(fallbackMock.canvas, {
    device: fallbackMock.device, context: fallbackMock.context, format: 'rgba8unorm',
    gpuLod: true, gpuLodSelectedDepth: true,
  });
  t.after(async () => { fallbackMock.resolveLost(); await fallbackRenderer.dispose(); });
  await fallbackRenderer.setScene(buildMixedSmallPrimitiveGlb());
  const fallback = await fallbackRenderer.renderWithGpuLod({
    viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0, 0, 0],
    timestampSeconds: 3, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2,
  });
  assert.equal(fallback.mode, 'direct-fallback');
  assert.match(fallback.reason ?? '', /Worker is unavailable/);
  assert.equal(fallbackMock.drawCalls.length, 4, 'fallback preserves every source draw');
  assert.equal(fallbackMock.indirectCalls.length, 0);
});

test('public GPU LOD draw cap is opt-in, bounded, and fails closed on resource limits', async (t) => {
  const previousWorker = Object.getOwnPropertyDescriptor(globalThis, 'Worker');
  let workerRequests = 0;
  class FakeWorker {
    onmessage: ((event: { data: unknown }) => void) | null = null;
    onerror: ((event: { message?: string }) => void) | null = null;
    onmessageerror: (() => void) | null = null;
    postMessage(message: any) {
      workerRequests += 1;
      const source = {
        positions: new Float32Array(message.positions), indices: new Uint32Array(message.indices),
        attributes: Object.fromEntries(Object.entries(message.attributes as Record<string, ArrayBuffer>)
          .map(([name, bytes]) => [name, new Float32Array(bytes)])),
      };
      const prepared = prepareAttributeAwareLods(source, { targetTriangleCounts: message.targetTriangleCounts });
      const repacked = repackAttributeAwareLodSetForViewer(prepared);
      const data = structuredClone({ type: 'result', id: message.id, prepared, repacked });
      queueMicrotask(() => this.onmessage?.({ data }));
    }
    terminate() {}
  }
  Object.defineProperty(globalThis, 'Worker', { configurable: true, value: FakeWorker });
  t.after(() => {
    if (previousWorker) Object.defineProperty(globalThis, 'Worker', previousWorker);
    else Reflect.deleteProperty(globalThis, 'Worker');
  });
  const mock = makeMockGpu();
  const base = { device: mock.device, context: mock.context, format: 'rgba8unorm' as const, gpuLod: true };
  const scene = buildManyInstanceLodGlb(2049);
  const focal = 1 / Math.tan(0.5);
  const frame = {
    viewFromWorld: identity,
    projectionFromView: new Float32Array([focal, 0, 0, 0, 0, focal, 0, 0, 0, 0, -1.001001, -1, 0, 0, -0.1001001, 0]),
    cameraPosition: [0, 0, 0] as const, timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2,
  };
  const ordinary = await createTerraStaticGlbRenderer(mock.canvas, base);
  t.after(async () => { mock.resolveLost(); await ordinary.dispose(); });
  await ordinary.setScene(scene);
  const fallback = await ordinary.renderWithGpuLod(frame);
  assert.equal(fallback.mode, 'direct-fallback');
  assert.equal(mock.drawCalls.length, 2049);
  assert.equal(workerRequests, 0, 'default cap rejects before worker creation');
  await ordinary.dispose();

  mock.drawCalls.length = 0;
  const expanded = await createTerraStaticGlbRenderer(mock.canvas, { ...base, maxGpuLodDrawCount: 4096 });
  t.after(async () => { mock.resolveLost(); await expanded.dispose(); });
  await expanded.setScene(scene);
  const indirect = await expanded.renderWithGpuLod(frame);
  assert.equal(indirect.mode, 'gpu-indirect', indirect.reason ?? '');
  assert.ok(mock.indirectCalls.length >= 2049);
  const priorRequests = workerRequests;
  await expanded.setScene(buildManyInstanceLodGlb(2049, true));
  mock.drawCalls.length = 0;
  mock.indirectCalls.length = 0;
  const clusters = await expanded.renderWithGpuLod(frame);
  assert.equal(clusters.mode, 'direct-fallback');
  assert.match(clusters.reason ?? '', /maxInstanceClusters/);
  assert.equal(workerRequests, priorRequests, 'cluster cap rejects before worker preparation');
  assert.equal(mock.drawCalls.length, 2049);
  assert.equal(mock.indirectCalls.length, 0);
  await expanded.dispose();

  mock.drawCalls.length = 0;
  const tiny = await createTerraStaticGlbRenderer(mock.canvas, {
    ...base, maxGpuLodDrawCount: 4096, maxGpuLodBytes: 1,
  });
  t.after(async () => { mock.resolveLost(); await tiny.dispose(); });
  await tiny.setScene(scene);
  const budget = await tiny.renderWithGpuLod(frame);
  assert.equal(budget.mode, 'direct-fallback');
  assert.equal(mock.drawCalls.length, 2049);
  await assert.rejects(createTerraStaticGlbRenderer(mock.canvas, { ...base, maxGpuLodDrawCount: 4097 }), /maxGpuLodDrawCount/);
});

test('public HDR output records linear scene and tone map, preserves target lifecycle and rejects unsupported paths', async () => {
  const fixture = await makeSceneFixtures(), mock = makeMockGpu(), device = mock.device as any;
  const targetTextures: Array<{ descriptor: GPUTextureDescriptor; texture: any; destroyed: number }> = [];
  const originalTexture = device.createTexture.bind(device);
  device.createTexture = (descriptor: GPUTextureDescriptor) => {
    const texture = originalTexture(descriptor);
    if (descriptor.label === 'Terra static HDR color target') {
      const record = { descriptor, texture, destroyed: 0 };
      texture.destroy = () => { record.destroyed++; };
      targetTextures.push(record);
    }
    return texture;
  };
  const passes: GPURenderPassDescriptor[] = [];
  const bindGroups: GPUBindGroupDescriptor[] = [];
  const originalBindGroup = device.createBindGroup.bind(device);
  device.createBindGroup = (descriptor: GPUBindGroupDescriptor) => { bindGroups.push(descriptor); return originalBindGroup(descriptor); };
  const originalEncoder = device.createCommandEncoder.bind(device);
  device.createCommandEncoder = () => {
    const encoder = originalEncoder(), begin = encoder.beginRenderPass;
    encoder.beginRenderPass = (descriptor: GPURenderPassDescriptor) => { passes.push(descriptor); return begin(descriptor); };
    return encoder;
  };
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', outputColor: 'hdr-reinhard', directLighting: 'bounded', maxHdrTargetBytes: 1024 * 1024 });
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
  try {
    await renderer.setScene(fixture.bothScenes, 0);
    renderer.render(frame, { directLights: [] });
    assert.equal(targetTextures.length, 1);
    assert.equal(targetTextures[0]!.descriptor.format, 'rgba16float');
    const hdrView = (passes[0]!.colorAttachments[0] as GPURenderPassColorAttachment).view;
    assert.equal((hdrView as unknown as { texture: unknown }).texture, targetTextures[0]!.texture);
    assert.equal(passes[1]!.label, 'Terra HDR Reinhard output');
    assert.ok(bindGroups.some(group => group.entries.some(entry => entry.resource === hdrView)), 'tone map reads the exact HDR attachment view');
    for (const draw of mock.drawCalls) {
      const descriptor = draw.pipeline!.descriptor;
      assert.equal(descriptor.fragment!.targets[0]!.format, 'rgba16float');
      const code = (descriptor.fragment!.module as unknown as { code: string }).code;
      assert.ok(code.includes('return vec4<f32>(linearColor, outputAlpha);'));
      assert.ok(!code.includes('terraStaticLinearToSrgb(linearColor)'));
    }
    const previous = renderer.lastFrameDiagnostics, count = mock.submissionCount();
    mock.canvas.width = 80; mock.canvas.height = 80;
    assert.throws(() => renderer.render(frame), /prepareHdrTarget/);
    assert.equal(mock.submissionCount(), count);
    assert.deepEqual(renderer.lastFrameDiagnostics, previous);
    await renderer.prepareHdrTarget();
    renderer.render(frame);
    assert.equal(mock.submissionCount(), count + 1);
    assert.equal(targetTextures.length, 2);
    const afterRender = mock.submissionCount();
    await assert.rejects(renderer.renderWithGpuLod({ viewFromWorld: identity, projectionFromView: identity,
      cameraPosition: [0, 0, 5], timestampSeconds: 0, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2 }), /opt-in/);
    await assert.rejects(renderer.renderWithDirectionalShadow(frame, { direction: [0, 1, 0], radiance: [1, 1, 1] }), /shadow/i);
    await assert.rejects(renderer.renderWithPatchGi(frame), /GI/i);
    assert.equal(mock.submissionCount(), afterRender);
    assert.equal(renderer.activeDrawCount, 3);
  } finally { mock.resolveLost(); await renderer.dispose(); }
  assert.ok(targetTextures.every(target => target.destroyed === 1));
});

test('public directional shadows share caster matrix, bounds and scene lifetime', async (t) => {
  const fixture = await makeSceneFixtures();
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm',
    directionalShadow: { mapSize: 64 },
  });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
  const light = { direction: [0, 2, 0] as const, radiance: [2, 3, 4] as const };
  await renderer.setScene(fixture.bothScenes, 0);
  const rendered = await renderer.renderWithDirectionalShadow(frame, light);
  assert.equal(rendered.mode, 'shadow', rendered.reason ?? '');
  assert.equal(mock.drawCalls.length, 3);
  assert.equal(mock.shadowCalls.length, 3);
  assert.ok(mock.shadowCalls.every(call => call.pass === 'Terra directional shadow depth pass'));
  assert.equal(mock.shadowCalls.reduce((sum, draw) => sum + draw.count, 0), mock.drawCalls.reduce((sum, draw) => sum + draw.indexCount, 0));
  const caster = mock.shadowCalls[0]!.vertex!;
  const parsed = parseStaticSceneGLB(fixture.bothScenes, 0);
  let casterVertex = 0;
  for (const instance of parsed.scene.meshInstances) {
    for (const primitive of parsed.primitives.filter(item => item.meshIndex === instance.meshIndex)) {
      for (const index of primitive.indices) {
        const source = index * 3;
        const m = instance.node.worldMatrix;
        const x = primitive.positions[source]!, y = primitive.positions[source + 1]!, z = primitive.positions[source + 2]!;
        assert.equal(f32At(caster, casterVertex * 3), Math.fround(m[0]! * x + m[4]! * y + m[8]! * z + m[12]!));
        assert.equal(f32At(caster, casterVertex * 3 + 1), Math.fround(m[1]! * x + m[5]! * y + m[9]! * z + m[13]!));
        assert.equal(f32At(caster, casterVertex * 3 + 2), Math.fround(m[2]! * x + m[6]! * y + m[10]! * z + m[14]!));
        casterVertex += 1;
      }
    }
  }
  const receiver = mock.buffers.find(buffer => buffer.label === 'Terra static directional light uniform')!;
  const depth = mock.buffers.find(buffer => buffer.label === 'Terra directional shadow light matrix')!;
  assert.deepEqual(Array.from(receiver.data.slice(0, 64)), Array.from(depth.data));
  assert.deepEqual([f32At(receiver, 16), f32At(receiver, 17), f32At(receiver, 18)], [0, 1, 0]);
  assert.deepEqual([f32At(receiver, 20), f32At(receiver, 21), f32At(receiver, 22)], [2, 3, 4]);
  assert.equal(renderer.lastFrameDiagnostics?.mode, 'directional-shadow');
  assert.equal(renderer.lastFrameDiagnostics?.colorDrawCalls, 3);

  let releaseFence!: () => void;
  const fence = new Promise<void>(resolve => { releaseFence = resolve; });
  const queue = mock.device.queue as any;
  const originalFence = queue.onSubmittedWorkDone;
  queue.onSubmittedWorkDone = () => fence;
  const override = renderer.getInstances()[0]!.worldMatrix.slice();
  override[12] += 1;
  const changing = renderer.setInstanceWorldTransform(0, override);
  await new Promise<void>(resolve => setImmediate(resolve));
  assert.equal(caster.destroyCount, 0, 'borrowed GPU work must retire before the caster buffer');
  releaseFence();
  await changing;
  queue.onSubmittedWorkDone = originalFence;
  assert.equal(caster.destroyCount, 1);
  const unsupportedOverride = await renderer.renderWithDirectionalShadow(frame, light);
  assert.equal(unsupportedOverride.mode, 'direct-fallback');
  assert.match(unsupportedOverride.reason ?? '', /override/i);
  await renderer.setInstanceWorldTransform(0);
  assert.equal((await renderer.renderWithDirectionalShadow(frame, light)).mode, 'shadow');
  const rebuilt = mock.shadowCalls.at(-1)!.vertex!;
  assert.notEqual(rebuilt, caster);
  await renderer.setScene(fixture.mirrored, 1);
  assert.equal(rebuilt.destroyCount, 1, 'scene swap retires the old caster buffer');
  mock.drawCalls.length = 0;
  assert.equal((await renderer.renderWithDirectionalShadow(frame, light)).mode, 'shadow');
  assert.equal(mock.drawCalls[0]!.pipeline!.descriptor.primitive!.frontFace, 'cw');
  await renderer.setScene(fixture.masked, 1);
  const mask = await renderer.renderWithDirectionalShadow(frame, light);
  assert.equal(mask.mode, 'shadow', mask.reason ?? '');
  assert.ok(mock.shadowCalls.some(call => call.pass === 'Terra static alpha-tested shadow pass'));
  await renderer.setScene(fixture.masked, 0);
  const mixedMask = await renderer.renderWithDirectionalShadow(frame, light);
  assert.equal(mixedMask.mode, 'shadow', mixedMask.reason ?? '');
  await renderer.setScene(fixture.blended, 1);
  const blend = await renderer.renderWithDirectionalShadow(frame, light);
  assert.equal(blend.mode, 'direct-fallback');
  assert.match(blend.reason ?? '', /BLEND/);
  await renderer.dispose();
  assert.equal(renderer.status, 'disposed');

  const smallMock = makeMockGpu();
  const small = await createTerraStaticGlbRenderer(smallMock.canvas, {
    device: smallMock.device, context: smallMock.context, format: 'rgba8unorm',
    directionalShadow: { mapSize: 64, maxCasterBytes: 36 },
  });
  t.after(async () => { smallMock.resolveLost(); await small.dispose(); });
  await small.setScene(fixture.bothScenes, 0);
  const budget = await small.renderWithDirectionalShadow(frame, light);
  assert.equal(budget.mode, 'direct-fallback');
  assert.match(budget.reason ?? '', /budget/);
  assert.equal(smallMock.shadowCalls.length, 0);
});

test('public shadow sidedness follows material and mirrored instance for mixed casters', async () => {
  const fixture = await makeSceneFixtures(), parsed = parseGLB(fixture.masked);
  assert.ok(parsed.bin);
  const doc = structuredClone(parsed.json) as Record<string, any>;
  doc.materials.push({ ...structuredClone(doc.materials[0]), doubleSided: true },
    { ...structuredClone(doc.materials[1]), doubleSided: true });
  doc.meshes.push({ primitives: doc.meshes[0].primitives.map((primitive: any) => ({ ...primitive, material: 2 })) },
    { primitives: doc.meshes[1].primitives.map((primitive: any) => ({ ...primitive, material: 3 })) });
  doc.nodes = [
    { mesh: 0 }, { mesh: 0, scale: [-1, 1, 1] }, { mesh: 2 },
    { mesh: 1 }, { mesh: 1, scale: [-1, 1, 1] }, { mesh: 3 },
  ];
  doc.scenes = [{ nodes: [0, 1, 2, 3, 4, 5] }]; doc.scene = 0;
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', directionalShadow: { mapSize: 64 } });
  try {
    await renderer.setScene(rebuildGlb(doc, parsed.bin));
    const result = await renderer.renderWithDirectionalShadow({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] },
      { direction: [0, 1, 0], radiance: [1, 1, 1] });
    assert.equal(result.mode, 'shadow', result.reason ?? '');
    for (const pass of ['Terra directional shadow depth pass', 'Terra static alpha-tested shadow pass']) {
      const draws = mock.shadowCalls.filter(call => call.pass === pass);
      assert.equal(draws.length, 3, pass);
      assert.deepEqual(draws.map(draw => [draw.pipeline!.descriptor.primitive!.cullMode, draw.pipeline!.descriptor.primitive!.frontFace]),
        [['back', 'ccw'], ['back', 'cw'], ['none', 'ccw']]);
      assert.deepEqual(draws.map(draw => draw.firstVertex), [0, draws[0]!.count, draws[0]!.count + draws[1]!.count]);
    }
  } finally { mock.resolveLost(); await renderer.dispose(); }
});

test('public receiver-plane PCF is opt-in and composes with OPAQUE and MASK shadow receivers', async () => {
  const fixture = await makeSceneFixtures();
  for (const enabled of [false, true]) {
    const mock = makeMockGpu();
    const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
      format: 'rgba8unorm', directionalShadow: { mapSize: 64 },
      ...(enabled ? { directionalShadowFilter: 'receiver-plane-pcf' as const } : {}) });
    try {
      await renderer.setScene(fixture.masked, 0);
      const result = await renderer.renderWithDirectionalShadow({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] },
        { direction: [0, 1, 0], radiance: [1, 1, 1] });
      assert.equal(result.mode, 'shadow', result.reason ?? '');
      assert.ok(mock.shadowCalls.some(call => call.pass === 'Terra static alpha-tested shadow pass'));
      assert.equal(mock.drawCalls.length, 3);
      for (const draw of mock.drawCalls) {
        const code = (draw.pipeline!.descriptor.fragment!.module as unknown as { code: string }).code;
        assert.equal(code.includes('fn terraReceiverPlaneShadow('), enabled);
        if (enabled) {
          assert.ok(code.indexOf('let terraPlaneDx = dpdx') < code.indexOf('discard;'));
          assert.match(code, /textureLoad\(terraShadowDepth/);
        }
      }
    } finally { mock.resolveLost(); await renderer.dispose(); }
  }
  const mock = makeMockGpu();
  await assert.rejects(createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', directionalShadowFilter: 'receiver-plane-pcf' }), /requires directionalShadow/);
  await assert.rejects(createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', directionalShadow: { mapSize: 64 }, directionalShadowFilter: 'unsupported' as never }), /unsupported directionalShadowFilter/);
  mock.resolveLost();
});

test('public MASK shadow binds textured UV transforms and vertex alpha from an imported GLB', async (t) => {
  const bytes = new Uint8Array(await readFile(new URL('./fixtures/public/terra-test-alpha-mask.glb', import.meta.url)));
  const source = parseGLB(bytes);
  assert.ok(source.bin);
  const document = structuredClone(source.json) as Record<string, any>;
  document.extensionsUsed = ['KHR_texture_transform'];
  document.materials[0].pbrMetallicRoughness.baseColorTexture.extensions = {
    KHR_texture_transform: { offset: [0.25, 0.5], scale: [2, 3], rotation: Math.PI / 2 },
  };
  const count = document.accessors[document.meshes[0].primitives[0].attributes.POSITION].count as number;
  const colors = new Float32Array(count * 4);
  for (let index = 0; index < count; index += 1) colors.set([1, 1, 1, 0.25], index * 4);
  const offset = Math.ceil(source.bin.length / 4) * 4;
  const binary = new Uint8Array(offset + colors.byteLength);
  binary.set(source.bin); binary.set(new Uint8Array(colors.buffer), offset);
  document.bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: colors.byteLength });
  document.accessors.push({ bufferView: document.bufferViews.length - 1, componentType: 5126, count, type: 'VEC4' });
  for (const mesh of document.meshes) mesh.primitives[0].attributes.COLOR_0 = document.accessors.length - 1;
  document.buffers[0].byteLength = binary.byteLength;
  const previousBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true,
    value: async () => ({ width: 2, height: 2, close() {} }) });
  t.after(() => {
    if (previousBitmap) Object.defineProperty(globalThis, 'createImageBitmap', previousBitmap);
    else Reflect.deleteProperty(globalThis, 'createImageBitmap');
  });
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm',
    directionalShadow: { mapSize: 64 }, textureTransform: 'base-mr-uv0',
  });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(rebuildGlb(document, binary));
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
  const result = await renderer.renderWithDirectionalShadow(frame, {
    direction: [0, 1, 0], radiance: [1, 1, 1],
  });
  assert.equal(result.mode, 'shadow', result.reason ?? '');
  const maskDraws = mock.shadowCalls.filter(call => call.pass === 'Terra static alpha-tested shadow pass');
  assert.equal(maskDraws.length, 3);
  const vertex = mock.buffers.find(buffer => buffer.label === 'Terra CSM MASK vertices')!;
  for (let index = 5; index < vertex.size / 4; index += 6) assert.equal(f32At(vertex, index), 0.25);
  const uniform = mock.buffers.find(buffer => buffer.label === 'Terra CSM MASK material uniforms')!;
  const expected = [0, -3, 0.25, 0, 2, 0, 0.5, 0];
  for (let index = 0; index < expected.length; index += 1) {
    assert.ok(Math.abs(f32At(uniform, 4 + index) - expected[index]!) < 1e-6);
  }
});

test('public GPU LOD uses eligible decoded quantized geometry and rejects non-unit normals', async (t) => {
  const previousWorker = Object.getOwnPropertyDescriptor(globalThis, 'Worker');
  const levelCounts: number[][] = [];
  class FakeWorker {
    onmessage: ((event: { data: unknown }) => void) | null = null;
    onerror: ((event: { message?: string }) => void) | null = null;
    onmessageerror: (() => void) | null = null;
    postMessage(message: unknown) {
      const request = message as { id: number; positions: ArrayBuffer; indices: ArrayBuffer;
        attributes: Record<string, ArrayBuffer>; targetTriangleCounts: number[] };
      const source = { positions: new Float32Array(request.positions), indices: new Uint32Array(request.indices),
        attributes: Object.fromEntries(Object.entries(request.attributes).map(([name, bytes]) => [name, new Float32Array(bytes)])) };
      const prepared = prepareAttributeAwareLods(source, { targetTriangleCounts: request.targetTriangleCounts });
      const repacked = repackAttributeAwareLodSetForViewer(prepared);
      levelCounts.push(prepared.levels.map(level => level.triangleCount));
      const data = structuredClone({ type: 'result', id: request.id, prepared, repacked });
      queueMicrotask(() => this.onmessage?.({ data }));
    }
    terminate() {}
  }
  Object.defineProperty(globalThis, 'Worker', { configurable: true, value: FakeWorker });
  t.after(() => { if (previousWorker) Object.defineProperty(globalThis, 'Worker', previousWorker); else Reflect.deleteProperty(globalThis, 'Worker'); });
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', meshQuantization: 'position-normal', gpuLod: true, gpuLodSelectedDepth: true });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(quantizedGridGlb());
  assert.equal(renderer.activeDrawCount, 4);
  const f = 1 / Math.tan(0.5);
  const projection = new Float32Array([f, 0, 0, 0, 0, f, 0, 0, 0, 0, -1.001001, -1, 0, 0, -0.1001001, 0]);
  const frame = { viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0, 0, 0] as const,
    timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2 };
  const result = await renderer.renderWithGpuLod(frame);
  assert.equal(result.mode, 'gpu-indirect', result.reason ?? '');
  assert.ok(levelCounts.some(counts => counts.some(count => count < counts[0]!)));
  const colors = mock.indirectCalls.filter(call => call.pass === '');
  const depths = mock.indirectCalls.filter(call => call.pass === 'Terra Hi-Z fresh static depth prepass');
  assert.ok(colors.length > 4);
  assert.equal(depths.length, 0, 'quantized LOD also keeps occluder depth disabled');
  await renderer.setScene(quantizedGridGlb(true));
  const fallback = await renderer.renderWithGpuLod(frame);
  assert.equal(fallback.mode, 'direct-fallback');
  assert.ok(fallback.reason);
});

test('public textured quantized GLB preserves decoded geometry, texture UV and effect gates', async (t) => {
  const previousBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => ({ width: 4, height: 4, close() {} }) });
  t.after(() => { if (previousBitmap) Object.defineProperty(globalThis, 'createImageBitmap', previousBitmap); else Reflect.deleteProperty(globalThis, 'createImageBitmap'); });
  const bytes = quantizedTexturedFixture();
  const strictMock = makeMockGpu();
  const strict = await createTerraStaticGlbRenderer(strictMock.canvas, { device: strictMock.device, context: strictMock.context,
    format: 'rgba8unorm', meshQuantization: 'position-normal' });
  t.after(async () => { strictMock.resolveLost(); await strict.dispose(); });
  await assert.rejects(strict.setScene(bytes), /texture_transform|texture transform/i);
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', meshQuantization: 'position-normal', textureTransform: 'base-mr-uv0',
    gpuLod: true, gpuLodCompaction: true, directionalShadow: { mapSize: 64 } });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(bytes);
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
  renderer.render(frame);
  const draw = mock.drawCalls.at(-1)!;
  assert.equal(f32At(draw.vertex!, 0), -1);
  assert.equal(f32At(draw.vertex!, 5), 1);
  const group = draw.material!;
  const view = group.entries.find(entry => entry.binding === 1)!.resource as any;
  assert.equal(view.texture.format, 'rgba8unorm-srgb');
  const rows = materialBuffer(group);
  const expected = [0, -0.5, 0.25, 0, 0.5, 0, 0.25, 0];
  expected.forEach((value, index) => assert.ok(Math.abs(f32At(rows, 16 + index) - value) < 1e-6));
  const bounds = renderer.getSceneWorldBounds()!;
  assert.ok(bounds.min[0] <= 8 && bounds.max[0] >= 12 && bounds.max[1] >= 3);
  const shadow = await renderer.renderWithDirectionalShadow(frame, { direction: [0, 1, 0], radiance: [1, 1, 1] });
  assert.equal(shadow.mode, 'direct-fallback');
  assert.equal(mock.drawCalls.at(-1)!.material, group);
  const f = 1 / Math.tan(0.5);
  const projection = new Float32Array([f, 0, 0, 0, 0, f, 0, 0, 0, 0, -1.001001, -1, 0, 0, -0.1001001, 0]);
  const lod = await renderer.renderWithGpuLod({ viewFromWorld: identity, projectionFromView: projection,
    cameraPosition: [0, 0, 5], timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2 });
  assert.equal(lod.mode, 'direct-fallback');
  assert.equal(mock.drawCalls.at(-1)!.material, group);
  const parsed = parseGLB(bytes);
  const invalid = structuredClone(parsed.json) as Record<string, any>;
  invalid.materials[0].alphaMode = 'MASK';
  await assert.rejects(renderer.setScene(rebuildGlb(invalid, parsed.bin!)), /OPAQUE/);
  assert.equal(renderer.activeDrawCount, 1);
  renderer.render(frame);
  assert.equal(mock.drawCalls.at(-1)!.material, group);

  const giMock = makeMockGpu();
  const gi = await createTerraStaticGlbRenderer(giMock.canvas, { device: giMock.device, context: giMock.context,
    format: 'rgba8unorm', meshQuantization: 'position-normal', textureTransform: 'base-mr-uv0', patchGi: { radius: 1 } });
  t.after(async () => { giMock.resolveLost(); await gi.dispose(); });
  await gi.setScene(bytes);
  assert.equal(gi.patchGiStatus.state, 'unsupported');
  assert.match(gi.patchGiStatus.reason!, /quantized/);
});

test('public renderer decodes opt-in static quantized POSITION and NORMAL with explicit effect fallbacks', async (t) => {
  const bytes = quantizedStaticFixture();
  const mock = makeMockGpu();
  const strict = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context, format: 'rgba8unorm' });
  t.after(async () => { mock.resolveLost(); await strict.dispose(); });
  await assert.rejects(strict.setScene(bytes), /quantization|extension/i);
  await strict.dispose();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', meshQuantization: 'position-normal', gpuLod: true, directionalShadow: { mapSize: 64 } });
  t.after(async () => { await renderer.dispose(); });
  await renderer.setScene(bytes);
  assert.equal(renderer.activeDrawCount, 1);
  const bounds = renderer.getSceneWorldBounds()!;
  assert.ok(bounds.min[0] <= 8 && bounds.max[0] >= 12 && bounds.max[1] >= 3);
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
  renderer.render(frame);
  const vertex = mock.drawCalls.at(-1)!.vertex!;
  assert.equal(f32At(vertex, 0), -1);
  assert.equal(f32At(vertex, 5), 1);
  await renderer.setScene(quantizedStaticFixture({ unnormalized: true }));
  assert.ok(renderer.getSceneWorldBounds()!.min[0] <= -65526);
  await assert.rejects(renderer.setScene(quantizedStaticFixture({ wrongBounds: true })), /min|max|bound/i);
  assert.ok(renderer.getSceneWorldBounds()!.min[0] <= -65526);
  await renderer.setScene(bytes);
  const shadow = await renderer.renderWithDirectionalShadow(frame, { direction: [0, 1, 0], radiance: [1, 1, 1] });
  assert.equal(shadow.mode, 'direct-fallback');
  assert.match(shadow.reason!, /quantized/);
  const f = 1 / Math.tan(0.5);
  const projection = new Float32Array([f, 0, 0, 0, 0, f, 0, 0, 0, 0, -1.001001, -1, 0, 0, -0.1001001, 0]);
  const lod = await renderer.renderWithGpuLod({ viewFromWorld: identity, projectionFromView: projection,
    cameraPosition: [0, 0, 5], timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2 });
  assert.equal(lod.mode, 'direct-fallback');
  assert.ok(lod.reason, 'unsupported LOD setup falls back to decoded source geometry');
  const parsed = parseGLB(bytes);
  const unsupported = structuredClone(parsed.json) as Record<string, any>;
  unsupported.materials = [{ alphaMode: 'BLEND' }];
  unsupported.meshes[0].primitives[0].material = 0;
  await assert.rejects(renderer.setScene(rebuildGlb(unsupported, parsed.bin!)), /OPAQUE/);
  assert.equal(renderer.activeDrawCount, 1);

  const giMock = makeMockGpu();
  const gi = await createTerraStaticGlbRenderer(giMock.canvas, { device: giMock.device, context: giMock.context,
    format: 'rgba8unorm', meshQuantization: 'position-normal', patchGi: { radius: 1 } });
  t.after(async () => { giMock.resolveLost(); await gi.dispose(); });
  await gi.setScene(bytes);
  assert.equal(gi.patchGiStatus.state, 'unsupported');
  assert.match(gi.patchGiStatus.reason!, /quantized/);
});

test('public TRS animation commits imported lights with the same pose and rolls back invalid lights', async (t) => {
  const source = parseGLB(buildTerraPunctualLightAnimatedDemoGlb());
  assert.ok(source.bin);
  const document = structuredClone(source.json) as Record<string, any>;
  const offset = Math.ceil(source.bin.byteLength / 4) * 4;
  const scaleValues = new Float32Array([1, 1, 1, 1, 1, 0]);
  const binary = new Uint8Array(offset + scaleValues.byteLength);
  binary.set(source.bin);
  binary.set(new Uint8Array(scaleValues.buffer), offset);
  document.buffers[0].byteLength = binary.byteLength;
  document.bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: scaleValues.byteLength });
  document.accessors.push({ bufferView: document.bufferViews.length - 1, componentType: 5126, count: 2, type: 'VEC3' });
  document.animations.push({ samplers: [{ input: document.animations[0].samplers[0].input, output: document.accessors.length - 1 }],
    channels: [{ sampler: 0, target: { node: 6, path: 'scale' } }] });
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', animation: 'trs', directLighting: 'bounded', gltfPunctualLights: true, gpuLod: true,
    directionalShadow: { mapSize: 64 } });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(rebuildGlb(document, binary));
  await renderer.selectAnimation(0);
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
  renderer.render(frame);
  const buffer = mock.buffers.find(item => item.label === 'Terra static bounded direct-light packet')!;
  assert.equal(f32At(buffer, 20), 2.25);
  await renderer.sampleAnimation(0.5);
  renderer.render(frame);
  assert.equal(f32At(buffer, 20), 1.25);
  const shadow = await renderer.renderWithDirectionalShadow(frame, { direction: [0, 1, 0], radiance: [1, 1, 1] });
  assert.equal(shadow.mode, 'direct-fallback');
  assert.equal(f32At(buffer, 20), 1.25, 'shadow fallback retains animated imported light packet');
  const f = 1 / Math.tan(0.5);
  const projection = new Float32Array([f, 0, 0, 0, 0, f, 0, 0, 0, 0, -1.001001, -1, 0, 0, -0.1001001, 0]);
  const lod = await renderer.renderWithGpuLod({ viewFromWorld: identity, projectionFromView: projection,
    cameraPosition: [0, 0, 5], timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2 });
  assert.equal(lod.mode, 'direct-fallback');
  assert.equal(f32At(buffer, 20), 1.25, 'LOD fallback retains animated imported light packet');

  await renderer.selectAnimation(1);
  renderer.render(frame);
  const oldPacket = Array.from(buffer.data);
  const oldState = renderer.animationState;
  const oldInstances = renderer.getInstances().map(instance => Array.from(instance.worldMatrix));
  const submitted = mock.submissionCount();
  await assert.rejects(renderer.sampleAnimation(1), /valid glTF lights/);
  await assert.rejects(renderer.mixAnimations([{ clipIndex: 1, elapsedSeconds: 1, weight: 1 }]), /valid glTF lights/);
  assert.deepEqual(renderer.animationState, oldState);
  assert.deepEqual(renderer.getInstances().map(instance => Array.from(instance.worldMatrix)), oldInstances);
  assert.equal(mock.submissionCount(), submitted);
  renderer.render(frame);
  assert.deepEqual(Array.from(buffer.data), oldPacket, 'failed pose leaves the prior light snapshot active');
  await renderer.selectAnimation(null);
  renderer.render(frame);
  assert.equal(f32At(buffer, 20), 2.25, 'reset restores imported light transforms');
});

test('public renderer imports bounded selected glTF punctual lights with explicit overrides', async (t) => {
  const source = parseGLB(buildStaticRendererGlb());
  assert.ok(source.bin);
  const document = structuredClone(source.json) as Record<string, any>;
  document.extensionsUsed = ['KHR_lights_punctual'];
  document.extensionsRequired = ['KHR_lights_punctual'];
  document.extensions = { KHR_lights_punctual: { lights: [
    { type: 'point', color: [0.5, 1, 0.25], intensity: 4 },
    { type: 'directional', color: [1, 0.5, 0.25], intensity: 2 },
    { type: 'spot', color: [1, 0.5, 0.25], intensity: 3, range: 7, spot: { innerConeAngle: 0.2, outerConeAngle: 0.5 } },
    { type: 'point', range: 2 },
  ] } };
  document.nodes.push(
    { translation: [1, 2, 3], children: [3, 4, 5] },
    { translation: [2, 0, 0], extensions: { KHR_lights_punctual: { light: 0 } } },
    { extensions: { KHR_lights_punctual: { light: 1 } } },
    { extensions: { KHR_lights_punctual: { light: 2 } } },
    { extensions: { KHR_lights_punctual: { light: 3 } } },
  );
  document.scenes[0].nodes.push(2);
  const mock = makeMockGpu();
  await assert.rejects(createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm', gltfPunctualLights: true,
  }), /requires directLighting/);
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm', directLighting: 'bounded',
    gltfPunctualLights: true, gpuLod: true,
  });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(rebuildGlb(document, source.bin));
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
  renderer.render(frame);
  const draw = mock.drawCalls.at(-1)!;
  assert.match(draw.pipeline!.descriptor.label!, /bounded direct-light/);
  const buffer = mock.buffers.find(item => item.label === 'Terra static bounded direct-light packet')!;
  assert.deepEqual(Array.from({ length: 3 }, (_, i) => f32At(buffer, i)), [3, 2, 176]);
  assert.deepEqual(Array.from({ length: 3 }, (_, i) => f32At(buffer, 8 + i)), [3, 2, 3]);
  assert.deepEqual(Array.from({ length: 3 }, (_, i) => f32At(buffer, 12 + i)), [2, 4, 1]);
  assert.deepEqual(Array.from({ length: 3 }, (_, i) => Math.abs(f32At(buffer, 20 + i))), [0, 0, 1]);
  assert.deepEqual(Array.from({ length: 3 }, (_, i) => f32At(buffer, 24 + i)), [2, 1, 0.5]);
  assert.equal(f32At(buffer, 30), 7);
  renderer.render(frame, { directLights: [] });
  assert.equal(f32At(buffer, 0), 0, 'explicit empty list overrides imported sources');

  const f = 1 / Math.tan(0.5);
  const projection = new Float32Array([f, 0, 0, 0, 0, f, 0, 0, 0, 0, -1.001001, -1, 0, 0, -0.1001001, 0]);
  const result = await renderer.renderWithGpuLod({ viewFromWorld: identity, projectionFromView: projection,
    cameraPosition: [0, 0, 5], timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2 });
  assert.equal(result.mode, 'direct-fallback');
  assert.match(result.reason!, /scene has no reduced LODs/);
  assert.equal(f32At(buffer, 0), 3, 'LOD fallback retains imported direct lights');

  document.scenes[0].nodes.push(6);
  await renderer.setScene(rebuildGlb(document, source.bin));
  renderer.render(frame);
  assert.equal(f32At(buffer, 0), 4);
  assert.equal(f32At(buffer, 46), 2, 'selected point range is carried into the direct-light packet');
  document.extensions.KHR_lights_punctual.lights[3].range = 1e-4;
  await assert.rejects(renderer.setScene(rebuildGlb(document, source.bin)), /range/);
  renderer.render(frame);
  assert.equal(f32At(buffer, 0), 4, 'invalid candidate preserves the preceding scene');
  document.extensions.KHR_lights_punctual.lights[3].range = 2;
  document.extensions.KHR_lights_punctual.lights[2].range = 1e-4;
  await assert.rejects(renderer.setScene(rebuildGlb(document, source.bin)), /spot range/);
  renderer.render(frame);
  assert.equal(f32At(buffer, 0), 4, 'invalid spot range preserves the previous scene');
  document.extensions.KHR_lights_punctual.lights[2].range = 7;
  document.scenes[0].nodes.pop();
  for (let i = 0; i < 6; i += 1) {
    document.nodes.push({ extensions: { KHR_lights_punctual: { light: 0 } } });
    document.scenes[0].nodes.push(document.nodes.length - 1);
  }
  await assert.rejects(renderer.setScene(rebuildGlb(document, source.bin)), /count must be in/);
  document.scenes[0].nodes.splice(-6);
  document.animations = [{}];
  await assert.rejects(renderer.setScene(rebuildGlb(document, source.bin)), /animations are unsupported|Invalid animation/);
  delete document.animations;
  delete document.extensionsUsed;
  delete document.extensionsRequired;
  await assert.rejects(renderer.setScene(rebuildGlb(document, source.bin)), /declared in extensionsUsed/);
});

test('selected scenes retain noncontiguous primitive mappings in public legacy and compact LOD', async (t) => {
  const oldWorker = Object.getOwnPropertyDescriptor(globalThis, 'Worker');
  class FakeWorker {
    onmessage: ((event: { data: unknown }) => void) | null = null;
    onerror = null; onmessageerror = null;
    postMessage(message: any) {
      const input = { positions: new Float32Array(message.positions), indices: new Uint32Array(message.indices),
        attributes: Object.fromEntries(Object.entries(message.attributes).map(([name, value]) => [name, new Float32Array(value as ArrayBuffer)])) };
      const prepared = prepareAttributeAwareLods(input, { targetTriangleCounts: message.targetTriangleCounts });
      const repacked = repackAttributeAwareLodSetForViewer(prepared);
      queueMicrotask(() => this.onmessage?.({ data: structuredClone({ type: 'result', id: message.id, prepared, repacked }) }));
    }
    terminate() {}
  }
  Object.defineProperty(globalThis, 'Worker', { configurable: true, value: FakeWorker });
  t.after(() => { if (oldWorker) Object.defineProperty(globalThis, 'Worker', oldWorker); else Reflect.deleteProperty(globalThis, 'Worker'); });
  const bytes = selectedScenesLodFixture(), f = 1 / Math.tan(.5);
  const projection = new Float32Array([f,0,0,0,0,f,0,0,0,0,-1.001001,-1,0,0,-0.1001001,0]);
  const frame = { viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0,0,0] as const,
    timestampSeconds: 1, verticalFovRadians: 1, nearPlane: .1, pixelTolerance: 2 };
  for (const compact of [false, true]) {
    const mock = makeMockGpu();
    const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
      format: 'rgba8unorm', gpuLod: true, ...(compact ? { gpuLodCompaction: true as const } : {}) });
    try {
      for (const [sceneIndex, materialIds] of [[0, [0, 1]], [1, [0, 2]], [0, [0, 1]]] as const) {
        await renderer.setScene(bytes, sceneIndex);
        assert.equal(renderer.activeDrawCount, 2);
        mock.indirectCalls.length = 0;
        const result = await renderer.renderWithGpuLod(frame);
        assert.equal(result.mode, 'gpu-indirect', result.reason ?? '');
        assert.equal(result.compacted, compact ? true : undefined);
        assert.deepEqual([...new Set(mock.indirectCalls.map(call => call.material!.label))].sort(),
          materialIds.map(index => 'Terra static material bind group ' + index).sort());
      }
    } finally { mock.resolveLost(); await renderer.dispose(); }
  }
});

test('combined source shadow preserves mixed UV1 LOD streams and shadowed fallback', async (t) => {
  const oldWorker = Object.getOwnPropertyDescriptor(globalThis, 'Worker');
  const oldBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  class FakeWorker {
    onmessage: ((event: { data: unknown }) => void) | null = null;
    onerror = null; onmessageerror = null;
    postMessage(message: any) {
      const input = { positions: new Float32Array(message.positions), indices: new Uint32Array(message.indices),
        attributes: Object.fromEntries(Object.entries(message.attributes).map(([name, value]) => [name, new Float32Array(value as ArrayBuffer)])) };
      const prepared = prepareAttributeAwareLods(input, { targetTriangleCounts: message.targetTriangleCounts });
      const repacked = input.attributes.TEXCOORD_1 ? repackAttributeAwareMultiUvLodSet(prepared).map(level =>
        ({ ...level.geometry, sourceLevelIndex: level.levelIndex, texcoord1Stream: level.texcoord1Stream }))
        : repackAttributeAwareLodSetForViewer(prepared);
      queueMicrotask(() => this.onmessage?.({ data: structuredClone({ type: 'result', id: message.id, prepared, repacked }) }));
    }
    terminate() {}
  }
  Object.defineProperty(globalThis, 'Worker', { configurable: true, value: FakeWorker });
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => ({ width: 2, height: 2, close() {} }) });
  t.after(() => {
    if (oldWorker) Object.defineProperty(globalThis, 'Worker', oldWorker); else Reflect.deleteProperty(globalThis, 'Worker');
    if (oldBitmap) Object.defineProperty(globalThis, 'createImageBitmap', oldBitmap); else Reflect.deleteProperty(globalThis, 'createImageBitmap');
  });
  const { uv0UnderUv1LodFixture } = await import('./terra-uv0-under-uv1-lod-fixture.ts');
  const parsed = parseGLB(uv0UnderUv1LodFixture());
  assert.ok(parsed.bin);
  const doc = structuredClone(parsed.json) as Record<string, any>;
  for (const info of [doc.materials[0].pbrMetallicRoughness.baseColorTexture, doc.materials[0].normalTexture, doc.materials[0].occlusionTexture]) {
    info.extensions.KHR_texture_transform.texCoord = 1;
  }
  doc.materials[0].doubleSided = true;
  const bytes = rebuildGlb(doc, parsed.bin);
  const f = 1 / Math.tan(.5), projection = new Float32Array([f,0,0,0,0,f,0,0,0,0,-1.001001,-1,0,0,-0.1001001,0]);
  const frame = { viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0,0,0] as const,
    timestampSeconds: 1, verticalFovRadians: 1, nearPlane: .1, pixelTolerance: 2 };
  const light = { direction: [0,1,0] as const, radiance: [1,1,1] as const };
  for (const [compact, hdr, limited] of [[false,false,false],[true,false,false],[false,true,false],[true,true,false],[false,false,true]] as const) {
    const mock = makeMockGpu();
    const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context, format: 'rgba8unorm',
      textureTransform: 'pbr-uv1', gpuLod: true, directionalShadow: { mapSize: 64 },
      ...(compact ? { gpuLodCompaction: true as const, directionalShadowFilter: 'receiver-plane-pcf' as const } : {}), ...(hdr ? { outputColor: 'hdr-reinhard' as const } : {}),
      ...(limited ? { maxGpuLodBytes: 1 } : {}) });
    try {
      await renderer.setScene(bytes);
      const sh = new Float32Array(27); sh[0] = 1; await renderer.setDiffuseEnvironmentSH(sh);
      const directFrame = { viewProjectionMatrix: projection, cameraPosition: [0,0,0] as const };
      const verifyStandalone = async () => {
        mock.drawCalls.length = 0;
        const standalone = await renderer.renderWithDirectionalShadow(directFrame, light);
        assert.equal(standalone.mode, 'shadow', standalone.reason ?? '');
        assert.equal(mock.drawCalls.length, renderer.activeDrawCount);
        const seen = new Set<string>();
        for (const draw of mock.drawCalls) {
          assert.ok(draw.secondVertex && draw.secondVertex.size * 8 === draw.vertex!.size);
          const shader = (draw.pipeline!.descriptor.vertex.module as any).code as string;
          assert.match(shader, /@location\(5\) uv1/);
          if (compact) assert.match(shader, /terraReceiverPlaneShadow/);
          assert.equal(materialBuffer(draw.material).size, 224);
          assert.equal(draw.pipeline!.descriptor.fragment!.targets[0]!.format, hdr ? 'rgba16float' : 'rgba8unorm');
          const doubleSided = draw.material!.label.endsWith(' 0');
          const mirrored = f32At(modelBuffer(draw.model), 0) < 0;
          assert.equal(draw.pipeline!.descriptor.primitive!.cullMode, doubleSided ? 'none' : 'back');
          assert.equal(draw.pipeline!.descriptor.primitive!.frontFace, mirrored ? 'cw' : 'ccw');
          seen.add((doubleSided ? 'double' : 'single') + '/' + (mirrored ? 'cw' : 'ccw'));
        }
        assert.deepEqual(seen, new Set(['double/ccw','double/cw','single/ccw','single/cw']));
      };
      if (!compact) await verifyStandalone();
      mock.drawCalls.length = 0; mock.indirectCalls.length = 0; mock.shadowCalls.length = 0;
      const result = await renderer.renderWithGpuLodAndDirectionalShadow(frame, light);
      assert.equal(result.mode, limited ? 'shadow-fallback' : 'gpu-indirect-shadow', result.reason ?? '');
      assert.equal(result.shadowCasterGeometry, 'source');
      const calls = (limited ? mock.drawCalls : mock.indirectCalls).filter(call => call.material?.label === 'Terra static material bind group 0');
      assert.ok(calls.length > (limited ? 0 : 1));
      for (const call of calls) {
        const draw = call as typeof call & { pipeline: MockPipeline; secondVertex?: MockBuffer };
        assert.ok((draw.pipeline.descriptor.vertex.module as unknown as { code: string }).code.includes('@location(5) uv1'));
        assert.ok(draw.secondVertex && draw.secondVertex.size * 8 === draw.vertex!.size);
        assert.equal(draw.pipeline.descriptor.primitive!.cullMode, 'none');
        assert.equal(draw.pipeline.descriptor.fragment!.targets[0]!.format, hdr ? 'rgba16float' : 'rgba8unorm');
        assert.equal(materialBuffer(draw.material).size, 224);
      }
      if (!limited) {
        assert.equal(result.compacted, compact ? true : undefined);
        assert.ok(new Set(calls.map(call => (call as any).secondVertex)).size > 1, 'each UV1 level binds its own stream');
        const other = mock.indirectCalls.filter(call => call.material?.label === 'Terra static material bind group 1');
        assert.ok(other.length && other.every(call => (call as any).pipeline.descriptor.primitive.cullMode === 'back'));
      }
      const casters = mock.shadowCalls.filter(draw => draw.pass === 'Terra directional shadow depth pass');
      assert.ok(casters.some(draw => draw.pipeline!.descriptor.primitive!.cullMode === 'none'));
      assert.ok(casters.some(draw => draw.pipeline!.descriptor.primitive!.cullMode === 'back'));
      const caster = casters[0]!.vertex!;
      if (compact) await verifyStandalone();
      let release!: () => void;
      const fence = new Promise<void>(resolve => { release = resolve; });
      const queue = mock.device.queue as any, previous = queue.onSubmittedWorkDone;
      queue.onSubmittedWorkDone = () => fence;
      const replacement = renderer.setScene(bytes);
      await new Promise<void>(resolve => setImmediate(resolve));
      assert.equal(caster.destroyCount, 0);
      release(); await replacement; queue.onSubmittedWorkDone = previous;
      assert.equal(caster.destroyCount, 1);
    } finally { mock.resolveLost(); await renderer.dispose(); }
  }
});

test('UV0 and authored normal UV1 textures keep GPU LOD under pbr-uv1 capability', async (t) => {
  const oldWorker = Object.getOwnPropertyDescriptor(globalThis, 'Worker');
  const oldBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  class FakeWorker {
    onmessage: ((event: { data: unknown }) => void) | null = null;
    onerror = null; onmessageerror = null;
    postMessage(message: any) {
      const input = { positions: new Float32Array(message.positions), indices: new Uint32Array(message.indices),
        attributes: Object.fromEntries(Object.entries(message.attributes).map(([name, value]) => [name, new Float32Array(value as ArrayBuffer)])) };
      const prepared = prepareAttributeAwareLods(input, { targetTriangleCounts: message.targetTriangleCounts });
      const repacked = input.attributes.TEXCOORD_1 ? repackAttributeAwareMultiUvLodSet(prepared).map(level =>
        ({ ...level.geometry, sourceLevelIndex:level.levelIndex, texcoord1Stream:level.texcoord1Stream }))
        : repackAttributeAwareLodSetForViewer(prepared);
      queueMicrotask(() => this.onmessage?.({ data: structuredClone({ type:'result', id:message.id, prepared, repacked }) }));
    }
    terminate() {}
  }
  Object.defineProperty(globalThis, 'Worker', { configurable:true, value:FakeWorker });
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable:true, value:async () => ({ width:2, height:2, close() {} }) });
  t.after(() => {
    if (oldWorker) Object.defineProperty(globalThis, 'Worker', oldWorker); else Reflect.deleteProperty(globalThis, 'Worker');
    if (oldBitmap) Object.defineProperty(globalThis, 'createImageBitmap', oldBitmap); else Reflect.deleteProperty(globalThis, 'createImageBitmap');
  });
  const { uv0UnderUv1LodGpuFixture } = await import('./terra-public-uv0-under-uv1-lod-fixture.ts');
  const baseline = parseGLB(uv0UnderUv1LodGpuFixture());
  assert.ok(baseline.bin);
  const doc = structuredClone(baseline.json) as Record<string, any>;
  // An extension override must win over a core UV1 selector for every enabled UV1 slot.
  for (const info of [doc.materials[0].pbrMetallicRoughness.baseColorTexture, doc.materials[0].normalTexture, doc.materials[0].occlusionTexture]) {
    info.texCoord = 1; info.extensions.KHR_texture_transform.texCoord = 0;
  }
  const positive = rebuildGlb(doc, baseline.bin);
  const f = 1 / Math.tan(.5), projection = new Float32Array([f,0,0,0,0,f,0,0,0,0,-1.001001,-1,0,0,-0.1001001,0]);
  const frame = { viewFromWorld:identity, projectionFromView:projection, cameraPosition:[0,0,0] as const,
    timestampSeconds:1, verticalFovRadians:1, nearPlane:.1, pixelTolerance:2 };
  for (const [compact,hdr] of [[false,false],[true,false],[false,true],[true,true]] as const) {
    const mock = makeMockGpu();
    const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device:mock.device, context:mock.context, format:'rgba8unorm',
      textureTransform:'pbr-uv1', gpuLod:true, directLighting:'bounded', gltfPunctualLights:true,
      directionalShadow:{mapSize:64}, ...(compact ? {gpuLodCompaction:true as const}:{}), ...(hdr ? {outputColor:'hdr-reinhard' as const}:{}) });
    try {
      await renderer.setScene(positive);
      const result = await renderer.renderWithGpuLod(frame);
      assert.equal(result.mode,'gpu-indirect',result.reason ?? '');
      assert.equal(result.compacted,compact ? true : undefined);
      assert.ok(mock.indirectCalls.length);
      for (const call of mock.indirectCalls) {
        const draw = call as typeof call & { pipeline: MockPipeline; gi?: MockBindGroup };
        const code = (draw.pipeline.descriptor.vertex.module as unknown as {code:string}).code;
        assert.ok(!code.includes('@location(5) uv1'), 'LOD shader uses only UV0');
        assert.ok(code.includes('normalUvRow0') && code.includes('occlusionUvRow0'));
        assert.equal(draw.pipeline.descriptor.fragment!.targets[0]!.format, hdr ? 'rgba16float' : 'rgba8unorm');
        assert.equal(materialBuffer(draw.material).size,224);
        assert.equal(f32At(modelBuffer(draw.gi),0),1,'selected imported point light binds group 3');
      }
      const sh = await renderer.renderWithGpuLodAndDirectionalShadow(frame,{direction:[0,0,1],radiance:[1,1,1]});
      assert.equal(sh.mode,'shadow-fallback');
      assert.match(sh.reason ?? '',/imported glTF lights/);
      assert.equal(sh.shadowCasterGeometry,'source');
      for (const control of ['base-uv1','normal-uv1','occlusion-uv1'] as const) {
        await renderer.setScene(uv0UnderUv1LodGpuFixture(control));
        mock.indirectCalls.length = 0;
        const selected = await renderer.renderWithGpuLod(frame);
        {
          assert.equal(selected.mode,'gpu-indirect',selected.reason ?? '');
          assert.equal(selected.compacted,compact ? true : undefined);
          const calls = mock.indirectCalls.filter(call => call.material?.label === 'Terra static material bind group 0');
          assert.ok(calls.length > 1, 'UV1 group encoded source and reduced levels');
          for (const call of calls) {
            const draw = call as typeof call & { pipeline:MockPipeline; secondVertex?:MockBuffer; gi?:MockBindGroup };
            const code = (draw.pipeline.descriptor.vertex.module as unknown as {code:string}).code;
            assert.ok(code.includes('@location(5) uv1'));
            assert.ok(draw.secondVertex && draw.secondVertex.size * 8 === draw.vertex!.size);
            assert.equal(materialBuffer(draw.material).size,224);
            assert.equal(f32At(modelBuffer(draw.gi),0),1);
          }
          assert.ok(new Set(calls.map(call => (call as any).secondVertex)).size > 1, 'each encoded level uses its own UV1 stream');
        }
      }
      const normalSource = parseGLB(uv0UnderUv1LodGpuFixture('normal-uv1'));
      assert.ok(normalSource.bin);
      const normalDoc = normalSource.json as Record<string, any>;
      const tangentAccessor = normalDoc.accessors[normalDoc.meshes[0].primitives[0].attributes.TANGENT];
      const tangentView = normalDoc.bufferViews[tangentAccessor.bufferView];
      const tangentOffset = (tangentView.byteOffset ?? 0) + (tangentAccessor.byteOffset ?? 0);
      const nonunit = normalSource.bin.slice(), nonunitView = new DataView(nonunit.buffer,nonunit.byteOffset,nonunit.byteLength);
      for (let i=0;i<3;i++) nonunitView.setFloat32(tangentOffset+i*4,nonunitView.getFloat32(tangentOffset+i*4,true)*2,true);
      await renderer.setScene(rebuildGlb(normalDoc,nonunit));
      const invalidTangent = await renderer.renderWithGpuLod(frame);
      assert.equal(invalidTangent.mode,'direct-fallback');
      assert.match(invalidTangent.reason ?? '',/malformed-attribute|TANGENT|tangent/i);
      const zero = normalSource.bin.slice(), zeroView = new DataView(zero.buffer,zero.byteOffset,zero.byteLength);
      for (let i=0;i<3;i++) zeroView.setFloat32(tangentOffset+i*4,0,true);
      await assert.rejects(renderer.setScene(rebuildGlb(normalDoc,zero)),/TANGENT|tangent/i);
      const retained = await renderer.renderWithGpuLod(frame);
      assert.equal(retained.mode,'direct-fallback','failed scene preserves prior nonunit tangent scene');
      assert.match(retained.reason ?? '',/malformed-attribute|TANGENT|tangent/i);
      await renderer.setScene(positive);
      const restored = await renderer.renderWithGpuLod(frame);
      assert.equal(restored.mode,'gpu-indirect',restored.reason ?? '');
    } finally { mock.resolveLost(); await renderer.dispose(); }
  }
});

test('AO-only and base-only UV1 without UV0 use real source and reduced LOD streams', async (t) => {
  const oldWorker = Object.getOwnPropertyDescriptor(globalThis, 'Worker');
  const oldBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  const packedLevels: Array<{ vertices: Float32Array; uv1: Float32Array }> = [];
  class FakeWorker {
    onmessage: ((event: { data: unknown }) => void) | null = null;
    onerror = null; onmessageerror = null;
    postMessage(message: any) {
      const input = { positions: new Float32Array(message.positions), indices: new Uint32Array(message.indices),
        attributes: Object.fromEntries(Object.entries(message.attributes).map(([name, value]) => [name, new Float32Array(value as ArrayBuffer)])) };
      assert.equal(input.attributes.TEXCOORD_0, undefined);
      assert.ok(input.attributes.TEXCOORD_1);
      const prepared = prepareAttributeAwareLods(input, { targetTriangleCounts: message.targetTriangleCounts });
      const repacked = repackAttributeAwareMultiUvLodSet(prepared).map(level => {
        const uv1 = level.texcoord1Stream;
        packedLevels.push({ vertices: level.geometry.vertices.slice(), uv1: uv1.slice() });
        return { ...level.geometry, sourceLevelIndex: level.levelIndex, texcoord1Stream: uv1 };
      });
      queueMicrotask(() => this.onmessage?.({ data: structuredClone({ type:'result', id:message.id, prepared, repacked }) }));
    }
    terminate() {}
  }
  Object.defineProperty(globalThis, 'Worker', { configurable: true, value: FakeWorker });
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => ({ width: 2, height: 2, close() {} }) });
  t.after(() => { if (oldWorker) Object.defineProperty(globalThis, 'Worker', oldWorker); else Reflect.deleteProperty(globalThis, 'Worker');
    if (oldBitmap) Object.defineProperty(globalThis, 'createImageBitmap', oldBitmap); else Reflect.deleteProperty(globalThis, 'createImageBitmap'); });
  const { uv0UnderUv1LodFixture } = await import('./terra-uv0-under-uv1-lod-fixture.ts');
  const source = parseGLB(uv0UnderUv1LodFixture({ slot:'occlusion', coreTexCoord:0, overrideTexCoord:1 }));
  assert.ok(source.bin);
  const doc = structuredClone(source.json) as Record<string, any>;
  const ao = structuredClone(doc.materials[0].occlusionTexture);
  for (const material of doc.materials) {
    delete material.pbrMetallicRoughness.baseColorTexture;
    delete material.pbrMetallicRoughness.metallicRoughnessTexture;
    delete material.normalTexture; delete material.emissiveTexture;
    material.occlusionTexture = structuredClone(ao);
  }
  for (const primitive of doc.meshes[0].primitives) delete primitive.attributes.TEXCOORD_0;
  const bytes = rebuildGlb(doc, source.bin), f = 1 / Math.tan(.5);
  const projection = new Float32Array([f,0,0,0,0,f,0,0,0,0,-1.001001,-1,0,0,-.1001001,0]);
  const frame = { viewFromWorld:identity, projectionFromView:projection, cameraPosition:[0,0,0] as const,
    timestampSeconds:1, verticalFovRadians:1, nearPlane:.1, pixelTolerance:2 };
  for (const compact of [false, true]) {
    const mock = makeMockGpu(), renderer = await createTerraStaticGlbRenderer(mock.canvas, { device:mock.device, context:mock.context,
      format:'rgba8unorm', textureTransform:'pbr-uv1', gpuLod:true, ...(compact ? {gpuLodCompaction:true as const} : {}) });
    try {
      packedLevels.length = 0;
      await renderer.setScene(bytes);
      const sh = new Float32Array(27); sh[0] = sh[1] = sh[2] = 2; await renderer.setDiffuseEnvironmentSH(sh);
      const result = await renderer.renderWithGpuLod(frame);
      assert.equal(result.mode, 'gpu-indirect', result.reason ?? '');
      assert.equal(result.compacted, compact ? true : undefined);
      assert.ok(packedLevels.length > 1 && mock.indirectCalls.length > 1);
      for (const level of packedLevels) {
        assert.equal(level.vertices.length / 16, level.uv1.length / 2);
        for (let i = 0; i < level.vertices.length; i += 16) assert.deepEqual([level.vertices[i+6], level.vertices[i+7]], [0,0]);
      }
      for (const call of mock.indirectCalls) {
        const draw = call as typeof call & { secondVertex?: MockBuffer; pipeline: MockPipeline };
        assert.ok(draw.secondVertex && draw.secondVertex.size * 8 === draw.vertex!.size);
        assert.match((draw.pipeline.descriptor.vertex.module as any).code, /@location\(5\) uv1/);
      }
      const missing = structuredClone(doc); delete missing.meshes[0].primitives[1].attributes.TEXCOORD_1;
      await assert.rejects(renderer.setScene(rebuildGlb(missing, source.bin)), /TEXCOORD_1/);
      assert.equal((await renderer.renderWithGpuLod(frame)).mode, 'gpu-indirect', 'invalid scene leaves prior LOD scene active');
      const baseOnly = structuredClone(doc);
      for (const material of baseOnly.materials) {
        material.pbrMetallicRoughness.baseColorTexture = structuredClone(material.occlusionTexture);
        delete material.occlusionTexture;
      }
      await renderer.setScene(rebuildGlb(baseOnly, source.bin));
      packedLevels.length = 0;
      const previousCalls = mock.indirectCalls.length;
      const baseLod = await renderer.renderWithGpuLod(frame);
      assert.equal(baseLod.mode, 'gpu-indirect', baseLod.reason ?? '');
      assert.equal(baseLod.compacted, compact ? true : undefined);
      assert.ok(packedLevels.length > 1, 'base-only source and reduced levels were prepared');
      for (const level of packedLevels) {
        assert.equal(level.vertices.length / 16, level.uv1.length / 2);
        for (let i = 0; i < level.vertices.length; i += 16) assert.deepEqual([level.vertices[i+6], level.vertices[i+7]], [0,0]);
      }
      const baseCalls = mock.indirectCalls.slice(previousCalls);
      assert.ok(baseCalls.length > 1);
      for (const call of baseCalls) {
        const draw = call as typeof call & { secondVertex?: MockBuffer; pipeline: MockPipeline };
        assert.ok(draw.secondVertex && draw.secondVertex.size * 8 === draw.vertex!.size);
        assert.match((draw.pipeline.descriptor.vertex.module as any).code, /@location\(5\) uv1/);
      }
      const missingBaseUv1 = structuredClone(baseOnly);
      delete missingBaseUv1.meshes[0].primitives[1].attributes.TEXCOORD_1;
      await assert.rejects(renderer.setScene(rebuildGlb(missingBaseUv1, source.bin)), /TEXCOORD_1/);
      assert.equal((await renderer.renderWithGpuLod(frame)).mode, 'gpu-indirect', 'invalid base-only scene leaves prior LOD scene active');
    } finally { mock.resolveLost(); await renderer.dispose(); }
  }
});

test('CPU timing is opt-in and reports only matching direct and shadow frames', async () => {
  const mock = makeMockGpu();
  const options = { device: mock.device, context: mock.context, format: 'rgba8unorm' as const };
  await assert.rejects(createTerraStaticGlbRenderer(mock.canvas, { ...options, cpuTiming: { sampleEvery: 0 } }), /cpuTiming.sampleEvery/);
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    ...options, cpuTiming: { sampleEvery: 2 }, directionalShadow: { mapSize: 128 },
  });
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 4] as const };
  try {
    assert.equal(renderer.cpuTimingStatus.state, 'ready');
    assert.equal(renderer.cpuTimingStatus.setup['base-pipelines']?.outcome, 'fulfilled');
    assert.equal(renderer.gpuTimingStatus.state, 'disabled');
    await renderer.setScene(buildStaticRendererGlb());

    renderer.render(frame);
    assert.equal(renderer.cpuTimingStatus.sample, null);
    renderer.render(frame);
    const direct = renderer.cpuTimingStatus.sample;
    assert.ok(direct);
    assert.equal(direct.frameId, renderer.lastFrameDiagnostics?.frameId);
    assert.equal(direct.mode, 'direct');
    assert.equal(direct.unit, 'milliseconds');
    assert.deepEqual(Object.keys(direct.phases), ['prepare', 'color', 'submit']);

    renderer.render(frame);
    assert.equal(renderer.cpuTimingStatus.sample, null);
    const shadow = await renderer.renderWithDirectionalShadow(frame, { direction: [0, 0, 1], radiance: [1, 1, 1] });
    assert.equal(shadow.mode, 'shadow');
    const sample = renderer.cpuTimingStatus.sample;
    assert.ok(sample);
    assert.equal(sample.frameId, renderer.lastFrameDiagnostics?.frameId);
    assert.equal(sample.mode, 'directional-shadow');
    assert.deepEqual(Object.keys(sample.phases), ['shadowFit', 'prepare', 'shadow', 'color', 'submit']);
    assert.ok(Object.values(sample.phases).every(value => Number.isFinite(value) && value >= 0));
    assert.equal(renderer.cpuTimingStatus.setup['directional-shadow-pipelines']?.attempts, 1);

    await renderer.renderWithDirectionalShadow(frame, { direction: [0, 0, 1], radiance: [1, 1, 1] });
    assert.equal(renderer.cpuTimingStatus.setup['directional-shadow-pipelines']?.attempts, 1);
    await renderer.setScene();
    assert.equal(renderer.cpuTimingStatus.sample, null);
    await renderer.setScene(buildStaticRendererGlb());
    renderer.render(frame);
    assert.ok(renderer.cpuTimingStatus.sample);
    const disposal = renderer.dispose();
    assert.equal(renderer.cpuTimingStatus.sample, null);
    await disposal;
  } finally {
    mock.resolveLost();
    await renderer.dispose();
  }
});

test('partially uploaded GLB and programmatic scenes keep buffers until a rejected fence is resolved by device loss', { timeout: 10_000 }, async () => {
  const { Node } = await import('../src/terra/scene/scene-graph.ts');
  const input = {
    roots: [new Node('root')], meshes: [{
      positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
      normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]), indices: new Uint32Array([0, 1, 2]),
    }], materials: [{}], lights: [],
  };
  for (const kind of ['glb', 'programmatic'] as const) {
    const mock = makeMockGpu();
    const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
      device: mock.device, context: mock.context, format: 'rgba8unorm', directLighting: 'bounded',
    });
    try {
      await renderer.setScene(buildStaticRendererGlb());
      const priorDraws = renderer.activeDrawCount;
      const start = mock.buffers.length;
      if (kind === 'glb') {
        const createBuffer = mock.device.createBuffer.bind(mock.device);
        mock.device.createBuffer = descriptor => {
          if (descriptor.label === 'Terra static instance model uniform') throw new Error('injected partial allocation failure');
          return createBuffer(descriptor);
        };
      } else {
        const writeBuffer = mock.device.queue.writeBuffer.bind(mock.device.queue);
        mock.device.queue.writeBuffer = (...args: Parameters<GPUQueue['writeBuffer']>) => {
          if (args[0].label === 'Terra static mesh indices') throw new Error('injected upload failure');
          writeBuffer(...args);
        };
      }
      let markFence!: () => void;
      const fenceSeen = new Promise<void>(resolve => { markFence = resolve; });
      mock.device.queue.onSubmittedWorkDone = () => {
        markFence();
        return Promise.reject(new Error('injected retirement fence failure'));
      };
      const pending = kind === 'glb'
        ? renderer.setScene(buildStaticRendererGlb())
        : renderer.setProgrammaticScene({ ...input, meshBindings: [{ node: input.roots[0]!, meshIndex: 0, materialIndex: 0 }] });
      const rejection = assert.rejects(pending, /GPU scene allocation failed/);
      await Promise.race([fenceSeen, rejection.then(() => assert.fail('allocation was destroyed without a fence'))]);
      assert.equal(renderer.activeDrawCount, priorDraws);
      const candidateBuffers = mock.buffers.slice(start);
      assert.ok(candidateBuffers.length > 0);
      assert.ok(candidateBuffers.every(buffer => buffer.destroyCount === 0));
      mock.resolveLost();
      await rejection;
      assert.ok(candidateBuffers.every(buffer => buffer.destroyCount === 1));
    } finally {
      mock.resolveLost();
      await renderer.dispose();
    }
  }
});

test('cancelled world tile candidates stay unpublished and a retiring tile can be replaced after its fence', { timeout: 10_000 }, async () => {
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm', worldStreaming: true,
  });
  const glb = buildStaticRendererGlb();
  const originalPop = mock.device.popErrorScope.bind(mock.device);
  const originalFence = mock.device.queue.onSubmittedWorkDone.bind(mock.device.queue);
  let finishScope: (() => void) | undefined, finishFence: (() => void) | undefined;
  try {
    const controller = new AbortController();
    const scopeGate = new Promise<void>(resolve => { finishScope = resolve; });
    let markScope!: () => void;
    const scopeSeen = new Promise<void>(resolve => { markScope = resolve; });
    mock.device.popErrorScope = async () => {
      markScope();
      await scopeGate;
      return originalPop();
    };
    const start = mock.buffers.length;
    const cancellation = assert.rejects(renderer.loadWorldTile('region', glb, { signal: controller.signal }), /tile cancelled/);
    await scopeSeen;
    assert.throws(() => renderer.setWorldRenderCut(['region']), /distinct resident tile IDs/);
    controller.abort(new Error('tile cancelled'));
    finishScope!();
    await cancellation;
    assert.ok(mock.buffers.slice(start).length > 0);
    assert.ok(mock.buffers.slice(start).every(buffer => buffer.destroyCount === 1));
    assert.throws(() => renderer.setWorldRenderCut(['region']), /distinct resident tile IDs/);

    const beforeLoad = mock.buffers.length;
    await renderer.loadWorldTile('region', glb);
    const resident = mock.buffers.slice(beforeLoad);
    assert.ok(resident.length > 0);
    renderer.setWorldRenderCut(['region']);
    await assert.rejects(renderer.releaseWorldTile('region'), /Remove the world tile/);
    renderer.setWorldRenderCut([]);

    const retirementGate = new Promise<void>(resolve => { finishFence = resolve; });
    let markFence!: () => void;
    const fenceSeen = new Promise<void>(resolve => { markFence = resolve; });
    let fenceCalls = 0;
    mock.device.queue.onSubmittedWorkDone = () => { fenceCalls += 1; markFence(); return retirementGate; };
    const release = renderer.releaseWorldTile('region');
    const duplicateRelease = renderer.releaseWorldTile('region');
    const beforeRetry = mock.buffers.length;
    const replacement = renderer.loadWorldTile('region', glb);
    await fenceSeen;
    assert.throws(() => renderer.setWorldRenderCut(['region']), /distinct resident tile IDs/);
    assert.equal(mock.buffers.length, beforeRetry);
    assert.ok(resident.every(buffer => buffer.destroyCount === 0));
    finishFence!();
    await Promise.all([release, duplicateRelease, replacement]);
    assert.equal(fenceCalls, 1);
    assert.ok(resident.every(buffer => buffer.destroyCount === 1));
    renderer.setWorldRenderCut(['region']);
  } finally {
    finishScope?.();
    finishFence?.();
    mock.device.popErrorScope = originalPop;
    mock.device.queue.onSubmittedWorkDone = originalFence;
    mock.resolveLost();
    await renderer.dispose();
  }
});

test('mutable programmatic instances commit atomically against shared meshes and stable handles', async () => {
  const { Node } = await import('../src/terra/scene/scene-graph.ts');
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', directLighting: 'bounded', directionalShadow: { mapSize: 128, maxCasterBytes: 36 } });
  const mesh = { positions:new Float32Array([0,0,0,1,0,0,0,1,0]),
    normals:new Float32Array([0,0,1,0,0,1,0,0,1]), indices:new Uint32Array([0,1,2]) };
  const authored = new Node('authored');
  const translate = (x: number) => new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,x,0,0,1]);
  const topology = { roots:[authored], meshes:[mesh],
    materials:[{}, { emissiveFactor:[0,1,0] as const }], meshBindings:[{ node:authored, meshIndex:0,materialIndex:0 }], lights:[] };
  const frame = { viewProjectionMatrix:identity, cameraPosition:[0,0,4] as const };
  try {
    await renderer.setProgrammaticScene(topology,{ instanceCapacity:1 });
    const geometry = mock.buffers.filter(buffer => buffer.label === 'Terra static mesh vertices');
    assert.equal(geometry.length,1);
    const startBuffers = mock.buffers.length;
    const transform = translate(2);
    const [first] = renderer.applyProgrammaticInstanceChanges({
      creates:[{ id:'drone', meshIndex:0, materialIndex:0, worldMatrix:transform }],
    });
    transform[12] = 123;
    assert.equal(renderer.activeDrawCount,2);
    assert.equal(renderer.getInstances()[1]!.worldMatrix[12],2);
    assert.equal(renderer.pickRay([2.25,.25,3],[0,0,-1])?.programmaticHandle,first);
    assert.throws(() => renderer.applyProgrammaticInstanceChanges({
      updates:[{ handle:first!, worldMatrix:translate(4), materialIndex:72 }],
    }), /material index/);
    assert.equal(renderer.getInstances()[1]!.worldMatrix[12],2);
    renderer.applyProgrammaticInstanceChanges({ updates:[{ handle:first!, worldMatrix:translate(4), materialIndex:1 }] });
    renderer.render(frame);
    assert.equal(mock.buffers.length,startBuffers);
    assert.equal(renderer.pickRay([2.25,.25,3],[0,0,-1]),null);
    assert.ok(renderer.getSceneWorldBounds()!.max[0] > 4.9);
    assert.equal(renderer.pickRay([4.25,.25,3],[0,0,-1])?.programmaticHandle,first);
    const light = { direction: [0, 0, 1], radiance: [1, 1, 1] };
    const renderShadow = async () => {
      const start = mock.drawCalls.length;
      const result = await renderer.renderWithDirectionalShadow(frame, light);
      assert.equal(result.mode, 'shadow', result.reason ?? '');
      return mock.drawCalls.slice(start).filter(draw => draw.pipeline?.descriptor.label?.startsWith('Terra indexed directional shadow caster'));
    };
    const firstCasters = await renderShadow();
    assert.equal(firstCasters.length, 2);
    assert.equal(firstCasters[1]!.vertex, geometry[0]);
    const shadowBuffers = mock.buffers.length;

    renderer.applyProgrammaticInstanceChanges({ updates: [{ handle: first!, worldMatrix: translate(6) }] });
    const movedCasters = await renderShadow();
    assert.equal(movedCasters.length, 2);
    assert.equal(movedCasters[1]!.model, firstCasters[1]!.model);
    const binding = movedCasters[1]!.model!.entries[0]!.resource as GPUBufferBinding;
    assert.equal(f32At(binding.buffer as MockBuffer, (binding.offset ?? 0) / 4 + 12), 6);

    const [second] = renderer.applyProgrammaticInstanceChanges({
      removes:[first!], creates:[{ id:'drone', meshIndex:0,materialIndex:0,worldMatrix:translate(3) }],
    });
    assert.ok(second!.generation > first!.generation);
    assert.throws(() => renderer.applyProgrammaticInstanceChanges({ removes:[first!] }), /Stale/);
    renderer.applyProgrammaticInstanceChanges({ removes:[second!] });
    assert.equal(renderer.activeDrawCount,1);
    assert.equal(renderer.getInstances().length,1);
    assert.equal((await renderShadow()).length, 1);
    assert.equal(mock.buffers.length, shadowBuffers);
  } finally { mock.resolveLost(); await renderer.dispose(); }
});

test('mixed GPU LOD shares asset levels, updates viewport selection and retains source under its budget', async t => {
  const { createTerraSphere, createTerraPbrMaterial, Node } = await import('../src/terra/render.ts');
  const previousWorker = Object.getOwnPropertyDescriptor(globalThis, 'Worker');
  const preparedCounts: number[][] = [];
  let workersStarted = 0, workersStopped = 0;
  class FakeWorker {
    constructor() { workersStarted++; }
    onmessage: ((event: { data: unknown }) => void) | null = null;
    postMessage(request: { id: number; positions: ArrayBuffer; indices: ArrayBuffer;
      attributes: Record<string, ArrayBuffer>; targetTriangleCounts: number[] }) {
      const source = { positions: new Float32Array(request.positions), indices: new Uint32Array(request.indices),
        attributes: Object.fromEntries(Object.entries(request.attributes).map(([key, bytes]) => [key, new Float32Array(bytes)])) };
      const prepared = prepareAttributeAwareLods(source, { targetTriangleCounts: request.targetTriangleCounts });
      const repacked = repackAttributeAwareLodSetForViewer(prepared);
      preparedCounts.push(prepared.levels.map(level => level.triangleCount));
      const data = structuredClone({ type: 'result', id: request.id, prepared, repacked });
      queueMicrotask(() => this.onmessage?.({ data }));
    }
    terminate() { workersStopped++; }
  }
  Object.defineProperty(globalThis, 'Worker', { configurable: true, value: FakeWorker });
  t.after(() => { if (previousWorker) Object.defineProperty(globalThis, 'Worker', previousWorker); else Reflect.deleteProperty(globalThis, 'Worker'); });
  for (const [maxGpuLodBytes, noUvSeams] of [[1024 * 1024, false], [1, false], [1024 * 1024, true]] as const) {
    const mock = makeMockGpu();
    const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context, format: 'rgba8unorm',
      maxGpuLodBytes, mixedScene: { drawCapacity: 8, instancing: true, gpuFrustumCulling: true, gpuLod: { pixelTolerance: 2 } } });
    const beginEncoder = mock.device.createCommandEncoder.bind(mock.device);
    let computePasses = 0;
    mock.device.createCommandEncoder = descriptor => {
      const encoder = beginEncoder(descriptor);
      const begin = encoder.beginComputePass.bind(encoder);
      encoder.beginComputePass = options => {
        if (options?.label === 'Terra mixed frustum culling') computePasses++;
        return begin(options);
      };
      return encoder;
    };
    const node = new Node('sphere');
    const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 4] as const };
    try {
      const material = createTerraPbrMaterial();
      const sphere = createTerraSphere({ radius: .325, segments: 24, rings: 12 });
      const { positions, normals, indices } = sphere;
      const mesh = noUvSeams ? { positions, normals, indices } : sphere;
      const preparations = preparedCounts.length;
      const asset = await renderer.loadSceneAsset('sphere', { kind: 'programmatic', scene: {
        roots: [node], lights: [], meshes: [mesh], materials: [material],
        meshBindings: [{ node, meshIndex: 0, materialIndex: 0 }],
      } });
      const handles = renderer.applySceneInstanceChanges({ creates: [{ asset, id: 'left' }, { asset, id: 'right' }] });
      renderer.render(frame);
      assert.equal(preparedCounts.length, preparations + 1);
      const counts = preparedCounts.at(-1)!;
      if (noUvSeams) assert.ok(counts.length > 1);
      const used = maxGpuLodBytes === 1 ? counts.slice(0, 1) : counts;
      const indirect = mock.indirectCalls;
      assert.equal(indirect.length, used.length);
      assert.equal(renderer.lastFrameDiagnostics?.instancedBatchCount, used.length);
      assert.deepEqual(indirect.map(draw => draw.offset), used.map((_, i) => 20 * i));
      assert.deepEqual(indirect.map(draw => new Uint32Array(draw.commands.data.buffer)[draw.offset / 4]), used.map(count => count * 3));
      const reduced = mock.buffers.filter(buffer => buffer.label === 'Terra mixed LOD vertices');
      assert.equal(reduced.length, used.length - 1);
      renderer.render(frame);
      assert.equal(computePasses, 1);
      mock.canvas.width += 4;
      renderer.render(frame);
      assert.equal(computePasses, 2);
      const indexBuffers = mock.buffers.filter(buffer => buffer.label === 'Terra mixed LOD indices');
      assert.deepEqual(indexBuffers.map(buffer => buffer.size), used.slice(1).map(count => Math.ceil(count * 3 / 2) * 4));

      const recordings: GPUIndexFormat[][] = [], replays: GPURenderBundle[] = [];
      mock.device.createRenderBundleEncoder = () => {
        const formats: GPUIndexFormat[] = [];
        recordings.push(formats);
        return { setBindGroup() {}, setVertexBuffer() {}, setPipeline() {}, drawIndexedIndirect() {},
          setIndexBuffer(_buffer: GPUBuffer, format: GPUIndexFormat) { formats.push(format); },
          finish() { return {}; },
        } as unknown as GPURenderBundleEncoder;
      };
      const previousEncoder = mock.device.createCommandEncoder.bind(mock.device);
      mock.device.createCommandEncoder = descriptor => {
        const encoder = previousEncoder(descriptor);
        const begin = encoder.beginRenderPass.bind(encoder);
        encoder.beginRenderPass = descriptor => {
          const pass = begin(descriptor);
          pass.executeBundles = bundles => { replays.push(...bundles); };
          return pass;
        };
        return encoder;
      };
      renderer.render(frame);
      const pose = new Float32Array(identity);
      pose[12] = 2;
      renderer.applySceneInstanceChanges({ updates: [{ handle: handles[0]!, worldMatrix: pose }] });
      renderer.render(frame);
      assert.deepEqual(recordings, [used.map((_, i) => i ? 'uint16' : 'uint32')]);
      assert.equal(replays[0], replays[1]);
      pose[0] = -1;
      renderer.applySceneInstanceChanges({ updates: [{ handle: handles[0]!, worldMatrix: pose }] });
      renderer.render(frame);
      assert.equal(recordings.length, 2);
      assert.notEqual(replays[1], replays[2]);
      renderer.applySceneInstanceChanges({ removes: handles });
      if (noUvSeams) {
        const loadVariant = (id: string, vertexNormals: Float32Array) => renderer.loadSceneAsset(id, {
          kind: 'programmatic', scene: { roots: [node], lights: [],
            meshes: [{ positions: positions.slice(), normals: vertexNormals, indices: indices.slice() }],
            materials: [createTerraPbrMaterial({ roughnessFactor: 0.3 })],
            meshBindings: [{ node, meshIndex: 0, materialIndex: 0 }] },
        });
        const source = mock.buffers.filter(buffer => buffer.label === 'Terra static mesh vertices');
        assert.equal(source.length, 1);
        const sibling = await loadVariant('different-material', normals.slice());
        assert.equal(mock.buffers.filter(buffer => buffer.label === 'Terra static mesh vertices').length, 1);
        assert.equal(preparedCounts.length, preparations + 1);
        assert.equal(mock.buffers.filter(buffer => buffer.label === 'Terra mixed LOD vertices').length, reduced.length);
        const changed = await loadVariant('different-normals', normals.map(n => -n));
        assert.equal(preparedCounts.length, preparations + 2);
        const variants = mock.buffers.filter(buffer => buffer.label === 'Terra static mesh vertices');
        assert.equal(variants.length, 2);
        await renderer.releaseSceneAsset(changed);
        assert.equal(variants[1]!.destroyCount, 1);
        await renderer.releaseSceneAsset(asset);
        assert.equal(source[0]!.destroyCount, 0);
        assert.ok(reduced.every(buffer => buffer.destroyCount === 0));
        const placements = renderer.applySceneInstanceChanges({ creates: [{ asset: sibling, id: 'survivor' }] });
        renderer.render(frame);
        assert.equal(renderer.lastFrameDiagnostics?.instancedBatchCount, used.length);
        renderer.applySceneInstanceChanges({ removes: placements });
        await renderer.releaseSceneAsset(sibling);
        assert.equal(source[0]!.destroyCount, 1);
        assert.ok(reduced.every(buffer => buffer.destroyCount === 1));
        const fresh = await loadVariant('reloaded', normals.slice());
        assert.equal(preparedCounts.length, preparations + 3);
        await renderer.releaseSceneAsset(fresh);
      } else {
        await renderer.releaseSceneAsset(asset);
      }
      assert.ok(reduced.every(buffer => buffer.destroyCount === 1));
    } finally {
      mock.resolveLost();
      await renderer.dispose();
    }
  }
  assert.equal(workersStarted, 3);
  assert.equal(workersStopped, workersStarted);
});

test('mixed assets share source meshes inside one load, survive a rejected upload and charge GPU memory only once', async () => {
  const { Node, createTerraSphere } = await import('../src/terra/render.ts');
  const mesh = createTerraSphere({ radius: 1, segments: 24, rings: 12 });
  const meshBytes = mesh.positions.length / 3 * 64 + mesh.indices.length * 4;
  for (const tight of [true, false]) {
    const mock = makeMockGpu();
    const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
      format: 'rgba8unorm', maxSceneGpuBytes: tight ? meshBytes + 4096 : meshBytes * 4,
      mixedScene: { drawCapacity: 4 } });
    const load = (id: string, count: number, scale = 1, signal?: AbortSignal) => {
      const nodes = Array.from({ length: count }, () => new Node());
      return renderer.loadSceneAsset(id, { kind: 'programmatic', scene: { roots: nodes, materials: [{}], lights: [],
        meshes: nodes.map(() => ({ positions: mesh.positions.map(n => n * scale), normals: mesh.normals.slice(), indices: mesh.indices.slice() })),
        meshBindings: nodes.map((node, meshIndex) => ({ node, meshIndex, materialIndex: 0 })) } }, { signal });
    };
    try {
      const first = await load('first', tight ? 1 : 2);
      const source = mock.buffers.filter(buffer => buffer.label === 'Terra static mesh vertices');
      assert.equal(source.length, 1);
      const pop = mock.device.popErrorScope.bind(mock.device);
      let inject = true;
      mock.device.popErrorScope = async () => {
        if (inject) { inject = false; return { message: 'injected validation failure' } as GPUError; }
        return pop();
      };
      await assert.rejects(load('second', 1), /injected validation failure/);
      const controller = new AbortController();
      mock.device.popErrorScope = async () => {
        controller.abort(new Error('cancel staged asset'));
        return pop();
      };
      await assert.rejects(load('second', 1, 1, controller.signal), /cancel staged asset/);
      mock.device.popErrorScope = pop;
      assert.equal(source[0]!.destroyCount, 0);
      const second = await load('second', 1);
      assert.equal(mock.buffers.filter(buffer => buffer.label === 'Terra static mesh vertices').length, 1);
      if (tight) await assert.rejects(load('other', 1, 2), /remaining resource budget/);
      await renderer.releaseSceneAsset(first);
      assert.equal(source[0]!.destroyCount, 0);
      await renderer.releaseSceneAsset(second);
      assert.equal(source[0]!.destroyCount, 1);
      const changed = await load('other', 1, 2);
      await renderer.releaseSceneAsset(changed);
    } finally { await renderer.dispose(); }
  }
});

test('an extended material preserves instancing for the remaining color and shadow draws', async () => {
  const { Node, createTerraBox, createTerraPbrMaterial } = await import('../src/terra/render.ts');
  const { hdrFactorFixture } = await import('./terra-public-hdr-factor-fixture.ts');
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm',
    iorSpecular: 'textured-direct', directLighting: 'bounded', directionalShadow: { mapSize: 64 },
    mixedScene: { drawCapacity: 1001, instancing: true, gpuFrustumCulling: true, gpuLod: {} },
  });
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 4] as const };
  try {
    const node = new Node('box');
    const box = await renderer.loadSceneAsset('box', { kind: 'programmatic', scene: {
      roots: [node], meshes: [createTerraBox()], materials: [createTerraPbrMaterial()], lights: [],
      meshBindings: [{ node, meshIndex: 0, materialIndex: 0 }],
    } });
    const specular = await renderer.loadSceneAsset('specular', { kind: 'glb',
      bytes: hdrFactorFixture('ior-specular', { ior: 1.5, specular: 0.6, clearcoat: 0 }) });
    const boxes = renderer.applySceneInstanceChanges({ creates: Array.from({ length: 1000 }, (_, i) => ({ id: 'box' + i, asset: box })) });
    renderer.render(frame);
    assert.equal(renderer.lastFrameDiagnostics?.colorDrawCalls, 1);

    const [special] = renderer.applySceneInstanceChanges({ creates: [{ id: 'special', asset: specular }] });
    renderer.render(frame, { directionalShadow: { direction: [0, 0, 1], radiance: [1, 1, 1] } });
    assert.equal(renderer.lastFrameDiagnostics?.mixedFrustumCulling, true);
    assert.equal(renderer.lastFrameDiagnostics?.instancedBatchCount, 1);
    assert.equal(renderer.lastFrameDiagnostics?.colorDrawCalls, 2);
    assert.equal(renderer.lastFrameDiagnostics?.mixedShadowCasterDrawCalls, 2);

    renderer.applySceneInstanceChanges({ removes: boxes });
    renderer.render(frame);
    assert.equal(renderer.lastFrameDiagnostics?.colorDrawCalls, 1);
    assert.equal(renderer.lastFrameDiagnostics?.instancedBatchCount, undefined);
    renderer.applySceneInstanceChanges({ removes: [special!], creates: [{ id: 'last-box', asset: box }] });
    renderer.render(frame);
    assert.equal(renderer.lastFrameDiagnostics?.colorDrawCalls, 1);
    assert.equal(renderer.lastFrameDiagnostics?.instancedBatchCount, 1);
  } finally { await renderer.dispose(); }
});

test('mixed visibility tracks actual batches and CPU queries track placed meshes', async () => {
  const { createTerraBox, createTerraPbrMaterial, Node } = await import('../src/terra/render.ts');
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', maxSceneGpuBytes: 4 * 1024 ** 2,
    mixedScene: { drawCapacity: 5000, instancing: true, gpuFrustumCulling: true, gpuLod: {} } });
  const visibility = () => mock.buffers.filter(buffer => buffer.label === 'Terra mixed frustum visible slots');
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 4] as const };
  try {
    const node = new Node('cube');
    const scene = { roots: [node], lights: [], meshes: [createTerraBox()], materials: [createTerraPbrMaterial()],
      meshBindings: [{ node, meshIndex: 0, materialIndex: 0 }] };
    const asset = await renderer.loadSceneAsset('cube', { kind: 'programmatic', scene });
    const [left] = renderer.applySceneInstanceChanges({ creates: [{ id: 'left', asset }] });
    renderer.render(frame);
    assert.deepEqual(visibility().map(buffer => buffer.size), [256]);
    const moved = new Float32Array(identity);
    moved[12] = 4;
    const second = await renderer.loadSceneAsset('other cube', { kind: 'programmatic', scene });
    const [right] = renderer.applySceneInstanceChanges({ creates: [{ id: 'right', asset: second, worldMatrix: moved }] });
    renderer.render(frame);
    assert.deepEqual(visibility().map(buffer => [buffer.size, buffer.destroyCount]), [[256, 1], [512, 0]]);
    assert.equal(renderer.lastFrameDiagnostics?.mixedFrustumCulling, true);
    assert.deepEqual(renderer.getInstances().map(mesh => mesh.sceneInstanceHandle), [left, right]);
    assert.equal(renderer.pickRay([4, 0, 3], [0, 0, -1])?.sceneInstanceHandle, right);
    assert.ok(renderer.getSceneWorldBounds()!.max[0] > 4);
    moved[12] = -3;
    renderer.applySceneInstanceChanges({ updates: [{ handle: right!, worldMatrix: moved }] });
    assert.equal(renderer.pickRay([4, 0, 3], [0, 0, -1]), null);
    assert.equal(renderer.pickRay([-3, 0, 3], [0, 0, -1])?.instanceIndex, 1);
    renderer.applySceneInstanceChanges({ removes: [left!, right!] });
    assert.equal(renderer.getSceneWorldBounds(), null);
    assert.deepEqual(renderer.getInstances(), []);
  } finally { await renderer.dispose(); }
  assert.ok(visibility().every(buffer => buffer.destroyCount === 1));
});

test('mixed shadow fallback includes the sun and six spot lights', async () => {
  const { createTerraBox, createTerraPbrMaterial, Node } = await import('../src/terra/render.ts');
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', directLighting: 'bounded', gltfPunctualLights: true, spotShadow: { mapSize: 64 }, directionalShadow: { mapSize: 64 } });
  try {
    const cube = new Node('cube'), spots = Array.from({ length: 6 }, (_, i) => new Node('spot' + i));
    await renderer.setProgrammaticScene({ roots: [cube, ...spots], meshes: [createTerraBox()], materials: [createTerraPbrMaterial()],
      meshBindings: [{ node: cube, meshIndex: 0, materialIndex: 0 }],
      lights: spots.map(node => ({ kind: 'spot', node, color: [1, 1, 1], intensity: 1 })) });
    const result = await renderer.renderWithMixedShadows({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 4] },
      { direction: [0, 1, 0], radiance: [1, 1, 1] }, { spotNodeIndex: 0 });
    assert.equal(result.mode, 'direct-fallback');
    const buffer = mock.buffers.find(b => b.label === 'Terra static bounded direct-light packet')!;
    assert.equal(f32At(buffer, 0), 7);
  } finally { await renderer.dispose(); }
});

test('instanced mixed scenes above 4096 slots draw through the native visibility pool', async () => {
  const { createTerraBox, createTerraPbrMaterial, Node } = await import('../src/terra/render.ts');
  const mock = makeMockGpu();
  const options = { device: mock.device, context: mock.context, format: 'rgba8unorm' as const };
  const count = 5000;
  Object.defineProperty(mock.device.limits, 'maxComputeWorkgroupsPerDimension', { value: 16 });
  const dispatches: number[][] = [];
  const createEncoder = mock.device.createCommandEncoder.bind(mock.device);
  mock.device.createCommandEncoder = descriptor => {
    const encoder = createEncoder(descriptor);
    const begin = encoder.beginComputePass.bind(encoder);
    encoder.beginComputePass = desc => {
      const pass = begin(desc);
      if (desc?.label === 'Terra mixed frustum culling') pass.dispatchWorkgroups = (x, y = 1) => { dispatches.push([x, y]); };
      return pass;
    };
    return encoder;
  };
  await assert.rejects(createTerraStaticGlbRenderer(mock.canvas, { ...options, mixedScene: { drawCapacity: count } }), /draw limit/);
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { ...options,
    mixedScene: { drawCapacity: count, instancing: true, gpuFrustumCulling: true, gpuLod: {} } });
  try {
    let modelBindings = 0;
    const bind = mock.device.createBindGroup.bind(mock.device);
    mock.device.createBindGroup = descriptor => {
      if (/^Terra mixed scene model \d+$/.test(descriptor.label ?? '')) modelBindings++;
      return bind(descriptor);
    };
    const node = new Node('box');
    const asset = await renderer.loadSceneAsset('box', { kind: 'programmatic', scene: {
      roots: [node], lights: [], meshes: [createTerraBox()], materials: [createTerraPbrMaterial()],
      meshBindings: [{ node, meshIndex: 0, materialIndex: 0 }],
    } });
    const handles = renderer.applySceneInstanceChanges({ creates: Array.from({ length: count }, (_, i) => ({ id: String(i), asset })) });
    renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 4] });
    assert.equal(renderer.activeDrawCount, count);
    assert.equal(renderer.lastFrameDiagnostics?.instancedBatchCount, 1);
    assert.equal(modelBindings, 0);
    assert.deepEqual(dispatches, [[16, 5]]);
    assert.equal(f32At(mock.buffers.find(b => b.label === 'Terra mixed frustum camera planes')!, 67), 79);
    renderer.applySceneInstanceChanges({ removes: handles });
    await renderer.releaseSceneAsset(asset);
  } finally { mock.resolveLost(); await renderer.dispose(); }
});

test('mixed visibility binds the matching vertex slot range for each indirect batch and LOD', async () => {
  const { createMixedSceneFrustum } = await import('../src/terra/renderer/static/static-renderer-mixed-frustum.ts');
  const { device } = makeMockGpu();
  const layout = device.createBindGroupLayout({ entries: [] });
  const visibility = createMixedSceneFrustum(device, 8, 256, layout, 1, true);
  const buffer = device.createBuffer({ size: 2048, usage: GPUBufferUsage.STORAGE });
  try {
    visibility.prepare(buffer, buffer);
    const level = { vertex: buffer, index: buffer, indexFormat: 'uint32' as const, indexCount: 6, objectSpaceErrorBound: 0 };
    const source = { indexCount: 6, mixedLod: { bounds: [-1,-1,-1,1,1,1], levels: [level, { ...level, indexCount: 3, objectSpaceErrorBound: 1 }] } };
    assert.ok(visibility.setBatches([{ first: 0, count: 3, source }, { first: 3, count: 2, source }]));
    const encoder = device.createCommandEncoder();
    const projection = new Float32Array(identity);
    let dispatches = 0;
    const begin = encoder.beginComputePass.bind(encoder);
    encoder.beginComputePass = descriptor => {
      const compute = begin(descriptor);
      compute.dispatchWorkgroups = () => { dispatches++; };
      return compute;
    };
    assert.ok(visibility.encode(encoder, projection, 800, 600));
    visibility.markSubmitted();
    assert.ok(visibility.encode(encoder, projection, 800, 600));
    assert.equal(dispatches, 1);
    projection[12] = 0.25;
    assert.ok(visibility.encode(encoder, projection, 800, 600));
    assert.equal(dispatches, 2, 'a reused camera buffer can change in place');
    const pass = encoder.beginRenderPass({ colorAttachments: [] });
    const ranges: number[][] = [];
    pass.setVertexBuffer = (slot, slots, offset = 0, size) => {
      assert.ok(slots && (slots.usage & GPUBufferUsage.VERTEX));
      ranges.push([slot, offset, size!]);
    };
    for (const batch of [0, 1]) for (const lod of [0, 1]) visibility.draw(pass, batch, lod, 1);
    const alignment = device.limits.minStorageBufferOffsetAlignment;
    assert.deepEqual(ranges, [[1,0,12], [1,alignment,12], [1,2*alignment,8], [1,3*alignment,8]]);
    pass.end();
  } finally { visibility.dispose(); buffer.destroy(); }
});

test('mixed frustum dispatches only for new visibility and draws separate indirect instance ranges', async () => {
  const { createTerraBox, createTerraPbrMaterial, Node } = await import('../src/terra/render.ts');
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context, format: 'rgba8unorm',
    mixedScene: { drawCapacity: 8, instancing: true, gpuFrustumCulling: true } });
  const createEncoder = mock.device.createCommandEncoder.bind(mock.device);
  const workgroups: number[] = [];
  mock.device.createCommandEncoder = descriptor => {
    const encoder = createEncoder(descriptor);
    const begin = encoder.beginComputePass.bind(encoder);
    encoder.beginComputePass = computeDescriptor => {
      const pass = begin(computeDescriptor);
      if (computeDescriptor?.label === 'Terra mixed frustum culling') {
        pass.dispatchWorkgroups = count => { workgroups.push(count); };
      }
      return pass;
    };
    return encoder;
  };
  const projection = new Float32Array(identity);
  const frame = { viewProjectionMatrix: projection, cameraPosition: [0, 0, 3] as const };
  try {
    const load = (id: string) => {
      const node = new Node(id);
      return renderer.loadSceneAsset(id, { kind: 'programmatic', scene: {
        roots: [node], lights: [], meshes: [createTerraBox()], materials: [createTerraPbrMaterial()],
        meshBindings: [{ node, meshIndex: 0, materialIndex: 0 }],
      } });
    };
    const a = await load('a'), b = await load('b');
    const [near] = renderer.applySceneInstanceChanges({ creates: [
      { id: 'a1', asset: a }, { id: 'a2', asset: a }, { id: 'b1', asset: b },
    ] });
    renderer.render(frame);
    assert.equal(renderer.lastFrameDiagnostics?.mixedFrustumCulling, true);
    assert.equal(renderer.lastFrameDiagnostics?.submittedTriangleInstances, null);
    assert.equal(renderer.lastFrameDiagnostics?.colorDrawCalls, 2);
    assert.deepEqual(workgroups, [2]);
    const indirect = mock.indirectCalls.slice(-2);
    assert.deepEqual(indirect.map(call => call.offset), [0, 20]);
    const args = new Uint32Array(indirect[0]!.commands.data.buffer);
    assert.deepEqual(Array.from(args.slice(0, 10)), [36, 0, 0, 0, 0, 36, 0, 0, 0, 0]);
    const range = (call: typeof indirect[number]) => call.model!.entries[1]!.resource as GPUBufferBinding;
    assert.equal(range(indirect[0]!).offset, 0);
    assert.equal(range(indirect[0]!).size, 8);
    assert.equal(range(indirect[1]!).offset, mock.device.limits.minStorageBufferOffsetAlignment);
    assert.equal(range(indirect[1]!).size, 4);

    renderer.render(frame);
    assert.deepEqual(workgroups, [2]);
    const moved = new Float32Array(identity);
    moved[12] = 2;
    renderer.applySceneInstanceChanges({ updates: [{ handle: near!, worldMatrix: moved }] });
    renderer.render(frame);
    assert.deepEqual(workgroups, [2, 2]);

    const submit = mock.device.queue.submit.bind(mock.device.queue);
    projection[12] = 0.25;
    mock.device.queue.submit = () => { throw new Error('submission rejected'); };
    assert.throws(() => renderer.render(frame), /submission rejected/);
    mock.device.queue.submit = submit;
    renderer.render(frame);
    assert.deepEqual(workgroups, [2, 2, 2, 2]);

    projection[0] = projection[3] = 3e38;
    renderer.render(frame);
    assert.equal(renderer.lastFrameDiagnostics?.mixedFrustumCulling, undefined);
    assert.equal(renderer.lastFrameDiagnostics?.submittedTriangleInstances, 36);
    assert.deepEqual(workgroups, [2, 2, 2, 2]);
  } finally {
    mock.resolveLost();
    await renderer.dispose();
  }
});

test('mixed directional shadows draw every source caster and cache successful submissions', async () => {
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm', directionalShadow: { mapSize: 64 },
    mixedScene: { drawCapacity: 8, instancing: true, gpuFrustumCulling: true },
  });
  const casterInstanceCounts: number[] = [];
  const createEncoder = mock.device.createCommandEncoder.bind(mock.device);
  mock.device.createCommandEncoder = descriptor => {
    const encoder = createEncoder(descriptor);
    const begin = encoder.beginRenderPass.bind(encoder);
    encoder.beginRenderPass = options => {
      const pass = begin(options);
      if (options.label === 'Terra mixed directional shadow casters') {
        const drawIndexed = pass.drawIndexed.bind(pass);
        pass.drawIndexed = (indexCount, instanceCount, firstIndex, baseVertex, firstInstance) => {
          casterInstanceCounts.push(instanceCount ?? 1);
          drawIndexed(indexCount, instanceCount, firstIndex, baseVertex, firstInstance);
        };
      }
      return pass;
    };
    return encoder;
  };
  const projection = new Float32Array(identity);
  const frame = { viewProjectionMatrix: projection, cameraPosition: [0, 0, 4] as const };
  const sun = { direction: [1, 1, 0], radiance: [2, 2, 2] } as const;
  const worldMatrix = new Float32Array(identity);
  worldMatrix[12] = 4;
  try {
    const asset = await renderer.loadSceneAsset('masked', { kind: 'glb', bytes: buildStaticRendererGlb({ alphaMode: 'MASK' }) });
    const [, blocker] = renderer.applySceneInstanceChanges({ creates: [
      { asset, id: 'receiver' }, { asset, id: 'offscreen-caster', worldMatrix },
    ] });
    renderer.render(frame, { directionalShadow: sun });
    assert.deepEqual(casterInstanceCounts, [2, 2]);
    assert.equal(renderer.lastFrameDiagnostics?.mixedShadowCasterDrawCalls, 2);
    assert.equal(renderer.lastFrameDiagnostics?.mixedFrustumCulling, true);
    assert.ok(mock.drawCalls.slice(-2).every(draw => draw.pipeline?.descriptor.fragment), 'Both MASK windings retain alpha testing');

    projection[12] = 0.25;
    renderer.render(frame, { directionalShadow: { ...sun, radiance: [1, 1, 1] } });
    assert.equal(renderer.lastFrameDiagnostics?.mixedShadowCasterDrawCalls, 0);
    assert.deepEqual(casterInstanceCounts, [2, 2]);
    assert.throws(() => renderer.render(frame, { directionalShadow: sun, directLights: [] }), /directLighting/);

    worldMatrix[12] = 5;
    renderer.applySceneInstanceChanges({ updates: [{ handle: blocker!, worldMatrix }] });
    const submit = mock.device.queue.submit.bind(mock.device.queue);
    mock.device.queue.submit = () => { throw new Error('submission rejected'); };
    assert.throws(() => renderer.render(frame, { directionalShadow: sun }), /submission rejected/);
    mock.device.queue.submit = submit;
    renderer.render(frame, { directionalShadow: sun });
    assert.equal(casterInstanceCounts.length, 6);
    const result = await renderer.renderWithDirectionalShadow(frame, { ...sun, direction: [1, 2, 0] });
    assert.equal(result.mode, 'shadow');
    assert.deepEqual(casterInstanceCounts, Array(8).fill(2));
  } finally {
    mock.resolveLost();
    await renderer.dispose();
  }
});

test('mixed canvas frames reuse unchanged GPU inputs and pick up mutations in caller arrays', async () => {
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', mixedScene: { drawCapacity: 8, instancing: true }, directLighting: 'bounded' });
  const writes: string[] = [];
  const write = mock.device.queue.writeBuffer.bind(mock.device.queue);
  mock.device.queue.writeBuffer = (buffer, offset, data, dataOffset, size) => {
    writes.push(buffer.label);
    write(buffer, offset, data, dataOffset, size);
  };
  let views = 0;
  const makeCanvasTexture = () => ({ createView() { views++; return {}; } }) as GPUTexture;
  let canvasTexture = makeCanvasTexture();
  mock.context.getCurrentTexture = () => canvasTexture;

  const projection = new Float32Array(identity);
  const camera: [number, number, number] = [0, 0, 4];
  const irradiance: [number, number, number] = [1, 2, 3];
  const options = { directLights: [{ kind: 'directional' as const, light: { directionToLight: [0, 0, 1] as const, irradiance } }] };
  const sceneLabel = 'Terra static scene uniforms', lightLabel = 'Terra static bounded direct-light packet';
  try {
    const frame = { viewProjectionMatrix: projection, cameraPosition: camera };
    renderer.render(frame, options);
    renderer.render(frame, options);
    assert.equal(views, 1);
    assert.deepEqual(writes, [sceneLabel, lightLabel]);
    writes.length = 0;
    canvasTexture = makeCanvasTexture();
    projection[12] = 0.125;
    renderer.render(frame, options);
    assert.equal(views, 2);
    assert.deepEqual(writes, [sceneLabel]);
    assert.equal(f32At(mock.buffers.find(buffer => buffer.label === sceneLabel)!, 12), 0.125);
    writes.length = 0;
    camera[2] = 5;
    irradiance[1] = 6;
    renderer.render(frame, options);
    assert.deepEqual(writes, [sceneLabel, lightLabel]);
    writes.length = 0;
    renderer.render(frame, { directLights: [] });
    renderer.render(frame, options);
    assert.deepEqual(writes, [lightLabel, lightLabel]);
    const packet = mock.buffers.find(buffer => buffer.label === lightLabel)!;
    assert.equal(f32At(packet, 13), 6);
  } finally {
    mock.resolveLost();
    await renderer.dispose();
  }
});

test('node placements share ancestor uploads, skip static frames and restore an affine CPU pose on fallback', async () => {
  const { createTerraBox, createTerraPbrMaterial, Node } = await import('../src/terra/render.ts');
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', mixedScene: { drawCapacity: 65, instancing: true, gpuFrustumCulling: true } });
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 4] as const };
  const writes: [string, number][] = [];
  const write = mock.device.queue.writeBuffer.bind(mock.device.queue);
  mock.device.queue.writeBuffer = (buffer, off, data, start, size) => {
    if (buffer.label.startsWith('Terra node')) writes.push([buffer.label, size ?? data.byteLength]);
    write(buffer, off, data, start, size);
  };
  try {
    const mesh = new Node();
    const asset = await renderer.loadSceneAsset('box', { kind: 'programmatic', scene: {
      roots: [mesh], lights: [], meshes: [createTerraBox()], materials: [createTerraPbrMaterial()],
      meshBindings: [{ node: mesh, meshIndex: 0, materialIndex: 0 }],
    } });
    const parent = new Node().setLocalTRS(1, 0, 0, 0, 0, 0, 1);
    const nodes = Array.from({ length: 65 }, (_, i) => {
      const node = new Node().setLocalTRS(i + 1, 0, 0, 0, 0, 0, 1);
      parent.add(node);
      return node;
    });
    const handles = renderer.applySceneInstanceChanges({ creates: nodes.map((node, i) => ({ id: String(i), node, asset })) });
    assert.throws(() => renderer.applySceneInstanceChanges({ updates: [{ handle: handles[0]!, worldMatrix: identity }] }), /bound scene node/);
    renderer.render(frame);
    assert.deepEqual(writes, [['Terra node rotations', 66*16], ['Terra node translations and scales', 66*16]]);
    writes.length = 0;
    renderer.render(frame);
    assert.deepEqual(writes, []);
    parent.setLocalTRS(1, 0, 0, 0, 0, 1, 0);
    renderer.render(frame);
    assert.deepEqual(writes, [['Terra node rotations', 16]]);
    assert.equal(renderer.getInstances()[0]!.worldMatrix[12], 0);
    const next = new Node().setLocalTRS(5, 0, 0, 0, 0, 0, 1);
    next.add(nodes[0]!);
    renderer.render(frame);
    assert.equal(renderer.getInstances()[0]!.worldMatrix[12], 6);
    const affine = Float32Array.from(identity);
    affine[0] = -2; affine[4] = 0.5;
    next.setLocalMatrix(affine);
    renderer.render(frame);
    const models = mock.buffers.find(buf => buf.label === 'Terra mixed scene models')!;
    assert.equal(f32At(models, 0), -2);
    assert.equal(f32At(models, 4), 0.5);
    assert.equal(f32At(models, 32), -1);
    writes.length = 0;
    parent.setLocalTRS(1, 0, 0, 0, 1, 0, 0);
    renderer.render(frame);
    assert.deepEqual(writes, [['Terra node rotations', 16]], 'the affine placement leaves its siblings on the GPU');
    renderer.applySceneInstanceChanges({ removes: [handles[0]!], creates: [{ id: '0', asset }] });
    renderer.render(frame);
    assert.equal(f32At(models, 0), 1);
    assert.equal(f32At(models, 32), 1);
  } finally { mock.resolveLost(); await renderer.dispose(); }
});

test('node hierarchy bounds the CPU trial and restores both GPU channels after a slower split', async () => {
  const { Node } = await import('../src/terra/render.ts');
  const { createNodeHierarchy } = await import('../src/terra/renderer/static/static-renderer-node-hierarchy.ts');
  const mock = makeMockGpu();
  const count = 2240;
  const nodes = Array.from({ length: count }, (_, i) => new Node().setLocalTRS(i, 0, 0, 0, 0, 0, 1));
  const models = mock.device.createBuffer({ size: count * 256, usage: GPUBufferUsage.STORAGE });
  const targets = new Map(nodes.map((node, slot) => {
    const handle = { kind: 'instance', id: String(slot), generation: slot + 1 } as const;
    return [handle, { node, handle, slot, worldMatrix: new Float32Array(16) }] as const;
  }));
  const budget = { maxSceneCpuBytes: 1e7, maxSceneGpuBytes: 1e7, maxSceneTextureBytes: 0 };
  const make = () => createNodeHierarchy(mock.device, models, 256, targets, budget)!;
  const owner = make();
  const marked: number[] = [];
  let time = 0;
  const step = (ms: number) => {
    time += ms;
    nodes.forEach((node, i) => node.setLocalTRS(i, time, 0, 0, 0, 0, 1));
    assert.ok(owner.sync(slot => marked.push(slot), time));
  };
  try {
    assert.ok(owner.sync());
    const translations = mock.buffers.find(b => b.label === 'Terra node translations and scales')!;
    const rotations = mock.buffers.find(b => b.label === 'Terra node rotations')!;
    for (let i = 0; i < 49; i++) step(i % 3 === 0 ? 17 : 1);
    const start = count - owner.cpuPlacements.length;
    assert.ok(start >= 64 && start < count && start % 64 === 0);
    assert.ok((count - start) * 256 <= 512 * 1024);
    assert.deepEqual(marked, nodes.slice(start).map((_, i) => i + start));
    assert.equal(f32At(translations, (start - 1) * 4 + 1), time);
    assert.notEqual(f32At(translations, start * 4 + 1), time);
    nodes[count - 1]!.setLocalTRS(7, 9, 0, 0, 0, 0.6, 0.8);
    for (let i = 0; i < 49; i++) {
      time += 12;
      nodes.forEach((node, j) => { if (j < count - 1) node.setLocalTRS(j, time, 0, 0, 0, 0, 1); });
      assert.ok(owner.sync(slot => marked.push(slot), time));
    }
    assert.equal(owner.cpuPlacements.length, 0);
    assert.equal(f32At(translations, (count - 1) * 4), 7);
    assert.equal(f32At(rotations, (count - 1) * 4 + 2), Math.fround(0.6));
    assert.equal(f32At(translations, (count - 2) * 4 + 1), time);
  } finally { owner.dispose(); models.destroy(); mock.resolveLost(); }
});

test('shared node streams keep independent row orders, upload retries and lifetimes', async () => {
  const { createTerraBox, createTerraPbrMaterial, Node } = await import('../src/terra/render.ts');
  const nodes = Array.from({ length: 96 }, (_, i) => new Node().setLocalTRS(i, 0, 0, 0, 0, 0, 1));
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 4] as const };
  const make = async (ordered: typeof nodes) => {
    const mock = makeMockGpu();
    const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
      format: 'rgba8unorm', mixedScene: { drawCapacity: nodes.length, instancing: true, gpuFrustumCulling: true } });
    const dispose = async () => { mock.resolveLost(); await renderer.dispose(); };
    try {
      const mesh = new Node();
      const asset = await renderer.loadSceneAsset('box', { kind: 'programmatic', scene: {
        roots: [mesh], lights: [], meshes: [createTerraBox()], materials: [createTerraPbrMaterial()],
        meshBindings: [{ node: mesh, meshIndex: 0, materialIndex: 0 }],
      } });
      renderer.applySceneInstanceChanges({ creates: ordered.map((node, i) => ({ id: String(i), node, asset })) });
      const draw = () => renderer.render(frame);
      draw();
      const rotations = mock.buffers.find(b => b.label === 'Terra node rotations')!;
      const translations = mock.buffers.find(b => b.label === 'Terra node translations and scales')!;
      const original = mock.device.queue.writeBuffer.bind(mock.device.queue);
      let reject = false;
      mock.device.queue.writeBuffer = (buffer, ...args) => {
        if (reject && buffer === translations) throw new Error('placement rejected');
        original(buffer, ...args);
      };
      return { dispose, draw, translations, rotations, reject: (value: boolean) => { reject = value; } };
    } catch (error) { await dispose(); throw error; }
  };
  const first = await make(nodes);
  let disposed = false;
  try {
    const second = await make(nodes.slice().reverse());
    try {
      nodes.forEach((node, i) => node.setLocalTRS(i + 100, i, 0, 0, 0, 0.6, 0.8));
      first.draw();
      second.reject(true);
      assert.throws(second.draw, /placement rejected/);
      nodes[0]!.setLocalTRS(7, 0, 0, 0, 0, -0.6, 0.8);
      second.reject(false);
      second.draw();
      assert.equal(f32At(first.translations, 0), 100);
      assert.equal(f32At(second.translations, 95 * 4), 7);
      assert.equal(f32At(second.rotations, 95 * 4 + 2), Math.fround(-0.6));
      for (let i = 1; i < 96; i++) {
        assert.equal(f32At(second.translations, (95 - i) * 4), i + 100);
        assert.equal(f32At(second.rotations, (95 - i) * 4 + 2), Math.fround(0.6));
      }
      await first.dispose();
      disposed = true;
      nodes[2]!.setLocalTRS(44, 0, 0, 0, 0, 0, 1);
      second.draw();
      assert.equal(f32At(second.translations, 93 * 4), 44);
      assert.equal(f32At(second.rotations, 93 * 4 + 3), 1);
    } finally { await second.dispose(); }
  } finally { if (!disposed) await first.dispose(); }
});

test('sparse node edits combine channels, retry uploads, and preserve the original budget fallback', async () => {
  const { Node } = await import('../src/terra/render.ts');
  const { createNodeHierarchy } = await import('../src/terra/renderer/static/static-renderer-node-hierarchy.ts');
  const count = 4096;
  const nodes = Array.from({ length: count }, (_, i) => new Node().setLocalTRS(i, 0, 0, 0, 0, 0, 1));
  const targets = new Map(nodes.map((node, slot) => {
    const handle = { kind: 'instance', id: String(slot), generation: slot + 1 } as const;
    return [handle, { node, handle, slot, worldMatrix: new Float32Array(16) }] as const;
  }));
  const mock = makeMockGpu();
  const models = mock.device.createBuffer({ size: count * 256, usage: GPUBufferUsage.STORAGE });
  const make = (gpu: number, cpu = 1e7) => createNodeHierarchy(mock.device, models, 256, targets, {
    maxSceneCpuBytes: cpu, maxSceneGpuBytes: gpu, maxSceneTextureBytes: 0, maxDrawCount: count,
  })!;
  const baseGpu = count * 44;
  const limited = make(baseGpu);
  const cpuLimited = make(1e7, limited.cpuBytes);
  const full = make(1e7);
  const write = mock.device.queue.writeBuffer.bind(mock.device.queue);
  const writes: [string, number][] = [];
  let reject = false;
  mock.device.queue.writeBuffer = (buffer, off, data, start, size) => {
    if (reject && buffer.label === 'Terra sparse node edits') throw Error('packet rejected');
    writes.push([buffer.label, size ?? data.byteLength]);
    write(buffer, off, data, start, size);
  };
  const upload = (h: typeof full) => {
    writes.length = 0;
    assert.ok(h.sync());
    const encoder = mock.device.createCommandEncoder();
    assert.ok(h.encode(encoder));
    mock.device.queue.submit([encoder.finish()]);
    h.submitted();
    return writes;
  };
  const label = 'Terra node translations and scales';
  const packet = () => mock.buffers.find(b => b.label === 'Terra sparse node edits');
  try {
    assert.equal(cpuLimited.gpuBytes, baseGpu);
    assert.ok(full.gpuBytes > baseGpu && full.cpuBytes > limited.cpuBytes);
    for (const h of [limited, cpuLimited, full]) upload(h);
    for (let i = 0; i < 64; i++) nodes[i]!.setLocalTRS(i, 5, 0, 0, 0, 0, 1);
    nodes[count - 1]!.setLocalTRS(0, 5, 0, 0, 0, 0, 1);
    assert.deepEqual(upload(full), [[label, 64 * 16], [label, 16]]);
    assert.equal(packet(), undefined, 'two direct writes do not allocate a packet');
    for (let i = 63; i >= 0; i--) {
      const row = i * 65;
      nodes[row]!.setLocalTRS(1, i, 0, 0, 0, 0.6, 0.8);
      nodes[row]!.setLocalTRS(2, i, 0, 0, 0, 1, 0);
    }
    for (const h of [limited, cpuLimited]) {
      upload(h);
      assert.equal(writes.length, 2);
      assert.equal(packet(), undefined);
    }
    reject = true;
    assert.throws(() => full.sync(), /packet rejected/);
    reject = false;
    nodes[0]!.setLocalTRS(123, 10, 0, 0, 0, 1, 0);
    assert.deepEqual(upload(full), [['Terra sparse node edits', 4 + 128 * 20]]);
    const edits = packet()!;
    assert.equal(edits.size, full.gpuBytes - baseGpu);
    const words = new DataView(edits.data.buffer, edits.data.byteOffset, edits.data.length);
    assert.equal(words.getUint32(0, true), 128);
    assert.equal(words.getUint32(4, true), 0);
    assert.equal(words.getUint32(4 + 64 * 20, true), 0x80000000);
    assert.equal(words.getFloat32(8 + 64 * 20, true), 123);
    assert.equal(full.encode(mock.device.createCommandEncoder()), false);
    nodes.forEach((node, i) => node.setLocalTRS(i, 9, 0, 0, 0, 0, 1));
    // All translations changed but only 64 rotations were reset.
    assert.deepEqual(upload(full), [[label, count * 16], ['Terra sparse node edits', 4 + 64 * 20]]);
    nodes.forEach((node, i) => node.setLocalTRS(i, 10, 0, 0, 1, 0, 0));
    assert.deepEqual(upload(full), [['Terra node rotations', count * 16], [label, count * 16]]);
  } finally {
    limited.dispose(); cpuLimited.dispose(); full.dispose();
    models.destroy(); mock.resolveLost();
  }
  assert.equal(packet()?.destroyCount, 1);
});

test('node uploads split distant edits, retry failed writes and ignore unrelated animation', async () => {
  const { createTerraBox, createTerraPbrMaterial, Node } = await import('../src/terra/render.ts');
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', mixedScene: { drawCapacity: 513, instancing: true, gpuFrustumCulling: true } });
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 4] as const };
  try {
    const mesh = new Node();
    const asset = await renderer.loadSceneAsset('box', { kind: 'programmatic', scene: {
      roots: [mesh], lights: [], meshes: [createTerraBox()], materials: [createTerraPbrMaterial()],
      meshBindings: [{ node: mesh, meshIndex: 0, materialIndex: 0 }],
    } });
    const nodes = Array.from({ length: 513 }, (_, i) => new Node().setLocalTRS(i, 0, 0, 0, 0, 0, 1));
    renderer.applySceneInstanceChanges({ creates: nodes.map((node, i) => ({ id: String(i), node, asset })) });
    renderer.render(frame);
    const placements = mock.buffers.find(buf => buf.label === 'Terra node translations and scales')!;
    const writes: number[][] = [];
    const write = mock.device.queue.writeBuffer.bind(mock.device.queue);
    let fail = false;
    mock.device.queue.writeBuffer = (buffer, off, data, start, size) => {
      if (buffer.label === placements.label) {
        writes.push([off, size ?? data.byteLength]);
        if (fail && off) throw new Error('upload interrupted');
      }
      write(buffer, off, data, start, size);
    };
    const move = (i: number, x: number) => nodes[i]!.setLocalTRS(x, 0, 0, 0, 0, 0, 1);
    move(512, 81);
    move(0, 21);
    move(0, 42);
    renderer.render(frame);
    assert.deepEqual(writes, [[0, 16], [512 * 16, 16]]);
    assert.equal(f32At(placements, 0), 42);
    assert.equal(f32At(placements, 512 * 4), 81);
    fail = true;
    move(0, 11);
    move(512, 12);
    assert.throws(() => renderer.render(frame), /upload interrupted/);
    fail = false;
    renderer.render(frame);
    assert.equal(f32At(placements, 0), 11);
    assert.equal(f32At(placements, 512 * 4), 12);
    move(17, 107);
    const unrelated = new Node();
    for (let i = 0; i < 128; i++) unrelated.setLocalTRS(i, 0, 0, 0, 0, 0, 1);
    renderer.render(frame);
    assert.equal(f32At(placements, 17 * 4), 107);
    writes.length = 0;
    unrelated.setLocalTRS(200, 0, 0, 0, 0, 0, 1);
    renderer.render(frame);
    assert.deepEqual(writes, []);
  } finally { mock.resolveLost(); await renderer.dispose(); }
});

test('mixed GPU poses upload bases once, run before visibility and release recycled slots', async () => {
  const { createTerraBox, createTerraPbrMaterial, Node } = await import('../src/terra/render.ts');
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', mixedScene: { drawCapacity: 8, instancing: true, gpuFrustumCulling: true } });
  const passes: string[] = [];
  const begin = mock.device.createCommandEncoder.bind(mock.device);
  mock.device.createCommandEncoder = (...args) => {
    const encoder = begin(...args);
    const compute = encoder.beginComputePass.bind(encoder);
    encoder.beginComputePass = desc => { passes.push(desc?.label ?? ''); return compute(desc); };
    return encoder;
  };
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 4] as const };
  const node = new Node('cube');
  const buffer = mock.device.createBuffer({ size: 96, usage: GPUBufferUsage.STORAGE });
  try {
    const asset = await renderer.loadSceneAsset('cube', { kind: 'programmatic', scene: {
      roots: [node], lights: [], meshes: [createTerraBox()], materials: [createTerraPbrMaterial()],
      meshBindings: [{ node, meshIndex: 0, materialIndex: 0 }],
    } });
    const base = new Float32Array(identity);
    base[0] = -2; base[12] = 7;
    const [a, b] = renderer.applySceneInstanceChanges({ creates: [
      { id: 'a', asset, worldMatrix: base }, { id: 'b', asset },
    ] });
    await assert.rejects(renderer.bindSceneInstanceGpuPoses([a!, a!], { buffer }), /distinct/);
    await assert.rejects(renderer.bindSceneInstanceGpuPoses([a!, b!], { buffer, byteOffset: 80 }), /range/);
    const binding = await renderer.bindSceneInstanceGpuPoses([b!, a!], { buffer, byteOffset: 12, byteStride: 32 });
    assert.throws(() => renderer.getSceneWorldBounds(), /worldBounds/);
    assert.throws(() => renderer.getInstances(), /CPU-authored/);
    assert.throws(() => renderer.pickRay([0, 0, 3], [0, 0, -1]), /CPU-authored/);
    const targets = mock.buffers.find(buf => buf.label === 'Terra GPU pose targets')!;
    const slots = new Uint32Array(targets.data.buffer);
    assert.deepEqual([slots[0], slots[1], slots[36], slots[37]], [1, 3, 0, 11]);
    assert.equal(f32At(targets, 36 + 4), -2);
    assert.equal(f32At(targets, 36 + 4 + 12), 7);
    assert.equal(f32At(targets, 36 + 20), -.5);
    assert.throws(() => renderer.applySceneInstanceChanges({ updates: [{ handle: a!, worldMatrix: identity }] }), /GPU pose/);
    renderer.render(frame);
    renderer.render(frame);
    assert.deepEqual(passes, ['Terra GPU instance poses', 'Terra mixed frustum culling',
      'Terra GPU instance poses', 'Terra mixed frustum culling']);
    renderer.applySceneInstanceChanges({ removes: [b!], creates: [{ id: 'b', asset }] });
    assert.equal(slots[0], 0xffffffff, 'the removed input cannot overwrite its replacement');
    assert.equal(slots[36], 0, 'surviving input keeps its original source record');
    binding.dispose();
    binding.dispose();
    assert.equal(targets.destroyCount, 1);
    passes.length = 0;
    renderer.render(frame);
    assert.deepEqual(passes, ['Terra mixed frustum culling']);
    const models = mock.buffers.find(buf => buf.label === 'Terra mixed scene models')!;
    assert.equal(f32At(models, 0), -2);
    assert.equal(f32At(models, 12), 7);
    renderer.applySceneInstanceChanges({ updates: [{ handle: a!, worldMatrix: identity }] });
    await assert.rejects(renderer.bindSceneInstanceGpuPoses([b!], { buffer }), /live rigid/);
    const bounded = await renderer.bindSceneInstanceGpuPoses([a!], { buffer, worldBounds: { min: [2, 1, 1], max: [9, 8, 7] } });
    assert.deepEqual(renderer.getSceneWorldBounds()!.max, [9, 8, 7]);
    bounded.dispose();
  } finally { buffer.destroy(); mock.resolveLost(); await renderer.dispose(); }
});

test('mixed pose uploads preserve atomic updates and only bridge CPU-owned rows', async () => {
  const { createTerraBox, createTerraPbrMaterial, Node } = await import('../src/terra/render.ts');
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', mixedScene: { drawCapacity: 80, instancing: true } });
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 4] as const };
  try {
    const node = new Node('box');
    const asset = await renderer.loadSceneAsset('box', { kind: 'programmatic', scene: {
      roots: [node], lights: [], meshes: [createTerraBox()], materials: [createTerraPbrMaterial()],
      meshBindings: [{ node, meshIndex: 0, materialIndex: 0 }],
    } });
    const handles = renderer.applySceneInstanceChanges({ creates: Array.from({ length: 72 }, (_, i) => ({ id: String(i), asset })) });
    const updates = handles.map((handle, i) => {
      const worldMatrix = Float32Array.from(identity);
      worldMatrix[0] = 2; worldMatrix[12] = i;
      return { handle, worldMatrix };
    });
    renderer.applySceneInstanceChanges({ updates });
    renderer.render(frame);
    const models = mock.buffers.find(buf => buf.label === 'Terra mixed scene models')!;
    const stride = mock.device.limits.minUniformBufferOffsetAlignment / 4;
    for (let i = 0; i < handles.length; i++) {
      assert.equal(f32At(models, stride * i + 12), i);
      assert.equal(f32At(models, stride * i + 16), 0.5);
    }
    const before = models.data.slice();
    for (const update of updates) update.worldMatrix[0] = 3;
    updates.at(-1)!.worldMatrix[0] = 0;
    assert.throws(() => renderer.applySceneInstanceChanges({ updates }), /singular/);
    renderer.render(frame);
    assert.deepEqual(models.data, before);
    assert.equal(renderer.getInstances()[0]!.worldMatrix[0], 2);

    updates[0]!.worldMatrix[0] = -3;
    updates[1]!.worldMatrix[0] = 2;
    updates[1]!.worldMatrix[12] = 55;
    updates.at(-1)!.worldMatrix[0] = 3;
    renderer.applySceneInstanceChanges({ updates: [...updates].reverse() });
    // A translation before rendering must preserve a preceding full-model change.
    updates[0]!.worldMatrix[12] = 91;
    renderer.applySceneInstanceChanges({ updates: [updates[0]!] });
    renderer.render(frame);
    assert.equal(f32At(models, 0), -3);
    assert.equal(f32At(models, 12), 91);
    assert.equal(f32At(models, 16), Math.fround(-1 / 3));
    assert.equal(f32At(models, stride + 12), 55);
    assert.equal(f32At(models, stride * 71 + 16), Math.fround(1 / 3));
    assert.equal(renderer.lastFrameDiagnostics?.instancedBatchCount, 2);

    const writes: number[][] = [];
    const write = mock.device.queue.writeBuffer.bind(mock.device.queue);
    mock.device.queue.writeBuffer = (buffer, offset, data, dataOffset, size) => {
      if (buffer.label === 'Terra mixed scene models') writes.push([offset, size ?? data.byteLength]);
      write(buffer, offset, data, dataOffset, size);
    };
    const even = updates.filter((_, i) => i % 2 === 0);
    const moveEven = () => {
      for (const update of even) update.worldMatrix[12]! += 1;
      renderer.applySceneInstanceChanges({ updates: even });
      renderer.render(frame);
    };
    moveEven();
    assert.deepEqual(writes, [[48, 70 * stride * 4 + 12]]);
    assert.equal(f32At(models, stride + 12), 55, 'bridged CPU pose stays intact');

    const poseBuffer = mock.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
    try {
      const bound = await renderer.bindSceneInstanceGpuPoses([handles[1]!], { buffer: poseBuffer });
      writes.length = 0;
      moveEven();
      assert.deepEqual(writes, even.map((_, i) => [2 * i * stride * 4 + 48, 12]));
      bound.dispose();
    } finally { poseBuffer.destroy(); }
  } finally { mock.resolveLost(); await renderer.dispose(); }
});

test('opaque mixed HDR switches between direct display and the linear target when exposure or cutouts change', async () => {
  const { Node, createTerraPbrMaterial } = await import('../src/terra/render.ts');
  const mock = makeMockGpu();
  const passes: GPURenderPassDescriptor[] = [];
  const createEncoder = mock.device.createCommandEncoder.bind(mock.device);
  mock.device.createCommandEncoder = descriptor => {
    const encoder = createEncoder(descriptor);
    const begin = encoder.beginRenderPass.bind(encoder);
    encoder.beginRenderPass = desc => { passes.push(desc); return begin(desc); };
    return encoder;
  };
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', outputColor: 'hdr-reinhard', mixedScene: { drawCapacity: 8, instancing: true, gpuFrustumCulling: true } });
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0,0,4] as const, backgroundColorLinear: [1,0,0] as const };
  const render = () => { passes.length = 0; renderer.render(frame); return passes.length; };
  try {
    const node = new Node('mesh');
    const asset = await renderer.loadSceneAsset('triangle', { kind: 'programmatic', scene: { roots: [node], lights: [],
      meshes: [{ positions: new Float32Array([0,0,0, 1,0,0, 0,1,0]), normals: new Float32Array([0,0,1, 0,0,1, 0,0,1]), indices: new Uint32Array([0,1,2]) }],
      materials: [createTerraPbrMaterial()], meshBindings: [{ node, meshIndex: 0, materialIndex: 0 }] } });
    renderer.applySceneInstanceChanges({ creates: [{ id: 'plain', asset }] });
    await renderer.prepareHdrTarget();
    assert.equal(render(), 1);
    const clear = (passes[0]!.colorAttachments[0]!.clearValue as GPUColorDict);
    assert.ok(Math.abs(clear.r - 0.735357) < 1e-5);
    assert.equal(clear.g, 0);
    await renderer.setHdrExposure(2);
    assert.equal(render(), 2);
    assert.equal(passes[1]!.label, 'Terra HDR Reinhard output');
    await renderer.setHdrExposure(1);
    assert.equal(render(), 1);
    const [cutout] = renderer.applySceneInstanceChanges({ creates: [{ id: 'cutout', asset, cameraCutout: true }] });
    assert.equal(render(), 2);
    renderer.applySceneInstanceChanges({ removes: [cutout!] });
    assert.equal(render(), 1);
  } finally { mock.resolveLost(); await renderer.dispose(); }
});

test('opaque material factors follow a mixed instance across sparse moves and slot reuse', async () => {
  const { Node, createTerraPbrMaterial } = await import('../src/terra/render.ts');
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', mixedScene: { drawCapacity: 8, instancing: true } });
  const mesh = { positions: new Float32Array([0,0,0, 1,0,0, 0,1,0]), normals: new Float32Array([0,0,1, 0,0,1, 0,0,1]),
    indices: new Uint32Array([0,1,2]) };
  const load = (id: string, color: [number, number, number, number]) => {
    const node = new Node(id);
    return renderer.loadSceneAsset(id, { kind: 'programmatic', scene: { roots: [node], lights: [], meshes: [mesh],
      materials: [createTerraPbrMaterial({ baseColorFactor: color })], meshBindings: [{ node, meshIndex: 0, materialIndex: 0 }] } });
  };
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 4] as const };
  try {
    const red = await load('red', [1,0,0,1]), blue = await load('blue', [0,0,1,1]);
    const [a, b] = renderer.applySceneInstanceChanges({ creates: [{ id: 'a', asset: red }, { id: 'b', asset: blue }] });
    renderer.render(frame);
    assert.equal(renderer.lastFrameDiagnostics?.colorDrawCalls, 1);
    const models = mock.buffers.find(buffer => buffer.label === 'Terra mixed scene models')!;
    const color = (slot: number) => Array.from(new Float32Array(models.data.buffer, slot * 256 + 144, 4));
    assert.deepEqual(color(0), [1,0,0,1]);
    assert.deepEqual(color(1), [0,0,1,1]);
    const moved = new Float32Array(identity);
    moved[12] = 3;
    renderer.applySceneInstanceChanges({ updates: [{ handle: b!, worldMatrix: moved }] });
    renderer.render(frame);
    assert.deepEqual(color(1), [0,0,1,1]);
    renderer.applySceneInstanceChanges({ removes: [a!], creates: [{ id: 'replacement', asset: blue }] });
    renderer.render(frame);
    assert.deepEqual(color(0), [0,0,1,1]);
    assert.equal(renderer.lastFrameDiagnostics?.colorDrawCalls, 1);
    moved[0] = -1;
    renderer.applySceneInstanceChanges({ updates: [{ handle: b!, worldMatrix: moved }] });
    renderer.render(frame);
    assert.equal(renderer.lastFrameDiagnostics?.colorDrawCalls, 2);
    assert.deepEqual(color(1), [0,0,1,1]);
  } finally { mock.resolveLost(); await renderer.dispose(); }
});

test('mixed instancing batches equal geometry and material while preserving winding and dirty uploads', async () => {
  const { createTerraBox, createTerraPbrMaterial, Node } = await import('../src/terra/render.ts');
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', mixedScene: { drawCapacity: 8, instancing: true } });
  const writes: Array<{ label: string; offset: number; size: number }> = [];
  const write = mock.device.queue.writeBuffer.bind(mock.device.queue);
  mock.device.queue.writeBuffer = (buffer, offset, data, dataOffset, size) => {
    if (buffer.label.startsWith('Terra mixed scene')) writes.push({ label: buffer.label, offset, size: size ?? data.byteLength });
    write(buffer, offset, data, dataOffset, size);
  };
  const node = new Node('cube');
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 4] as const };
  try {
    const asset = await renderer.loadSceneAsset('cube', { kind: 'programmatic', scene: {
      roots: [node], lights: [], meshes: [createTerraBox()], materials: [createTerraPbrMaterial()],
      meshBindings: [{ node, meshIndex: 0, materialIndex: 0 }],
    } });
    const [a, b, c] = renderer.applySceneInstanceChanges({ creates: [
      { id: 'a', asset }, { id: 'b', asset }, { id: 'c', asset },
    ] });
    renderer.render(frame);
    assert.equal(renderer.activeDrawCount, 3);
    assert.equal(renderer.lastFrameDiagnostics?.colorDrawCalls, 1);
    assert.equal(renderer.lastFrameDiagnostics?.sourceTriangleInstances, 36);
    assert.equal(writes.filter(entry => entry.label === 'Terra mixed scene models').length, 1);
    const map = mock.buffers.find(buffer => buffer.label === 'Terra mixed scene instance indices')!;
    assert.deepEqual(Array.from(new Uint32Array(map.data.buffer).slice(0, 3)), [0, 1, 2]);

    writes.length = 0;
    renderer.render(frame);
    assert.deepEqual(writes, []);
    const moved = new Float32Array(identity);
    moved[12] = 2;
    renderer.applySceneInstanceChanges({ updates: [{ handle: b!, worldMatrix: moved }] });
    renderer.render(frame);
    assert.deepEqual(writes, [{ label: 'Terra mixed scene models', offset: 304, size: 12 }]);
    assert.equal(renderer.lastFrameDiagnostics?.instancedBatchCount, 1);

    const models = mock.buffers.find(buffer => buffer.label === 'Terra mixed scene models')!;
    const translate = (x: number) => Float32Array.from(identity, (value, i) => i === 12 ? x : value);
    const bad = translate(0);
    bad[0] = 0;
    writes.length = 0;
    assert.throws(() => renderer.applySceneInstanceChanges({ updates: [
      { handle: a!, worldMatrix: translate(7) }, { handle: c!, worldMatrix: bad },
    ] }), /singular/);
    assert.throws(() => renderer.applySceneInstanceChanges({ updates: [
      { handle: a!, worldMatrix: translate(7) }, { handle: a!, worldMatrix: translate(8) },
    ] }), /Duplicate/);
    renderer.render(frame);
    assert.deepEqual(writes, []);
    assert.equal(f32At(models, 12), 0);
    assert.equal(f32At(models, 64 + 12), 2);
    const reentrant = Array.from(identity);
    Object.defineProperty(reentrant, 12, { get() {
      renderer.applySceneInstanceChanges({ removes: [b!] });
      return 4;
    } });
    assert.throws(() => renderer.applySceneInstanceChanges({ updates: [
      { handle: a!, worldMatrix: translate(7) }, { handle: c!, worldMatrix: reentrant },
    ] }), /during another update/);
    renderer.render(frame);
    assert.deepEqual(writes, []);
    assert.equal(renderer.activeDrawCount, 3);

    const poseC = translate(5);
    renderer.applySceneInstanceChanges({ updates: [
      { handle: c!, worldMatrix: poseC }, { handle: a!, worldMatrix: translate(7) },
    ] });
    poseC[12] = 99;
    renderer.render(frame);
    assert.deepEqual(writes, [
      { label: 'Terra mixed scene models', offset: 48, size: 12 },
      { label: 'Terra mixed scene models', offset: 560, size: 12 },
    ]);
    assert.equal(f32At(models, 12), 7);
    assert.equal(f32At(models, 128 + 12), 5);
    const rootOf = (handle: typeof a) => renderer.getInstances().find(mesh => mesh.sceneInstanceHandle === handle)!.worldMatrix;
    assert.equal(rootOf(c)[12], 5);
    writes.length = 0;
    const rotated = Float32Array.of(0, 2, 0, 0, -3, 0, 0, 0, 0, 0, 4, 0, 9, 8, 7, 1);
    const invalid = rotated.slice(); invalid[13] = Infinity;
    assert.throws(() => renderer.applySceneInstanceChanges({ updates: [
      { handle: a!, worldMatrix: rotated }, { handle: c!, worldMatrix: invalid },
    ] }), /finite Float32/);
    renderer.render(frame);
    assert.deepEqual(writes, []);
    assert.equal(rootOf(a)[12], 7);
    renderer.applySceneInstanceChanges({ updates: [{ handle: c!, worldMatrix: Array.from(rotated) }] });
    renderer.render(frame);
    assert.deepEqual(Array.from(rootOf(c)), Array.from(rotated));
    assert.equal(f32At(models, 128 + 16 + 1), 0.5);
    assert.equal(f32At(models, 128 + 16 + 4), Math.fround(-1 / 3));
    renderer.applySceneInstanceChanges({ updates: [{ handle: c!, worldMatrix: translate(5) }] });
    renderer.render(frame);
    writes.length = 0;
    renderer.applySceneInstanceChanges({ updates: [
      { handle: a!, worldMatrix: translate(7) }, { handle: c!, worldMatrix: translate(5) },
    ] });
    renderer.render(frame);
    assert.deepEqual(writes, []);

    moved[0] = -1;
    renderer.applySceneInstanceChanges({ updates: [{ handle: b!, worldMatrix: moved }] });
    renderer.render(frame);
    assert.equal(renderer.lastFrameDiagnostics?.instancedBatchCount, 2);
    assert.deepEqual(Array.from(new Uint32Array(map.data.buffer).slice(0, 3)), [0, 2, 1]);
    assert.equal(mock.drawCalls.at(-1)?.pipeline?.descriptor.primitive?.frontFace, 'cw');

    renderer.applySceneInstanceChanges({ removes: [a!, c!] });
    renderer.render(frame);
    assert.equal(renderer.lastFrameDiagnostics?.instancedBatchCount, 1);
    assert.equal(renderer.activeDrawCount, 1);
    assert.equal(new Uint32Array(map.data.buffer)[0], 1);
    const [replacement] = renderer.applySceneInstanceChanges({ creates: [{ id: 'a', asset }] });
    renderer.applySceneInstanceChanges({ updates: [{ handle: replacement!, worldMatrix: translate(11) }] });
    assert.throws(() => renderer.applySceneInstanceChanges({ updates: [
      { handle: replacement!, worldMatrix: translate(12) }, { handle: a!, worldMatrix: translate(7) },
    ] }), /Stale or foreign/);
    renderer.render(frame);
    assert.equal(f32At(models, 128 + 12), 11);
  } finally {
    mock.resolveLost();
    await renderer.dispose();
  }
});

test('mixed scene composes static GLB assets and live programmatic instances with shared leases', { timeout: 5_000 }, async t => {
  const { createTerraPlane, createTerraPbrMaterial, createTerraSceneInstancePresentation, createTerraRenderModule, createApp, Node } = await import('../src/terra/index.ts');
  const { createTerraEcsWorld, createTerraEcsModule } = await import('../src/terra/modules/ecs.ts');
  const bitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => ({ width: 2, height: 2, close() {} }) });
  t.after(() => { if (bitmap) Object.defineProperty(globalThis, 'createImageBitmap', bitmap); else Reflect.deleteProperty(globalThis, 'createImageBitmap'); });
  const mock = makeMockGpu(), device = mock.device;
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device, context: mock.context, format: 'rgba8unorm', mixedScene: { drawCapacity: 7 } });
  const app = createApp();
  const translation = (x: number) => Float32Array.from(identity, (value, index) => index === 12 ? x : value);
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 4] as const };
  const draw = () => {
    mock.drawCalls.length = 0;
    renderer.render(frame);
    return [...mock.drawCalls];
  };
  let resolveFence: (() => void) | undefined;
  try {
    const floorNode = new Node('floor');
    const floor = await renderer.loadSceneAsset('floor', { kind: 'programmatic', scene: {
      roots: [floorNode], meshes: [createTerraPlane()], lights: [], materials: [createTerraPbrMaterial()],
      meshBindings: [{ node: floorNode, meshIndex: 0, materialIndex: 0 }],
    } });
    renderer.applySceneInstanceChanges({ creates: [{ id: 'floor', asset: floor }] });
    const floorDraw = draw()[0]!;
    assert.equal(renderer.activeDrawCount, 1);

    const bytes = buildStaticRendererGlb({ texture: true });
    const pending = renderer.loadSceneAsset('statue', { kind: 'glb', bytes });
    bytes.fill(0);
    assert.equal(draw()[0]!.vertex, floorDraw.vertex);
    const statue = await pending;
    const lamp = await renderer.loadSceneAsset('lamp', { kind: 'glb', bytes: buildStaticRendererGlb() });
    const [left, right] = renderer.applySceneInstanceChanges({ creates: [
      { id: 'left', asset: statue, worldMatrix: translation(-2) }, { id: 'right', asset: statue, worldMatrix: translation(2) },
      { id: 'lamp', asset: lamp },
    ] });
    const many = draw();
    assert.equal(many.length, 7);
    assert.equal(many[1]!.vertex, many[3]!.vertex);
    assert.equal(many[1]!.material, many[3]!.material);
    assert.notEqual(many[1]!.model, many[3]!.model);
    assert.notEqual(many[1]!.pipeline, many[2]!.pipeline, 'the mirrored GLB node keeps its winding');
    await assert.rejects(renderer.releaseSceneAsset(statue), /active instances/);
    assert.throws(() => renderer.applySceneInstanceChanges({ creates: [{ id: 'overflow', asset: lamp }] }), /capacity/);
    await assert.rejects(renderer.loadSceneAsset('unsupported', { kind: 'glb', bytes: buildStaticRendererGlb({ animation: true }) }), /static GLB/);
    assert.equal(renderer.activeDrawCount, 7);

    const geometryBuffers = mock.buffers.filter(buffer => buffer.label === 'Terra static mesh vertices').length;
    const invalid = translation(5);
    invalid[15] = 0;
    assert.throws(() => renderer.applySceneInstanceChanges({
      updates: [{ handle: left!, worldMatrix: translation(9) }, { handle: right!, worldMatrix: invalid }],
    }), /affine/);
    const modelX = (call: typeof floorDraw) => {
      const { buffer, offset } = call.model!.entries[0]!.resource as GPUBufferBinding;
      return f32At(buffer as MockBuffer, (offset ?? 0) / 4 + 12);
    };
    assert.ok(Math.abs(modelX(draw()[1]!) - (-2.35)) < 1e-5);
    renderer.applySceneInstanceChanges({ updates: [{ handle: left!, worldMatrix: translation(8) }], removes: [right!] });
    let remaining = draw();
    assert.equal(remaining.length, 5);
    assert.ok(Math.abs(modelX(remaining[1]!) - 7.65) < 1e-5);
    assert.equal(remaining[0]!.model, floorDraw.model);
    assert.equal(remaining[1]!.vertex, many[1]!.vertex);
    assert.equal(mock.buffers.filter(buffer => buffer.label === 'Terra static mesh vertices').length, geometryBuffers);
    assert.throws(() => renderer.applySceneInstanceChanges({ removes: [right!] }), /Stale/);

    const world = createTerraEcsWorld();
    const entity = world.createEntity();
    const presentation = createTerraSceneInstancePresentation(renderer);
    const ecs = createTerraEcsModule({ app, session: app.root, world, presentation, simulate: () => undefined,
      read: () => ({ asset: statue, worldMatrix: translation(-0.5) }) });
    app.use(ecs.module);
    app.use(createTerraRenderModule({ renderer, cameraFrame: () => frame }));
    ecs.bind(entity, 'ecs statue');
    app.step(0);
    assert.equal(renderer.activeDrawCount, 7);
    world.destroyEntity(entity);
    app.step(0);
    assert.equal(renderer.activeDrawCount, 5);

    renderer.applySceneInstanceChanges({ removes: [left!] });
    let signalFence!: () => void;
    const fenceRequested = new Promise<void>(resolve => { signalFence = resolve; });
    device.queue.onSubmittedWorkDone = () => new Promise<void>(resolve => { resolveFence = resolve; signalFence(); });
    const released = renderer.releaseSceneAsset(statue);
    await fenceRequested;
    assert.equal(many[1]!.vertex!.destroyCount, 0);
    assert.throws(() => renderer.applySceneInstanceChanges({ creates: [{ id: 'racing', asset: statue }] }), /Stale/);
    resolveFence!();
    await released;
    device.queue.onSubmittedWorkDone = async () => {};
    assert.equal(many[1]!.vertex!.destroyCount, 1);
    remaining = draw();
    assert.equal(remaining.length, 3);
    assert.equal(remaining[0]!.vertex, floorDraw.vertex);
    assert.equal(remaining[1]!.vertex, many[5]!.vertex);
  } finally {
    app.dispose();
    resolveFence?.();
    device.queue.onSubmittedWorkDone = async () => {};
    mock.resolveLost();
    await renderer.dispose();
  }
});

test('programmatic PBR updates preserve geometry, snapshot pixels and retire only replaced textures', { timeout: 5_000 }, async () => {
  const { Node, createTerraPlane, createTerraPbrMaterial } = await import('../src/terra/render.ts');
  const mock = makeMockGpu();
  const device = mock.device;
  const textures: Array<{ format: GPUTextureFormat; destroyed: number }> = [];
  const writes: number[][] = [];
  const createTexture = device.createTexture.bind(device);
  device.createTexture = descriptor => {
    const texture = createTexture(descriptor);
    if (descriptor.label?.startsWith('Terra programmatic')) {
      const record = { format: descriptor.format, destroyed: 0 };
      textures.push(record);
      const destroy = texture.destroy.bind(texture);
      texture.destroy = () => { record.destroyed++; destroy(); };
    }
    return texture;
  };
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device, context: mock.context, format: 'rgba8unorm' });
  device.queue.writeTexture = (_destination, data) => { writes.push(Array.from(data as Uint8Array)); };
  const node = new Node('textured floor');
  const red = { width: 1, height: 1, pixels: new Uint8Array([255, 0, 0, 255]) };
  const green = { ...red, pixels: new Uint8Array([0, 255, 0, 255]) };
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 3, 0] as const };
  let releaseFence: (() => void) | undefined;
  try {
    await renderer.setProgrammaticScene({
      roots: [node], meshes: [createTerraPlane()], lights: [],
      materials: [createTerraPbrMaterial({ textures: { baseColor: red, normal: {
        ...red, pixels: new Uint8Array([128, 128, 255, 255]),
      } } }), createTerraPbrMaterial()],
      meshBindings: [{ node, meshIndex: 0, materialIndex: 0 }],
    });
    const { sceneGeneration } = renderer.getProgrammaticSceneState()!;
    renderer.render(frame);
    const before = mock.drawCalls.at(-1)!;
    const beforeModel = before.model;
    const beforeVertices = before.vertex;
    const materialUniform = mock.buffers.find(buffer => buffer.label === 'Terra static material 0')!;
    await renderer.updateProgrammaticMaterials({ sceneGeneration, materials: [{ materialIndex: 0, roughnessFactor: 0.25 }] });
    renderer.render(frame);
    assert.equal(mock.drawCalls.at(-1)!.material, before.material);
    assert.equal(f32At(materialUniform, 9), 0.25);
    assert.deepEqual(textures.map(texture => texture.format), ['rgba8unorm-srgb', 'rgba8unorm']);

    let startFence!: () => void;
    const fenceStarted = new Promise<void>(resolve => { startFence = resolve; });
    device.queue.onSubmittedWorkDone = () => new Promise<void>(resolve => { releaseFence = resolve; startFence(); });
    const update = renderer.updateProgrammaticMaterials({ sceneGeneration, materials: [{ materialIndex: 0, textures: { baseColor: green } }] });
    green.pixels.fill(0);
    await fenceStarted;
    renderer.render(frame);
    const after = mock.drawCalls.at(-1)!;
    assert.deepEqual(writes.at(-1), [0, 255, 0, 255]);
    assert.notEqual(after.material, before.material);
    assert.equal(after.model, beforeModel);
    assert.equal(after.vertex, beforeVertices);
    assert.ok(textures.every(texture => texture.destroyed === 0));
    releaseFence!();
    await update;
    device.queue.onSubmittedWorkDone = async () => {};
    assert.deepEqual(textures.map(texture => texture.destroyed), [1, 0, 0]);

    const tooWide = { width: device.limits.maxTextureDimension2D + 1, height: 1, pixels: new Uint8Array((device.limits.maxTextureDimension2D + 1) * 4) };
    await assert.rejects(renderer.updateProgrammaticMaterials({ sceneGeneration, materials: [
      { materialIndex: 0, textures: { baseColor: red } }, { materialIndex: 1, textures: { baseColor: tooWide } },
    ] }), /device dimensions/);
    await assert.rejects(renderer.updateProgrammaticMaterials({ sceneGeneration: sceneGeneration + 1, materials: [] }), /stale/);
    renderer.render(frame);
    assert.equal(mock.drawCalls.at(-1)!.material, after.material);
    assert.deepEqual(textures.map(texture => texture.destroyed), [1, 0, 0, 1]);
  } finally {
    releaseFence?.();
    device.queue.onSubmittedWorkDone = async () => {};
    mock.resolveLost();
    await renderer.dispose();
  }
});

test('programmatic scene snapshots hierarchy and renders shared meshes with bounded lights', async () => {
  const { Node } = await import('../src/terra/scene/scene-graph.ts');
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', directLighting: 'bounded', gpuLod: true, directionalShadow: { mapSize: 256 } });
  const parent = new Node('parent'), childA = new Node('a'), childB = new Node('b'), lightNode = new Node('light');
  const translation = (x: number, y: number, z: number) => new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,x,y,z,1]);
  parent.setLocalMatrix(translation(2,0,0)); childB.setLocalMatrix(translation(0,3,0)); lightNode.setLocalMatrix(translation(0,0,3));
  parent.add(childA).add(childB).add(lightNode);
  const positions = new Float32Array([0,0,0,1,0,0,0,1,0]);
  const input = { roots:[parent], meshes:[{ positions, normals:new Float32Array([0,0,1,0,0,1,0,0,1]), indices:new Uint32Array([0,1,2]) }],
    materials:[{pbrMetallicRoughness:{baseColorFactor:[1,0,0,1] as [number,number,number,number]}}],
    meshBindings:[{node:childA,meshIndex:0,materialIndex:0},{node:childB,meshIndex:0,materialIndex:0}],
    lights:[{node:lightNode,kind:'point' as const,color:[1,1,1] as [number,number,number],intensity:4}] };
  try {
    const installing = renderer.setProgrammaticScene(input);
    positions[0] = 100; parent.setLocalMatrix(translation(20,0,0));
    await installing;
    assert.equal(renderer.activeDrawCount, 2);
    const instances = renderer.getInstances();
    assert.equal(instances[0]!.worldMatrix[12], 2);
    assert.equal(instances[1]!.worldMatrix[12], 2);
    assert.equal(instances[1]!.worldMatrix[13], 3);
    assert.ok(renderer.getSceneWorldBounds());
    const frame = {viewProjectionMatrix:identity, cameraPosition:[0,0,4] as const};
    renderer.render(frame);
    const packet = mock.buffers.find(buffer => buffer.label === 'Terra static bounded direct-light packet')!;
    assert.equal(f32At(packet, 0), 1);
    assert.deepEqual([f32At(packet, 8), f32At(packet, 9), f32At(packet, 10)], [2, 0, 3]);
    renderer.render(frame, { directLights: [] });
    assert.equal(f32At(packet, 0), 0, 'explicit empty lights override scene lights');
    const shadow = await renderer.renderWithDirectionalShadow(frame, {direction:[0,0,1],radiance:[1,1,1]});
    assert.equal(shadow.mode, 'shadow', shadow.reason ?? '');
    assert.ok(mock.shadowCalls.some(draw => draw.pass === 'Terra directional shadow depth pass'));
    const invalid = { ...input, meshBindings:[{node:childA,meshIndex:99,materialIndex:0}] };
    await assert.rejects(renderer.setProgrammaticScene(invalid), /meshIndex/);
    assert.equal(renderer.activeDrawCount, 2);
    const f = 1 / Math.tan(.5), projection = new Float32Array([f,0,0,0,0,f,0,0,0,0,-1.001001,-1,0,0,-.1001001,0]);
    const lod = await renderer.renderWithGpuLod({viewFromWorld:identity,projectionFromView:projection,cameraPosition:[0,0,0],
      timestampSeconds:1,verticalFovRadians:1,nearPlane:.1,pixelTolerance:2});
    assert.equal(lod.mode, 'direct-fallback');
    assert.match(lod.reason ?? '', /scene has no reduced LODs/, 'one triangle cannot be reduced');
    const fixtures = await makeSceneFixtures();
    await renderer.setScene(fixtures.bothScenes, 1);
    assert.ok(renderer.activeDrawCount > 0, 'GLB replacement remains supported');
    positions[0] = 0;
    parent.setLocalMatrix(translation(5,0,0));
    const first = renderer.setProgrammaticScene(input);
    parent.setLocalMatrix(translation(7,0,0));
    const second = renderer.setProgrammaticScene(input);
    parent.setLocalMatrix(translation(9,0,0));
    await Promise.all([first, second]);
    assert.equal(renderer.getInstances()[0]!.worldMatrix[12], 7, 'queued replacements use snapshots in invocation order');
  } finally { mock.resolveLost(); await renderer.dispose(); }
});

test('programmatic pose updates snapshot hierarchy and lights atomically without reallocating geometry', async () => {
  const { Node } = await import('../src/terra/scene/scene-graph.ts');
  const mock=makeMockGpu(), renderer=await createTerraStaticGlbRenderer(mock.canvas,{device:mock.device,context:mock.context,format:'rgba8unorm',directLighting:'bounded'});
  const root=new Node('root'), child=new Node('child'), light=new Node('point'); root.add(child).add(light);
  const matrix=(x:number,y=0,z=0)=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,x,y,z,1]);
  child.setLocalMatrix(matrix(0,2,0)); light.setLocalMatrix(matrix(0,0,3));
  const input={roots:[root],meshes:[{positions:new Float32Array([0,0,0,1,0,0,0,1,0]),normals:new Float32Array([0,0,1,0,0,1,0,0,1]),indices:new Uint32Array([0,1,2])}],
    materials:[{}],meshBindings:[{node:child,meshIndex:0,materialIndex:0}],lights:[{node:light,kind:'point' as const,color:[1,1,1] as [number,number,number],intensity:2}]};
  try {
    await renderer.setProgrammaticScene(input);
    const state=renderer.getProgrammaticSceneState()!;
    assert.equal(state.poseRevision,0);
    assert.deepEqual(state.nodes.map(node=>node.parentIndex),[null,0,0]);
    const geometry=mock.buffers.filter(buffer=>buffer.label==='Terra static mesh vertices'||buffer.label==='Terra static mesh indices');
    const queue=mock.device.queue as GPUQueue & {onSubmittedWorkDone:()=>Promise<void>};
    const oldFence=queue.onSubmittedWorkDone; let release!:()=>void;
    queue.onSubmittedWorkDone=()=>new Promise<void>(resolve=>{release=resolve;});
    const requested=matrix(4), pending=renderer.updateProgrammaticScene({sceneGeneration:state.sceneGeneration,nodes:[{nodeIndex:0,localMatrix:requested}],
      lights:[{lightIndex:0,intensity:3,range:5}]});
    requested[12]=99;
    await new Promise<void>(resolve=>setImmediate(resolve));
    assert.ok(release); assert.equal(renderer.getInstances()[0]!.worldMatrix[12],0);
    renderer.render({viewProjectionMatrix:identity,cameraPosition:[0,0,4]});
    release(); await pending; queue.onSubmittedWorkDone=oldFence;
    assert.equal(renderer.getInstances()[0]!.worldMatrix[12],4);
    assert.equal(renderer.getInstances()[0]!.worldMatrix[13],2);
    const updated=renderer.getProgrammaticSceneState()!;
    assert.equal(updated.sceneGeneration,state.sceneGeneration); assert.equal(updated.poseRevision,1);
    assert.equal(updated.nodes[0]!.localMatrix[12],4);
    renderer.render({viewProjectionMatrix:identity,cameraPosition:[0,0,4]});
    const packet=mock.buffers.find(buffer=>buffer.label==='Terra static bounded direct-light packet')!;
    assert.deepEqual([f32At(packet,8),f32At(packet,9),f32At(packet,10)],[4,0,3]);
    assert.equal(f32At(packet,6),5);
    assert.ok(geometry.every(buffer=>buffer.destroyCount===0));
    assert.deepEqual(mock.buffers.filter(buffer=>buffer.label==='Terra static mesh vertices'||buffer.label==='Terra static mesh indices'),geometry);
    const singular=matrix(1); singular[0]=0;
    await assert.rejects(renderer.updateProgrammaticScene({sceneGeneration:state.sceneGeneration,nodes:[{nodeIndex:0,localMatrix:singular}]}),/invertible/i);
    assert.equal(renderer.getProgrammaticSceneState()!.poseRevision,1);
    assert.equal(renderer.getInstances()[0]!.worldMatrix[12],4);
    const first=renderer.updateProgrammaticScene({sceneGeneration:state.sceneGeneration,nodes:[{nodeIndex:0,localMatrix:matrix(5)}]});
    const second=renderer.updateProgrammaticScene({sceneGeneration:state.sceneGeneration,nodes:[{nodeIndex:1,localMatrix:matrix(0,6)}]});
    await Promise.all([first,second]);
    assert.equal(renderer.getInstances()[0]!.worldMatrix[12],5); assert.equal(renderer.getInstances()[0]!.worldMatrix[13],6);
    await renderer.setProgrammaticScene(input);
    await assert.rejects(renderer.updateProgrammaticScene({sceneGeneration:state.sceneGeneration,lights:[{lightIndex:0,intensity:4}]}),/stale/i);
  } finally { mock.resolveLost(); await renderer.dispose(); }
});

test('programmatic spot scene and updates route bounded packets with atomic rollback', async () => {
  const { Node }=await import('../src/terra/scene/scene-graph.ts');
  for(const gi of [false,true]) {
    const mock=makeMockGpu(),renderer=await createTerraStaticGlbRenderer(mock.canvas,{device:mock.device,context:mock.context,
      format:'rgba8unorm',directLighting:'bounded',...(gi?{patchGi:{radius:4}}:{})});
    const node=new Node('spot'), geometry=new Node('geometry');
    node.setLocalMatrix(new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,3,1]));
    const light={node,kind:'spot' as const,color:[1,.5,.25] as [number,number,number],intensity:4,range:5};
    const scene={roots:[node,geometry],meshes:[{positions:new Float32Array([0,0,0,1,0,0,0,1,0]),
      normals:new Float32Array([0,0,1,0,0,1,0,0,1]),indices:new Uint32Array([0,1,2])}],
      materials:[{}],meshBindings:[{node:geometry,meshIndex:0,materialIndex:0}],lights:[light]};
    const frame={viewProjectionMatrix:identity,cameraPosition:[0,0,4] as const};
    try {
      await renderer.setProgrammaticScene(scene);
      const state=renderer.getProgrammaticSceneState()!;
      assert.equal(state.lights[0]!.kind,'spot');assert.equal(state.lights[0]!.innerConeAngle,0);
      assert.equal(state.lights[0]!.outerConeAngle,Math.PI/4);
      renderer.render(frame);
      const packet=mock.buffers.find(buffer=>buffer.label==='Terra static bounded direct-light packet')!;
      assert.equal(f32At(packet,4),2);assert.equal(f32At(packet,6),5);assert.equal(f32At(packet,7),0);
      assert.equal(f32At(packet,10),3);assert.equal(f32At(packet,11),Math.fround(Math.PI/4));
      assert.deepEqual([f32At(packet,12),f32At(packet,13),f32At(packet,14)],[0,0,-1]);
      assert.deepEqual([f32At(packet,16),f32At(packet,17),f32At(packet,18)],[4,2,1]);
      const geometryBuffers=mock.buffers.filter(buffer=>buffer.label==='Terra static mesh vertices'||buffer.label==='Terra static mesh indices');
      await renderer.updateProgrammaticScene({sceneGeneration:state.sceneGeneration,lights:[{lightIndex:0,innerConeAngle:.2,outerConeAngle:.6,range:null}]});
      const updated=renderer.getProgrammaticSceneState()!;assert.equal(updated.poseRevision,1);
      renderer.render(frame);
      assert.equal(f32At(packet,6),0);assert.equal(f32At(packet,7),Math.fround(.2));assert.equal(f32At(packet,11),Math.fround(.6));
      await assert.rejects(renderer.updateProgrammaticScene({sceneGeneration:state.sceneGeneration,lights:[{lightIndex:0,outerConeAngle:.1}]}),/angle/i);
      assert.equal(renderer.getProgrammaticSceneState()!.poseRevision,1);
      await assert.rejects(renderer.setProgrammaticScene({...scene,lights:Array.from({length:7},()=>light)}),/packet|bytes/i);
      assert.equal(renderer.getProgrammaticSceneState()!.poseRevision,1);
      assert.ok(geometryBuffers.every(buffer=>buffer.destroyCount===0));
      if(gi) {
        await renderer.renderWithPatchGi(frame);
        const giPacket=mock.buffers.filter(buffer=>buffer.label==='Terra static GI direct-light snapshot').at(-1)!;
        assert.equal(f32At(giPacket,4),2); assert.equal(f32At(giPacket,7),Math.fround(.2));
        assert.equal(f32At(giPacket,11),Math.fround(.6));
      }
      renderer.render(frame,{directLights:[]});assert.equal(f32At(packet,0),0);
    } finally {mock.resolveLost();await renderer.dispose();}
  }
});

test('programmatic pose update holds resources on rejected fence until device loss', async () => {
  const { Node }=await import('../src/terra/scene/scene-graph.ts');
  const mock=makeMockGpu(), renderer=await createTerraStaticGlbRenderer(mock.canvas,{device:mock.device,context:mock.context,format:'rgba8unorm',directLighting:'bounded'});
  const node=new Node('node');
  const input={roots:[node],meshes:[{positions:new Float32Array([0,0,0,1,0,0,0,1,0]),normals:new Float32Array([0,0,1,0,0,1,0,0,1]),indices:new Uint32Array([0,1,2])}],
    materials:[{}],meshBindings:[{node,meshIndex:0,materialIndex:0}],lights:[]};
  try {
    await renderer.setProgrammaticScene(input);
    const state=renderer.getProgrammaticSceneState()!;
    const geometry=mock.buffers.filter(buffer=>buffer.label==='Terra static mesh vertices'||buffer.label==='Terra static mesh indices');
    const queue=mock.device.queue as GPUQueue & {onSubmittedWorkDone:()=>Promise<void>};
    queue.onSubmittedWorkDone=()=>Promise.reject(new Error('simulated fence rejection'));
    const next=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,2,0,0,1]);
    let settled=false;
    const update=renderer.updateProgrammaticScene({sceneGeneration:state.sceneGeneration,nodes:[{nodeIndex:0,localMatrix:next}]});
    void update.then(()=>{settled=true;},()=>{settled=true;});
    await new Promise<void>(resolve=>setImmediate(resolve));
    assert.equal(settled,false); assert.equal(renderer.getInstances()[0]!.worldMatrix[12],0);
    assert.ok(geometry.every(buffer=>buffer.destroyCount===0));
    mock.resolveLost();
    await assert.rejects(update,/lost/i);
  } finally { mock.resolveLost(); await renderer.dispose(); }
});

test('programmatic patch GI maps source draws, lights and pose invalidation', async () => {
  const { Node }=await import('../src/terra/scene/scene-graph.ts');
  const mock=makeMockGpu(), renderer=await createTerraStaticGlbRenderer(mock.canvas,{device:mock.device,context:mock.context,
    format:'rgba8unorm',directLighting:'bounded',patchGi:{radius:4},outputColor:'hdr-reinhard'});
  const a=new Node('a'), b=new Node('b'), light=new Node('light');
  const matrix=(x:number,y=0,z=0)=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,x,y,z,1]);
  b.setLocalMatrix(matrix(2)); light.setLocalMatrix(matrix(0,0,3));
  const input={roots:[a,b,light],meshes:[{positions:new Float32Array([0,0,0,1,0,0,0,1,0]),normals:new Float32Array([0,0,1,0,0,1,0,0,1]),indices:new Uint32Array([0,1,2])}],
    materials:[{pbrMetallicRoughness:{metallicFactor:0}},{pbrMetallicRoughness:{metallicFactor:0,baseColorFactor:[.5,.8,.3,1] as [number,number,number,number]}}],
    meshBindings:[{node:a,meshIndex:0,materialIndex:0},{node:b,meshIndex:0,materialIndex:1}],
    lights:[{node:light,kind:'point' as const,color:[1,1,1] as [number,number,number],intensity:2}]};
  const frame={viewProjectionMatrix:identity,cameraPosition:[0,0,4] as const};
  try {
    await renderer.setProgrammaticScene(input);
    assert.equal(renderer.patchGiStatus.state,'ready',renderer.patchGiStatus.reason ?? '');
    assert.equal(renderer.patchGiStatus.patchCount,2);
    const sh=new Float32Array(27); sh[0]=sh[1]=sh[2]=1; await renderer.setDiffuseEnvironmentSH(sh);
    await renderer.renderWithPatchGi(frame);
    assert.equal(mock.drawCalls.length,2);
    assert.notEqual(mock.drawCalls[0]!.material,mock.drawCalls[1]!.material);
    assert.equal(mock.drawCalls[0]!.material!.label,'Terra static material bind group 0');
    assert.equal(mock.drawCalls[1]!.material!.label,'Terra static material bind group 1');
    assert.equal(f32At(modelBuffer(mock.drawCalls[0]!.model),12),0);
    assert.equal(f32At(modelBuffer(mock.drawCalls[1]!.model),12),2);
    const patchIds=mock.buffers.filter(buffer=>buffer.label==='Terra static patch GI triangle IDs');
    assert.equal(patchIds.length,2);
    assert.deepEqual(patchIds.map(buffer=>Array.from(new Uint32Array(buffer.data.buffer,buffer.data.byteOffset,3))),[[0,0,0],[1,1,1]]);
    const binding=mock.buffers.filter(buffer=>buffer.label==='Terra static GI direct-light snapshot').at(-1)!;
    assert.equal(f32At(binding,0),1);
    assert.deepEqual([f32At(binding,8),f32At(binding,9),f32At(binding,10)],[0,0,3]);
    const state=renderer.getProgrammaticSceneState()!;
    await renderer.updateProgrammaticScene({sceneGeneration:state.sceneGeneration,lights:[{lightIndex:0,intensity:0}]});
    assert.equal(renderer.patchGiStatus.state,'ready');
    await renderer.renderWithPatchGi(frame);
    const updated=mock.buffers.filter(buffer=>buffer.label==='Terra static GI direct-light snapshot').at(-1)!;
    assert.deepEqual([f32At(updated,12),f32At(updated,13),f32At(updated,14)],[0,0,0]);
    await renderer.renderWithPatchGi(frame,{directLights:[]});
    const overridden=mock.buffers.filter(buffer=>buffer.label==='Terra static GI direct-light snapshot').at(-1)!;
    assert.equal(f32At(overridden,0),0,'explicit empty lights override scene light');
    const giBuffers=mock.buffers.filter(buffer=>buffer.label.startsWith('Terra static patch GI'));
    const patchBuffer=mock.buffers.find(buffer=>buffer.label==='Terra GI frame patches')!;
    const priorPatchX=f32At(patchBuffer,0);
    await renderer.updateProgrammaticScene({sceneGeneration:state.sceneGeneration,nodes:[{nodeIndex:0,localMatrix:matrix(1)}]});
    assert.equal(renderer.patchGiStatus.state,'ready',renderer.patchGiStatus.reason ?? '');
    assert.equal(renderer.getInstances()[0]!.worldMatrix[12],1);
    await renderer.renderWithPatchGi(frame);
    assert.ok(Math.abs(f32At(patchBuffer,0)-priorPatchX-1)<1e-6,'GI patch follows the committed node transform');
    assert.deepEqual(mock.buffers.filter(buffer=>buffer.label.startsWith('Terra static patch GI')),giBuffers,'pose update reuses GI GPU buffers');
    assert.ok(giBuffers.every(buffer=>buffer.destroyCount===0));
    const reflected=matrix(0); reflected[0]=-1;
    await renderer.updateProgrammaticScene({sceneGeneration:state.sceneGeneration,nodes:[{nodeIndex:0,localMatrix:reflected}]});
    assert.equal(renderer.patchGiStatus.state,'ready');
    mock.drawCalls.length=0; await renderer.renderWithPatchGi(frame);
    assert.equal(mock.drawCalls[0]!.pipeline!.descriptor.primitive!.frontFace,'cw');
    assert.equal(mock.drawCalls[0]!.material!.label,'Terra static material bind group 0');
    assert.ok(Math.abs(f32At(patchBuffer,6)-1)<1e-6,'mirrored patch normal follows corrected orientation');
    assert.deepEqual(mock.buffers.filter(buffer=>buffer.label.startsWith('Terra static patch GI')),giBuffers);
    const singular=matrix(0); singular[0]=0;
    await assert.rejects(renderer.updateProgrammaticScene({sceneGeneration:state.sceneGeneration,nodes:[{nodeIndex:0,localMatrix:singular}]}),/invertible/i);
    assert.equal(renderer.getInstances()[0]!.worldMatrix[0],-1,'invalid update preserves mirrored pose');
    await renderer.updateProgrammaticScene({sceneGeneration:state.sceneGeneration,nodes:[{nodeIndex:0,localMatrix:matrix(0)}]});
    mock.drawCalls.length=0; await renderer.renderWithPatchGi(frame);
    assert.equal(mock.drawCalls[0]!.pipeline!.descriptor.primitive!.frontFace,'ccw');
    a.setLocalMatrix(reflected);
    await renderer.setProgrammaticScene(input);
    assert.equal(renderer.patchGiStatus.state,'ready',renderer.patchGiStatus.reason ?? '');
    mock.drawCalls.length=0; await renderer.renderWithPatchGi(frame);
    assert.equal(mock.drawCalls[0]!.pipeline!.descriptor.primitive!.frontFace,'cw');
    a.setLocalMatrix(matrix(0));
    await renderer.setProgrammaticScene({...input,materials:[{doubleSided:true},input.materials[1]!]});
    assert.equal(renderer.patchGiStatus.state,'unsupported');
    assert.match(renderer.patchGiStatus.reason ?? '',/double-sided/i);
    renderer.render(frame);
  } finally { mock.resolveLost(); await renderer.dispose(); }
  const { snapshotTerraProgrammaticScene, estimateTerraProgrammaticUpdateWorkspaceBytes } = await import('../src/terra/renderer/static/static-renderer-programmatic-scene.ts');
  const { estimateTerraStaticGlbRendererSceneBytes } = await import('../src/terra/renderer/static/static-glb-renderer.ts');
  const snapshot=snapshotTerraProgrammaticScene(input);
  const estimate=estimateTerraStaticGlbRendererSceneBytes(snapshot.parsed);
  const base=snapshot.snapshotBytes+Math.max(snapshot.gpuBytes,estimate.gpuBytes), giBytes=2*3*72;
  const limit=base+giBytes+estimateTerraProgrammaticUpdateWorkspaceBytes(snapshot.updateState)+80-1;
  const limitedMock=makeMockGpu(), limited=await createTerraStaticGlbRenderer(limitedMock.canvas,{device:limitedMock.device,context:limitedMock.context,
    format:'rgba8unorm',directLighting:'bounded',patchGi:{radius:4},maxSceneCpuBytes:limit});
  try {
    await limited.setProgrammaticScene(input);
    assert.equal(limited.patchGiStatus.state,'ready',limited.patchGiStatus.reason ?? '');
    const state=limited.getProgrammaticSceneState()!;
    await assert.rejects(limited.updateProgrammaticScene({sceneGeneration:state.sceneGeneration,nodes:[{nodeIndex:0,localMatrix:matrix(1)}]}),/CPU workspace budget/);
    assert.equal(limited.patchGiStatus.state,'ready','budget rejection preserves GI');
    assert.equal(limited.getProgrammaticSceneState()!.poseRevision,0);
  } finally { limitedMock.resolveLost(); await limited.dispose(); }
});

test('programmatic directional source shadow preserves shared sided geometry, fallback and retirement', async () => {
  const { Node } = await import('../src/terra/scene/scene-graph.ts');
  const normal = new Node('normal'), mirrored = new Node('mirrored'), double = new Node('double'), mirroredDouble = new Node('mirrored double'), lightNode = new Node('light');
  const transform = (x: number, flip = false) => new Float32Array([flip ? -1 : 1,0,0,0,0,1,0,0,0,0,1,0,x,0,0,1]);
  normal.setLocalMatrix(transform(-3)); mirrored.setLocalMatrix(transform(-1,true));
  double.setLocalMatrix(transform(1)); mirroredDouble.setLocalMatrix(transform(3,true));
  const positions = new Float32Array([0,0,0,1,0,0,0,1,0]);
  const input = { roots:[normal,mirrored,double,mirroredDouble,lightNode],
    meshes:[{positions,normals:new Float32Array([0,0,1,0,0,1,0,0,1]),indices:new Uint32Array([0,1,2])}],
    materials:[{}, {doubleSided:true}],
    meshBindings:[{node:normal,meshIndex:0,materialIndex:0},{node:mirrored,meshIndex:0,materialIndex:0},
      {node:double,meshIndex:0,materialIndex:1},{node:mirroredDouble,meshIndex:0,materialIndex:1}],
    lights:[{node:lightNode,kind:'point' as const,color:[1,1,1] as [number,number,number],intensity:4}] };
  const frame={viewProjectionMatrix:identity,cameraPosition:[0,0,5] as const}, light={direction:[0,0,1] as const,radiance:[1,1,1] as const};
  for (const hdr of [false,true]) {
    const mock=makeMockGpu();
    const renderer=await createTerraStaticGlbRenderer(mock.canvas,{device:mock.device,context:mock.context,format:'rgba8unorm',
      directLighting:'bounded',directionalShadow:{mapSize:64},...(hdr?{outputColor:'hdr-reinhard' as const}:{})});
    try {
      const pending=renderer.setProgrammaticScene(input);positions[0]=99;normal.setLocalMatrix(transform(100));await pending;
      const result=await renderer.renderWithDirectionalShadow(frame,light);
      assert.equal(result.mode,'shadow',result.reason ?? '');
      const casters=mock.shadowCalls.filter(draw=>draw.pass==='Terra directional shadow depth pass');
      assert.equal(casters.length,4);
      assert.deepEqual(casters.map(draw=>[draw.firstVertex,draw.count,draw.pipeline!.descriptor.primitive!.cullMode,draw.pipeline!.descriptor.primitive!.frontFace]),
        [[0,3,'back','ccw'],[3,3,'back','cw'],[6,3,'none','ccw'],[9,3,'none','ccw']]);
      const caster=casters[0]!.vertex!;
      assert.deepEqual(Array.from(new Float32Array(caster.data.buffer).slice(0,9)),[-3,0,0,-2,0,0,-3,1,0], 'caster uses the committed source snapshot');
      const receivers=mock.drawCalls.slice(-4);
      assert.equal(receivers[0]!.vertex,receivers[2]!.vertex,'different materials reuse source geometry');
      assert.notEqual(receivers[0]!.material,receivers[2]!.material);
      assert.deepEqual(receivers.map(draw=>[draw.pipeline!.descriptor.primitive!.cullMode,draw.pipeline!.descriptor.primitive!.frontFace]),
        [['back','ccw'],['back','cw'],['none','ccw'],['none','cw']]);
      assert.ok(receivers.every(draw=>draw.pipeline!.descriptor.fragment!.targets[0]!.format===(hdr?'rgba16float':'rgba8unorm')));
      positions[0]=0;normal.setLocalMatrix(transform(-3));
      let release!:()=>void;const fence=new Promise<void>(resolve=>{release=resolve;});
      const queue=mock.device.queue as any, oldFence=queue.onSubmittedWorkDone;queue.onSubmittedWorkDone=()=>fence;
      const replacement=renderer.setProgrammaticScene(input);await new Promise<void>(resolve=>setImmediate(resolve));
      assert.equal(caster.destroyCount,0);release();await replacement;queue.onSubmittedWorkDone=oldFence;assert.equal(caster.destroyCount,1);
    } finally { positions[0]=0;normal.setLocalMatrix(transform(-3));mock.resolveLost();await renderer.dispose(); }
  }
  const mock=makeMockGpu();
  const renderer=await createTerraStaticGlbRenderer(mock.canvas,{device:mock.device,context:mock.context,format:'rgba8unorm',
    directLighting:'bounded',directionalShadow:{mapSize:64,maxCasterBytes:36}});
  try {
    await renderer.setProgrammaticScene(input);
    const result=await renderer.renderWithDirectionalShadow(frame,light);
    assert.equal(result.mode,'direct-fallback');assert.match(result.reason ?? '',/budget/i);
    assert.equal(mock.shadowCalls.filter(draw=>draw.pass==='Terra directional shadow depth pass').length,0);
    const packet=mock.buffers.find(buffer=>buffer.label==='Terra static bounded direct-light packet')!;
    assert.equal(f32At(packet,0),1,'fallback uses the programmatic scene point light');
  } finally { mock.resolveLost();await renderer.dispose(); }
});

test('programmatic mesh geometry is shared across materials within each candidate', async () => {
  const { Node } = await import('../src/terra/scene/scene-graph.ts');
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device:mock.device, context:mock.context,
    format:'rgba8unorm', directLighting:'bounded', textureTransform:'pbr-uv1' });
  const a = new Node('a'), b = new Node('b'), c = new Node('c');
  b.setLocalMatrix(new Float32Array([-1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]));
  const mesh = () => ({ positions:new Float32Array([0,0,0,1,0,0,0,1,0]), normals:new Float32Array([0,0,1,0,0,1,0,0,1]), indices:new Uint32Array([0,1,2]) });
  const input = { roots:[a,b,c], meshes:[mesh(),mesh()], materials:[
    {pbrMetallicRoughness:{baseColorFactor:[1,0,0,1] as [number,number,number,number]}},
    {pbrMetallicRoughness:{baseColorFactor:[0,1,0,1] as [number,number,number,number]}, doubleSided:true}],
    meshBindings:[{node:a,meshIndex:0,materialIndex:0},{node:b,meshIndex:0,materialIndex:1},{node:c,meshIndex:1,materialIndex:0}], lights:[] };
  try {
    const before = mock.buffers.length;
    await renderer.setProgrammaticScene(input);
    const allocated = mock.buffers.slice(before);
    const vertices = allocated.filter(buffer => buffer.label === 'Terra static mesh vertices');
    const indices = allocated.filter(buffer => buffer.label === 'Terra static mesh indices');
    const uv1 = allocated.filter(buffer => buffer.label === 'Terra static mesh TEXCOORD_1');
    assert.equal(vertices.length, 2); assert.equal(indices.length, 2); assert.equal(uv1.length, 2);
    renderer.render({viewProjectionMatrix:identity,cameraPosition:[0,0,4]});
    const draws = mock.drawCalls.slice(-3);
    assert.equal(draws[0]!.vertex, draws[1]!.vertex);
    assert.equal(draws[0]!.secondVertex, draws[1]!.secondVertex);
    assert.notEqual(draws[0]!.vertex, draws[2]!.vertex, 'equal values in different meshes remain separate');
    assert.notEqual(draws[0]!.material, draws[1]!.material);
    assert.notEqual(draws[0]!.model, draws[1]!.model);
    assert.equal(draws[1]!.pipeline!.descriptor.primitive!.frontFace, 'cw');
    assert.equal(draws[1]!.pipeline!.descriptor.primitive!.cullMode, 'none');
    const originalCreate = mock.device.createBuffer.bind(mock.device);
    let vertexAllocations = 0;
    mock.device.createBuffer = ((descriptor: GPUBufferDescriptor) => {
      if (descriptor.label === 'Terra static mesh vertices' && ++vertexAllocations === 2) throw new Error('simulated second mesh allocation failure');
      return originalCreate(descriptor);
    }) as GPUDevice['createBuffer'];
    const failedStart = mock.buffers.length;
    await assert.rejects(renderer.setProgrammaticScene(input), /GPU scene allocation failed/);
    mock.device.createBuffer = originalCreate;
    assert.equal(renderer.activeDrawCount, 3, 'failed candidate retains prior scene');
    const failedBuffers = mock.buffers.slice(failedStart).filter(buffer => buffer.label?.startsWith('Terra static mesh'));
    assert.equal(failedBuffers.length, 3);
    for (const buffer of failedBuffers) assert.equal(buffer.destroyCount, 1);
    for (const buffer of [...vertices,...indices,...uv1]) assert.equal(buffer.destroyCount, 0);
    const queue = mock.device.queue as GPUQueue & { onSubmittedWorkDone: () => Promise<void> };
    const originalFence = queue.onSubmittedWorkDone;
    let releaseFence!: () => void;
    queue.onSubmittedWorkDone = () => new Promise<void>(resolve => { releaseFence = resolve; });
    const replacement = renderer.setProgrammaticScene(input);
    await new Promise<void>(resolve => setImmediate(resolve));
    assert.ok(releaseFence, 'replacement waits for the prior scene fence');
    for (const buffer of [...vertices,...indices,...uv1]) assert.equal(buffer.destroyCount, 0);
    releaseFence(); await replacement; queue.onSubmittedWorkDone = originalFence;
    for (const buffer of [...vertices,...indices,...uv1]) assert.equal(buffer.destroyCount, 1);
  } finally { mock.resolveLost(); await renderer.dispose(); }
});

test('programmatic GPU LOD preserves scene lights and distinct material groups', async (t) => {
  const { Node } = await import('../src/terra/scene/scene-graph.ts');
  const oldWorker = Object.getOwnPropertyDescriptor(globalThis, 'Worker');
  class FakeWorker {
    onmessage: ((event: { data: unknown }) => void) | null = null;
    onerror = null; onmessageerror = null;
    postMessage(message: any) {
      const input = { positions:new Float32Array(message.positions), indices:new Uint32Array(message.indices),
        attributes:Object.fromEntries(Object.entries(message.attributes).map(([name,value]) => [name,new Float32Array(value as ArrayBuffer)])) };
      const prepared = prepareAttributeAwareLods(input, {targetTriangleCounts:message.targetTriangleCounts});
      const repacked = repackAttributeAwareLodSetForViewer(prepared);
      queueMicrotask(() => this.onmessage?.({data:structuredClone({type:'result',id:message.id,prepared,repacked})}));
    }
    terminate() {}
  }
  Object.defineProperty(globalThis,'Worker',{configurable:true,value:FakeWorker});
  t.after(() => { if (oldWorker) Object.defineProperty(globalThis,'Worker',oldWorker); else Reflect.deleteProperty(globalThis,'Worker'); });
  const positions:number[] = [], normals:number[] = [], indices:number[] = [], side = 12;
  for (let y=0; y<side; y++) for (let x=0; x<side; x++) { positions.push(x/(side-1),y/(side-1),0); normals.push(0,0,1); }
  for (let y=0; y<side-1; y++) for (let x=0; x<side-1; x++) {
    const v=y*side+x; indices.push(v,v+1,v+side,v+1,v+side+1,v+side);
  }
  const left=new Node('left'), right=new Node('right'), light=new Node('point');
  right.setLocalMatrix(new Float32Array([-1,0,0,0,0,1,0,0,0,0,1,0,2,0,0,1]));
  light.setLocalMatrix(new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,3,2,1,1]));
  const input = {roots:[left,right,light], meshes:[{positions:new Float32Array(positions),normals:new Float32Array(normals),indices:new Uint32Array(indices)}],
    materials:[{}, {doubleSided:true}], meshBindings:[{node:left,meshIndex:0,materialIndex:0},{node:right,meshIndex:0,materialIndex:1}],
    lights:[{node:light,kind:'point' as const,color:[1,1,1] as [number,number,number],intensity:3}] };
  const f=1/Math.tan(.5), frame={viewFromWorld:identity,projectionFromView:new Float32Array([f,0,0,0,0,f,0,0,0,0,-1.001001,-1,0,0,-.1001001,0]),
    cameraPosition:[0,0,0] as const,timestampSeconds:1,verticalFovRadians:1,nearPlane:.1,pixelTolerance:2};
  for (const [compact,hdr] of [[false,false],[true,false],[false,true],[true,true]] as const) {
    const mock=makeMockGpu(), renderer=await createTerraStaticGlbRenderer(mock.canvas,{device:mock.device,context:mock.context,format:'rgba8unorm',
      directLighting:'bounded',gpuLod:true,directionalShadow:{mapSize:64},...(compact?{gpuLodCompaction:true as const}:{}),...(hdr?{outputColor:'hdr-reinhard' as const}:{})});
    try {
      await renderer.setProgrammaticScene(input);
      const result=await renderer.renderWithGpuLod(frame);
      assert.equal(result.mode,'gpu-indirect',result.reason ?? '');
      assert.equal(result.compacted,compact?true:undefined);
      assert.equal(result.occluderDepthMode,'disabled');
      assert.ok(mock.indirectCalls.length>1);
      for (const call of mock.indirectCalls) {
        const group=(call as typeof call & {gi?:MockBindGroup}).gi;
        assert.ok(group);
        const packet=modelBuffer(group);
        assert.equal(f32At(packet,0),1);
        assert.deepEqual([f32At(packet,8),f32At(packet,9),f32At(packet,10)],[3,2,1]);
      }
      await renderer.setProgrammaticScene({...input,lights:[{...input.lights[0]!,kind:'spot' as const,innerConeAngle:.1,outerConeAngle:.7}]});
      mock.indirectCalls.length=0;
      const spotLod=await renderer.renderWithGpuLod(frame);
      assert.equal(spotLod.mode,'gpu-indirect',spotLod.reason ?? '');
      assert.equal(spotLod.compacted,compact?true:undefined);
      for(const call of mock.indirectCalls) {
        const group=(call as typeof call & {gi?:MockBindGroup}).gi!;
        const packet=modelBuffer(group);
        assert.equal(f32At(packet,4),2);assert.equal(f32At(packet,7),Math.fround(.1));
        assert.equal(f32At(packet,11),Math.fround(.7));assert.equal(f32At(packet,14),-1);
      }
      await renderer.setProgrammaticScene(input);
      mock.indirectCalls.length=0; mock.shadowCalls.length=0;
      const combined=await renderer.renderWithGpuLodAndDirectionalShadow(frame,{direction:[0,0,1],radiance:[2,3,4]});
      assert.equal(combined.mode,'gpu-indirect-shadow',combined.reason ?? '');
      assert.equal(combined.shadowCasterGeometry,'source');
      assert.equal(combined.compacted,compact?true:undefined);
      assert.ok(mock.shadowCalls.length && mock.indirectCalls.length > 1);
      for (const call of mock.indirectCalls) {
        const draw=call as typeof call & {pipeline:MockPipeline; gi?:MockBindGroup};
        assert.match((draw.pipeline.descriptor.vertex.module as any).code,/shadow/i);
        assert.ok(draw.gi && draw.gi.label !== 'Terra static bounded direct-light group');
        assert.equal(draw.pipeline.descriptor.fragment!.targets[0]!.format,hdr?'rgba16float':'rgba8unorm');
      }
      const shadowLight=mock.buffers.find(buffer => buffer.label==='Terra static directional light uniform')!;
      assert.deepEqual([f32At(shadowLight,20),f32At(shadowLight,21),f32At(shadowLight,22)],[2,3,4]);
      const caster=mock.shadowCalls[0]!.vertex!, geometry=mock.buffers.filter(buffer=>buffer.destroyCount===0 && (buffer.label==='Terra static mesh vertices'||buffer.label==='Terra static mesh indices'));
      const state=renderer.getProgrammaticSceneState()!;
      const commands=mock.indirectCalls[0]!.commands;
      await renderer.updateProgrammaticScene({sceneGeneration:state.sceneGeneration,lights:[{lightIndex:0,intensity:2}]});
      assert.equal(caster.destroyCount,0,'light-only update retains source caster');
      mock.indirectCalls.length=0;
      const relit=await renderer.renderWithGpuLodAndDirectionalShadow(frame,{direction:[0,0,1],radiance:[2,3,4]});
      assert.equal(relit.mode,'gpu-indirect-shadow',relit.reason ?? '');
      assert.equal(mock.indirectCalls[0]!.commands,commands,'light-only update reuses the LOD owner');
      const moved=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,1,0,0,1]);
      await renderer.updateProgrammaticScene({sceneGeneration:state.sceneGeneration,nodes:[{nodeIndex:0,localMatrix:moved}]});
      assert.equal(caster.destroyCount,1,'geometry update retires old source caster');
      assert.ok(geometry.every(buffer=>buffer.destroyCount===0),'geometry buffers survive pose update');
      const updated=await renderer.renderWithGpuLodAndDirectionalShadow(frame,{direction:[0,0,1],radiance:[2,3,4]});
      assert.equal(updated.mode,'gpu-indirect-shadow',updated.reason ?? '');
      assert.notEqual(mock.shadowCalls.at(-1)!.vertex,caster,'next frame rebuilds source caster');
    } finally { mock.resolveLost(); await renderer.dispose(); }
  }
  for (const failure of ['caster','lod'] as const) {
    const mock=makeMockGpu(), renderer=await createTerraStaticGlbRenderer(mock.canvas,{device:mock.device,context:mock.context,format:'rgba8unorm',
      directLighting:'bounded',gpuLod:true,directionalShadow:{mapSize:64,...(failure==='caster'?{maxCasterBytes:36}:{})},
      ...(failure==='lod'?{maxGpuLodBytes:1}:{})});
    try {
      await renderer.setProgrammaticScene(input);
      const result=await renderer.renderWithGpuLodAndDirectionalShadow(frame,{direction:[0,0,1],radiance:[2,3,4]});
      if (failure==='caster') {
        assert.equal(result.mode,'direct-fallback');
        assert.match(result.reason ?? '',/caster.*budget/i);
        assert.equal(mock.shadowCalls.length,0);
        const packet=mock.buffers.find(buffer => buffer.label==='Terra static bounded direct-light packet')!;
        assert.equal(f32At(packet,0),1);
        assert.deepEqual([f32At(packet,8),f32At(packet,9),f32At(packet,10)],[3,2,1]);
      } else {
        assert.equal(result.mode,'shadow-fallback',result.reason ?? '');
        assert.equal(result.shadowCasterGeometry,'source');
        assert.ok(mock.shadowCalls.length && mock.drawCalls.length);
        const light=mock.buffers.find(buffer => buffer.label==='Terra static directional light uniform')!;
        assert.deepEqual([f32At(light,20),f32At(light,21),f32At(light,22)],[2,3,4]);
      }
    } finally { mock.resolveLost(); await renderer.dispose(); }
  }
});

test('explicit legacy LOD GI uses bounded per-face samples and source GI fallback', async (t) => {
  const { Node } = await import('../src/terra/scene/scene-graph.ts');
  const oldWorker = Object.getOwnPropertyDescriptor(globalThis,'Worker');
  class FakeWorker {
    onmessage:((event:{data:unknown})=>void)|null=null; onerror=null; onmessageerror=null;
    postMessage(message:any) {
      const input={positions:new Float32Array(message.positions),indices:new Uint32Array(message.indices),
        attributes:Object.fromEntries(Object.entries(message.attributes).map(([name,value])=>[name,new Float32Array(value as ArrayBuffer)]))};
      const prepared=prepareAttributeAwareLods(input,{targetTriangleCounts:message.targetTriangleCounts});
      const repacked=repackAttributeAwareLodSetForViewer(prepared);
      queueMicrotask(()=>this.onmessage?.({data:structuredClone({type:'result',id:message.id,prepared,repacked})}));
    }
    terminate(){}
  }
  Object.defineProperty(globalThis,'Worker',{configurable:true,value:FakeWorker});
  t.after(()=>{if(oldWorker)Object.defineProperty(globalThis,'Worker',oldWorker);else Reflect.deleteProperty(globalThis,'Worker');});
  const node=new Node('grid'),other=new Node('other'),light=new Node('point'),positions:number[]=[],normals:number[]=[],indices:number[]=[],side=5;
  for(let y=0;y<side;y++)for(let x=0;x<side;x++){positions.push(x/(side-1),y/(side-1),0);normals.push(0,0,1);}
  for(let y=0;y<side-1;y++)for(let x=0;x<side-1;x++){const v=y*side+x;indices.push(v,v+1,v+side,v+1,v+side+1,v+side);}
  light.setLocalMatrix(new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,3,1]));
  other.setLocalMatrix(new Float32Array([-1,0,0,0,0,1,0,0,0,0,1,0,2,0,0,1]));
  const scene={roots:[node,other,light],meshes:[{positions:new Float32Array(positions),normals:new Float32Array(normals),indices:new Uint32Array(indices)}],
    materials:[{pbrMetallicRoughness:{metallicFactor:0}},{pbrMetallicRoughness:{metallicFactor:0,baseColorFactor:[.4,.7,.8,1] as [number,number,number,number]}}],
    meshBindings:[{node,meshIndex:0,materialIndex:0},{node:other,meshIndex:0,materialIndex:1}],
    lights:[{node:light,kind:'point' as const,color:[1,1,1] as [number,number,number],intensity:2}]};
  const f=1/Math.tan(.5),frame={viewFromWorld:identity,projectionFromView:new Float32Array([f,0,0,0,0,f,0,0,0,0,-1.001001,-1,0,0,-.1001001,0]),
    cameraPosition:[0,0,0] as const,timestampSeconds:1,verticalFovRadians:1,nearPlane:.1,pixelTolerance:2};
  for(const scenario of ['normal','hdr','limited','overflow','recordFailure','resize','loss'] as const) {
    const mock=makeMockGpu(),renderer=await createTerraStaticGlbRenderer(mock.canvas,{device:mock.device,context:mock.context,format:'rgba8unorm',
      directLighting:'bounded',gpuLod:true,patchGi:{radius:4},gpuLodPatchGi:true,...(['hdr','resize','loss'].includes(scenario)?{outputColor:'hdr-reinhard' as const}:{}),...(scenario==='limited'?{maxGpuLodBytes:1}:{})});
    const passes: GPURenderPassDescriptor[]=[];
    const device=mock.device as any, baseEncoder=device.createCommandEncoder.bind(device);
    device.createCommandEncoder=(...args:unknown[])=>{const encoder=baseEncoder(...args),begin=encoder.beginRenderPass.bind(encoder);
      encoder.beginRenderPass=(descriptor:GPURenderPassDescriptor)=>{passes.push(descriptor);return begin(descriptor);};return encoder;};
    const third=new Node('third');
    const selected=scenario==='overflow'?{...scene,roots:[...scene.roots,third],meshBindings:[...scene.meshBindings,{node:third,meshIndex:0,materialIndex:0}]}:scene;
    try {
      await renderer.setProgrammaticScene(selected);
      assert.equal(renderer.patchGiStatus.state,'ready',renderer.patchGiStatus.reason ?? '');
      const sh=new Float32Array(27); sh[0]=sh[1]=sh[2]=1; await renderer.setDiffuseEnvironmentSH(sh);
      if (scenario==='recordFailure') {
        const device=mock.device as any, makeEncoder=device.createCommandEncoder.bind(device);
        let fail=true;
        device.createCommandEncoder=(...args:unknown[])=>{
          const encoder=makeEncoder(...args), begin=encoder.beginRenderPass.bind(encoder);
          encoder.beginRenderPass=(descriptor:GPURenderPassDescriptor)=>{
            const pass=begin(descriptor), draw=pass.drawIndexedIndirect.bind(pass);
            pass.drawIndexedIndirect=(...drawArgs:unknown[])=>{if(fail){fail=false;throw new Error('simulated GI indirect recording failure');} return draw(...drawArgs);};
            return pass;
          };
          return encoder;
        };
      }
      if (scenario==='resize' || scenario==='loss') {
        const device=mock.device as any, makeEncoder=device.createCommandEncoder.bind(device), pop=device.popErrorScope.bind(device);
        let intercept=false, release!:()=>void;
        device.createCommandEncoder=(descriptor?:GPUCommandEncoderDescriptor)=>{
          if(descriptor?.label==='Terra patch GI complete frame') intercept=true;
          return makeEncoder(descriptor);
        };
        device.popErrorScope=()=>{
          if(intercept){intercept=false;return new Promise<GPUError|null>(resolve=>{release=()=>resolve(null);});}
          return pop();
        };
        const pending=renderer.renderWithGpuLodAndPatchGi(frame);
        for(let i=0;i<20 && !release;i++) await new Promise<void>(resolve=>setImmediate(resolve));
        assert.ok(release,'GI compute submit reached deferred scope');
        assert.ok(mock.submissionCount()>0,'GI compute may already be submitted');
        if(scenario==='resize') mock.canvas.width=80; else mock.resolveLost();
        release(); await assert.rejects(pending,/stale|lost/i);
        assert.equal(mock.indirectCalls.length,0,'stale or lost GI frame submits no indirect color');
        assert.equal(mock.drawCalls.length,0,'stale or lost GI frame submits no source fallback color');
        continue;
      }
      const result=await renderer.renderWithGpuLodAndPatchGi(frame);
      const sceneUniform=mock.buffers.find(buffer=>buffer.label==='Terra static scene uniforms')!;
      assert.deepEqual(Array.from({length:7},(_,i)=>f32At(sceneUniform,20+i)),[0,0,0,0,0,0,0], 'GI indirect and fallback disable legacy scene light');
      if(scenario!=='normal' && scenario!=='hdr'){
        assert.equal(result.mode,'gi-fallback');
        assert.match(result.reason ?? '',scenario==='limited'?/budget|reserve/i:scenario==='overflow'?/sample cap/i:/record|failure/i);
        assert.equal(mock.indirectCalls.length,0,'fallback does not submit partial indirect raster');
        assert.ok(mock.drawCalls.length,'fallback renders source GI');
        assert.ok(mock.drawCalls.every(draw=>draw.gi?.label.includes('GI surface')));
      } else {
        assert.equal(result.mode,'gpu-indirect-gi',result.reason ?? '');
        assert.equal(result.occluderDepthMode,'disabled');
        assert.equal(mock.indirectCalls.length,4,'selector exposes source and one reduced level for each instance');
        const calls=mock.indirectCalls as Array<typeof mock.indirectCalls[number]&{secondVertex?:MockBuffer;gi?:MockBindGroup}>;
        assert.ok(calls.every(call=>call.secondVertex && call.gi?.label.includes('GI surface')));
        if(scenario==='hdr') {
          assert.equal(passes.filter(pass=>pass.label==='Terra HDR Reinhard output').length,1,'one tone pass after GI color');
          assert.ok(calls.every(call=>(call as typeof call & {pipeline:MockPipeline}).pipeline.descriptor.fragment!.targets[0]!.format==='rgba16float'));
        }
        assert.deepEqual(calls.map(call=>call.secondVertex!.label),['Terra static patch GI triangle IDs','Terra LOD GI reduced patch IDs','Terra static patch GI triangle IDs','Terra LOD GI reduced patch IDs']);
        const sampleBinding=calls[0]!.gi!.entries[0]!.resource as GPUBufferBinding;
        assert.ok((sampleBinding.size as number)>64*16 && (sampleBinding.size as number)<=128*16);
        const reducedIds=mock.buffers.filter(buffer=>buffer.label==='Terra LOD GI reduced patch IDs');
        assert.equal(reducedIds.length,2);
        const firstIds=reducedIds.map(buffer=>new DataView(buffer.data.buffer,buffer.data.byteOffset).getUint32(0,true));
        assert.ok(firstIds[0]!>=64 && firstIds[1]!>firstIds[0]!,'instances receive distinct absolute sample ranges');
        const sourceIds=mock.buffers.filter(buffer=>buffer.label==='Terra static patch GI triangle IDs');
        const unlit=await renderer.renderWithGpuLodAndPatchGi(frame,{directLights:[]});
        assert.equal(unlit.mode,'gpu-indirect-gi',unlit.reason ?? '');
        const giLightBuffer=mock.buffers.filter(buffer=>buffer.label==='Terra static GI direct-light snapshot').at(-1)!;
        assert.equal(f32At(giLightBuffer,0),0,'explicit empty light list overrides scene light');
        const state=renderer.getProgrammaticSceneState()!;
        const moved=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,.25,0,0,1]);
        await renderer.updateProgrammaticScene({sceneGeneration:state.sceneGeneration,nodes:[{nodeIndex:0,localMatrix:moved}]});
        assert.equal(renderer.patchGiStatus.state,'ready');
        assert.ok(reducedIds.every(buffer=>buffer.destroyCount===1),'old reduced GI streams are fence-retired');
        assert.ok(sourceIds.every(buffer=>buffer.destroyCount===0),'source GI raster is preserved');
        const after=await renderer.renderWithGpuLodAndPatchGi(frame);
        assert.equal(after.mode,'gpu-indirect-gi',after.reason ?? '');
        assert.ok(sourceIds.every(buffer=>buffer.destroyCount===0));
      }
    } finally {mock.resolveLost();await renderer.dispose();}
  }
  // Both instances use one primitive/material group but retain different GI sample ranges.
  const compactScene={...scene,meshBindings:scene.meshBindings.map(binding=>({...binding,materialIndex:0}))};
  for(const scenario of ['compact','compactHdr','compactLimited','compactRecordFailure'] as const) {
    const mock=makeMockGpu(),renderer=await createTerraStaticGlbRenderer(mock.canvas,{device:mock.device,context:mock.context,format:'rgba8unorm',
      directLighting:'bounded',gpuLod:true,patchGi:{radius:4},gpuLodPatchGi:true,gpuLodCompaction:true,
      ...(scenario==='compactHdr'?{outputColor:'hdr-reinhard' as const}:{}),
      ...(scenario==='compactLimited'?{maxGpuLodBytes:1}:{})});
    try {
      await renderer.setProgrammaticScene(compactScene);
      if(scenario==='compactRecordFailure') {
        const device=mock.device as any, makeEncoder=device.createCommandEncoder.bind(device); let fail=true;
        device.createCommandEncoder=(...args:unknown[])=>{
          const encoder=makeEncoder(...args),begin=encoder.beginRenderPass.bind(encoder);
          encoder.beginRenderPass=(descriptor:GPURenderPassDescriptor)=>{
            const pass=begin(descriptor),draw=pass.drawIndexedIndirect.bind(pass);
            pass.drawIndexedIndirect=(...drawArgs:unknown[])=>{if(fail){fail=false;throw new Error('simulated compact GI failure');}return draw(...drawArgs);};
            return pass;
          };return encoder;
        };
      }
      const result=await renderer.renderWithGpuLodAndPatchGi(frame);
      const sceneUniform=mock.buffers.find(buffer=>buffer.label==='Terra static scene uniforms')!;
      assert.deepEqual(Array.from({length:7},(_,i)=>f32At(sceneUniform,20+i)),[0,0,0,0,0,0,0]);
      if(scenario==='compactLimited' || scenario==='compactRecordFailure') {
        assert.equal(result.mode,'gi-fallback',result.reason ?? '');
        assert.equal(mock.indirectCalls.length,0);
        assert.ok(mock.drawCalls.length && mock.drawCalls.every(draw=>draw.gi?.label.includes('GI surface')));
      } else {
        assert.equal(result.mode,'gpu-indirect-gi',result.reason ?? '');
        assert.equal(result.compacted,true);
        const calls=mock.indirectCalls as Array<typeof mock.indirectCalls[number]&{secondVertex?:MockBuffer;gi?:MockBindGroup;pipeline:MockPipeline}>;
        assert.equal(calls.length,4,'one group has source/reduced and two winding buckets');
        assert.ok(calls.every(call=>call.secondVertex?.label==='Terra compact LOD GI local face IDs' &&
          call.vertex?.label==='Terra compact LOD GI vertices' && call.gi?.label.includes('GI surface')));
        assert.ok(calls.every(call=>call.model?.entries.length===3));
        const bases=mock.buffers.filter(buffer=>buffer.label==='Terra compact LOD GI sample bases');
        assert.equal(bases.length,2);
        assert.deepEqual(Array.from(new Uint32Array(bases[0]!.data.buffer,bases[0]!.data.byteOffset,2)),[0,32]);
        const state=renderer.getProgrammaticSceneState()!;
        const moved=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,.25,0,0,1]);
        await renderer.updateProgrammaticScene({sceneGeneration:state.sceneGeneration,nodes:[{nodeIndex:0,localMatrix:moved}]});
        assert.ok(bases.every(buffer=>buffer.destroyCount===1),'compact GI buffers retire on pose update');
        const after=await renderer.renderWithGpuLodAndPatchGi(frame);
        assert.equal(after.mode,'gpu-indirect-gi',after.reason ?? '');
      }
    } finally {mock.resolveLost();await renderer.dispose();}
  }
});

test('public GPU LOD uses decoded quantized tangent for source and reduced levels', async (t) => {
  const oldWorker = Object.getOwnPropertyDescriptor(globalThis, 'Worker');
  const oldBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  const captured: Float32Array[] = [];
  class FakeWorker {
    onmessage: ((event: { data: unknown }) => void) | null = null;
    onerror = null; onmessageerror = null;
    postMessage(message: any) {
      const input = { positions: new Float32Array(message.positions), indices: new Uint32Array(message.indices),
        attributes: Object.fromEntries(Object.entries(message.attributes).map(([name, value]) => [name, new Float32Array(value as ArrayBuffer)])) };
      captured.push((input.attributes.TANGENT as Float32Array).slice());
      const prepared = prepareAttributeAwareLods(input, { targetTriangleCounts: message.targetTriangleCounts });
      const repacked = repackAttributeAwareLodSetForViewer(prepared);
      queueMicrotask(() => this.onmessage?.({ data: structuredClone({ type: 'result', id: message.id, prepared, repacked }) }));
    }
    terminate() {}
  }
  Object.defineProperty(globalThis, 'Worker', { configurable: true, value: FakeWorker });
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => ({ width: 2, height: 2, close() {} }) });
  t.after(() => { if (oldWorker) Object.defineProperty(globalThis, 'Worker', oldWorker); else Reflect.deleteProperty(globalThis, 'Worker');
    if (oldBitmap) Object.defineProperty(globalThis, 'createImageBitmap', oldBitmap); else Reflect.deleteProperty(globalThis, 'createImageBitmap'); });
  const f = 1 / Math.tan(.5), projection = new Float32Array([f,0,0,0,0,f,0,0,0,0,-1.001001,-1,0,0,-.1001001,0]);
  const frame = { viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0,0,0] as const,
    timestampSeconds: 1, verticalFovRadians: 1, nearPlane: .1, pixelTolerance: 2 };
  for (const encoding of ['byte', 'short'] as const) for (const compact of [false, true]) {
    const bytes = quantizedTangentGpuFixture(encoding), source = parseGLB(bytes), doc = source.json as Record<string, any>;
    assert.ok(source.bin);
    const data = new DataView(source.bin.buffer, source.bin.byteOffset, source.bin.byteLength);
    for (const primitive of doc.meshes[0].primitives) {
      const n = doc.accessors[primitive.attributes.NORMAL], nv = doc.bufferViews[n.bufferView];
      for (let i = 0; i < n.count; i++) for (let c = 0; c < 3; c++)
        data.setFloat32((nv.byteOffset ?? 0) + (n.byteOffset ?? 0) + i * (nv.byteStride ?? 12) + c * 4, c === 2 ? 1 : 0, true);
      const a = doc.accessors[primitive.attributes.TANGENT], v = doc.bufferViews[a.bufferView];
      const stride = v.byteStride ?? (encoding === 'byte' ? 4 : 8);
      for (let i = 0; i < a.count; i++) for (let c = 0; c < 4; c++) {
        const value = c === 0 || c === 3 ? (encoding === 'byte' ? 127 : 32767) : 0;
        const offset = (v.byteOffset ?? 0) + (a.byteOffset ?? 0) + i * stride + c * (encoding === 'byte' ? 1 : 2);
        if (encoding === 'byte') data.setInt8(offset, value); else data.setInt16(offset, value, true);
      }
    }
    const mock = makeMockGpu();
    const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
      format: 'rgba8unorm', meshQuantization: 'position-normal', textureTransform: 'pbr-uv0', gpuLod: true,
      ...(compact ? { gpuLodCompaction: true as const } : {}) });
    try {
      captured.length = 0; await renderer.setScene(bytes);
      const lod = await renderer.renderWithGpuLod(frame);
      assert.equal(lod.mode, 'gpu-indirect', lod.reason ?? '');
      assert.equal(lod.compacted, compact ? true : undefined);
      assert.ok(captured.length > 0 && mock.indirectCalls.length > 0);
      for (const tangent of captured) for (let i = 0; i < tangent.length; i += 4) {
        assert.deepEqual(Array.from(tangent.subarray(i, i + 4)), [1,0,0,1]);
      }
      assert.ok(mock.indirectCalls.some(call => call.commands.size > 20), 'source and reduced indirect commands are encoded');
    } finally { mock.resolveLost(); await renderer.dispose(); }
  }
});

test('public GPU LOD uses selected imported light packet in legacy and compact paths', async (t) => {
  const oldWorker = Object.getOwnPropertyDescriptor(globalThis, 'Worker');
  class FakeWorker {
    onmessage: ((event: { data: unknown }) => void) | null = null;
    onerror = null; onmessageerror = null;
    postMessage(message: any) {
      const input = { positions: new Float32Array(message.positions), indices: new Uint32Array(message.indices),
        attributes: Object.fromEntries(Object.entries(message.attributes).map(([name, value]) => [name, new Float32Array(value as ArrayBuffer)])) };
      const prepared = prepareAttributeAwareLods(input, { targetTriangleCounts: message.targetTriangleCounts });
      const repacked = repackAttributeAwareLodSetForViewer(prepared);
      queueMicrotask(() => this.onmessage?.({ data: structuredClone({ type: 'result', id: message.id, prepared, repacked }) }));
    }
    terminate() {}
  }
  Object.defineProperty(globalThis, 'Worker', { configurable: true, value: FakeWorker });
  t.after(() => { if (oldWorker) Object.defineProperty(globalThis, 'Worker', oldWorker); else Reflect.deleteProperty(globalThis, 'Worker'); });
  const source = parseGLB(buildSharedAttributeAwareLodGlb());
  assert.ok(source.bin);
  const doc = structuredClone(source.json) as Record<string, any>;
  doc.extensionsUsed = ['KHR_lights_punctual'];
  doc.extensions = { KHR_lights_punctual: { lights: [{ type: 'point', intensity: 4 }] } };
  doc.nodes.push({ translation: [3, 2, 1], extensions: { KHR_lights_punctual: { light: 0 } } });
  doc.scenes[0].nodes.push(doc.nodes.length - 1);
  const makeBytes = () => rebuildGlb(doc, source.bin!);
  const f = 1 / Math.tan(.5);
  const projection = new Float32Array([f,0,0,0,0,f,0,0,0,0,-1.001001,-1,0,0,-0.1001001,0]);
  const frame = { viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0,0,0] as const,
    timestampSeconds: 1, verticalFovRadians: 1, nearPlane: .1, pixelTolerance: 2 };
  for (const [compact, hdr] of [[false,false],[true,false],[false,true],[true,true]] as const) {
    const mock = makeMockGpu();
    const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
      format: 'rgba8unorm', directLighting: 'bounded', gltfPunctualLights: true, gpuLod: true,
      directionalShadow: { mapSize: 64 }, ...(compact ? { gpuLodCompaction: true as const } : {}),
      ...(hdr ? { outputColor: 'hdr-reinhard' as const } : {}) });
    try {
      doc.nodes.at(-1).translation = [3,2,1];
      await renderer.setScene(makeBytes());
      const result = await renderer.renderWithGpuLod(frame);
      assert.equal(result.mode, 'gpu-indirect', result.reason ?? '');
      assert.equal(result.compacted, compact ? true : undefined);
      assert.ok(mock.indirectCalls.length);
      for (const call of mock.indirectCalls) {
        const group = (call as typeof call & { gi?: MockBindGroup }).gi;
        assert.ok(group, 'indirect color draw binds bounded light group 3');
        const packet = modelBuffer(group);
        assert.equal(packet.label, 'Terra static bounded direct-light packet');
        assert.equal(f32At(packet, 0), 1);
        assert.deepEqual([f32At(packet,8), f32At(packet,9), f32At(packet,10)], [3,2,1]);
      }
      doc.nodes.at(-1).translation = [8,2,1];
      await renderer.setScene(makeBytes());
      mock.indirectCalls.length = 0;
      const moved = await renderer.renderWithGpuLod(frame);
      assert.equal(moved.mode, 'gpu-indirect', moved.reason ?? '');
      const movedPacket = modelBuffer((mock.indirectCalls[0] as any).gi);
      assert.equal(f32At(movedPacket,8), 8, 'replacement uses new scene light');
      const shadow = await renderer.renderWithGpuLodAndDirectionalShadow(frame, { direction: [0,0,1], radiance: [1,1,1] });
      assert.equal(shadow.mode, 'shadow-fallback');
      assert.match(shadow.reason ?? '', /imported glTF lights/i);
    } finally { mock.resolveLost(); await renderer.dispose(); }
  }
});

test('patch GI defaults to selected glTF lights and respects explicit overrides', async (t) => {
  const source = parseGLB(buildStaticRendererGlb());
  assert.ok(source.bin);
  const document = structuredClone(source.json) as Record<string, any>;
  document.extensionsUsed = ['KHR_lights_punctual'];
  document.extensionsRequired = ['KHR_lights_punctual'];
  document.extensions = { KHR_lights_punctual: { lights: [{ type: 'point', intensity: 2, range: 8 }] } };
  document.nodes.push({ translation: [0, 0, 3], extensions: { KHR_lights_punctual: { light: 0 } } });
  document.scenes[0].nodes.push(document.nodes.length - 1);
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm',
    directLighting: 'bounded', gltfPunctualLights: true, patchGi: { radius: 4 },
  });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(rebuildGlb(document, source.bin));
  assert.equal(renderer.patchGiStatus.state, 'ready', renderer.patchGiStatus.reason ?? '');
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
  await renderer.renderWithPatchGi(frame);
  const packet = mock.buffers.filter(buffer => buffer.label === 'Terra static GI direct-light snapshot').at(-1)!;
  const patches = mock.buffers.find(buffer => buffer.label === 'Terra GI frame patches')!;
  assert.equal(f32At(packet, 0), 1);
  assert.equal(f32At(packet, 6), 8);
  assert.ok(f32At(patches, 12) > 0, 'imported light seeds outgoing patch radiance');
  await renderer.renderWithPatchGi(frame, { directLights: [] });
  assert.equal(f32At(packet, 0), 0, 'explicit empty list overrides imported sources');
  assert.equal(f32At(patches, 12), 0, 'explicit override also controls GI source patches');
  await renderer.renderWithPatchGi(frame, { directLight: { kind: 'point',
    light: { position: [0, 0, 3], intensity: [1, 1, 1], range: 1 } } });
  assert.equal(f32At(packet, 6), 1);
  assert.equal(f32At(patches, 12), 0, 'explicit finite range excludes the patch');
  await renderer.renderWithPatchGi(frame);
  assert.equal(f32At(packet, 6), 8, 'default imported lights recover after override');
  assert.ok(f32At(patches, 12) > 0);
  const replacement = renderer.setScene(buildStaticRendererGlb());
  const queuedFrame = renderer.renderWithPatchGi(frame);
  await Promise.all([replacement, queuedFrame]);
  const replacementPacket = mock.buffers.filter(buffer => buffer.label === 'Terra static GI direct-light snapshot').at(-1)!;
  assert.equal(f32At(replacementPacket, 0), 0, 'queued GI frame reads the newly committed scene lights');
});

test('bounded direct lights drive ordinary PBR draws with explicit zero and legacy fallback', async (t) => {
  const fixtures = await makeSceneFixtures();
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm', directLighting: 'bounded',
  });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(fixtures.bothScenes, 1);
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
  const point = { kind: 'point' as const, light: { position: [1, 2, 3] as const, intensity: [2, 3, 4] as const } };
  const directional = { kind: 'directional' as const, light: { directionToLight: [0, 0, 1] as const, irradiance: [0.25, 0.5, 0.75] as const } };
  const spot = { kind: 'spot' as const, light: {
    type: 'spot' as const, position: [0, 0, 4] as const, emissionDirection: [0, 0, -1] as const,
    color: [1, 0.5, 0.25] as const, intensity: 2, range: 8, innerConeAngle: 0.2, outerConeAngle: 0.5,
  } };
  renderer.render(frame);
  assert.ok(!mock.drawCalls.at(-1)!.pipeline!.descriptor.label!.includes('bounded direct-light'));
  const sceneBuffer = mock.buffers.find(buffer => buffer.label === 'Terra static scene uniforms')!;
  assert.deepEqual(Array.from({ length: 7 }, (_, i) => f32At(sceneBuffer, 20 + i)), [2, 4, 3, 1000, 4, 4, 4]);
  renderer.render(frame, { directLights: [point, directional, spot] });
  const draw = mock.drawCalls.at(-1)!;
  assert.match(draw.pipeline!.descriptor.label!, /bounded direct-light/);
  const buffer = mock.buffers.find(item => item.label === 'Terra static bounded direct-light packet')!;
  assert.equal((draw.gi!.entries[0]!.resource as GPUBufferBinding).buffer, buffer);
  assert.deepEqual(Array.from({ length: 3 }, (_, i) => f32At(buffer, i)), [3, 2, 176]);
  renderer.render(frame, { directLights: [] });
  assert.deepEqual(Array.from({ length: 3 }, (_, i) => f32At(buffer, i)), [0, 2, 16]);
  renderer.render(frame, { directLights: [{ ...point, light: { ...point.light, range: 5 } }] });
  assert.equal(f32At(buffer, 6), 5);
  renderer.render(frame, { directLights: Array.from({ length: 16 }, () => spot) });
  assert.deepEqual([f32At(buffer, 0), f32At(buffer, 2)], [16, 1040]);
  const before = mock.submissionCount();
  assert.throws(() => renderer.render(frame, { directLights: [{ ...point, light: { ...point.light, range: 0 } }] }), /range/);
  assert.throws(() => renderer.render(frame, { directLights: Array.from({ length: 17 }, () => point) }), /\[0, 16\]/);
  assert.equal(mock.submissionCount(), before, 'invalid lists are rejected before submission');
  renderer.render(frame);
  assert.ok(!mock.drawCalls.at(-1)!.pipeline!.descriptor.label!.includes('bounded direct-light'));
  assert.deepEqual(Array.from({ length: 7 }, (_, i) => f32At(sceneBuffer, 20 + i)), [2, 4, 3, 1000, 4, 4, 4]);
  await renderer.dispose();
  assert.equal(buffer.destroyCount, 1);
});

test('bounded direct lights respect a device with a 400-byte light binding', async (t) => {
  const mock = makeMockGpu();
  Object.defineProperty(mock.device.limits, 'maxStorageBufferBindingSize', { value: 400 });
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm', directLighting: 'bounded',
  });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene((await makeSceneFixtures()).bothScenes, 1);
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
  const point = { kind: 'point' as const, light: { position: [1,2,3] as const, intensity: [2,3,4] as const } };
  const lights = Array.from({ length: 8 }, () => point);
  renderer.render(frame, { directLights: lights });
  const before = mock.submissionCount();
  assert.throws(() => renderer.render(frame, { directLights: [...lights, point] }), /400 bytes/);
  assert.equal(mock.submissionCount(), before);
});

test('HDR distance fog validates finite perspective planes, density and linear color', async () => {
  const mock = makeMockGpu();
  const options = { device: mock.device, context: mock.context, format: 'rgba8unorm' as const };
  const fog = { near: 0.2, far: 100, density: 0.006, colorLinear: [0,0,0] as const };
  await assert.rejects(createTerraStaticGlbRenderer(mock.canvas, { ...options, hdrDistanceFog: fog }), /requires HDR/);
  for (const invalid of [{ near: 0 }, { far: 0.2 }, { density: -1 }, { density: Infinity }, { colorLinear: [0, NaN, 0] as const }]) {
    await assert.rejects(createTerraStaticGlbRenderer(mock.canvas, { ...options, outputColor: 'hdr-reinhard',
      hdrDistanceFog: { ...fog, ...invalid } }), /distance fog/);
  }
});

test('GPU LOD opt-in falls back to source draws when worker setup is unavailable', async (t) => {
  const fixtures = await makeSceneFixtures();
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm', gpuLod: true, gpuLodSelectedDepth: true,
  });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(fixtures.bothScenes, 1);
  const f = 1 / Math.tan(0.5);
  const perspective = new Float32Array([f, 0, 0, 0, 0, f, 0, 0, 0, 0, -1.001001, -1, 0, 0, -0.1001001, 0]);
  const frame = {
    viewFromWorld: identity, projectionFromView: perspective, cameraPosition: [0, 0, 5] as const,
    timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2,
  };
  const before = mock.submissionCount();
  const result = await renderer.renderWithGpuLod(frame);
  assert.equal(result.mode, 'direct-fallback');
  assert.ok(result.reason);
  assert.equal(renderer.gpuLodStatus.state, 'fallback');
  assert.equal(mock.submissionCount(), before + 1);
  assert.equal(mock.drawCalls.length, renderer.activeDrawCount);
  assert.ok(mock.drawCalls.every(draw => !draw.pipeline?.descriptor.label?.includes('bounded direct-light')));
  await assert.rejects(renderer.renderWithGpuLod({ ...frame, nearPlane: 0 }), /camera values/);
  assert.equal(mock.submissionCount(), before + 1);
  const orthographic = await renderer.renderWithGpuLod({ ...frame, projectionFromView: identity });
  assert.match(orthographic.reason!, /perspective projection/);
  const mismatch = await renderer.renderWithGpuLod({ ...frame, nearPlane: 0.2 });
  assert.match(mismatch.reason!, /near plane/);
  const offAxis = perspective.slice();
  offAxis[8] = 0.000001;
  const asymmetric = await renderer.renderWithGpuLod({ ...frame, projectionFromView: offAxis });
  assert.match(asymmetric.reason!, /perspective projection/);
  renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] });
  assert.equal(mock.submissionCount(), before + 5, 'ordinary render stays usable after fallback');
  assert.equal(renderer.gpuLodDiagnostics, null);
  await assert.rejects(createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm', gpuLod: true, patchGi: { radius: 1 },
  }), /cannot be combined/);
  await assert.rejects(createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm', gpuLod: true, maxGpuLodBytes: 0,
  }), /positive safe integer/);
  await assert.rejects(createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm', maxGpuLodBytes: 1024,
  }), /requires gpuLod/);
  await assert.rejects(createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm', gpuLodSelectedDepth: true,
  }), /requires gpuLod/);
});

test('HDR BLEND uses linear depth-aware pipelines and preserves HDR fallbacks', async () => {
  const fixtures = await makeSceneFixtures(), parsed = parseGLB(fixtures.bothScenes);
  const document = structuredClone(parsed.json) as Record<string, any>;
  const primitive = document.meshes[0].primitives[0];
  document.materials = [
    { alphaMode: 'OPAQUE' }, { alphaMode: 'MASK', alphaCutoff: 0.5 },
    { alphaMode: 'BLEND', pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 0.5] } },
  ];
  document.meshes = document.materials.map((_: unknown, material: number) => ({ primitives: [{ ...primitive, material }] }));
  document.nodes = [
    { mesh: 2, translation: [0, 0, 0.2] }, { mesh: 1, translation: [0, 0, 0.4] },
    { mesh: 2, translation: [0, 0, 0.8], scale: [-1, 1, 1] }, { mesh: 0, translation: [0, 0, 0.6] },
  ];
  document.scenes = [{ nodes: [0, 1, 2, 3] }]; document.scene = 0;
  const bytes = rebuildGlb(document, parsed.bin!);
  const mock = makeMockGpu(), device = mock.device as any, passes: GPURenderPassDescriptor[] = [];
  const createEncoder = device.createCommandEncoder.bind(device);
  device.createCommandEncoder = (...args: unknown[]) => {
    const encoder = createEncoder(...args), begin = encoder.beginRenderPass;
    encoder.beginRenderPass = (descriptor: GPURenderPassDescriptor) => { passes.push(descriptor); return begin(descriptor); };
    return encoder;
  };
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context, format: 'rgba8unorm',
    outputColor: 'hdr-reinhard', gpuLod: true, directionalShadow: { mapSize: 64 } });
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
  const focal = 1 / Math.tan(0.5);
  const lodFrame = { viewFromWorld: identity, projectionFromView: new Float32Array([focal, 0, 0, 0, 0, focal, 0, 0, 0, 0, -1.001001, -1, 0, 0, -0.1001001, 0]), cameraPosition: [0, 0, 5] as const,
    timestampSeconds: 0, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2 };
  try {
    const configurations = mock.contextState.configureCount;
    await renderer.setScene(bytes);
    assert.equal(mock.contextState.configureCount, configurations, 'HDR must not reconfigure an sRGB canvas view');
    renderer.render(frame);
    assert.equal(mock.drawCalls.length, 4);
    assert.deepEqual(mock.drawCalls.map(draw => Math.round(f32At(modelBuffer(draw.model), 14) * 10)), [4, 6, 8, 2]);
    for (const [i, draw] of mock.drawCalls.entries()) {
      const pipeline = draw.pipeline!.descriptor, target = pipeline.fragment!.targets[0]!;
      const code = (pipeline.fragment!.module as unknown as { code: string }).code;
      assert.equal(target.format, 'rgba16float');
      assert.doesNotMatch(code, /terraStaticLinearToSrgb\(linearColor\)|clamp\(linearColor, vec3<f32>\(0\.0\), vec3<f32>\(1\.0\)\)/);
      assert.equal(pipeline.depthStencil!.depthWriteEnabled, i < 2);
      if (i >= 2) {
        assert.equal(target.blend!.color.srcFactor, 'src-alpha');
        assert.equal(target.blend!.color.dstFactor, 'one-minus-src-alpha');
      } else assert.equal(target.blend, undefined);
    }
    assert.equal(mock.drawCalls[2]!.pipeline!.descriptor.primitive!.frontFace, 'cw');
    assert.equal(passes.filter(pass => pass.label === 'Terra HDR Reinhard output').length, 1);
    const before = mock.submissionCount();
    mock.canvas.width = 80; mock.canvas.height = 80;
    assert.throws(() => renderer.render(frame), /prepareHdrTarget/);
    assert.equal(mock.submissionCount(), before);
    await renderer.prepareHdrTarget();
    passes.length = 0;
    const lod = await renderer.renderWithGpuLod(lodFrame);
    assert.equal(lod.mode, 'direct-fallback'); assert.match(lod.reason ?? '', /BLEND/);
    assert.equal(passes.filter(pass => pass.label === 'Terra HDR Reinhard output').length, 1);
    passes.length = 0;
    const beforeShadowDraws = mock.drawCalls.length;
    const shadow = await renderer.renderWithDirectionalShadow(frame, { direction: [0, 1, 0], radiance: [1, 1, 1] });
    assert.equal(shadow.mode, 'shadow', shadow.reason ?? '');
    const shadowDraws = mock.drawCalls.slice(beforeShadowDraws);
    assert.equal(shadowDraws.length, 4, 'BLEND receivers remain in the color pass');
    assert.deepEqual(shadowDraws.map(draw => Math.round(f32At(modelBuffer(draw.model), 14) * 10)), [4, 6, 8, 2]);
    for (const [i, draw] of shadowDraws.entries()) {
      const pipeline = draw.pipeline!.descriptor, target = pipeline.fragment!.targets[0]!;
      const code = (pipeline.fragment!.module as unknown as { code: string }).code;
      assert.equal(target.format, 'rgba16float');
      assert.doesNotMatch(code, /terraStaticLinearToSrgb\(linearColor\)|clamp\(linearColor, vec3<f32>\(0\.0\), vec3<f32>\(1\.0\)\)/);
      assert.match(code, /material\.alpha\.x < 2\.5/);
      assert.equal(pipeline.depthStencil!.depthWriteEnabled, i < 2);
      if (i >= 2) { assert.equal(target.blend!.color.srcFactor, 'src-alpha'); assert.equal(target.blend!.color.dstFactor, 'one-minus-src-alpha'); }
      else assert.equal(target.blend, undefined);
    }
    assert.equal(shadowDraws[2]!.pipeline!.descriptor.primitive!.frontFace, 'cw');
    assert.equal(mock.shadowCalls.filter(call => call.pass === 'Terra directional shadow depth pass').length, 1, 'only OPAQUE geometry uses the opaque caster stream');
    assert.equal(passes.filter(pass => pass.label === 'Terra HDR Reinhard output').length, 1);
    const priorDrawCount = renderer.activeDrawCount;
    await assert.rejects(renderer.setScene(fixtures.animated), /static scenes|animation|animated/i);
    assert.equal(renderer.activeDrawCount, priorDrawCount, 'invalid replacement preserves the active scene');
    const submitted = mock.submissionCount();
    mock.resolveLost(); await new Promise<void>(resolve => setImmediate(resolve));
    assert.throws(() => renderer.render(frame), /lost/i);
    assert.equal(mock.submissionCount(), submitted);
  } finally { mock.resolveLost(); await renderer.dispose(); }
  const giMock = makeMockGpu();
  const gi = await createTerraStaticGlbRenderer(giMock.canvas, { device: giMock.device, context: giMock.context, format: 'rgba8unorm',
    outputColor: 'hdr-reinhard', patchGi: { radius: 1 } });
  try {
    await gi.setScene(bytes);
    assert.equal(gi.patchGiStatus.state, 'unsupported');
    const beforeGi = giMock.submissionCount();
    await assert.rejects(gi.renderWithPatchGi(frame), /BLEND/i);
    assert.equal(giMock.submissionCount(), beforeGi);
    gi.render(frame);
    assert.equal(giMock.drawCalls.length, 4, 'unsupported GI does not remove baseline HDR rendering');
  } finally { giMock.resolveLost(); await gi.dispose(); }
});

test('SDR mixed BLEND directional shadow keeps opaque casters and sorted linear receivers', async () => {
  const fixtures = await makeSceneFixtures(), parsed = parseGLB(fixtures.bothScenes);
  const document = structuredClone(parsed.json) as Record<string, any>;
  const primitive = document.meshes[0].primitives[0];
  document.materials = [{ alphaMode: 'OPAQUE' }, { alphaMode: 'BLEND', doubleSided:true,
    pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 0.5] } }];
  document.meshes = document.materials.map((_: unknown, material: number) => ({ primitives: [{ ...primitive, material }] }));
  document.nodes = [{mesh:1,translation:[0,0,.2]}, {mesh:0,translation:[0,0,.6]},
    {mesh:1,translation:[0,0,.8],scale:[-1,1,1]}];
  document.scenes = [{nodes:[0,1,2]}]; document.scene = 0;
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {device:mock.device,context:mock.context,
    format:'rgba8unorm',directionalShadow:{mapSize:64,maxCasterBytes:256*1024*1024}});
  const frame = {viewProjectionMatrix:identity,cameraPosition:[0,0,5] as const};
  try {
    await renderer.setScene(rebuildGlb(document,parsed.bin!));
    const result = await renderer.renderWithDirectionalShadow(frame,{direction:[0,1,0],radiance:[1,1,1]});
    assert.equal(result.mode,'shadow',result.reason ?? '');
    assert.deepEqual(mock.drawCalls.map(draw=>Math.round(f32At(modelBuffer(draw.model),14)*10)),[6,8,2]);
    assert.equal(mock.shadowCalls.filter(call=>call.pass==='Terra directional shadow depth pass').length,1);
    for(const [i,draw] of mock.drawCalls.entries()) {
      const pipeline=draw.pipeline!.descriptor,target=pipeline.fragment!.targets[0]!;
      const code=(pipeline.fragment!.module as unknown as {code:string}).code;
      assert.equal(target.format,'rgba8unorm-srgb');
      assert.match(code,/clamp\(linearColor, vec3<f32>\(0\.0\), vec3<f32>\(1\.0\)\)/);
      assert.equal(pipeline.depthStencil!.depthWriteEnabled,i===0);
      assert.equal(Boolean(target.blend),i>0);
    }
    assert.equal(mock.drawCalls[1]!.pipeline!.descriptor.primitive!.frontFace,'cw');
    assert.equal(mock.drawCalls[1]!.pipeline!.descriptor.primitive!.cullMode,'none');
  } finally {mock.resolveLost();await renderer.dispose();}
  const limited = makeMockGpu();
  const fallbackRenderer = await createTerraStaticGlbRenderer(limited.canvas, {device:limited.device,context:limited.context,
    format:'rgba8unorm',directionalShadow:{mapSize:64,maxCasterBytes:36}});
  try {
    await fallbackRenderer.setScene(rebuildGlb(document,parsed.bin!));
    const result = await fallbackRenderer.renderWithDirectionalShadow(frame,{direction:[0,1,0],radiance:[1,1,1]});
    assert.equal(result.mode,'direct-fallback');assert.match(result.reason ?? '',/budget/);
    assert.equal(limited.drawCalls.length,3,'budget fallback retains all color draws including BLEND');
  } finally {limited.resolveLost();await fallbackRenderer.dispose();}
});

test('HDR exposure validates input and survives scene and target replacement', async () => {
  const fixtures = await makeSceneFixtures(), mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', outputColor: 'hdr-reinhard' });
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
  try {
    await renderer.setScene(fixtures.blended, 1);
    const exposure = mock.buffers.find(buffer => buffer.label === 'Terra HDR exposure')!;
    assert.equal(exposure.size, 16); assert.equal(f32At(exposure, 0), 1);
    for (const invalid of [-Number.MIN_VALUE, 64 + 1e-8, NaN, Infinity, -Infinity]) {
      await assert.rejects(renderer.setHdrExposure(invalid), /exposure/i);
      assert.equal(f32At(exposure, 0), 1);
    }
    for (const value of [0, 0.5, 2, 64]) {
      await renderer.setHdrExposure(value);
      assert.equal(f32At(exposure, 0), value);
    }
    await renderer.setHdrExposure(2);
    renderer.render(frame);
    assert.ok(mock.drawCalls.some(draw => draw.pipeline!.descriptor.fragment!.targets[0]!.blend));
    await renderer.setScene(fixtures.bothScenes, 0);
    mock.canvas.width = 80; mock.canvas.height = 80; await renderer.prepareHdrTarget();
    assert.equal(f32At(exposure, 0), 2, 'renderer-owned exposure survives scene and target changes');
    renderer.render(frame);
    mock.resolveLost(); await new Promise<void>(resolve => setImmediate(resolve));
    await assert.rejects(renderer.setHdrExposure(1), /lost/i);
    assert.equal(f32At(exposure, 0), 2);
  } finally { mock.resolveLost(); await renderer.dispose(); }
  await assert.rejects(renderer.setHdrExposure(1), /dispos/i);
  const sdrMock = makeMockGpu();
  const sdr = await createTerraStaticGlbRenderer(sdrMock.canvas, { device: sdrMock.device, context: sdrMock.context, format: 'rgba8unorm' });
  try {
    await assert.rejects(sdr.setHdrExposure(2), /HDR/i);
    assert.equal(sdrMock.buffers.some(buffer => buffer.label === 'Terra HDR exposure'), false);
  } finally { sdrMock.resolveLost(); await sdr.dispose(); }
});

test('HDR exposure buffer survives a rejected retirement fence until loss', async () => {
  const mock = makeMockGpu(), queue = mock.device.queue as any;
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', outputColor: 'hdr-reinhard' });
  await renderer.setScene(buildStaticRendererGlb());
  renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] });
  const exposure = mock.buffers.find(buffer => buffer.label === 'Terra HDR exposure')!;
  queue.onSubmittedWorkDone = () => Promise.reject(new Error('simulated fence failure'));
  const disposal = renderer.dispose();
  await new Promise<void>(resolve => setImmediate(resolve));
  assert.equal(exposure.destroyCount, 0, 'failed fence does not prove work completed');
  mock.resolveLost(); await disposal;
  assert.equal(exposure.destroyCount, 1);
});

test('HDR exposure remains ordered after pending LOD and rejects queued update on loss', async (t) => {
  const oldWorker = Object.getOwnPropertyDescriptor(globalThis, 'Worker');
  let release!: () => void, signal!: () => void;
  let gate = new Promise<void>(resolve => { release = resolve; });
  let entered = new Promise<void>(resolve => { signal = resolve; });
  class DeferredWorker {
    onmessage: ((event: { data: unknown }) => void) | null = null;
    onerror = null; onmessageerror = null;
    postMessage(message: any) {
      signal(); void gate.then(() => {
        const input = { positions: new Float32Array(message.positions), indices: new Uint32Array(message.indices),
          attributes: Object.fromEntries(Object.entries(message.attributes).map(([name, value]) => [name, new Float32Array(value as ArrayBuffer)])) };
        const prepared = prepareAttributeAwareLods(input, { targetTriangleCounts: message.targetTriangleCounts });
        const repacked = repackAttributeAwareLodSetForViewer(prepared);
        this.onmessage?.({ data: structuredClone({ type: 'result', id: message.id, prepared, repacked }) });
      });
    }
    terminate() {}
  }
  Object.defineProperty(globalThis, 'Worker', { configurable: true, value: DeferredWorker });
  t.after(() => { if (oldWorker) Object.defineProperty(globalThis, 'Worker', oldWorker); else Reflect.deleteProperty(globalThis, 'Worker'); });
  const f = 1 / Math.tan(0.5);
  const frame = { viewFromWorld: identity, projectionFromView: new Float32Array([f,0,0,0,0,f,0,0,0,0,-1.001001,-1,0,0,-0.1001001,0]),
    cameraPosition: [0,0,0] as const, timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2 };
  for (const lose of [false, true]) {
    const mock = makeMockGpu();
    const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
      format: 'rgba8unorm', outputColor: 'hdr-reinhard', gpuLod: true });
    try {
      await renderer.setScene(buildSharedAttributeAwareLodGlb());
      const exposure = mock.buffers.find(buffer => buffer.label === 'Terra HDR exposure')!;
      const queue = mock.device.queue as any, submit = queue.submit.bind(queue), submitted: number[] = [];
      queue.submit = (commands: unknown) => { submitted.push(f32At(exposure, 0)); return submit(commands); };
      const pending = renderer.renderWithGpuLod(frame); await entered;
      const update = renderer.setHdrExposure(2);
      assert.equal(f32At(exposure, 0), 1);
      if (lose) { mock.resolveLost(); await new Promise<void>(resolve => setImmediate(resolve)); }
      release();
      if (lose) {
        await assert.rejects(pending, /lost|unavailable/i);
        await assert.rejects(update, /lost|disposed/i);
        assert.equal(f32At(exposure, 0), 1);
      } else {
        assert.equal((await pending).mode, 'gpu-indirect'); await update;
        assert.ok(submitted.length > 0 && submitted.every(value => value === 1));
        assert.equal(f32At(exposure, 0), 2);
      }
    } finally { release(); mock.resolveLost(); await renderer.dispose(); }
    entered = new Promise<void>(resolve => { signal = resolve; });
    gate = new Promise<void>(resolve => { release = resolve; });
  }
});

test('HDR exposure waits for earlier GI and shadow frames', async () => {
  const fixtures = await makeSceneFixtures();
  for (const mode of ['gi', 'shadow'] as const) {
    const mock = makeMockGpu(), device = mock.device as any;
    const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
      format: 'rgba8unorm', outputColor: 'hdr-reinhard',
      ...(mode === 'gi' ? { patchGi: { radius: 100, minNormalDot: 0.25 } } : { directionalShadow: { mapSize: 64 } }) });
    let release!: () => void, signal!: () => void;
    const gate = new Promise<void>(resolve => { release = resolve; });
    const entered = new Promise<void>(resolve => { signal = resolve; });
    try {
      await renderer.setScene(fixtures.bothScenes, 0);
      const exposure = mock.buffers.find(buffer => buffer.label === 'Terra HDR exposure')!;
      const oldPop = device.popErrorScope.bind(device);
      let once = true;
      device.popErrorScope = async () => { if (once) { once = false; signal(); await gate; } return oldPop(); };
      const queue = device.queue, submit = queue.submit.bind(queue), submitted: number[] = [];
      queue.submit = (commands: unknown) => { submitted.push(f32At(exposure, 0)); return submit(commands); };
      const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
      const pending = mode === 'gi' ? renderer.renderWithPatchGi(frame, { directLights: [] })
        : renderer.renderWithDirectionalShadow(frame, { direction: [0, 1, 0], radiance: [1, 1, 1] });
      await entered;
      const update = renderer.setHdrExposure(2);
      assert.equal(f32At(exposure, 0), 1, 'setter cannot overtake prior frame');
      release(); await pending; await update;
      assert.ok(submitted.length > 0 && submitted.every(value => value === 1));
      assert.equal(f32At(exposure, 0), 2);
      renderer.render(frame); assert.equal(submitted.at(-1), 2);
    } finally { release(); mock.resolveLost(); await renderer.dispose(); }
  }
});

test('public HDR bloom records four linear passes before one tone and fails closed on resize', async (t) => {
  const oldWorker = Object.getOwnPropertyDescriptor(globalThis, 'Worker');
  class BloomWorker {
    onmessage: ((event: { data: unknown }) => void) | null = null;
    onerror = null; onmessageerror = null;
    postMessage(message: any) {
      const input = { positions: new Float32Array(message.positions), indices: new Uint32Array(message.indices),
        attributes: Object.fromEntries(Object.entries(message.attributes).map(([name, value]) => [name, new Float32Array(value as ArrayBuffer)])) };
      const prepared = prepareAttributeAwareLods(input, { targetTriangleCounts: message.targetTriangleCounts });
      const repacked = repackAttributeAwareLodSetForViewer(prepared);
      queueMicrotask(() => this.onmessage?.({ data: structuredClone({ type: 'result', id: message.id, prepared, repacked }) }));
    }
    terminate() {}
  }
  Object.defineProperty(globalThis, 'Worker', { configurable: true, value: BloomWorker });
  t.after(() => { if (oldWorker) Object.defineProperty(globalThis, 'Worker', oldWorker); else Reflect.deleteProperty(globalThis, 'Worker'); });
  const mock = makeMockGpu(), device = mock.device as any, passes: GPURenderPassDescriptor[] = [], groups: GPUBindGroupDescriptor[] = [];
  const originalTexture = device.createTexture.bind(device), textures: Array<{ descriptor: GPUTextureDescriptor; texture: any }> = [];
  device.createTexture = (descriptor: GPUTextureDescriptor) => {
    const texture = originalTexture(descriptor); texture.usage = descriptor.usage; textures.push({ descriptor, texture }); return texture;
  };
  const originalGroup = device.createBindGroup.bind(device);
  device.createBindGroup = (descriptor: GPUBindGroupDescriptor) => { groups.push(descriptor); return originalGroup(descriptor); };
  const originalEncoder = device.createCommandEncoder.bind(device);
  device.createCommandEncoder = (...args: unknown[]) => {
    const encoder = originalEncoder(...args), begin = encoder.beginRenderPass;
    encoder.beginRenderPass = (descriptor: GPURenderPassDescriptor) => { passes.push(descriptor); return begin(descriptor); };
    return encoder;
  };
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context, format: 'rgba8unorm',
    outputColor: 'hdr-reinhard', hdrBloom: { threshold: 1, knee: .5, radius: 3, intensity: .7 },
    gpuLod: true, directionalShadow: { mapSize: 64 } });
  try {
    await renderer.setScene(buildStaticRendererGlb());
    const frame = { viewProjectionMatrix: identity, cameraPosition: [0,0,5] as const };
    const verify = () => {
      const labels = passes.map(pass => pass.label ?? '');
      const tone = labels.indexOf('Terra HDR Reinhard output'), names = [
        'Terra bloom threshold and downsample', 'Terra bloom horizontal blur',
        'Terra bloom vertical blur', 'Terra bloom additive HDR composite',
      ];
      const positions = names.map(name => labels.indexOf(name));
      assert.ok(positions[0]! > 0 && positions.every((value, index) => index === 0 || value > positions[index - 1]!));
      assert.ok(tone > positions[3]!); assert.equal(labels.filter(label => label === 'Terra HDR Reinhard output').length, 1);
      const hdr = textures.find(item => item.descriptor.label === 'Terra static HDR color target')!.texture;
      const composite = textures.find(item => item.descriptor.label === 'Terra bloom linear HDR composite')!.texture;
      const sourceView = (passes[0]!.colorAttachments[0] as GPURenderPassColorAttachment).view as unknown as { texture: unknown };
      assert.equal(sourceView.texture, hdr);
      assert.ok(groups.some(group => group.entries.some(entry => (entry.resource as any)?.texture === hdr)));
      assert.ok(groups.some(group => group.entries.some(entry => (entry.resource as any)?.texture === composite)));
    };
    renderer.render(frame); verify();
    const initial = mock.submissionCount();
    mock.canvas.width = 80; mock.canvas.height = 80;
    assert.throws(() => renderer.render(frame), /prepareHdrTarget/i);
    assert.equal(mock.submissionCount(), initial);
    await renderer.prepareHdrTarget(); passes.length = 0; renderer.render(frame);
    assert.equal(passes.filter(pass => pass.label === 'Terra bloom additive HDR composite').length, 1);
    assert.equal(passes.filter(pass => pass.label === 'Terra HDR Reinhard output').length, 1);
    const focal = 1 / Math.tan(.5);
    const lodFrame = { viewFromWorld: identity,
      projectionFromView: new Float32Array([focal,0,0,0,0,focal,0,0,0,0,-1.001001,-1,0,0,-.1001001,0]),
      cameraPosition: [0,0,5] as const, timestampSeconds: 1, verticalFovRadians: 1, nearPlane: .1, pixelTolerance: 2 };
    await renderer.setScene(buildSharedAttributeAwareLodGlb());
    passes.length = 0;
    const reduced = await renderer.renderWithGpuLod(lodFrame);
    assert.equal(reduced.mode, 'gpu-indirect', reduced.reason ?? '');
    assert.equal(passes.filter(pass => pass.label === 'Terra bloom additive HDR composite').length, 1);
    assert.equal(passes.filter(pass => pass.label === 'Terra HDR Reinhard output').length, 1);
    passes.length = 0;
    const shadowed = await renderer.renderWithDirectionalShadow(frame, { direction: [0,1,0], radiance: [1,1,1] });
    assert.equal(shadowed.mode, 'shadow', shadowed.reason ?? '');
    assert.equal(passes.filter(pass => pass.label === 'Terra bloom additive HDR composite').length, 1);
    assert.equal(passes.filter(pass => pass.label === 'Terra HDR Reinhard output').length, 1);
    passes.length = 0;
    const combined = await renderer.renderWithGpuLodAndDirectionalShadow(lodFrame, { direction: [0,1,0], radiance: [1,1,1] });
    assert.equal(combined.mode, 'gpu-indirect-shadow', combined.reason ?? '');
    assert.equal(passes.filter(pass => pass.label === 'Terra bloom additive HDR composite').length, 1);
    assert.equal(passes.filter(pass => pass.label === 'Terra HDR Reinhard output').length, 1);
    const fixtures = await makeSceneFixtures(); await renderer.setScene(fixtures.blended, 1);
    passes.length = 0;
    const lod = await renderer.renderWithGpuLod({ viewFromWorld: identity,
      projectionFromView: new Float32Array([focal,0,0,0,0,focal,0,0,0,0,-1.001001,-1,0,0,-.1001001,0]),
      cameraPosition: [0,0,5], timestampSeconds: 1, verticalFovRadians: 1, nearPlane: .1, pixelTolerance: 2 });
    assert.equal(lod.mode, 'direct-fallback'); assert.match(lod.reason ?? '', /BLEND/i);
    assert.equal(passes.filter(pass => pass.label === 'Terra bloom additive HDR composite').length, 1);
    assert.equal(passes.filter(pass => pass.label === 'Terra HDR Reinhard output').length, 1);
    passes.length = 0;
    const shadow = await renderer.renderWithDirectionalShadow(frame, { direction: [0,1,0], radiance: [1,1,1] });
    assert.equal(shadow.mode, 'direct-fallback'); assert.match(shadow.reason ?? '', /BLEND/i);
    assert.equal(passes.filter(pass => pass.label === 'Terra bloom additive HDR composite').length, 1);
  } finally { mock.resolveLost(); await renderer.dispose(); }
});

test('HDR bloom resize remains fail-closed during delayed setup and loss', async () => {
  const mock = makeMockGpu(), device = mock.device as any, originalTexture = device.createTexture.bind(device);
  device.createTexture = (descriptor: GPUTextureDescriptor) => { const texture = originalTexture(descriptor); texture.usage = descriptor.usage; return texture; };
  const originalShader = device.createShaderModule.bind(device);
  let delay = false, signal!: () => void, release!: () => void;
  const entered = new Promise<void>(resolve => { signal = resolve; });
  const gate = new Promise<void>(resolve => { release = resolve; });
  device.createShaderModule = (descriptor: GPUShaderModuleDescriptor) => {
    const module = originalShader(descriptor);
    if (delay && descriptor.label === 'Terra texture bloom WGSL') {
      module.getCompilationInfo = async () => { signal(); await gate; return { messages: [] }; };
    }
    return module;
  };
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context, format: 'rgba8unorm',
    outputColor: 'hdr-reinhard', hdrBloom: { threshold: 1, knee: .5, radius: 3, intensity: .7 } });
  try {
    await renderer.setScene(buildStaticRendererGlb());
    const frame = { viewProjectionMatrix: identity, cameraPosition: [0,0,5] as const };
    renderer.render(frame);
    mock.canvas.width = 80; mock.canvas.height = 80; delay = true;
    const preparing = renderer.prepareHdrTarget();
    await entered;
    const before = mock.submissionCount();
    assert.throws(() => renderer.render(frame), /bloom|prepareHdrTarget/i);
    assert.equal(mock.submissionCount(), before);
    mock.resolveLost(); release();
    await assert.rejects(preparing, /lost|Bloom|HDR/i);
    assert.equal(mock.submissionCount(), before);
  } finally { release(); mock.resolveLost(); await renderer.dispose(); }
});

test('HDR bloom composes after GI and deformed morph rendering', async (t) => {
  const previousBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => ({ width: 1, height: 1, close() {} }) });
  t.after(() => { if (previousBitmap) Object.defineProperty(globalThis, 'createImageBitmap', previousBitmap); else Reflect.deleteProperty(globalThis, 'createImageBitmap'); });
  for (const mode of ['gi', 'morph'] as const) {
    const mock = makeMockGpu(), device = mock.device as any, events: string[] = [];
    const texture = device.createTexture.bind(device);
    device.createTexture = (descriptor: GPUTextureDescriptor) => { const value = texture(descriptor); value.usage = descriptor.usage; return value; };
    const createEncoder = device.createCommandEncoder.bind(device);
    device.createCommandEncoder = (...args: unknown[]) => {
      const encoder = createEncoder(...args), render = encoder.beginRenderPass, compute = encoder.beginComputePass;
      encoder.beginComputePass = (descriptor?: GPUComputePassDescriptor) => { events.push('compute'); return compute(descriptor); };
      encoder.beginRenderPass = (descriptor: GPURenderPassDescriptor) => { events.push(descriptor.label ?? 'color'); return render(descriptor); };
      return encoder;
    };
    const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context, format: 'rgba8unorm',
      outputColor: 'hdr-reinhard', hdrBloom: { threshold: 1, knee: .5, radius: 3, intensity: .7 },
      ...(mode === 'gi' ? { patchGi: { radius: 100, minNormalDot: .25 } } : { morphSkinPnt: 'single-draw' as const }) });
    try {
      const fixtures = await makeSceneFixtures();
      await renderer.setScene(mode === 'gi' ? fixtures.bothScenes : buildMorphSkinPntAnimatedGlb({ normalMap: true }), 0);
      const frame = { viewProjectionMatrix: identity, cameraPosition: [0,0,5] as const };
      events.length = 0;
      if (mode === 'gi') await renderer.renderWithPatchGi(frame, { directLights: [] }); else renderer.render(frame);
      const bloom = events.indexOf('Terra bloom threshold and downsample'), tone = events.indexOf('Terra HDR Reinhard output');
      assert.ok(events.indexOf('compute') >= 0 && bloom > events.indexOf('compute') && tone > bloom);
      assert.equal(events.filter(event => event === 'Terra HDR Reinhard output').length, 1);
      assert.equal(events.filter(event => event === 'Terra bloom additive HDR composite').length, 1);
    } finally { mock.resolveLost(); await renderer.dispose(); }
  }
});

test('HDR patch GI renders linear color once and invalidates history after late resize', async () => {
  const fixtures = await makeSceneFixtures(), mock = makeMockGpu(), device = mock.device as any;
  const passes: GPURenderPassDescriptor[] = [];
  const originalEncoder = device.createCommandEncoder.bind(device);
  device.createCommandEncoder = (...args: unknown[]) => {
    const encoder = originalEncoder(...args), begin = encoder.beginRenderPass;
    encoder.beginRenderPass = (descriptor: GPURenderPassDescriptor) => { passes.push(descriptor); return begin(descriptor); };
    return encoder;
  };
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', outputColor: 'hdr-reinhard', patchGi: { radius: 100, minNormalDot: 0.25, historyWeight: 0.6 } });
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };
  try {
    await renderer.setScene(fixtures.bothScenes, 0);
    const coefficients = new Float32Array(27); coefficients[0] = 0.75;
    await renderer.setDiffuseEnvironmentSH(coefficients);
    const before = mock.submissionCount();
    await renderer.renderWithPatchGi(frame, { directLights: [] });
    assert.equal(mock.submissionCount(), before + 2, 'GI compute and raster are separate submissions');
    assert.equal(passes.filter(pass => pass.label === 'Terra HDR Reinhard output').length, 1);
    const draw = mock.drawCalls.at(-1)!;
    assert.equal(draw.pipeline!.descriptor.fragment!.targets[0]!.format, 'rgba16float');
    const code = (draw.pipeline!.descriptor.fragment!.module as unknown as { code: string }).code;
    assert.match(code, /return vec4<f32>\(linearColor, outputAlpha\)/);
    assert.doesNotMatch(code, /terraStaticLinearToSrgb\(linearColor\)/);
    assert.ok(draw.gi?.entries.some(entry => entry.binding === 0));
    assert.ok(draw.gi?.entries.some(entry => entry.binding === 1));
    const packet = mock.buffers.filter(buffer => buffer.label === 'Terra static GI direct-light snapshot').at(-1)!;
    assert.equal(f32At(packet, 0), 0);
    const sh = mock.buffers.find(buffer => buffer.label === 'Terra static zero SH uniforms')!;
    assert.equal(f32At(sh, 0), 0.75);
    assert.equal(f32At(sh, 36), 1);
    const temporal = mock.buffers.find(buffer => buffer.label === 'Terra GI temporal params')!;
    await renderer.renderWithPatchGi(frame, { directLights: [] });
    assert.equal(new DataView(temporal.data.buffer).getUint32(4, true), 1, 'matching frames use history');
    passes.length = 0;
    const submit = device.queue.submit.bind(device.queue);
    let resizeOnSubmit = true;
    device.queue.submit = (commands: GPUCommandBuffer[]) => {
      submit(commands);
      if (resizeOnSubmit) { resizeOnSubmit = false; mock.canvas.width = 80; mock.canvas.height = 80; }
    };
    const beforeResize = mock.submissionCount();
    await assert.rejects(renderer.renderWithPatchGi(frame, { directLights: [] }), /HDR target|prepareHdrTarget/);
    assert.equal(mock.submissionCount(), beforeResize + 1, 'already submitted GI compute is allowed');
    assert.equal(passes.length, 0, 'no stale color or tone pass is recorded');
    await renderer.prepareHdrTarget();
    await renderer.renderWithPatchGi(frame, { directLights: [] });
    assert.equal(new DataView(temporal.data.buffer).getUint32(4, true), 0, 'stale GI output invalidates history');
    await renderer.setInstanceWorldTransform(0, identity);
    const beforeUnsupported = mock.submissionCount();
    await assert.rejects(renderer.renderWithPatchGi(frame), /world overrides/i);
    assert.equal(mock.submissionCount(), beforeUnsupported);
  } finally { mock.resolveLost(); await renderer.dispose(); }
});

test('HDR patch GI device loss during binding submits no stale color or tone', async () => {
  const fixtures = await makeSceneFixtures(), mock = makeMockGpu(), device = mock.device as any;
  const passes: GPURenderPassDescriptor[] = [];
  const originalEncoder = device.createCommandEncoder.bind(device);
  device.createCommandEncoder = (...args: unknown[]) => {
    const encoder = originalEncoder(...args), begin = encoder.beginRenderPass;
    encoder.beginRenderPass = (descriptor: GPURenderPassDescriptor) => { passes.push(descriptor); return begin(descriptor); };
    return encoder;
  };
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', outputColor: 'hdr-reinhard', patchGi: { radius: 100, minNormalDot: 0.25 } });
  try {
    await renderer.setScene(fixtures.bothScenes, 0);
    const createGroup = device.createBindGroup.bind(device);
    let lostAtBinding = false;
    device.createBindGroup = (descriptor: GPUBindGroupDescriptor) => {
      const group = createGroup(descriptor);
      if (descriptor.label?.includes('GI surface and direct-light')) { lostAtBinding = true; mock.resolveLost(); }
      return group;
    };
    const before = mock.submissionCount();
    await assert.rejects(renderer.renderWithPatchGi({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] }, { directLights: [] }), /lost|binding/i);
    assert.equal(lostAtBinding, true);
    assert.equal(mock.submissionCount(), before + 1, 'GI compute may already have been submitted');
    assert.equal(passes.length, 0, 'no color or tone pass after loss');
  } finally { mock.resolveLost(); await renderer.dispose(); }
});

test('opt-in patch GI binds coordinator output to the matching expanded PBR triangles and rejects unsupported GI without disabling baseline rendering', async (t) => {
  const fixtures = await makeSceneFixtures();
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device,
    context: mock.context,
    format: 'rgba8unorm',
    patchGi: { radius: 100, minNormalDot: 0.25, historyWeight: 0 },
  });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  assert.equal(renderer.patchGiStatus.state, 'idle', renderer.patchGiStatus.reason ?? '');
  await renderer.setScene(fixtures.bothScenes, 0);
  assert.equal(renderer.patchGiStatus.state, 'ready');
  assert.ok(renderer.patchGiStatus.patchCount > 0 && renderer.patchGiStatus.patchCount <= 128);

  mock.drawCalls.length = 0;
  const frame = {
    viewProjectionMatrix: identity,
    cameraPosition: [0, 0, 5] as const,
  };
  const light = { kind: 'point' as const, light: { position: [0, 0, 4] as const, intensity: [2, 3, 4] as const } };
  const originalInstances = renderer.getInstances();
  assert.equal(originalInstances.length, 3);
  const changed = originalInstances[0]!.worldMatrix.slice();
  changed[0] = -2;
  changed[12] = 7;
  const pendingMove = renderer.setInstanceWorldTransform(0, changed);
  changed.fill(0);
  await pendingMove;
  assert.equal(renderer.patchGiStatus.state, 'unsupported');
  assert.match(renderer.patchGiStatus.reason ?? '', /world overrides/);
  assert.equal(renderer.getInstances()[0]!.worldMatrix[12], 7, 'the queued matrix is a snapshot');
  const externalCopy = renderer.getInstances()[0]!.worldMatrix;
  externalCopy[12] = 99;
  assert.equal(renderer.getInstances()[0]!.worldMatrix[12], 7, 'instance inspection never exposes mutable state');
  mock.drawCalls.length = 0;
  renderer.render(frame);
  assert.equal(f32At(modelBuffer(mock.drawCalls[0]!.model), 12), 7);
  assert.equal(f32At(modelBuffer(mock.drawCalls[0]!.model), 16), -0.5, 'normal matrix follows nonuniform mirrored transform');
  assert.equal(mock.drawCalls[0]!.pipeline!.descriptor.primitive!.frontFace, 'cw');
  assert.equal(f32At(modelBuffer(mock.drawCalls[1]!.model), 12), -4, 'other instance remains unchanged');
  await assert.rejects(renderer.renderWithPatchGi(frame, { directLight: light }), /world overrides/);
  await renderer.setInstanceWorldTransform(0);
  assert.equal(renderer.patchGiStatus.state, 'ready', 'reset restores imported GI eligibility');
  assert.equal(renderer.getInstances()[0]!.worldMatrix[12], originalInstances[0]!.worldMatrix[12]);
  mock.drawCalls.length = 0;
  mock.failNextPatchGiLightUpload();
  await assert.rejects(
    renderer.renderWithPatchGi(frame, { directLight: light }),
    /GI PBR direct-light binding failed|simulated transient GI light upload failure/,
  );
  assert.equal(renderer.patchGiStatus.state, 'ready', 'rolled-back candidate allocation failure remains retryable');
  const failedCandidate = mock.buffers.filter(buffer => buffer.label === 'Terra static GI direct-light snapshot').at(-1);
  assert.equal(failedCandidate?.destroyCount, 1, 'failed initial upload releases its candidate buffer');
  await renderer.renderWithPatchGi(frame, { directLight: light });
  assert.equal(renderer.patchGiStatus.state, 'ready', 'a fresh binding can be created after transient initial upload failure');
  assert.equal(mock.drawCalls.length, renderer.activeDrawCount);
  assert.ok(mock.drawCalls.every((draw) => draw.pipeline?.descriptor.label?.includes('one-bounce GI')));
  assert.ok(mock.drawCalls.every((draw) => draw.gi?.label.includes('GI surface and direct-light')));
  assert.ok(mock.drawCalls.every((draw) => (draw.pipeline?.descriptor.vertex?.buffers?.length ?? 0) === 2),
    'GI raster pipeline binds production PBR vertices and the flat per-triangle sample index');
  const sceneBuffer = mock.buffers.find((buffer) => buffer.label === 'Terra static scene uniforms');
  assert.ok(sceneBuffer);
  assert.deepEqual(
    Array.from({ length: 7 }, (_, index) => f32At(sceneBuffer, 20 + index)),
    [0, 0, 0, 0, 0, 0, 0],
    'GI direct sources are exclusively consumed from the versioned packet, not the legacy scene uniform',
  );
  const lightPacketBuffer = mock.buffers.filter((buffer) => buffer.label === 'Terra static GI direct-light snapshot').at(-1);
  assert.ok(lightPacketBuffer);
  assert.equal(lightPacketBuffer.size, 400);
  assert.deepEqual(Array.from({ length: 7 }, (_, index) => f32At(lightPacketBuffer, index)), [1, 2, 64, 0, 0, 3, 0]);
  const directEntry = mock.drawCalls[0]!.gi!.entries.find((entry) => entry.binding === 1)!;
  assert.equal((directEntry.resource as GPUBufferBinding).buffer, lightPacketBuffer);
  const shBuffer = mock.buffers.find(buffer => buffer.label === 'Terra static zero SH uniforms')!;
  const sh = new Float32Array(27); sh[0] = 0.75;
  const shUpdate = renderer.setDiffuseEnvironmentSH(sh); sh[0] = 9; await shUpdate;
  assert.equal(f32At(shBuffer, 0), 0.75, 'SH input is snapshotted');
  const lightSnapshot = lightPacketBuffer.data.slice();
  await renderer.renderWithPatchGi(frame, { directLight: light });
  assert.equal(f32At(shBuffer, 36), 1);
  assert.deepEqual(lightPacketBuffer.data, lightSnapshot, 'SH does not change the GI direct-light packet');
  await renderer.setDiffuseEnvironmentSH(null);
  assert.equal(f32At(shBuffer, 36), 0, 'GI-only frame has SH disabled');
  mock.drawCalls.length = renderer.activeDrawCount;
  const secondLight = { kind: 'point' as const, light: { position: [1, 0, 4] as const, intensity: [5, 6, 7] as const } };
  await renderer.renderWithPatchGi(frame, { directLight: secondLight });
  assert.equal(mock.drawCalls.length, renderer.activeDrawCount * 2);
  assert.equal(mock.drawCalls[0]!.gi, mock.drawCalls[renderer.activeDrawCount]!.gi,
    'the persistent bind group reuses the coordinator output buffer without an extra per-frame binding allocation');
  const spotLight = {
    kind: 'spot' as const,
    light: {
      type: 'spot' as const,
      position: [0, 0, 4] as const,
      emissionDirection: [0, 0, -2] as const,
      color: [1, 0.5, 0.25] as const,
      intensity: 2,
      range: 8,
      innerConeAngle: 0.2,
      outerConeAngle: 0.5,
    },
  };
  const directional = {
    kind: 'directional' as const,
    light: { directionToLight: [0, 0, 1] as const, irradiance: [0.25, 0.5, 0.75] as const },
  };
  await renderer.renderWithPatchGi(frame, { directLights: [directional, spotLight, secondLight] });
  assert.equal(mock.drawCalls.length, renderer.activeDrawCount * 3);
  assert.deepEqual(Array.from({ length: 3 }, (_, index) => f32At(lightPacketBuffer, index)), [3, 2, 176]);
  assert.deepEqual(Array.from({ length: 4 }, (_, index) => f32At(lightPacketBuffer, 16 + index)), [2, 4, 8, Math.fround(0.2)]);
  assert.deepEqual(Array.from({ length: 4 }, (_, index) => f32At(lightPacketBuffer, 28 + index)), [2, 1, 0.5, 0]);
  await renderer.setDiffuseEnvironmentSH(new Float32Array(27).fill(0.25));
  await renderer.renderWithPatchGi(frame);
  assert.equal(mock.drawCalls.length, renderer.activeDrawCount * 4);
  assert.equal(f32At(shBuffer, 36), 1, 'SH remains enabled with no dynamic lights');
  assert.deepEqual(Array.from({ length: 3 }, (_, index) => f32At(lightPacketBuffer, index)), [0, 2, 16]);
  assert.deepEqual(
    Array.from({ length: 7 }, (_, index) => f32At(sceneBuffer, 20 + index)),
    [0, 0, 0, 0, 0, 0, 0],
    'no-source GI disables the legacy scene direct source and adds no ambient/direct fallback',
  );
  await renderer.setDiffuseEnvironmentSH(null);

  const submissionsBeforeRange = mock.submissionCount();
  await renderer.renderWithPatchGi(frame, { directLight: { kind: 'point', light: {
    position: [0, 0, 1], intensity: [1, 1, 1], range: 2,
  } } });
  assert.ok(mock.submissionCount() > submissionsBeforeRange);
  assert.equal(f32At(lightPacketBuffer, 6), 2, 'GI and direct shading share the ranged point snapshot');
  const submissionsBeforeOverCap = mock.submissionCount();
  await assert.rejects(
    renderer.renderWithPatchGi(frame, { directLights: Array.from({ length: 7 }, () => spotLight) }),
    /400 bytes/,
  );
  assert.equal(mock.submissionCount(), submissionsBeforeOverCap,
    'a 7-spot packet exceeds the variable-stride byte cap and must fail before any coordinator GPU submission');
  assert.equal(renderer.status, 'ready', 'invalid light request must not disable baseline rendering');

  const recoverScene = parseStaticSceneGLB(fixtures.bothScenes, 0);
  const recoverPatch = prepareViewerPatchGiScene(recoverScene).patches.find(patch => patch.albedo.some(value => value > 0));
  assert.ok(recoverPatch, 'fixture has a diffuse patch for the recoverable-light rejection probe');
  const overbrightPoint = {
    kind: 'point' as const,
    light: {
      position: [
        recoverPatch.center[0] + recoverPatch.normal[0] * 0.01,
        recoverPatch.center[1] + recoverPatch.normal[1] * 0.01,
        recoverPatch.center[2] + recoverPatch.normal[2] * 0.01,
      ] as const,
      intensity: [10_000, 10_000, 10_000] as const,
    },
  };
  await assert.rejects(renderer.renderWithPatchGi(frame, { directLight: overbrightPoint }), /radiance|snapshot rejected/i);
  assert.equal(renderer.patchGiStatus.state, 'ready', 'recoverable frame input rejection must not poison the scene capability');
  await renderer.renderWithPatchGi(frame, { directLight: light });
  assert.equal(renderer.patchGiStatus.state, 'ready', 'valid inputs recover on the same selected scene');
  await renderer.setScene(fixtures.bothScenes, 0);
  assert.equal(renderer.patchGiStatus.state, 'ready', 'valid scene replacement does not inherit a recoverable prior frame error');
  await renderer.renderWithPatchGi(frame, { directLight: light });
  assert.equal(renderer.patchGiStatus.state, 'ready', 'valid inputs recover after scene replacement too');

  mock.failNextPatchGiLightUpload();
  await assert.rejects(renderer.renderWithPatchGi(frame, { directLight: light }), /simulated transient GI light upload failure/);
  assert.equal(renderer.patchGiStatus.state, 'ready', 'transient update failure does not poison the existing binding');
  await renderer.renderWithPatchGi(frame, { directLight: light });
  assert.equal(renderer.patchGiStatus.state, 'ready', 'existing binding accepts the next valid update');

  const coloredGlb = addColor0Accessor(fixtures.bothScenes);
  await renderer.setScene(coloredGlb, 1);
  assert.equal(renderer.patchGiStatus.state, 'ready', 'unselected mesh COLOR_0 must not disable uncolored selected-scene GI');
  await renderer.renderWithPatchGi(frame, { directLight: light });
  assert.equal(renderer.patchGiStatus.state, 'ready');

  const coloredParsed = parseStaticSceneGLB(coloredGlb, 0);
  const colorPlan = prepareViewerPatchGiSceneWithColor0(coloredParsed);
  const coloredSource = coloredParsed.primitives.find((primitive) => primitive.meshIndex === 0)!;
  const color0 = coloredSource.attributes.COLOR_0!;
  await renderer.setScene(coloredGlb, 0);
  assert.equal(renderer.patchGiStatus.state, 'ready', renderer.patchGiStatus.reason ?? '');
  assert.equal(renderer.patchGiStatus.patchCount, colorPlan.giScene.patches.length);

  mock.drawCalls.length = 0;
  renderer.render(frame);
  assert.equal(mock.drawCalls.length, renderer.activeDrawCount);
  const directDraw = mock.drawCalls.find((draw) => draw.vertex?.label === 'Terra static mesh vertices')!;
  assert.ok(directDraw, 'baseline draw exposes its vertex buffer');
  assert.ok(!directDraw.pipeline?.descriptor.label?.includes('one-bounce GI'), 'baseline render remains on the direct PBR pipeline');
  const sourceVertex = coloredSource.indices[0]!;
  for (let channel = 0; channel < 3; channel += 1) {
    assert.equal(
      f32At(directDraw.vertex!, sourceVertex * 16 + 12 + channel),
      Math.fround(color0.values[sourceVertex * color0.componentsPerElement + channel]!),
      'baseline direct PBR keeps the original per-vertex COLOR_0',
    );
  }
  assert.ok(Math.abs(f32At(materialBuffer(directDraw.material), 0) - 0.9) < 1e-6,
    'direct baseColorFactor is not replaced by the GI-averaged factor');

  mock.drawCalls.length = 0;
  await renderer.renderWithPatchGi(frame, { directLight: light });
  assert.equal(mock.drawCalls.length, renderer.activeDrawCount);
  assert.ok(mock.drawCalls.every((draw) => draw.pipeline?.descriptor.label?.includes('one-bounce GI')), 'GI call selects the patch-GI PBR pipeline for each draw');
  const giDraw = mock.drawCalls.find((draw) => draw.vertex?.label === 'Terra static patch GI expanded PBR vertices')!;
  assert.ok(giDraw, 'GI draw exposes its expanded vertex buffer');
  for (let channel = 0; channel < 3; channel += 1) {
    assert.equal(
      f32At(giDraw.vertex!, 12 + channel),
      Math.fround(color0.values[sourceVertex * color0.componentsPerElement + channel]!),
      'expanded direct PBR raster keeps the same source COLOR_0 values',
    );
  }
  const packedPatches = mock.buffers.find((buffer) => buffer.label === 'Terra GI frame patches')!;
  assert.ok(packedPatches, 'GI coordinator writes its immutable patch snapshot buffer');
  for (let channel = 0; channel < 3; channel += 1) {
    assert.equal(
      f32At(packedPatches, 8 + channel),
      Math.fround(colorPlan.giScene.patches[0]!.albedo[channel]!),
      'only the GI patch albedo receives the planner’s linear triangle mean',
    );
  }
  assert.equal(renderer.status, 'ready');
});

test('device loss is terminal for frame rendering and scene mutation', async (t) => {
  const fixture = await makeSceneFixtures();
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device,
    context: mock.context,
    format: 'rgba8unorm',
  });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(fixture.bothScenes, 0);
  mock.resolveLost();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(renderer.status, 'lost');
  assert.throws(() => renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] }), /lost/i);
  await assert.rejects(renderer.setScene(undefined), /lost/i);
  await renderer.dispose();
  assert.equal(renderer.status, 'disposed');
});

test('public LOD status reports unique work-limited primitives and resets with the scene', async (t) => {
  const previousWorker = Object.getOwnPropertyDescriptor(globalThis, 'Worker');
  let requestCount = 0, failures = 1;
  class WorkLimitWorker {
    onmessage: ((event: { data: unknown }) => void) | null = null;
    onerror = null; onmessageerror = null;
    postMessage(message: any) {
      requestCount++;
      if (failures > 0) {
        failures--;
        queueMicrotask(() => this.onmessage?.({ data: { type: 'error', id: message.id,
          code: 'work-budget-exceeded', message: 'work limit' } }));
        return;
      }
      const input = { positions: new Float32Array(message.positions), indices: new Uint32Array(message.indices),
        attributes: Object.fromEntries(Object.entries(message.attributes).map(([name, value]) => [name, new Float32Array(value as ArrayBuffer)])) };
      const prepared = prepareAttributeAwareLods(input, { targetTriangleCounts: message.targetTriangleCounts });
      const repacked = repackAttributeAwareLodSetForViewer(prepared);
      queueMicrotask(() => this.onmessage?.({ data: structuredClone({ type: 'result', id: message.id, prepared, repacked }) }));
    }
    terminate() {}
  }
  Object.defineProperty(globalThis, 'Worker', { configurable: true, value: WorkLimitWorker });
  t.after(() => { if (previousWorker) Object.defineProperty(globalThis, 'Worker', previousWorker); else Reflect.deleteProperty(globalThis, 'Worker'); });
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context, format: 'rgba8unorm', gpuLod: true });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  const source = parseGLB(buildSharedAttributeAwareLodGlb());
  const doc = structuredClone(source.json) as Record<string, any>;
  doc.meshes[0].primitives.push({ ...doc.meshes[0].primitives[0] });
  const mixed = rebuildGlb(doc, source.bin!);
  const f = 1 / Math.tan(0.5);
  const projection = new Float32Array([f,0,0,0,0,f,0,0,0,0,-1.001001,-1,0,0,-0.1001001,0]);
  const frame = { viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0, 0, 0] as const,
    timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2 };
  await renderer.setScene(mixed);
  assert.equal(renderer.gpuLodStatus.workBudgetSourceOnlyPrimitiveCount, null);
  const outcome = await renderer.renderWithGpuLod(frame);
  assert.equal(outcome.mode, 'gpu-indirect', outcome.reason ?? '');
  assert.equal(requestCount, 2);
  assert.equal(renderer.gpuLodStatus.workBudgetSourceOnlyPrimitiveCount, 1);
  await renderer.setScene(buildSharedAttributeAwareLodGlb());
  assert.equal(renderer.gpuLodStatus.workBudgetSourceOnlyPrimitiveCount, null);
  failures = 1;
  const fallback = await renderer.renderWithGpuLod(frame);
  assert.equal(fallback.mode, 'direct-fallback');
  assert.equal(renderer.gpuLodStatus.workBudgetSourceOnlyPrimitiveCount, 1);
  assert.equal((await renderer.renderWithGpuLod(frame)).mode, 'direct-fallback');
  assert.equal(renderer.gpuLodStatus.workBudgetSourceOnlyPrimitiveCount, 1, 'cached failure retains its count');
  await renderer.setScene(buildSharedAttributeAwareLodGlb());
  assert.equal(renderer.gpuLodStatus.workBudgetSourceOnlyPrimitiveCount, null);
  assert.equal((await renderer.renderWithGpuLod(frame)).mode, 'gpu-indirect');
  assert.equal(renderer.gpuLodStatus.workBudgetSourceOnlyPrimitiveCount, 0);
  await renderer.dispose();
  assert.equal(renderer.gpuLodStatus.workBudgetSourceOnlyPrimitiveCount, null);
});

test('double-sided pbr-uv0 LOD selects correct winding and cull pipelines', async (t) => {
  const oldWorker = Object.getOwnPropertyDescriptor(globalThis, 'Worker'), oldBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  class Worker {
    onmessage: ((event: { data: unknown }) => void) | null = null;
    onerror = null; onmessageerror = null;
    postMessage(request: any) {
      const input = { positions: new Float32Array(request.positions), indices: new Uint32Array(request.indices),
        attributes: Object.fromEntries(Object.entries(request.attributes).map(([name, value]) => [name, new Float32Array(value as ArrayBuffer)])) };
      const prepared = prepareAttributeAwareLods(input, { targetTriangleCounts: request.targetTriangleCounts });
      const repacked = repackAttributeAwareLodSetForViewer(prepared);
      queueMicrotask(() => this.onmessage?.({ data: structuredClone({ type: 'result', id: request.id, prepared, repacked }) }));
    }
    terminate() {}
  }
  Object.defineProperty(globalThis, 'Worker', { configurable: true, value: Worker });
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => ({ width: 2, height: 2, close() {} }) });
  t.after(() => { if (oldWorker) Object.defineProperty(globalThis, 'Worker', oldWorker); else Reflect.deleteProperty(globalThis, 'Worker');
    if (oldBitmap) Object.defineProperty(globalThis, 'createImageBitmap', oldBitmap); else Reflect.deleteProperty(globalThis, 'createImageBitmap'); });
  const { buildPbrUv0LodFixtureGlb } = await import('./terra-pbr-uv0-lod-fixture.ts');
  const source = parseGLB(buildPbrUv0LodFixtureGlb()), document = structuredClone(source.json) as Record<string, any>;
  document.materials[0].doubleSided = true; document.materials[1].doubleSided = false;
  const bytes = rebuildGlb(document, source.bin!), focal = 1 / Math.tan(.5);
  const lodFrame = { viewFromWorld: identity, projectionFromView: new Float32Array([focal,0,0,0,0,focal,0,0,0,0,-1.001001,-1,0,0,-.1001001,0]),
    cameraPosition: [0,0,0] as const, timestampSeconds: 1, verticalFovRadians: 1, nearPlane: .1, pixelTolerance: 2 };
  for (const hdr of [false, true]) for (const compact of [false, true]) {
    const mock = makeMockGpu();
    const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
      format: 'rgba8unorm', gpuLod: true, textureTransform: 'pbr-uv0', directionalShadow: { mapSize: 64 },
      ...(compact ? { gpuLodCompaction: true as const } : {}), ...(hdr ? { outputColor: 'hdr-reinhard' as const } : {}) });
    try {
      await renderer.setScene(bytes);
      const result = await renderer.renderWithGpuLod(lodFrame);
      assert.equal(result.mode, 'gpu-indirect', result.reason ?? '');
      assert.equal(result.compacted, compact ? true : undefined);
      assert.equal(result.occluderDepthMode, 'disabled');
      const draws = mock.indirectCalls.filter(draw => draw.pass === '');
      assert.ok(draws.length > 0);
      const seen = new Set<string>();
      for (const draw of draws) {
        const doubleSided = draw.material!.label.endsWith(' 0');
        const mirrored = compact ? draw.offset >= draw.commands.size / 2 : f32At(modelBuffer(draw.model), 0) < 0;
        const pipeline = draw.pipeline!.descriptor;
        assert.equal(pipeline.primitive!.frontFace, mirrored ? 'cw' : 'ccw');
        assert.equal(pipeline.primitive!.cullMode, doubleSided ? 'none' : 'back');
        assert.equal(pipeline.fragment!.targets[0]!.format, hdr ? 'rgba16float' : 'rgba8unorm');
        seen.add((doubleSided ? 'double' : 'single') + '/' + (mirrored ? 'cw' : 'ccw'));
      }
      assert.deepEqual(seen, new Set(['double/ccw', 'double/cw', 'single/ccw', 'single/cw']));
      mock.drawCalls.length = 0; mock.indirectCalls.length = 0; mock.shadowCalls.length = 0;
      const combined = await renderer.renderWithGpuLodAndDirectionalShadow(lodFrame, { direction: [0,1,0], radiance: [1,1,1] });
      assert.equal(combined.mode, 'gpu-indirect-shadow', combined.reason ?? '');
      assert.equal(combined.shadowCasterGeometry, 'source');
      assert.equal(combined.occluderDepthMode, 'disabled');
      const shadowDraws = mock.indirectCalls.filter(draw => draw.pass === '');
      const seenShadow = new Set<string>();
      for (const draw of shadowDraws) {
        const doubleSided = draw.material!.label.endsWith(' 0');
        const mirrored = compact ? draw.offset >= draw.commands.size / 2 : f32At(modelBuffer(draw.model), 0) < 0;
        const pipeline = (draw as typeof draw & { pipeline: MockPipeline }).pipeline.descriptor;
        assert.equal(pipeline.primitive!.frontFace, mirrored ? 'cw' : 'ccw');
        assert.equal(pipeline.primitive!.cullMode, doubleSided ? 'none' : 'back');
        assert.equal(pipeline.fragment!.targets[0]!.format, hdr ? 'rgba16float' : 'rgba8unorm');
        seenShadow.add((doubleSided ? 'double' : 'single') + '/' + (mirrored ? 'cw' : 'ccw'));
      }
      assert.deepEqual(seenShadow, new Set(['double/ccw', 'double/cw', 'single/ccw', 'single/cw']));
      const casters = mock.shadowCalls.filter(call => call.pass === 'Terra directional shadow depth pass');
      assert.equal(casters.length, 4);
      assert.deepEqual(new Set(casters.map(call => call.pipeline!.descriptor.primitive!.cullMode)), new Set(['back', 'none']));
    } finally { mock.resolveLost(); await renderer.dispose(); }
  }
  for (const compact of [false, true]) {
    const mock = makeMockGpu();
    const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
      format: 'rgba8unorm', gpuLod: true, maxGpuLodBytes: 1, textureTransform: 'pbr-uv0', directionalShadow: { mapSize: 64 },
      ...(compact ? { gpuLodCompaction: true as const } : {}) });
    try {
      await renderer.setScene(bytes);
      const result = await renderer.renderWithGpuLodAndDirectionalShadow(lodFrame, { direction: [0,1,0], radiance: [1,1,1] });
      assert.equal(result.mode, 'shadow-fallback', result.reason ?? '');
      assert.equal(result.shadowCasterGeometry, 'source');
      assert.equal(mock.indirectCalls.length, 0);
      assert.equal(mock.drawCalls.length, 4);
      const seen = new Set<string>();
      for (const draw of mock.drawCalls) {
        const doubleSided = draw.material!.label.endsWith(' 0');
        const mirrored = f32At(modelBuffer(draw.model), 0) < 0;
        assert.equal(draw.pipeline!.descriptor.primitive!.frontFace, mirrored ? 'cw' : 'ccw');
        assert.equal(draw.pipeline!.descriptor.primitive!.cullMode, doubleSided ? 'none' : 'back');
        seen.add((doubleSided ? 'double' : 'single') + '/' + (mirrored ? 'cw' : 'ccw'));
      }
      assert.deepEqual(seen, new Set(['double/ccw', 'double/cw', 'single/ccw', 'single/cw']));
      assert.equal(mock.shadowCalls.filter(call => call.pass === 'Terra directional shadow depth pass').length, 4);
    } finally { mock.resolveLost(); await renderer.dispose(); }
  }
});

test('public pbr-uv0 LOD keeps transformed material, UV and tangents for legacy and compact', async (t) => {
  const originalWorker = Object.getOwnPropertyDescriptor(globalThis, 'Worker');
  const originalBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  const levels: Array<ReturnType<typeof repackAttributeAwareLodSetForViewer>> = [];
  class FakeWorker {
    onmessage: ((event: { data: unknown }) => void) | null = null;
    onerror = null; onmessageerror = null;
    postMessage(message: any) {
      const input = { positions: new Float32Array(message.positions), indices: new Uint32Array(message.indices),
        attributes: Object.fromEntries(Object.entries(message.attributes).map(([name, bytes]) => [name, new Float32Array(bytes as ArrayBuffer)])) };
      assert.ok(input.attributes.NORMAL && input.attributes.TEXCOORD_0 && input.attributes.TANGENT);
      const prepared = prepareAttributeAwareLods(input, { targetTriangleCounts: message.targetTriangleCounts });
      const repacked = repackAttributeAwareLodSetForViewer(prepared);
      levels.push(repacked);
      queueMicrotask(() => this.onmessage?.({ data: structuredClone({ type: 'result', id: message.id, prepared, repacked }) }));
    }
    terminate() {}
  }
  Object.defineProperty(globalThis, 'Worker', { configurable: true, value: FakeWorker });
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => ({ width: 2, height: 2, close() {} }) });
  t.after(() => {
    if (originalWorker) Object.defineProperty(globalThis, 'Worker', originalWorker); else Reflect.deleteProperty(globalThis, 'Worker');
    if (originalBitmap) Object.defineProperty(globalThis, 'createImageBitmap', originalBitmap); else Reflect.deleteProperty(globalThis, 'createImageBitmap');
  });
  const { buildPbrUv0LodFixtureGlb } = await import('./terra-pbr-uv0-lod-fixture.ts');
  const bytes = buildPbrUv0LodFixtureGlb();
  const f = 1 / Math.tan(0.5);
  const projection = new Float32Array([f,0,0,0,0,f,0,0,0,0,-1.001001,-1,0,0,-0.1001001,0]);
  const frame = { viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0,0,0] as const,
    timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2 };
  for (const compact of [false, true]) {
    const mock = makeMockGpu();
    const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
      format: 'rgba8unorm', gpuLod: true, textureTransform: 'pbr-uv0', ...(compact ? { gpuLodCompaction: true as const } : {}) });
    try {
      await renderer.setScene(bytes);
      const source = renderer.getInstances(); assert.equal(source.length, 2);
      assert.ok(source[1]!.worldMatrix[0]! < 0, 'second instance uses mirrored winding');
      const result = await renderer.renderWithGpuLod(frame);
      assert.equal(result.mode, 'gpu-indirect', result.reason ?? '');
      assert.equal(result.occluderDepthMode, 'disabled');
      assert.equal(result.compacted, compact ? true : undefined);
      const draws = mock.indirectCalls.filter(draw => draw.pass === '');
      assert.ok(draws.length > 0);
      assert.deepEqual(new Set(draws.map(draw => draw.pipeline!.descriptor.primitive!.frontFace)), new Set(['ccw', 'cw']),
        'indirect draws include both winding pipelines');
      if (!compact) {
        for (const draw of draws) {
          const mirrored = f32At(modelBuffer(draw.model), 0) < 0;
          assert.equal(draw.pipeline!.descriptor.primitive!.frontFace, mirrored ? 'cw' : 'ccw', 'legacy winding matches model');
        }
      } else {
        for (const draw of draws) {
          assert.equal(draw.pipeline!.descriptor.primitive!.frontFace, draw.offset < draw.commands.size / 2 ? 'ccw' : 'cw',
            'compact winding follows the bucket command');
        }
      }
      const material = draws.find(draw => Math.abs(f32At(materialBuffer(draw.material), 42) - 0.25) < 1e-6)!.material!;
      const rows = materialBuffer(material); assert.equal(rows.size, 224);
      assert.ok(Math.abs(f32At(rows, 40) - Math.cos(Math.PI / 6) * 1.5) < 1e-6);
      assert.ok(Math.abs(f32At(rows, 50) + 0.125) < 1e-6);
      assert.ok(material.entries.some(entry => entry.binding === 7));
      assert.ok(material.entries.some(entry => entry.binding === 9));
      assert.ok(new Set(draws.map(draw => draw.material)).size >= 2, 'source-only and reduced primitives retain their material');
    } finally { mock.resolveLost(); await renderer.dispose(); }
  }
  assert.equal(levels.length, 2, 'one reducible primitive is prepared per renderer');
  const successfulLevels = levels.slice();
  const limitedMock = makeMockGpu();
  const limited = await createTerraStaticGlbRenderer(limitedMock.canvas, { device: limitedMock.device, context: limitedMock.context,
    format: 'rgba8unorm', gpuLod: true, textureTransform: 'pbr-uv0', maxGpuLodBytes: 1 });
  try {
    await limited.setScene(bytes);
    assert.equal((await limited.renderWithGpuLod(frame)).mode, 'direct-fallback', 'LOD budget fails closed');
  } finally { limitedMock.resolveLost(); await limited.dispose(); }
  const withoutTangent = parseGLB(bytes), document = structuredClone(withoutTangent.json) as Record<string, any>;
  for (const primitive of document.meshes[0].primitives) delete primitive.attributes.TANGENT;
  const fallbackMock = makeMockGpu();
  const fallbackRenderer = await createTerraStaticGlbRenderer(fallbackMock.canvas, { device: fallbackMock.device, context: fallbackMock.context,
    format: 'rgba8unorm', gpuLod: true, textureTransform: 'pbr-uv0' });
  try {
    await fallbackRenderer.setScene(rebuildGlb(document, withoutTangent.bin!));
    assert.equal((await fallbackRenderer.renderWithGpuLod(frame)).mode, 'direct-fallback', 'normal map without authored tangent stays source-only');
  } finally { fallbackMock.resolveLost(); await fallbackRenderer.dispose(); }
  for (const set of successfulLevels) {
    assert.ok(set.length > 1, 'reduced levels were prepared');
    for (const level of set) for (let vertex = 0; vertex < level.vertices.length; vertex += 16) {
      const values = level.vertices.subarray(vertex, vertex + 16);
      assert.ok([...values].every(Number.isFinite));
      assert.ok(Math.abs(Math.hypot(values[8]!, values[9]!, values[10]!) - 1) < 1e-4);
      assert.ok(Math.abs(values[3]! * values[8]! + values[4]! * values[9]! + values[5]! * values[10]!) < 0.051);
      assert.ok(values[6]! >= 0 && values[7]! >= 0, 'UV0 survives repacking');
      assert.ok(values[11] === 1 || values[11] === -1);
    }
  }
});

test('diffuse SH waits for prior GPU LOD setup and fails closed on loss', async (t) => {
  const oldWorker = Object.getOwnPropertyDescriptor(globalThis, 'Worker');
  let release!: () => void, signal!: () => void;
  let entered = new Promise<void>(resolve => { signal = resolve; });
  let gate = new Promise<void>(resolve => { release = resolve; });
  class DeferredWorker {
    onmessage: ((event: { data: unknown }) => void) | null = null;
    onerror = null; onmessageerror = null;
    postMessage(message: any) {
      signal();
      void gate.then(() => {
        const input = { positions: new Float32Array(message.positions), indices: new Uint32Array(message.indices),
          attributes: Object.fromEntries(Object.entries(message.attributes).map(([name, value]) => [name, new Float32Array(value as ArrayBuffer)])) };
        const prepared = prepareAttributeAwareLods(input, { targetTriangleCounts: message.targetTriangleCounts });
        const repacked = repackAttributeAwareLodSetForViewer(prepared);
        this.onmessage?.({ data: structuredClone({ type: 'result', id: message.id, prepared, repacked }) });
      });
    }
    terminate() {}
  }
  Object.defineProperty(globalThis, 'Worker', { configurable: true, value: DeferredWorker });
  t.after(() => { if (oldWorker) Object.defineProperty(globalThis, 'Worker', oldWorker); else Reflect.deleteProperty(globalThis, 'Worker'); });
  const f = 1 / Math.tan(0.5);
  const projection = new Float32Array([f,0,0,0,0,f,0,0,0,0,-1.001001,-1,0,0,-0.1001001,0]);
  const frame = { viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0,0,0] as const,
    timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2 };
  for (const lose of [false, true]) {
    const mock = makeMockGpu();
    const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
      format: 'rgba8unorm', gpuLod: true });
    try {
      await renderer.setScene(buildSharedAttributeAwareLodGlb());
      const sh = mock.buffers.find(buffer => buffer.label === 'Terra static zero SH uniforms')!;
      const queue = mock.device.queue as any, submit = queue.submit.bind(queue), submittedSh: number[] = [];
      queue.submit = (commands: unknown) => { submittedSh.push(f32At(sh, 36)); return submit(commands); };
      const pendingFrame = renderer.renderWithGpuLod(frame);
      await entered;
      const input = new Float32Array(27); input[0] = 3;
      const update = renderer.setDiffuseEnvironmentSH(input);
      input[0] = 9;
      assert.equal(f32At(sh, 36), 0, 'queued update cannot overtake earlier LOD frame');
      if (lose) { mock.resolveLost(); await Promise.resolve(); await Promise.resolve(); }
      release();
      if (lose) {
        await assert.rejects(pendingFrame, /lost|unavailable/i);
        await assert.rejects(update, /lost|disposed/i);
        assert.equal(f32At(sh, 36), 0, 'device loss prevents queued write');
      } else {
        assert.equal((await pendingFrame).mode, 'gpu-indirect');
        await update;
        assert.ok(submittedSh.length > 0 && submittedSh.every(value => value === 0), 'prior frame submits with old SH');
        assert.equal(f32At(sh, 0), 3, 'queued update retained call-time snapshot');
        assert.equal(f32At(sh, 36), 1);
      }
    } finally {
      release(); mock.resolveLost(); await renderer.dispose();
    }
    entered = new Promise<void>(resolve => { signal = resolve; });
    gate = new Promise<void>(resolve => { release = resolve; });
  }
});

test('diffuse SH waits for an earlier directional shadow setup', async () => {
  const fixtures = await makeSceneFixtures();
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', directionalShadow: { mapSize: 64 } });
  let release!: () => void, entered!: () => void;
  const gate = new Promise<void>(resolve => { release = resolve; });
  const started = new Promise<void>(resolve => { entered = resolve; });
  try {
    await renderer.setScene(fixtures.bothScenes, 0);
    const sh = mock.buffers.find(buffer => buffer.label === 'Terra static zero SH uniforms')!;
    const device = mock.device as any, oldPop = device.popErrorScope.bind(device);
    let once = true;
    device.popErrorScope = async () => {
      if (once) { once = false; entered(); await gate; }
      return oldPop();
    };
    const queue = device.queue, oldSubmit = queue.submit.bind(queue), submittedSh: number[] = [];
    queue.submit = (commands: unknown) => { submittedSh.push(f32At(sh, 36)); return oldSubmit(commands); };
    const shadow = renderer.renderWithDirectionalShadow({ viewProjectionMatrix: identity, cameraPosition: [0,0,5] },
      { direction: [0,1,0], radiance: [1,1,1] });
    await started;
    const values = new Float32Array(27); values[0] = 2;
    const update = renderer.setDiffuseEnvironmentSH(values); values[0] = 10;
    assert.equal(f32At(sh, 36), 0);
    release();
    const frame = await shadow; assert.equal(frame.mode, 'shadow', frame.reason ?? '');
    await update;
    assert.ok(submittedSh.length && submittedSh.every(value => value === 0));
    assert.equal(f32At(sh, 0), 2); assert.equal(f32At(sh, 36), 1);
  } finally { release(); mock.resolveLost(); await renderer.dispose(); }
});

test('HDR factor-only routes preserve linear color and fail closed for unsupported features', async () => {
  const original = parseGLB(buildStaticRendererGlb());
  const routes = [
    { option: { iorClearcoat: 'factor-only-direct' as const }, names: ['KHR_materials_ior', 'KHR_materials_clearcoat'] },
    { option: { iorSpecular: 'factor-only-direct' as const }, names: ['KHR_materials_ior', 'KHR_materials_specular'] },
    { option: { iorSpecularClearcoat: 'factor-only-direct' as const }, names: ['KHR_materials_ior', 'KHR_materials_specular', 'KHR_materials_clearcoat'] },
  ];
  for (const route of routes) {
    const doc = structuredClone(original.json) as Record<string, any>;
    const extensions: Record<string, unknown> = { KHR_materials_ior: { ior: 1.42 } };
    if (route.names.includes('KHR_materials_specular')) extensions.KHR_materials_specular = { specularFactor: 0.7 };
    if (route.names.includes('KHR_materials_clearcoat')) extensions.KHR_materials_clearcoat = { clearcoatFactor: 0.5 };
    doc.materials[0].extensions = extensions; doc.extensionsUsed = route.names; doc.extensionsRequired = route.names;
    const bytes = rebuildGlb(doc, original.bin!);
    const mock = makeMockGpu(), device = mock.device as any, passes: GPURenderPassDescriptor[] = [];
    const createEncoder = device.createCommandEncoder.bind(device);
    device.createCommandEncoder = (...args: unknown[]) => {
      const encoder = createEncoder(...args), begin = encoder.beginRenderPass;
      encoder.beginRenderPass = (descriptor: GPURenderPassDescriptor) => { passes.push(descriptor); return begin(descriptor); };
      return encoder;
    };
    const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
      format: 'rgba8unorm', outputColor: 'hdr-reinhard', directLighting: 'bounded', gpuLod: true,
      directionalShadow: { mapSize: 64 }, ...route.option });
    try {
      await renderer.setScene(bytes);
      await assert.rejects(renderer.setDiffuseEnvironmentSH(new Float32Array(27)), /selected extension materials/i);
      const frame = { viewProjectionMatrix: identity, cameraPosition: [0,0,5] as const };
      for (const bounded of [false, true]) {
        passes.length = 0; mock.drawCalls.length = 0;
        if (bounded) renderer.render(frame, { directLights: [] }); else renderer.render(frame);
        assert.ok(mock.drawCalls.length > 0);
        for (const draw of mock.drawCalls) {
          const pipeline = draw.pipeline!.descriptor;
          assert.equal(pipeline.fragment!.targets[0]!.format, 'rgba16float');
          const shader = (pipeline.fragment!.module as GPUShaderModule & { code: string }).code;
          assert.match(shader, /return vec4<f32>\(linearColor, outputAlpha\)/);
          assert.doesNotMatch(shader, /terraStaticLinearToSrgb\(linearColor\)/);
          assert.equal(/terraPatchGiPbrDirect/.test(shader), bounded);
        }
        assert.equal(passes.filter(pass => pass.label === 'Terra HDR Reinhard output').length, 1);
      }
      const focal = 1 / Math.tan(.5);
      const lodFrame = { viewFromWorld: identity, projectionFromView: new Float32Array([focal,0,0,0,0,focal,0,0,0,0,-1.001001,-1,0,0,-.1001001,0]),
        cameraPosition: [0,0,5] as const, timestampSeconds: 1, verticalFovRadians: 1, nearPlane: .1, pixelTolerance: 2 };
      passes.length = 0;
      const lod = await renderer.renderWithGpuLod(lodFrame);
      assert.equal(lod.mode, 'direct-fallback'); assert.match(lod.reason ?? '', /extension/i);
      assert.equal(passes.filter(pass => pass.label === 'Terra HDR Reinhard output').length, 1);
      passes.length = 0;
      const shadow = await renderer.renderWithDirectionalShadow(frame, { direction: [0,1,0], radiance: [1,1,1] });
      assert.equal(shadow.mode, 'direct-fallback'); assert.match(shadow.reason ?? '', /extension/i);
      assert.equal(passes.filter(pass => pass.label === 'Terra HDR Reinhard output').length, 1);
      const prior = renderer.activeDrawCount;
      const blend = structuredClone(doc); blend.materials[0].alphaMode = 'BLEND';
      await assert.rejects(renderer.setScene(rebuildGlb(blend, original.bin!)), /BLEND|OPAQUE/i);
      assert.equal(renderer.activeDrawCount, prior);
      const submitted = mock.submissionCount();
      mock.canvas.width = 80; mock.canvas.height = 80;
      assert.throws(() => renderer.render(frame), /prepareHdrTarget/i);
      assert.equal(mock.submissionCount(), submitted);
      await renderer.prepareHdrTarget(); renderer.render(frame);
    } finally { mock.resolveLost(); await renderer.dispose(); }
    await assert.rejects(createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
      format: 'rgba8unorm', outputColor: 'hdr-reinhard', patchGi: { radius: 1 }, ...route.option }), /patch GI/i);
  }
});

test('diffuse SH permits baseline scenes with extension capabilities and gates selected extension draws atomically', async () => {
  const original = parseGLB(buildStaticRendererGlb());
  assert.ok(original.bin);
  const routes = [
    { option: { iorClearcoat: 'factor-only-direct' as const }, names: ['KHR_materials_ior', 'KHR_materials_clearcoat'] },
    { option: { iorSpecular: 'factor-only-direct' as const }, names: ['KHR_materials_ior', 'KHR_materials_specular'] },
    { option: { iorSpecularClearcoat: 'factor-only-direct' as const }, names: ['KHR_materials_ior', 'KHR_materials_specular', 'KHR_materials_clearcoat'] },
  ];
  for (const route of routes) {
    const doc = structuredClone(original.json) as Record<string, any>;
    const source = doc.meshes[0].primitives[0];
    const extensions: Record<string, unknown> = { KHR_materials_ior: { ior: 1.42 } };
    if (route.names.includes('KHR_materials_specular')) extensions.KHR_materials_specular = { specularFactor: 0.7 };
    if (route.names.includes('KHR_materials_clearcoat')) extensions.KHR_materials_clearcoat = { clearcoatFactor: 0.5 };
    doc.materials.push({ ...structuredClone(doc.materials[0]), extensions });
    doc.meshes = [{ primitives: [{ ...source, material: 0 }] }, { primitives: [{ ...source, material: 1 }] }];
    doc.nodes = [{ mesh: 0 }, { mesh: 1 }];
    doc.scenes = [{ nodes: [0] }, { nodes: [1] }, { nodes: [0, 1] }];
    doc.scene = 0; doc.extensionsUsed = route.names; doc.extensionsRequired = route.names;
    const bytes = rebuildGlb(doc, original.bin);
    const mock = makeMockGpu();
    const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
      device: mock.device, context: mock.context, format: 'rgba8unorm', ...route.option,
    });
    try {
      const sh = mock.buffers.find(buffer => buffer.label === 'Terra static zero SH uniforms')!;
      await renderer.setScene(bytes, 0);
      const coefficients = new Float32Array(27); coefficients[0] = 2;
      await renderer.setDiffuseEnvironmentSH(coefficients);
      const before = sh.data.slice();
      await assert.rejects(renderer.setScene(bytes, 2), /selected extension materials/);
      assert.equal(renderer.activeDrawCount, 1);
      assert.deepEqual(sh.data, before, 'failed scene swap retains environment');
      await renderer.setDiffuseEnvironmentSH(null);
      await renderer.setScene(bytes, 1);
      await assert.rejects(renderer.setDiffuseEnvironmentSH(coefficients), /selected extension materials/);
      assert.ok(sh.data.every(value => value === 0), 'rejected setter leaves SH disabled');
      const replacement = renderer.setScene(bytes, 0);
      const update = renderer.setDiffuseEnvironmentSH(coefficients);
      await replacement; await update;
      assert.equal(f32At(sh, 36), 1, 'queued update observes selected replacement');
    } finally { mock.resolveLost(); await renderer.dispose(); }
  }
});

test('diffuse SH rejects unsupported deformation capability without writing', async () => {
  const cases = [
    { morphSkinPnt: 'single-draw' as const },
  ];
  for (const option of cases) {
    const mock = makeMockGpu();
    const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
      device: mock.device, context: mock.context, format: 'rgba8unorm', ...option,
    });
    try {
      const sh = mock.buffers.find(buffer => buffer.label === 'Terra static zero SH uniforms')!;
      const before = sh.data.slice();
      await assert.rejects(renderer.setDiffuseEnvironmentSH(new Float32Array(27)), /cannot be combined/);
      assert.deepEqual(sh.data, before);
      await renderer.setDiffuseEnvironmentSH(null);
      assert.ok(sh.data.every(value => value === 0));
    } finally { mock.resolveLost(); await renderer.dispose(); }
  }
});

test('pbr-uv0 directional shadow preserves transformed material, diffuse SH and caster retirement', async (t) => {
  const originalBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => ({ width: 2, height: 2, close() {} }) });
  t.after(() => { if (originalBitmap) Object.defineProperty(globalThis, 'createImageBitmap', originalBitmap); else Reflect.deleteProperty(globalThis, 'createImageBitmap'); });
  const { buildPbrUv0LodFixtureGlb } = await import('./terra-pbr-uv0-lod-fixture.ts');
  const bytes = buildPbrUv0LodFixtureGlb(), mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context,
    format: 'rgba8unorm', textureTransform: 'pbr-uv0', directionalShadow: { mapSize: 64 } });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  const frame = { viewProjectionMatrix: identity, cameraPosition: [0,0,5] as const };
  const light = { direction: [0,1,0] as const, radiance: [1,1,1] as const };
  await renderer.setScene(bytes);
  const coefficients = new Float32Array(27); coefficients[0] = 1;
  await renderer.setDiffuseEnvironmentSH(coefficients);
  renderer.render(frame);
  const baseline = mock.drawCalls.find(draw => Math.abs(f32At(materialBuffer(draw.material), 42) - 0.25) < 1e-6)!;
  const result = await renderer.renderWithDirectionalShadow(frame, light);
  assert.equal(result.mode, 'shadow', result.reason ?? '');
  const shadowDraws = mock.drawCalls.slice(4);
  assert.equal(shadowDraws.length, 4);
  assert.ok(mock.shadowCalls.some(call => call.pass === 'Terra directional shadow depth pass'));
  const transformed = shadowDraws.find(draw => draw.material === baseline.material)!;
  assert.ok(transformed, 'shadow receiver retains exact material binding');
  const material = materialBuffer(transformed.material);
  assert.equal(material.size, 224); assert.equal(f32At(material, 42), 0.25);
  assert.equal(f32At(material, 50), -0.125);
  const code = (transformed.pipeline!.descriptor.fragment!.module as GPUShaderModule & { code: string }).code;
  assert.match(code, /normalUvRow0/); assert.match(code, /occlusionUvRow0/);
  assert.match(code, /terraEvaluateDiffuseIrradianceSH/);
  assert.ok(shadowDraws.some(draw => draw.pipeline!.descriptor.primitive!.frontFace === 'cw'));
  assert.ok(shadowDraws.some(draw => draw.pipeline!.descriptor.primitive!.frontFace === 'ccw'));
  const sh = mock.buffers.find(buffer => buffer.label === 'Terra static zero SH uniforms')!;
  assert.equal(f32At(sh, 0), 1); assert.equal(f32At(sh, 36), 1);
  const caster = mock.shadowCalls.at(-1)!.vertex!;
  let release!: () => void;
  const fence = new Promise<void>(resolve => { release = resolve; });
  const queue = mock.device.queue as any, originalFence = queue.onSubmittedWorkDone;
  queue.onSubmittedWorkDone = () => fence;
  const replacing = renderer.setScene(bytes);
  await new Promise<void>(resolve => setImmediate(resolve));
  assert.equal(caster.destroyCount, 0, 'caster remains alive until the retirement fence');
  release(); await replacing; queue.onSubmittedWorkDone = originalFence;
  assert.equal(caster.destroyCount, 1);
  assert.equal(f32At(sh, 36), 1, 'renderer-owned environment survives scene replacement');

  const tinyMock = makeMockGpu();
  const tiny = await createTerraStaticGlbRenderer(tinyMock.canvas, { device: tinyMock.device, context: tinyMock.context,
    format: 'rgba8unorm', textureTransform: 'pbr-uv0', directionalShadow: { mapSize: 64, maxCasterBytes: 36 } });
  try {
    await tiny.setScene(bytes);
    const fallback = await tiny.renderWithDirectionalShadow(frame, light);
    assert.equal(fallback.mode, 'direct-fallback');
    assert.match(fallback.reason ?? '', /budget/);
  } finally { tinyMock.resolveLost(); await tiny.dispose(); }
});

test('combined GPU LOD and source directional shadow retains materials, fallback and fences', async (t) => {
  const oldWorker = Object.getOwnPropertyDescriptor(globalThis, 'Worker');
  const oldBitmap = Object.getOwnPropertyDescriptor(globalThis, 'createImageBitmap');
  let workerHold: { entered(): void; promise: Promise<void> } | undefined;
  class FakeWorker {
    onmessage: ((event: { data: unknown }) => void) | null = null;
    onerror = null; onmessageerror = null;
    postMessage(message: any) {
      const input = { positions: new Float32Array(message.positions), indices: new Uint32Array(message.indices),
        attributes: Object.fromEntries(Object.entries(message.attributes).map(([name, value]) => [name, new Float32Array(value as ArrayBuffer)])) };
      const prepared = prepareAttributeAwareLods(input, { targetTriangleCounts: message.targetTriangleCounts });
      const repacked = repackAttributeAwareLodSetForViewer(prepared);
      const deliver = () => this.onmessage?.({ data: structuredClone({ type: 'result', id: message.id, prepared, repacked }) });
      const hold = workerHold;
      if (hold) { hold.entered(); void hold.promise.then(deliver); } else queueMicrotask(deliver);
    }
    terminate() {}
  }
  Object.defineProperty(globalThis, 'Worker', { configurable: true, value: FakeWorker });
  Object.defineProperty(globalThis, 'createImageBitmap', { configurable: true, value: async () => ({ width: 2, height: 2, close() {} }) });
  t.after(() => {
    if (oldWorker) Object.defineProperty(globalThis, 'Worker', oldWorker); else Reflect.deleteProperty(globalThis, 'Worker');
    if (oldBitmap) Object.defineProperty(globalThis, 'createImageBitmap', oldBitmap); else Reflect.deleteProperty(globalThis, 'createImageBitmap');
  });
  const { buildPbrUv0LodFixtureGlb } = await import('./terra-pbr-uv0-lod-fixture.ts');
  const bytes = buildPbrUv0LodFixtureGlb();
  const f = 1 / Math.tan(0.5), projection = new Float32Array([f,0,0,0,0,f,0,0,0,0,-1.001001,-1,0,0,-0.1001001,0]);
  const frame = { viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0,0,0] as const,
    timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2 };
  const light = { direction: [0,1,0] as const, radiance: [1,1,1] as const };
  for (const [compact, hdr] of [[false, false], [true, false], [false, true], [true, true]] as const) {
    const mock = makeMockGpu();
    const device = mock.device as any;
    const passDescriptors: GPURenderPassDescriptor[] = [];
    const bindDescriptors: GPUBindGroupDescriptor[] = [];
    const createGroup = device.createBindGroup.bind(device);
    device.createBindGroup = (descriptor: GPUBindGroupDescriptor) => { bindDescriptors.push(descriptor); return createGroup(descriptor); };
    device.features.add('timestamp-query');
    device.createQuerySet = () => ({ destroy() {} });
    const createBuffer = device.createBuffer.bind(device);
    device.createBuffer = (descriptor: GPUBufferDescriptor) => {
      const buffer = createBuffer(descriptor);
      if (descriptor.label === 'Terra timestamp readback') {
        buffer.mapState = 'unmapped'; buffer.mapAsync = async () => { buffer.mapState = 'mapped'; };
        buffer.unmap = () => { buffer.mapState = 'unmapped'; };
      }
      return buffer;
    };
    const passWrites: Array<{ label: string; writes: GPURenderPassTimestampWrites | GPUComputePassTimestampWrites }> = [];
    const createEncoder = device.createCommandEncoder.bind(device);
    device.createCommandEncoder = () => {
      const encoder = createEncoder();
      const compute = encoder.beginComputePass, render = encoder.beginRenderPass;
      encoder.beginComputePass = (descriptor?: GPUComputePassDescriptor) => {
        if (descriptor?.timestampWrites) passWrites.push({ label: descriptor.label ?? '', writes: descriptor.timestampWrites });
        return compute(descriptor);
      };
      encoder.beginRenderPass = (descriptor: GPURenderPassDescriptor) => {
        passDescriptors.push(descriptor);
        if (descriptor.timestampWrites) passWrites.push({ label: descriptor.label ?? '', writes: descriptor.timestampWrites });
        return render(descriptor);
      };
      encoder.resolveQuerySet = (_query: unknown, _first: number, count: number, buffer: MockBuffer) => {
        const values = new DataView(buffer.data.buffer);
        for (let i = 0; i < count; i++) values.setBigUint64(i * 8, BigInt(100 + i * 10), true);
      };
      return encoder;
    };
    const renderer = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context, format: 'rgba8unorm',
      gpuLod: true, gpuTiming: { sampleEvery: 1, coverage: 'lod-passes-and-shadow' }, directionalShadow: { mapSize: 64 },
      directionalShadowFilter: 'receiver-plane-pcf', textureTransform: 'pbr-uv0', ...(hdr ? { outputColor: 'hdr-reinhard' as const } : {}),
      ...(compact ? { gpuLodCompaction: true as const } : {}) });
    try {
      await renderer.setScene(bytes);
      const sh = new Float32Array(27); sh[0] = 1; await renderer.setDiffuseEnvironmentSH(sh);
      const result = await renderer.renderWithGpuLodAndDirectionalShadow(frame, light);
      assert.equal(result.mode, 'gpu-indirect-shadow', result.reason ?? '');
      assert.equal(result.shadowCasterGeometry, 'source');
      assert.equal(result.occluderDepthMode, 'disabled');
      assert.equal(result.compacted, compact ? true : undefined);
      await new Promise<void>(resolve => setImmediate(resolve));
      const timing = renderer.gpuTimingStatus.sample;
      assert.equal(timing?.coverage, 'lod-passes-and-shadow');
      assert.equal(timing?.frameId, renderer.lastFrameDiagnostics?.frameId);
      if (timing?.coverage !== 'lod-passes-and-shadow') throw new Error('missing LOD shadow timing sample');
      assert.equal(timing.shadowDuration, 10);
      assert.equal(timing.depthDuration, 10);
      assert.equal(timing.selectorPassCount, 2);
      assert.equal(timing.composerDuration, 20);
      assert.equal(timing.compactionDuration, compact ? 20 : null);
      assert.equal(passWrites.length, compact ? 12 : 10);
      assert.equal(passWrites.filter(pass => pass.label === 'Terra directional shadow depth pass').length, 1);
      assert.equal(new Set(passWrites.flatMap(pass => [pass.writes.beginningOfPassWriteIndex, pass.writes.endOfPassWriteIndex])).size, passWrites.length * 2);
      const color = mock.indirectCalls.filter(draw => draw.pass === '');
      assert.ok(color.length >= 4);
      assert.ok(color.every(draw => ((draw as typeof draw & { pipeline: MockPipeline }).pipeline.descriptor.fragment!.module as unknown as { code: string }).code.includes('fn terraReceiverPlaneShadow(')));
      for (const draw of color) {
        const fragment = (draw as typeof draw & { pipeline: MockPipeline }).pipeline.descriptor.fragment!;
        const code = (fragment.module as unknown as { code: string }).code;
        assert.equal(fragment.targets[0]!.format, hdr ? 'rgba16float' : 'rgba8unorm');
        assert.equal(code.includes('terraStaticLinearToSrgb(linearColor)'), !hdr);
      }
      const tonePasses = passDescriptors.filter(pass => pass.label === 'Terra HDR Reinhard output');
      assert.equal(tonePasses.length, hdr ? 1 : 0);
      if (hdr) {
        const toneIndex = passDescriptors.indexOf(tonePasses[0]!);
        const colorPass = passDescriptors[toneIndex - 1]!;
        const view = (colorPass.colorAttachments[0] as GPURenderPassColorAttachment).view;
        assert.equal((view as unknown as { texture: { format: string } }).texture.format, 'rgba16float');
        assert.ok(bindDescriptors.some(group => group.entries.some(entry => entry.resource === view)));
      }
      const combinedCasters = mock.shadowCalls.filter(draw => draw.pass === 'Terra directional shadow depth pass');
      assert.ok(combinedCasters.length >= 4);
      assert.deepEqual(new Set(combinedCasters.map(draw => draw.pipeline!.descriptor.primitive!.frontFace)), new Set(['ccw', 'cw']));
      assert.ok(combinedCasters.every(draw => draw.pipeline!.descriptor.primitive!.cullMode === 'back'));
      const textured = color.find(draw => Math.abs(f32At(materialBuffer(draw.material), 42) - 0.25) < 1e-6)!;
      const rows = materialBuffer(textured.material);
      assert.equal(rows.size, 224); assert.equal(f32At(rows, 50), -0.125);
      const windings = new Set(color.map(draw => (draw as any).pipeline.descriptor.primitive.frontFace));
      assert.deepEqual(windings, new Set(['cw', 'ccw']));
      const caster = mock.shadowCalls.at(-1)!.vertex!;
      if (hdr) {
        passDescriptors.length = 0; mock.indirectCalls.length = 0;
        const standaloneLod = await renderer.renderWithGpuLod(frame);
        assert.equal(standaloneLod.mode, 'gpu-indirect', standaloneLod.reason ?? '');
        assert.equal(passDescriptors.filter(pass => pass.label === 'Terra HDR Reinhard output').length, 1);
        assert.ok(mock.indirectCalls.length > 0 && mock.indirectCalls.every(draw => {
          const pipeline = (draw as typeof draw & { pipeline: MockPipeline }).pipeline;
          return pipeline.descriptor.fragment!.targets[0]!.format === 'rgba16float' &&
            !(pipeline.descriptor.fragment!.module as unknown as { code: string }).code.includes('terraStaticLinearToSrgb(linearColor)');
        }));
        passDescriptors.length = 0; mock.drawCalls.length = 0;
        const standaloneShadow = await renderer.renderWithDirectionalShadow({ viewProjectionMatrix: projection, cameraPosition: [0, 0, 0] }, light);
        assert.equal(standaloneShadow.mode, 'shadow', standaloneShadow.reason ?? '');
        assert.equal(passDescriptors.filter(pass => pass.label === 'Terra HDR Reinhard output').length, 1);
        assert.ok(mock.drawCalls.length > 0 && mock.drawCalls.every(draw => draw.pipeline!.descriptor.fragment!.targets[0]!.format === 'rgba16float'));
      }
      let release!: () => void;
      const fence = new Promise<void>(resolve => { release = resolve; });
      const queue = mock.device.queue as any, previous = queue.onSubmittedWorkDone;
      queue.onSubmittedWorkDone = () => fence;
      const replacing = renderer.setScene(bytes);
      await new Promise<void>(resolve => setImmediate(resolve));
      assert.equal(caster.destroyCount, 0);
      release(); await replacing; queue.onSubmittedWorkDone = previous;
      assert.equal(caster.destroyCount, 1);
      assert.equal(renderer.gpuTimingStatus.sample, null, 'scene replacement invalidates the old timing sample');
    } finally { mock.resolveLost(); await renderer.dispose(); }
  }
  const mock = makeMockGpu();
  const limitedDevice = mock.device as any;
  limitedDevice.features.add('timestamp-query');
  limitedDevice.createQuerySet = () => ({ destroy() {} });
  const limited = await createTerraStaticGlbRenderer(mock.canvas, { device: mock.device, context: mock.context, format: 'rgba8unorm',
    gpuLod: true, gpuTiming: { sampleEvery: 1, coverage: 'lod-passes-and-shadow' }, directionalShadow: { mapSize: 64 },
    directionalShadowFilter: 'receiver-plane-pcf', outputColor: 'hdr-reinhard', textureTransform: 'pbr-uv0', maxGpuLodBytes: 1 });
  try {
    await limited.setScene(bytes);
    const fallback = await limited.renderWithGpuLodAndDirectionalShadow(frame, light);
    assert.equal(fallback.mode, 'shadow-fallback', fallback.reason ?? '');
    assert.equal(fallback.shadowCasterGeometry, 'source');
    assert.equal(limited.gpuTimingStatus.sample, null, 'shadow fallback does not publish a combined timing sample');
    const fallbackCasters = mock.shadowCalls.filter(draw => draw.pass === 'Terra directional shadow depth pass');
    assert.deepEqual(new Set(fallbackCasters.map(draw => draw.pipeline!.descriptor.primitive!.frontFace)), new Set(['ccw', 'cw']));
    assert.ok(fallbackCasters.every(draw => draw.pipeline!.descriptor.primitive!.cullMode === 'back'));
    assert.equal(mock.drawCalls.length, 4, 'failed LOD records shadowed source draws');
    assert.ok(mock.drawCalls.every(draw => (draw.pipeline!.descriptor.fragment!.module as unknown as { code: string }).code.includes('fn terraReceiverPlaneShadow(')));
    assert.ok(mock.drawCalls.every(draw => draw.pipeline!.descriptor.fragment!.targets[0]!.format === 'rgba16float'));
    assert.ok(mock.drawCalls.every(draw => !(draw.pipeline!.descriptor.fragment!.module as unknown as { code: string }).code.includes('terraStaticLinearToSrgb(linearColor)')));
  } finally { mock.resolveLost(); await limited.dispose(); }
  for (const action of ['resize', 'loss'] as const) {
    const staleMock = makeMockGpu();
    let release!: () => void, entered!: () => void;
    const ready = new Promise<void>(resolve => { entered = resolve; });
    const gate = new Promise<void>(resolve => { release = resolve; });
    const staleRenderer = await createTerraStaticGlbRenderer(staleMock.canvas, { device: staleMock.device,
      context: staleMock.context, format: 'rgba8unorm', outputColor: 'hdr-reinhard', gpuLod: true, textureTransform: 'pbr-uv0' });
    try {
      await staleRenderer.setScene(bytes);
      workerHold = { entered, promise: gate };
      const before = staleMock.submissionCount();
      const pending = staleRenderer.renderWithGpuLod(frame);
      await ready;
      if (action === 'resize') { staleMock.canvas.width = 80; staleMock.canvas.height = 80; }
      else { staleMock.resolveLost(); await new Promise<void>(resolve => setImmediate(resolve)); }
      release(); workerHold = undefined;
      await assert.rejects(pending, action === 'resize' ? /HDR target|prepareHdrTarget/ : /lost/);
      assert.equal(staleMock.submissionCount(), before, action + ' must not submit a stale color or fallback');
    } finally { release(); workerHold = undefined; staleMock.resolveLost(); await staleRenderer.dispose(); }
  }
  const shadowLimitedMock = makeMockGpu();
  const shadowLimited = await createTerraStaticGlbRenderer(shadowLimitedMock.canvas, { device: shadowLimitedMock.device,
    context: shadowLimitedMock.context, format: 'rgba8unorm', gpuLod: true, textureTransform: 'pbr-uv0',
    directionalShadow: { mapSize: 64, maxCasterBytes: 36 } });
  try {
    await shadowLimited.setScene(bytes);
    const before = shadowLimitedMock.submissionCount();
    await assert.rejects(shadowLimited.renderWithGpuLodAndDirectionalShadow(frame, { direction: [0,0,0], radiance: [1,1,1] }), /direction/);
    assert.equal(shadowLimitedMock.submissionCount(), before, 'invalid light fails before submission');
    const fallback = await shadowLimited.renderWithGpuLodAndDirectionalShadow(frame, light);
    assert.equal(fallback.mode, 'direct-fallback');
    assert.match(fallback.reason ?? '', /shadow.*budget|shadow.*limit/i);
    assert.equal(shadowLimitedMock.shadowCalls.length, 0);
    assert.equal(shadowLimitedMock.drawCalls.length, 4);
  } finally { shadowLimitedMock.resolveLost(); await shadowLimited.dispose(); }
  const lossMock = makeMockGpu();
  const lossRenderer = await createTerraStaticGlbRenderer(lossMock.canvas, { device: lossMock.device, context: lossMock.context,
    format: 'rgba8unorm', gpuLod: true, gpuLodCompaction: true, textureTransform: 'pbr-uv0', directionalShadow: { mapSize: 64 } });
  let releaseFence!: () => void;
  try {
    await lossRenderer.setScene(bytes);
    assert.equal((await lossRenderer.renderWithGpuLodAndDirectionalShadow(frame, light)).mode, 'gpu-indirect-shadow');
    const queue = lossMock.device.queue as any, previous = queue.onSubmittedWorkDone;
    let signal!: () => void;
    const entered = new Promise<void>(resolve => { signal = resolve; });
    const fence = new Promise<void>(resolve => { releaseFence = resolve; });
    queue.onSubmittedWorkDone = () => { signal(); return fence; };
    lossMock.canvas.width = 80; lossMock.canvas.height = 80;
    const before = lossMock.submissionCount();
    let settled = false;
    const resizing = lossRenderer.renderWithGpuLodAndDirectionalShadow(frame, light);
    void resizing.then(() => { settled = true; }, () => { settled = true; });
    await entered;
    await new Promise<void>(resolve => setImmediate(resolve));
    assert.equal(settled, false, 'resize is waiting on LOD retirement fence');
    lossMock.resolveLost();
    await new Promise<void>(resolve => setImmediate(resolve));
    assert.equal(lossRenderer.status, 'lost');
    releaseFence();
    await assert.rejects(resizing, /lost/);
    assert.equal(lossMock.submissionCount(), before, 'lost device does not submit fallback after deferred LOD retirement');
    queue.onSubmittedWorkDone = previous;
  } finally { releaseFence?.(); lossMock.resolveLost(); await lossRenderer.dispose(); }
});

test('world GI geometry opt-in cancels on scene replacement and rejects MASK', async () => {
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm',
    maxSceneCpuBytes: 4 * 1024 * 1024, maxSceneGpuBytes: 4 * 1024 * 1024,
    worldGiBvh: { maxBytes: 32 * 1024 * 1024, maxPackedBytes: 1024 * 1024 },
  });
  try {
    await renderer.setScene(buildStaticRendererGlb());
    const snapshot = renderer.worldGiStatus;
    assert.ok(Object.isFrozen(snapshot));
    assert.throws(() => { (snapshot as {state:string}).state = 'ready'; }, TypeError);
    assert.equal(renderer.worldGiStatus.state, 'unavailable');
    const preparation = renderer.prepareWorldGiScene();
    const rejected = assert.rejects(preparation);
    assert.equal(renderer.worldGiStatus.state, 'preparing');
    await renderer.setScene(undefined);
    await rejected;
    assert.equal(renderer.worldGiStatus.state, 'unavailable');

    const original = parseGLB(buildStaticRendererGlb());
    assert.ok(original.bin);
    const json = structuredClone(original.json) as Record<string, any>;
    json.materials = [{ alphaMode: 'MASK' }];
    json.meshes[0].primitives[0].material = 0;
    await renderer.setScene(rebuildGlb(json, original.bin));
    await assert.rejects(renderer.prepareWorldGiScene(), /MASK/);
    assert.equal(renderer.worldGiStatus.state, 'unavailable');
    assert.match(renderer.worldGiStatus.reason ?? '', /MASK/);
  } finally { await renderer.dispose(); }
});
