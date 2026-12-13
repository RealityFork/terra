import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import {
  createTerraStaticGlbRenderer,
  estimateTerraStaticGlbRendererSceneBytes,
  type TerraStaticGlbRenderer,
} from '../src/terra/renderer/static/static-glb-renderer.ts';
import { buildStaticRendererGlb } from './terra-static-glb-renderer-fixture.ts';

interface MockBuffer extends GPUBuffer {
  readonly label: string;
  readonly data: Uint8Array;
  destroyCount: number;
}
interface MockTexture extends GPUTexture {
  readonly label: string;
  destroyCount: number;
}
interface MockGroup extends GPUBindGroup {
  readonly label: string;
  readonly entries: GPUBindGroupEntry[];
}

function rebuildGlb(document: Record<string, unknown>, bin: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = (json.byteLength + 3) & ~3;
  const binLength = (bin.byteLength + 3) & ~3;
  const bytes = new Uint8Array(12 + 8 + jsonLength + 8 + binLength);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, bytes.byteLength, true);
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

function buildMixedMaterialGlb(textureBaseline = false, requireAllExtensions = false): Uint8Array {
  const source = parseGLB(buildStaticRendererGlb({ texture: textureBaseline }));
  assert.ok(source.bin);
  const document = structuredClone(source.json) as Record<string, unknown>;
  const sourceMesh = (document.meshes as Array<{ primitives: Array<Record<string, unknown>> }>)[0]!;
  const primitive = sourceMesh.primitives[0]!;
  const materials = document.materials as Array<Record<string, unknown>>;
  const plain = structuredClone(materials[0]!);
  plain.emissiveFactor = [0.11, 0.22, 0.33];
  const extended = structuredClone(materials[0]!);
  if (textureBaseline) {
    delete (extended.pbrMetallicRoughness as Record<string, unknown>).baseColorTexture;
  }
  extended.emissiveFactor = [0.44, 0.55, 0.66];
  extended.extensions = {
    KHR_materials_ior: { ior: 1.6 },
    KHR_materials_clearcoat: { clearcoatFactor: 0.65, clearcoatRoughnessFactor: 0.3 },
    KHR_materials_emissive_strength: { emissiveStrength: 12 },
  };
  document.extensionsUsed = [
    'KHR_materials_ior',
    'KHR_materials_clearcoat',
    'KHR_materials_emissive_strength',
  ];
  document.extensionsRequired = requireAllExtensions
    ? ['KHR_materials_ior', 'KHR_materials_clearcoat', 'KHR_materials_emissive_strength']
    : ['KHR_materials_ior', 'KHR_materials_clearcoat'];
  document.materials = [plain, extended];
  document.meshes = [
    { primitives: [{ ...primitive, material: 0 }] },
    { primitives: [{ ...primitive, material: 1 }] },
  ];
  document.nodes = [{ mesh: 0, translation: [-0.25, 0, 0] }, { mesh: 1, translation: [0.25, 0, 0] }];
  document.scenes = [{ nodes: [0, 1] }];
  document.scene = 0;
  return rebuildGlb(document, source.bin);
}

function makeMockGpu() {
  Object.defineProperties(globalThis, {
    GPUBufferUsage: { configurable: true, value: { MAP_READ: 1, COPY_SRC: 2, COPY_DST: 4, INDEX: 8, VERTEX: 16, UNIFORM: 32, STORAGE: 64, INDIRECT: 256 } },
    GPUTextureUsage: { configurable: true, value: { COPY_DST: 2, TEXTURE_BINDING: 4, RENDER_ATTACHMENT: 16 } },
    GPUShaderStage: { configurable: true, value: { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 } },
    createImageBitmap: { configurable: true, value: async () => ({ width: 2, height: 2, close() {} }) },
  });
  const buffers: MockBuffer[] = [];
  const textures: MockTexture[] = [];
  const groups: MockGroup[] = [];
  const draws: Array<{ group?: MockGroup; indexCount: number }> = [];
  let rejectBindGroupLabel: string | undefined;
  let resolveLost!: () => void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => {
    resolveLost = () => resolve({ message: 'mock device loss' } as GPUDeviceLostInfo);
  });
  let deferredFence: { promise: Promise<void>; resolve: () => void; started: () => void } | undefined;
  let fenceCallCount = 0;
  let deferredScopePop: { promise: Promise<GPUError | null>; resolve: () => void; started: Promise<void>; markStarted: () => void } | undefined;
  const queue = {
    writeBuffer(buffer: MockBuffer, offset: number, value: ArrayBuffer | ArrayBufferView, dataOffset = 0, size?: number) {
      const bytes = value instanceof ArrayBuffer
        ? new Uint8Array(value, dataOffset, size ?? value.byteLength - dataOffset)
        : new Uint8Array(value.buffer, value.byteOffset + dataOffset, size ?? value.byteLength - dataOffset);
      buffer.data.set(bytes, offset);
    },
    writeTexture() {},
    copyExternalImageToTexture() {},
    submit() {},
    onSubmittedWorkDone() {
      fenceCallCount += 1;
      const barrier = deferredFence;
      if (!barrier) return Promise.resolve();
      deferredFence = undefined;
      barrier.started();
      return barrier.promise;
    },
  };
  const device = {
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
      maxComputeWorkgroupsPerDimension: 65535,
      maxTextureDimension2D: 4096,
    },
    lost,
    queue,
    pushErrorScope() {},
    popErrorScope() {
      const barrier = deferredScopePop;
      if (!barrier) return Promise.resolve(null);
      barrier.markStarted();
      return barrier.promise;
    },
    createBuffer(descriptor: GPUBufferDescriptor) {
      const buffer: MockBuffer = {
        label: descriptor.label ?? 'buffer',
        size: descriptor.size,
        usage: descriptor.usage ?? 0,
        data: new Uint8Array(descriptor.size),
        destroyCount: 0,
        destroy() { this.destroyCount += 1; },
      } as MockBuffer;
      buffers.push(buffer);
      return buffer;
    },
    createTexture(descriptor: GPUTextureDescriptor) {
      const texture: MockTexture = {
        label: descriptor.label ?? 'texture',
        width: Array.isArray(descriptor.size) ? descriptor.size[0] : descriptor.size.width,
        height: Array.isArray(descriptor.size) ? descriptor.size[1] : descriptor.size.height,
        createView() { return {}; },
        destroyCount: 0,
        destroy() { this.destroyCount += 1; },
      } as MockTexture;
      textures.push(texture);
      return texture;
    },
    createSampler() { return {}; },
    createShaderModule() { return { async getCompilationInfo() { return { messages: [] }; } }; },
    createBindGroupLayout() { return {}; },
    createPipelineLayout() { return {}; },
    createBindGroup(descriptor: GPUBindGroupDescriptor) {
      if (rejectBindGroupLabel && descriptor.label?.includes(rejectBindGroupLabel)) {
        rejectBindGroupLabel = undefined;
        throw new Error('injected bind group failure');
      }
      const group = { label: descriptor.label ?? 'group', entries: descriptor.entries } as MockGroup;
      groups.push(group);
      return group;
    },
    createRenderPipeline(descriptor: GPURenderPipelineDescriptor) { return { descriptor }; },
    createComputePipeline() { return { getBindGroupLayout() { return {}; } }; },
    createCommandEncoder() {
      let currentGroup: MockGroup | undefined;
      return {
        beginComputePass() { return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }; },
        beginRenderPass() {
          return {
            setPipeline() {},
            setBindGroup(index: number, group: MockGroup) { if (index === 1) currentGroup = group; },
            setVertexBuffer() {},
            setIndexBuffer() {},
            drawIndexed(indexCount: number) { draws.push({ group: currentGroup, indexCount }); },
            end() {},
          };
        },
        finish() { return {}; },
      };
    },
  } as unknown as GPUDevice;
  const context = {
    configure() {},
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
    device, context, canvas, buffers, textures, groups, draws,
    failNextBindGroup(label: string) { rejectBindGroupLabel = label; },
    getFenceCallCount() { return fenceCallCount; },
    resolveLost,
    deferNextErrorScopePops() {
      let resolve!: () => void;
      let markStarted!: () => void;
      const promise = new Promise<GPUError | null>((done) => { resolve = () => done(null); });
      const started = new Promise<void>((done) => { markStarted = done; });
      deferredScopePop = { promise, resolve, started, markStarted };
      return { started, resolve() { deferredScopePop = undefined; resolve(); } };
    },
    deferNextFence() {
      let resolve!: () => void;
      let started!: () => void;
      const promise = new Promise<void>((done) => { resolve = done; });
      const startedPromise = new Promise<void>((done) => { started = done; });
      deferredFence = { promise, resolve, started: () => started() };
      return { promise, resolve, started: startedPromise };
    },
  };
}

function materialBinding(group: MockGroup | undefined): { buffer: MockBuffer; size: number } {
  assert.ok(group);
  const entry = group.entries.find((value) => value.binding === 0)!;
  const binding = entry.resource as GPUBufferBinding;
  return { buffer: binding.buffer as MockBuffer, size: binding.size ?? binding.buffer.size };
}
function floatAt(buffer: MockBuffer, index: number): number {
  return new DataView(buffer.data.buffer, buffer.data.byteOffset, buffer.data.byteLength).getFloat32(index * 4, true);
}
const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

async function makeRenderer(mock: ReturnType<typeof makeMockGpu>, maxSceneGpuBytes = 1 << 24): Promise<TerraStaticGlbRenderer> {
  return createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device,
    context: mock.context,
    format: 'rgba8unorm',
    iorClearcoat: 'factor-only-direct',
    maxSceneGpuBytes,
  });
}

test('mixed 160/192-byte rows preserve the emissive prefix and charge the per-material tail exactly', async (t) => {
  const glb = buildMixedMaterialGlb();
  const parsed = parseStaticSceneGLB(glb, 0, {
    textureHandling: 'external',
    emissiveStrengthHandling: 'external',
    iorClearcoatHandling: 'external',
  });
  const estimate = estimateTerraStaticGlbRendererSceneBytes(parsed, 1);
  const baselineEstimate = estimateTerraStaticGlbRendererSceneBytes(parsed);
  assert.equal(estimate.gpuBytes, baselineEstimate.gpuBytes + 32);
  assert.equal(estimate.maxBufferBytes, 192);

  const mock = makeMockGpu();
  const renderer = await makeRenderer(mock, estimate.gpuBytes);
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(glb);
  mock.draws.length = 0;
  renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] });
  assert.equal(mock.draws.length, 2);
  const rows = mock.draws.map((draw) => materialBinding(draw.group)).sort((a, b) => a.size - b.size);
  assert.deepEqual(rows.map((row) => row.size), [160, 192]);
  assert.deepEqual(Array.from({ length: 4 }, (_, i) => floatAt(rows[0]!.buffer, 4 + i)), [0.11, 0.22, 0.33, 1].map(Math.fround));
  assert.deepEqual(Array.from({ length: 4 }, (_, i) => floatAt(rows[1]!.buffer, 4 + i)), [0.44, 0.55, 0.66, 12].map(Math.fround));
  assert.ok(Math.abs(floatAt(rows[1]!.buffer, 40) - ((1.6 - 1) / (1.6 + 1)) ** 2) < 1e-7);
  assert.equal(floatAt(rows[1]!.buffer, 44), Math.fround(0.65));
  assert.equal(floatAt(rows[1]!.buffer, 45), Math.fround(0.3));
});

test('renderer composes required IOR, clearcoat, and emissiveStrength into mixed 160/192-byte material rows', async (t) => {
  const glb = buildMixedMaterialGlb(false, true);
  const parsed = parseStaticSceneGLB(glb, 0, {
    textureHandling: 'external',
    emissiveStrengthHandling: 'external',
    iorClearcoatHandling: 'external',
  });
  assert.equal(parsed.materials.length, 2);

  const mock = makeMockGpu();
  const renderer = await makeRenderer(mock);
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(glb);
  renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] });
  const rows = mock.draws.map((draw) => materialBinding(draw.group)).sort((a, b) => a.size - b.size);
  assert.deepEqual(rows.map((row) => row.size), [160, 192]);
  assert.equal(floatAt(rows[1]!.buffer, 7), Math.fround(12), 'emissiveStrength prefix survives the IOR/clearcoat tail');
  assert.ok(Math.abs(floatAt(rows[1]!.buffer, 40) - ((1.6 - 1) / (1.6 + 1)) ** 2) < 1e-7);
});

test('GPU byte cap rejects a mixed IOR/clearcoat candidate before scene allocation', async (t) => {
  const glb = buildMixedMaterialGlb();
  const parsed = parseStaticSceneGLB(glb, 0, {
    textureHandling: 'external',
    emissiveStrengthHandling: 'external',
    iorClearcoatHandling: 'external',
  });
  const exact = estimateTerraStaticGlbRendererSceneBytes(parsed, 1).gpuBytes;
  const mock = makeMockGpu();
  const renderer = await makeRenderer(mock, exact - 1);
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  const bufferCount = mock.buffers.length;
  await assert.rejects(renderer.setScene(glb), /maxSceneGpuBytes|GPU estimate|configured limit/i);
  assert.equal(mock.buffers.length, bufferCount, 'budget rejection must precede candidate material/geometry allocation');
  assert.equal(renderer.activeDrawCount, 0);
});

test('candidate bind-group failure rolls back only candidate resources and replacement retires old rows after the queue fence', async (t) => {
  const glb = buildMixedMaterialGlb();
  const mock = makeMockGpu();
  const renderer = await makeRenderer(mock);
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(glb);
  const oldSceneBuffers = mock.buffers.filter((buffer) => buffer.label.startsWith('Terra static material ') ||
    buffer.label === 'Terra static mesh vertices' || buffer.label === 'Terra static mesh indices' ||
    buffer.label === 'Terra static instance model uniform');
  assert.ok(oldSceneBuffers.length > 0);
  const beforeFailure = mock.buffers.length;
  mock.failNextBindGroup('Terra static material bind group 1');
  await assert.rejects(renderer.setScene(glb), /GPU scene allocation failed/i);
  const failedCandidateBuffers = mock.buffers.slice(beforeFailure);
  assert.ok(failedCandidateBuffers.length > 0);
  assert.ok(failedCandidateBuffers.every((buffer) => buffer.destroyCount === 1),
    'a late synchronous bind-group failure destroys each partially allocated candidate buffer once');
  assert.ok(oldSceneBuffers.every((buffer) => buffer.destroyCount === 0),
    'failed candidate rollback leaves the active scene untouched');
  mock.draws.length = 0;
  renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] });
  assert.equal(mock.draws.length, 2);

  const fence = mock.deferNextFence();
  const replacement = renderer.setScene(glb);
  await fence.started;
  assert.ok(oldSceneBuffers.every((buffer) => buffer.destroyCount === 0), 'previous scene resources stay alive until queue work completes');
  fence.resolve();
  await replacement;
  assert.ok(oldSceneBuffers.every((buffer) => buffer.destroyCount === 1), 'previous material and geometry buffers retire after the fence');
  mock.resolveLost();
  await Promise.resolve();
  assert.equal(renderer.status, 'lost');
  assert.throws(() => renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] }), /lost/i);
});

test('device loss during deferred mixed-material setup prevents candidate publication and rolls its buffers back', async (t) => {
  const glb = buildMixedMaterialGlb();
  const mock = makeMockGpu();
  const renderer = await makeRenderer(mock);
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(glb);
  assert.equal(renderer.activeDrawCount, 2);
  const firstCandidateBuffer = mock.buffers.length;
  const scopePops = mock.deferNextErrorScopePops();
  const candidate = renderer.setScene(glb);
  await scopePops.started;
  mock.resolveLost();
  await Promise.resolve();
  scopePops.resolve();
  await assert.rejects(candidate, /lost|device/i);
  await Promise.resolve();
  assert.equal(renderer.status, 'lost');
  assert.ok(mock.buffers.slice(firstCandidateBuffer).every((buffer) => buffer.destroyCount === 1),
    'candidate buffers allocated before the deferred scope result are destroyed after loss');
  assert.equal(renderer.activeDrawCount, 0, 'device loss clears the previously committed scene and never publishes the candidate');
  assert.throws(() => renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] }), /lost/i);
});

test('dispose after loss releases retained mixed-scene 160/192 rows and uploaded baseline texture without a post-loss fence', async (t) => {
  const mock = makeMockGpu();
  const renderer = await makeRenderer(mock);
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(buildMixedMaterialGlb(true));
  mock.draws.length = 0;
  renderer.render({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] });
  assert.equal(mock.draws.length, 2);
  assert.deepEqual(mock.draws.map((draw) => materialBinding(draw.group).size).sort((a, b) => a - b), [160, 192]);
  const sceneTextures = mock.textures.filter((texture) => !texture.label.includes('fallback'));
  assert.ok(sceneTextures.length > 0, 'fixture uploads a real material texture resource');
  const fenceCallsBeforeLoss = mock.getFenceCallCount();
  mock.resolveLost();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(renderer.status, 'lost');
  await renderer.dispose();
  assert.ok(mock.buffers.every((buffer) => buffer.destroyCount === 1),
    'baseline and extended material rows, geometry, and renderer-owned buffers are released exactly once');
  assert.ok(mock.textures.every((texture) => texture.destroyCount === 1),
    'both active scene image textures and fallback textures are released exactly once');
  assert.equal(mock.getFenceCallCount(), fenceCallsBeforeLoss,
    'cleanup after device loss does not wait on an unavailable queue fence');
});

test('dispose after loss releases active patch-GI scene and coordinator buffers', async (t) => {
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device,
    context: mock.context,
    format: 'rgba8unorm',
    patchGi: { radius: 100, minNormalDot: 0.25, historyWeight: 0 },
  });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(buildStaticRendererGlb());
  await renderer.renderWithPatchGi({ viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] });
  assert.ok(mock.buffers.some((buffer) => buffer.label.startsWith('Terra GI ')), 'fixture owns GI coordinator buffers');
  mock.resolveLost();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(renderer.status, 'lost');
  await renderer.dispose();
  assert.ok(mock.buffers.every((buffer) => buffer.destroyCount === 1),
    `scene draw buffers, expanded GI geometry, and coordinator buffers are released exactly once: ${JSON.stringify(mock.buffers.map(({ label, destroyCount }) => ({ label, destroyCount })))}`);
  assert.ok(mock.textures.every((texture) => texture.destroyCount === 1));
  assert.equal(mock.getFenceCallCount(), 0, 'loss cleanup does not await a queue fence');
});
