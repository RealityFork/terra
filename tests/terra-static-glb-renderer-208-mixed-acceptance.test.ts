import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { createTerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { buildStaticRendererGlb } from './terra-static-glb-renderer-fixture.ts';

const IOR = 'KHR_materials_ior';
const SPECULAR = 'KHR_materials_specular';
const CLEARCOAT = 'KHR_materials_clearcoat';

type MockBuffer = GPUBuffer & { readonly id: number; readonly size: number; destroyCount: number };
type MockGroup = GPUBindGroup & { readonly entries: GPUBindGroupEntry[] };
type MockPipeline = GPURenderPipeline & { readonly descriptor: GPURenderPipelineDescriptor };
type Draw = { pipeline?: MockPipeline; material?: MockGroup };

function packGlb(document: Record<string, any>, bin: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = (json.byteLength + 3) & ~3;
  const binLength = (bin.byteLength + 3) & ~3;
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const bytes = new Uint8Array(totalLength);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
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

type Route = 'specular' | 'clearcoat' | 'triple';

/** A real self-contained GLB with baseline + one opted-in extension material. */
function buildMixedGlb(route: Route, alphaMode = 'OPAQUE'): Uint8Array {
  const base = parseGLB(buildStaticRendererGlb());
  if (!base.bin) throw new Error('base fixture must have a BIN chunk');
  const doc = structuredClone(base.json) as Record<string, any>;
  const sourceMaterial = doc.materials[0] as Record<string, any>;
  const sourcePrimitive = doc.meshes[0].primitives[0] as Record<string, any>;
  const extensionMaterial: Record<string, unknown> = {
    ...structuredClone(sourceMaterial),
    alphaMode,
    doubleSided: false,
    extensions: { [IOR]: { ior: 1.42 } },
  };
  if (route === 'specular' || route === 'triple') {
    (extensionMaterial.extensions as Record<string, unknown>)[SPECULAR] = {
      specularFactor: 0.72,
      specularColorFactor: [0.8, 0.65, 0.5],
    };
  }
  if (route === 'clearcoat' || route === 'triple') {
    (extensionMaterial.extensions as Record<string, unknown>)[CLEARCOAT] = {
      clearcoatFactor: 0.55,
      clearcoatRoughnessFactor: 0.3,
    };
  }
  const extensionNames = route === 'specular'
    ? [IOR, SPECULAR]
    : route === 'clearcoat'
      ? [IOR, CLEARCOAT]
      : [IOR, SPECULAR, CLEARCOAT];
  doc.materials = [sourceMaterial, extensionMaterial];
  doc.meshes = [
    { primitives: [{ ...structuredClone(sourcePrimitive), material: 0 }] },
    { primitives: [{ ...structuredClone(sourcePrimitive), material: 1 }] },
  ];
  doc.nodes = [{ mesh: 0, translation: [-0.35, 0, 0] }, { mesh: 1, translation: [0.35, 0, 0] }];
  doc.scenes = [{ nodes: [0, 1] }];
  doc.scene = 0;
  doc.extensionsUsed = extensionNames;
  doc.extensionsRequired = extensionNames;
  return packGlb(doc, base.bin);
}

/** One scene with all four material ABI families; each node references its own mesh/material. */
function buildAllVariantsGlb(): Uint8Array {
  const base = parseGLB(buildStaticRendererGlb());
  if (!base.bin) throw new Error('base fixture must have a BIN chunk');
  const doc = structuredClone(base.json) as Record<string, any>;
  const sourceMaterial = doc.materials[0] as Record<string, any>;
  const sourcePrimitive = doc.meshes[0].primitives[0] as Record<string, any>;
  const material = (extensions?: Record<string, unknown>) => ({
    ...structuredClone(sourceMaterial),
    alphaMode: 'OPAQUE',
    doubleSided: false,
    ...(extensions ? { extensions } : {}),
  });
  doc.materials = [
    material(),
    material({
      [IOR]: { ior: 1.42 },
      [SPECULAR]: { specularFactor: 0.72, specularColorFactor: [0.8, 0.65, 0.5] },
    }),
    material({
      [IOR]: { ior: 1.36 },
      [CLEARCOAT]: { clearcoatFactor: 0.55, clearcoatRoughnessFactor: 0.3 },
    }),
    material({
      [IOR]: { ior: 1.5 },
      [SPECULAR]: { specularFactor: 0.63, specularColorFactor: [0.75, 0.9, 0.7] },
      [CLEARCOAT]: { clearcoatFactor: 0.8, clearcoatRoughnessFactor: 0.18 },
    }),
  ];
  doc.meshes = doc.materials.map((_: unknown, index: number) => ({
    primitives: [{ ...structuredClone(sourcePrimitive), material: index }],
  }));
  doc.nodes = doc.meshes.map((_: unknown, index: number) => ({
    mesh: index,
    translation: [-0.6 + index * 0.4, 0, 0],
  }));
  doc.scenes = [{ nodes: [0, 1, 2, 3] }];
  doc.scene = 0;
  doc.extensionsUsed = [IOR, SPECULAR, CLEARCOAT];
  doc.extensionsRequired = [IOR, SPECULAR, CLEARCOAT];
  return packGlb(doc, base.bin);
}

function makeMockGpu() {
  Object.defineProperties(globalThis, {
    GPUBufferUsage: { configurable: true, value: { MAP_READ: 1, COPY_SRC: 2, COPY_DST: 4, INDEX: 8, VERTEX: 16, UNIFORM: 32, STORAGE: 64 } },
    GPUTextureUsage: { configurable: true, value: { COPY_DST: 2, TEXTURE_BINDING: 4, RENDER_ATTACHMENT: 16 } },
    GPUShaderStage: { configurable: true, value: { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 } },
  });
  const buffers: MockBuffer[] = [];
  const draws: Draw[] = [];
  const events: string[] = [];
  let nextBufferId = 0;
  let resolveLost!: () => void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => {
    resolveLost = () => resolve({ message: 'test device loss' } as GPUDeviceLostInfo);
  });
  const queue = {
    writeBuffer() {},
    writeTexture() {},
    copyExternalImageToTexture() {},
    submit() { events.push('submit'); },
    async onSubmittedWorkDone() { events.push('fence'); },
  };
  const device = {
    limits: {
      maxBufferSize: 1 << 24, maxStorageBufferBindingSize: 1 << 23, maxUniformBufferBindingSize: 1 << 16,
      maxVertexBuffers: 8, maxVertexAttributes: 16, maxVertexBufferArrayStride: 2048, maxColorAttachments: 8,
      maxBindGroups: 4, maxStorageBuffersPerShaderStage: 8, maxComputeWorkgroupsPerDimension: 65535,
      maxTextureDimension2D: 4096,
    },
    lost,
    queue,
    pushErrorScope() {},
    async popErrorScope() { return null; },
    createBuffer(descriptor: GPUBufferDescriptor) {
      const id = nextBufferId++;
      const buffer: MockBuffer = {
        id,
        size: descriptor.size,
        destroyCount: 0,
        destroy() { this.destroyCount += 1; events.push(`destroy:${id}`); },
      } as unknown as MockBuffer;
      buffers.push(buffer);
      return buffer;
    },
    createTexture(descriptor: GPUTextureDescriptor) {
      return {
        width: Array.isArray(descriptor.size) ? descriptor.size[0] : descriptor.size.width,
        height: Array.isArray(descriptor.size) ? descriptor.size[1] : descriptor.size.height,
        createView() { return {}; },
        destroy() {},
      };
    },
    createSampler() { return {}; },
    createShaderModule() { return { async getCompilationInfo() { return { messages: [] }; } }; },
    createBindGroupLayout() { return {}; },
    createPipelineLayout() { return {}; },
    createBindGroup(descriptor: GPUBindGroupDescriptor) { return { entries: descriptor.entries } as MockGroup; },
    createRenderPipeline(descriptor: GPURenderPipelineDescriptor) { return { descriptor } as MockPipeline; },
    createCommandEncoder() {
      const state: Draw = {};
      return {
        beginRenderPass() {
          return {
            setPipeline(pipeline: MockPipeline) { state.pipeline = pipeline; },
            setBindGroup(index: number, group: MockGroup) { if (index === 1) state.material = group; },
            setVertexBuffer() {},
            setIndexBuffer() {},
            drawIndexed() { draws.push({ ...state }); },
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
  const canvas = { clientWidth: 64, clientHeight: 64, width: 64, height: 64, getContext() { return context; } } as unknown as HTMLCanvasElement;
  return { device, context, canvas, buffers, draws, events, resolveLost };
}

function materialBytes(draw: Draw): number {
  const entry = draw.material?.entries.find((item) => item.binding === 0);
  assert.ok(entry, 'draw must bind a material uniform');
  return (entry.resource as GPUBufferBinding).size;
}

const frame = {
  viewProjectionMatrix: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
  cameraPosition: [0, 0, 5] as const,
};

test('mixed baseline + extension GLBs route per draw to the 176B, 192B, and 208B pipelines', async (t) => {
  const scenarios = [
    { route: 'specular' as const, options: { iorSpecular: 'factor-only-direct' as const }, bytes: 176, label: 'IOR + specular direct pipeline' },
    { route: 'clearcoat' as const, options: { iorClearcoat: 'factor-only-direct' as const }, bytes: 192, label: 'IOR + clearcoat direct pipeline' },
    { route: 'triple' as const, options: { iorSpecularClearcoat: 'factor-only-direct' as const }, bytes: 208, label: 'IOR + specular + clearcoat direct pipeline' },
  ];
  for (const scenario of scenarios) {
    const gpu = makeMockGpu();
    const renderer = await createTerraStaticGlbRenderer(gpu.canvas, {
      device: gpu.device,
      context: gpu.context,
      format: 'rgba8unorm',
      ...scenario.options,
    });
    t.after(async () => { gpu.resolveLost(); await renderer.dispose(); });
    await renderer.setScene(buildMixedGlb(scenario.route));
    assert.equal(renderer.activeDrawCount, 2);
    renderer.render(frame);
    assert.equal(gpu.draws.length, 2);
    assert.deepEqual(gpu.draws.map(materialBytes), [160, scenario.bytes]);
    assert.match(gpu.draws[0]!.pipeline?.descriptor.label ?? '', /Terra static OPAQUE PBR pipeline/);
    assert.ok((gpu.draws[1]!.pipeline?.descriptor.label ?? '').includes(scenario.label));
  }
});

test('one real GLB with 160B, 176B, 192B, and 208B materials routes every draw with all capabilities enabled', async (t) => {
  const gpu = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(gpu.canvas, {
    device: gpu.device,
    context: gpu.context,
    format: 'rgba8unorm',
    iorSpecular: 'factor-only-direct',
    iorClearcoat: 'factor-only-direct',
    iorSpecularClearcoat: 'factor-only-direct',
    directLighting: 'bounded',
  });
  t.after(async () => { gpu.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(buildAllVariantsGlb());
  assert.equal(renderer.activeDrawCount, 4);
  renderer.render(frame);
  assert.equal(gpu.draws.length, 4);
  assert.deepEqual(gpu.draws.map(materialBytes), [160, 176, 192, 208]);
  const labels = gpu.draws.map((draw) => draw.pipeline?.descriptor.label ?? '');
  assert.match(labels[0]!, /Terra static OPAQUE PBR pipeline/);
  assert.ok(labels[1]!.includes('IOR + specular direct pipeline'));
  assert.ok(labels[2]!.includes('IOR + clearcoat direct pipeline'));
  assert.ok(labels[3]!.includes('IOR + specular + clearcoat direct pipeline'));
  gpu.draws.length = 0;
  renderer.render(frame, { directLights: [
    { kind: 'point', light: { position: [1, 2, 3], intensity: [2, 3, 4] } },
    { kind: 'directional', light: { directionToLight: [0, 0, 1], irradiance: [1, 1, 1] } },
    { kind: 'spot', light: { type: 'spot', position: [0, 0, 4], emissionDirection: [0, 0, -1],
      color: [1, 0.5, 0.25], intensity: 2, range: 8, innerConeAngle: 0.2, outerConeAngle: 0.5 } },
  ] });
  assert.deepEqual(gpu.draws.map(materialBytes), [160, 176, 192, 208]);
  assert.deepEqual(gpu.draws.map(draw => draw.pipeline?.descriptor.label), [
    'Terra static bounded direct-light pipeline', 'Terra static bounded ior-specular pipeline',
    'Terra static bounded ior-clearcoat pipeline', 'Terra static bounded ior-specular-clearcoat pipeline',
  ]);
  gpu.draws.length = 0;
  renderer.render(frame);
  assert.deepEqual(gpu.draws.map(materialBytes), [160, 176, 192, 208]);
  assert.ok(gpu.draws[3]!.pipeline?.descriptor.label?.includes('IOR + specular + clearcoat direct pipeline'));
});

test('unsupported MASK and unopted triple materials reject atomically while the prior mixed scene remains drawable', async (t) => {
  const gpu = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(gpu.canvas, {
    device: gpu.device,
    context: gpu.context,
    format: 'rgba8unorm',
    iorSpecularClearcoat: 'factor-only-direct',
  });
  t.after(async () => { gpu.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(buildMixedGlb('triple'));
  const allocationsBefore = gpu.buffers.length;

  await assert.rejects(renderer.setScene(buildMixedGlb('triple', 'MASK')), /OPAQUE|alpha/i);
  assert.equal(gpu.buffers.length, allocationsBefore, 'unsupported alpha mode must reject before scene GPU allocation');
  renderer.render(frame);
  assert.equal(gpu.draws.length, 2);
  assert.deepEqual(gpu.draws.map(materialBytes), [160, 208]);

  const noOptIn = makeMockGpu();
  const baseline = await createTerraStaticGlbRenderer(noOptIn.canvas, {
    device: noOptIn.device,
    context: noOptIn.context,
    format: 'rgba8unorm',
  });
  t.after(async () => { noOptIn.resolveLost(); await baseline.dispose(); });
  await assert.rejects(baseline.setScene(buildMixedGlb('triple')), /unsupported required|unsupported material extension/i);
  assert.equal(baseline.activeDrawCount, 0);
  assert.equal(noOptIn.buffers.some((buffer) => buffer.size === 208), false);
});

test('textured specular uses double-sided extension pipelines for both windings and light paths', async (t) => {
  const gpu = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(gpu.canvas, {
    device: gpu.device,
    context: gpu.context,
    format: 'rgba8unorm',
    iorSpecular: 'textured-direct',
    directLighting: 'bounded',
  });
  t.after(async () => { gpu.resolveLost(); await renderer.dispose(); });
  const source = parseGLB(buildMixedGlb('specular'));
  const doc = source.json as Record<string, any>;
  doc.materials[1].doubleSided = true;
  doc.nodes.push({ mesh: 1, translation: [0.6, 0, 0], scale: [-1, 1, 1] });
  doc.scenes[0].nodes.push(2);
  await renderer.setScene(packGlb(doc, source.bin!));
  for (const options of [undefined, { directLights: [] }]) {
    gpu.draws.length = 0;
    renderer.render(frame, options);
    const variants = gpu.draws.slice(1).map(draw => draw.pipeline?.descriptor);
    assert.deepEqual(variants.map(p => p?.primitive?.frontFace), ['ccw', 'cw']);
    assert.ok(variants.every(p => p?.primitive?.cullMode === 'none' && p.label?.includes('specular')));
    assert.ok(variants.every(p => p?.label?.includes('bounded') === Boolean(options)));
  }
});

test('normal disposal is idempotent and releases all renderer buffers after the queue fence', async () => {
  const gpu = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(gpu.canvas, {
    device: gpu.device,
    context: gpu.context,
    format: 'rgba8unorm',
    iorSpecularClearcoat: 'factor-only-direct',
  });
  await renderer.setScene(buildMixedGlb('triple'));
  renderer.render(frame);
  assert.equal(renderer.activeDrawCount, 2);
  await renderer.dispose();
  assert.equal(renderer.status, 'disposed');
  assert.equal(renderer.activeDrawCount, 0);
  const fence = gpu.events.lastIndexOf('fence');
  assert.notEqual(fence, -1, 'dispose must wait for submitted GPU work');
  const firstDestroy = gpu.events.findIndex((event) => event.startsWith('destroy:'));
  assert.ok(firstDestroy > fence, 'renderer-owned buffers must survive until after the queue fence');
  assert.ok(gpu.buffers.length > 4);
  assert.ok(gpu.buffers.every((buffer) => buffer.destroyCount === 1));
  const eventCount = gpu.events.length;
  await renderer.dispose();
  assert.equal(gpu.events.length, eventCount, 'repeat disposal must not fence or destroy twice');
});
