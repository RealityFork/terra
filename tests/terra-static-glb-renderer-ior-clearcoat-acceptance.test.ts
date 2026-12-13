import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { createTerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { buildStaticRendererGlb } from './terra-static-glb-renderer-fixture.ts';
import { buildStaticRendererIorClearcoatGlb } from './terra-static-glb-renderer-ior-clearcoat-fixture.ts';
import { KHR_MATERIALS_IOR } from '../src/terra/gltf/materials/gltf-ior-materials.ts';
import { KHR_MATERIALS_SPECULAR } from '../src/terra/gltf/materials/gltf-specular-materials.ts';

type MockBuffer = GPUBuffer & { label: string; size: number; data: Uint8Array; destroyCount: number };
type MockGroup = GPUBindGroup & { label: string; entries: GPUBindGroupEntry[] };
type MockPipeline = GPURenderPipeline & { descriptor: GPURenderPipelineDescriptor };

function rebuildGlb(document: Record<string, unknown>, bin: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = (json.length + 3) & ~3;
  const binLength = (bin.length + 3) & ~3;
  const result = new Uint8Array(12 + 8 + jsonLength + 8 + binLength);
  const header = new DataView(result.buffer);
  header.setUint32(0, 0x46546c67, true);
  header.setUint32(4, 2, true);
  header.setUint32(8, result.length, true);
  header.setUint32(12, jsonLength, true);
  header.setUint32(16, 0x4e4f534a, true);
  result.fill(0x20, 20, 20 + jsonLength);
  result.set(json, 20);
  const binHeader = 20 + jsonLength;
  header.setUint32(binHeader, binLength, true);
  header.setUint32(binHeader + 4, 0x004e4942, true);
  result.set(bin, binHeader + 8);
  return result;
}

/** One textured baseline material and one factor-only IOR/clearcoat material share indexed source geometry. */
function buildMixedMaterialGlb(): Uint8Array {
  const source = parseGLB(buildStaticRendererGlb({ texture: true }));
  assert.ok(source.bin);
  const document = structuredClone(source.json) as Record<string, unknown>;
  const oldMesh = (document.meshes as Array<{ primitives: Array<Record<string, unknown>> }>)[0]!;
  const primitive = oldMesh.primitives[0]!;
  document.materials = [
    ...(document.materials as Array<Record<string, unknown>>),
    {
      pbrMetallicRoughness: { baseColorFactor: [0.25, 0.6, 0.8, 1], metallicFactor: 0.2, roughnessFactor: 0.45 },
      alphaMode: 'OPAQUE',
      extensions: {
        KHR_materials_ior: { ior: 1.5 },
        KHR_materials_clearcoat: { clearcoatFactor: 0.7, clearcoatRoughnessFactor: 0.2 },
      },
    },
  ];
  document.meshes = [
    { primitives: [{ ...primitive, material: 0 }] },
    { primitives: [{ ...primitive, material: 1 }] },
  ];
  document.nodes = [{ mesh: 0, translation: [-0.4, 0, 0] }, { mesh: 1, translation: [0.4, 0, 0] }];
  document.scenes = [{ nodes: [0, 1] }];
  document.scene = 0;
  document.extensionsUsed = ['KHR_materials_ior', 'KHR_materials_clearcoat'];
  document.extensionsRequired = ['KHR_materials_ior', 'KHR_materials_clearcoat'];
  return rebuildGlb(document, source.bin);
}

function buildIorSpecularGlb(): Uint8Array {
  const source = parseGLB(buildStaticRendererGlb());
  assert.ok(source.bin);
  const document = structuredClone(source.json) as Record<string, unknown>;
  const materials = document.materials as Array<Record<string, unknown>>;
  materials[0]!.extensions = {
    [KHR_MATERIALS_IOR]: { ior: 1.35 },
    [KHR_MATERIALS_SPECULAR]: { specularFactor: 0.65, specularColorFactor: [0.8, 0.7, 0.55] },
  };
  document.extensionsUsed = [KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR];
  document.extensionsRequired = [KHR_MATERIALS_IOR, KHR_MATERIALS_SPECULAR];
  return rebuildGlb(document, source.bin);
}

function buildIorSpecularClearcoatGlb(): Uint8Array {
  const source = parseGLB(buildStaticRendererIorClearcoatGlb());
  assert.ok(source.bin);
  const document = structuredClone(source.json) as Record<string, unknown>;
  const materials = document.materials as Array<Record<string, unknown>>;
  const material = materials[0]!;
  const extensions = material.extensions as Record<string, unknown>;
  extensions[KHR_MATERIALS_SPECULAR] = {
    specularFactor: 0.65,
    specularColorFactor: [0.8, 0.7, 0.55],
  };
  const used = new Set(document.extensionsUsed as string[]);
  const required = new Set(document.extensionsRequired as string[]);
  used.add(KHR_MATERIALS_SPECULAR);
  required.add(KHR_MATERIALS_SPECULAR);
  document.extensionsUsed = [...used];
  document.extensionsRequired = [...required];
  return rebuildGlb(document, source.bin);
}

function makeMockGpu() {
  Object.defineProperties(globalThis, {
    GPUBufferUsage: { configurable: true, value: { MAP_READ: 1, COPY_SRC: 2, COPY_DST: 4, INDEX: 8, VERTEX: 16, UNIFORM: 32, STORAGE: 64 } },
    GPUTextureUsage: { configurable: true, value: { COPY_DST: 2, TEXTURE_BINDING: 4, RENDER_ATTACHMENT: 16 } },
    GPUShaderStage: { configurable: true, value: { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 } },
  });
  Object.defineProperty(globalThis, 'createImageBitmap', {
    configurable: true,
    value: async () => ({ width: 2, height: 2, close() {} }) as ImageBitmap,
  });
  const buffers: MockBuffer[] = [];
  const draws: Array<{ material?: MockGroup; pipeline?: MockPipeline }> = [];
  const compilationScopeDepths: Array<{ label: string; depth: number }> = [];
  let scopeDepth = 0;
  let resolveLost!: () => void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => {
    resolveLost = () => resolve({ message: 'mock device loss' } as GPUDeviceLostInfo);
  });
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
    async onSubmittedWorkDone() {},
  };
  const device = {
    limits: {
      maxBufferSize: 1 << 24, maxStorageBufferBindingSize: 1 << 23, maxUniformBufferBindingSize: 1 << 16,
      maxVertexBuffers: 8, maxVertexAttributes: 16, maxVertexBufferArrayStride: 2048, maxColorAttachments: 8,
      maxBindGroups: 4, maxStorageBuffersPerShaderStage: 8, maxComputeWorkgroupsPerDimension: 65535,
      maxTextureDimension2D: 4096,
    },
    lost, queue,
    pushErrorScope() { scopeDepth += 1; },
    async popErrorScope() { scopeDepth = Math.max(0, scopeDepth - 1); return null; },
    createBuffer(descriptor: GPUBufferDescriptor) {
      const buffer: MockBuffer = {
        label: descriptor.label ?? 'buffer', size: descriptor.size, data: new Uint8Array(descriptor.size),
        destroyCount: 0, destroy() { this.destroyCount += 1; },
      } as unknown as MockBuffer;
      buffers.push(buffer);
      return buffer;
    },
    createTexture(descriptor: GPUTextureDescriptor) {
      return {
        width: Array.isArray(descriptor.size) ? descriptor.size[0] : descriptor.size.width,
        height: Array.isArray(descriptor.size) ? descriptor.size[1] : descriptor.size.height,
        createView() { return {}; }, destroy() {},
      };
    },
    createSampler() { return {}; },
    createShaderModule(descriptor: GPUShaderModuleDescriptor) {
      const label = descriptor.label ?? 'shader';
      return {
        async getCompilationInfo() {
          compilationScopeDepths.push({ label, depth: scopeDepth });
          return { messages: [] };
        },
      };
    },
    createBindGroupLayout() { return {}; },
    createPipelineLayout() { return {}; },
    createBindGroup(descriptor: GPUBindGroupDescriptor) {
      return { label: descriptor.label ?? 'group', entries: descriptor.entries } as MockGroup;
    },
    createRenderPipeline(descriptor: GPURenderPipelineDescriptor) { return { descriptor } as MockPipeline; },
    createComputePipeline() { return { getBindGroupLayout() { return {}; } }; },
    createCommandEncoder() {
      const state: { material?: MockGroup; pipeline?: MockPipeline } = {};
      return {
        beginComputePass() { return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }; },
        beginRenderPass() {
          return {
            setPipeline(pipeline: MockPipeline) { state.pipeline = pipeline; },
            setBindGroup(index: number, group: MockGroup) { if (index === 1) state.material = group; },
            setVertexBuffer() {}, setIndexBuffer() {},
            drawIndexed() { draws.push({ ...state }); },
            end() {},
          };
        },
        finish() { return {}; },
      };
    },
  } as unknown as GPUDevice;
  const contextState: { configured: number } = { configured: 0 };
  const context = {
    configure() { contextState.configured += 1; },
    unconfigure() {},
    getCurrentTexture() { return { createView() { return {}; } }; },
  } as unknown as GPUCanvasContext;
  const canvas = { clientWidth: 64, clientHeight: 64, width: 64, height: 64, getContext() { return context; } } as unknown as HTMLCanvasElement;
  return { device, context, canvas, buffers, draws, contextState, compilationScopeDepths, resolveLost };
}

function materialBufferSize(group: MockGroup | undefined): number {
  assert.ok(group);
  const entry = group.entries.find((item) => item.binding === 0);
  assert.ok(entry);
  return (entry.resource as GPUBufferBinding).size ?? ((entry.resource as GPUBufferBinding).buffer as GPUBuffer).size;
}

const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };

test('configured direct lights preserve extension route and GPU LOD still falls back', async (t) => {
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm',
    iorClearcoat: 'factor-only-direct', directLighting: 'bounded', gpuLod: true,
  });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(buildStaticRendererIorClearcoatGlb());
  renderer.render(frame, { directLights: [] });
  assert.ok(mock.draws.every(draw => draw.pipeline?.descriptor.label?.includes('bounded ior-clearcoat')));
  assert.ok(mock.draws.every(draw => materialBufferSize(draw.material) === 192));
  mock.draws.length = 0;
  renderer.render(frame);
  assert.ok(mock.draws.length > 0);
  assert.ok(mock.draws.every(draw => draw.pipeline?.descriptor.label?.includes('IOR + clearcoat')));
  const f = 1 / Math.tan(0.5);
  const projection = new Float32Array([f, 0, 0, 0, 0, f, 0, 0, 0, 0, -1.001001, -1, 0, 0, -0.1001001, 0]);
  const result = await renderer.renderWithGpuLod({
    viewFromWorld: identity, projectionFromView: projection, cameraPosition: [0, 0, 5],
    timestampSeconds: 1, verticalFovRadians: 1, nearPlane: 0.1, pixelTolerance: 2,
  });
  assert.equal(result.mode, 'direct-fallback');
  assert.match(result.reason!, /extension material/);
  assert.ok(mock.draws.every(draw => draw.pipeline?.descriptor.label?.includes('IOR + clearcoat')));
});

test('mixed baseline-textured and factor-only IOR/clearcoat materials keep 160B and 192B routes separate', async (t) => {
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm', iorClearcoat: 'factor-only-direct',
  });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(buildMixedMaterialGlb());
  renderer.render(frame);
  assert.equal(mock.draws.length, 2);
  const sizes = mock.draws.map((draw) => materialBufferSize(draw.material)).sort((a, b) => a - b);
  assert.deepEqual(sizes, [160, 192]);
  assert.equal(mock.draws.filter((draw) => draw.pipeline?.descriptor.label?.includes('IOR + clearcoat')).length, 1);
  assert.equal(mock.draws.filter((draw) => !draw.pipeline?.descriptor.label?.includes('IOR + clearcoat')).length, 1);
});

test('unsupported alpha/texture candidate replacement is atomic; GI combination rejects before canvas setup', async (t) => {
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm', iorClearcoat: 'factor-only-direct',
  });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  const good = buildMixedMaterialGlb();
  await renderer.setScene(good);
  renderer.render(frame);
  const beforeBuffers = mock.buffers.length;
  const oldSizes = mock.draws.map((draw) => materialBufferSize(draw.material));
  await assert.rejects(renderer.setScene(buildStaticRendererIorClearcoatGlb({ alphaMode: 'MASK' })), /OPAQUE|alpha/i);
  await assert.rejects(renderer.setScene(buildStaticRendererIorClearcoatGlb({ texture: true })), /textures|factor-only/i);
  assert.equal(mock.buffers.length, beforeBuffers, 'rejected candidates must fail before candidate buffer allocation');
  mock.draws.length = 0;
  renderer.render(frame);
  assert.equal(mock.draws.length, 2);
  assert.deepEqual(mock.draws.map((draw) => materialBufferSize(draw.material)), oldSizes);

  let contextRequests = 0;
  const noContextCanvas = { getContext() { contextRequests += 1; return null; } } as unknown as HTMLCanvasElement;
  await assert.rejects(
    createTerraStaticGlbRenderer(noContextCanvas, { iorClearcoat: 'factor-only-direct', patchGi: { radius: 1 } }),
    /cannot be combined with patch GI/i,
  );
  assert.equal(contextRequests, 0, 'incompatible capabilities reject before touching a user canvas');
});

test('scene loss prevents draws and disposes combined-layout buffers cleanly', async () => {
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm', iorClearcoat: 'factor-only-direct',
  });
  await renderer.setScene(buildMixedMaterialGlb());
  mock.resolveLost();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(renderer.status, 'lost');
  assert.throws(() => renderer.render(frame), /lost/i);
  await assert.rejects(renderer.setScene(undefined), /lost/i);
  await renderer.dispose();
  assert.equal(renderer.status, 'disposed');
  assert.ok(mock.buffers.some((buffer) => buffer.size === 192 && buffer.destroyCount > 0));
});

test('triple factor-only extensions use the explicit 208-byte pipeline and fail closed without opt-in', async (t) => {
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm',
    iorSpecularClearcoat: 'factor-only-direct',
  });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });

  const glb = buildIorSpecularClearcoatGlb();
  await renderer.setScene(glb);
  renderer.render(frame);
  assert.equal(mock.draws.length, 2);
  assert.deepEqual(mock.draws.map((draw) => materialBufferSize(draw.material)), [208, 208]);
  assert.ok(mock.draws.every((draw) => draw.pipeline?.descriptor.label?.includes('IOR + specular + clearcoat')));
  const combinedShaderCompile = mock.compilationScopeDepths.find((entry) =>
    entry.label.includes('IOR + specular + clearcoat PBR shader'));
  assert.deepEqual(combinedShaderCompile, {
    label: 'Terra static IOR + specular + clearcoat PBR shader (208-byte material)',
    depth: 0,
  }, 'the renderer must pop its GPU error scopes before awaiting shader compilation');

  const noOptIn = makeMockGpu();
  const baseline = await createTerraStaticGlbRenderer(noOptIn.canvas, {
    device: noOptIn.device, context: noOptIn.context, format: 'rgba8unorm',
  });
  t.after(async () => { noOptIn.resolveLost(); await baseline.dispose(); });
  await assert.rejects(baseline.setScene(glb), /unsupported required|unsupported material extension/i);
  assert.equal(noOptIn.buffers.some((buffer) => buffer.size === 208), false);
});

test('mixed positive and mirrored nodes choose matching frontFace in every opted-in material pipeline', async (t) => {
  const cases = [
    { glb: buildStaticRendererGlb(), options: {}, bytes: 160 },
    { glb: buildIorSpecularGlb(), options: { iorSpecular: 'factor-only-direct' as const }, bytes: 176 },
    { glb: buildStaticRendererIorClearcoatGlb(), options: { iorClearcoat: 'factor-only-direct' as const }, bytes: 192 },
    { glb: buildIorSpecularClearcoatGlb(), options: { iorSpecularClearcoat: 'factor-only-direct' as const }, bytes: 208 },
  ] as const;

  for (const entry of cases) {
    const mock = makeMockGpu();
    const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
      device: mock.device, context: mock.context, format: 'rgba8unorm', ...entry.options,
    });
    t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
    await renderer.setScene(entry.glb);
    renderer.render(frame);

    assert.equal(mock.draws.length, 2);
    assert.deepEqual(
      mock.draws.map((draw) => draw.pipeline?.descriptor.primitive?.frontFace),
      ['ccw', 'cw'],
      'the second node has negative determinant and must use the mirrored variant',
    );
    assert.deepEqual(mock.draws.map((draw) => materialBufferSize(draw.material)), [entry.bytes, entry.bytes]);
  }
});
