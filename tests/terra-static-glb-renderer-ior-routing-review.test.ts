import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { createTerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { KHR_MATERIALS_CLEARCOAT } from '../src/terra/gltf/materials/gltf-clearcoat-materials.ts';
import { KHR_MATERIALS_IOR } from '../src/terra/gltf/materials/gltf-ior-materials.ts';
import { KHR_MATERIALS_SPECULAR } from '../src/terra/gltf/materials/gltf-specular-materials.ts';
import { buildStaticRendererGlb } from './terra-static-glb-renderer-fixture.ts';

type MockGroup = GPUBindGroup & { entries: GPUBindGroupEntry[] };
type MockPipeline = GPURenderPipeline & { descriptor: GPURenderPipelineDescriptor };
type MockDraw = { material?: MockGroup; pipeline?: MockPipeline };

function packGlb(document: Record<string, any>, bin: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = Math.ceil(json.byteLength / 4) * 4;
  const binLength = Math.ceil(bin.byteLength / 4) * 4;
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

function buildIorVariant(kind: 'ior' | 'clearcoat' | 'specular' | 'both'): Uint8Array {
  const source = parseGLB(buildStaticRendererGlb());
  if (!source.bin) throw new Error('base fixture must contain a BIN chunk');
  const document = structuredClone(source.json) as Record<string, any>;
  const material = document.materials[0] as Record<string, any>;
  const extensions: Record<string, unknown> = { [KHR_MATERIALS_IOR]: { ior: 1.4 } };
  const used = [KHR_MATERIALS_IOR];
  if (kind === 'clearcoat' || kind === 'both') {
    extensions[KHR_MATERIALS_CLEARCOAT] = { clearcoatFactor: 0.35, clearcoatRoughnessFactor: 0.2 };
    used.push(KHR_MATERIALS_CLEARCOAT);
  }
  if (kind === 'specular' || kind === 'both') {
    extensions[KHR_MATERIALS_SPECULAR] = { specularFactor: 0.7, specularColorFactor: [0.8, 0.9, 0.6] };
    used.push(KHR_MATERIALS_SPECULAR);
  }
  material.extensions = extensions;
  document.extensionsUsed = used;
  document.extensionsRequired = [...used];
  return packGlb(document, source.bin);
}

function makeMockGpu() {
  Object.defineProperties(globalThis, {
    GPUBufferUsage: { configurable: true, value: { MAP_READ: 1, COPY_SRC: 2, COPY_DST: 4, INDEX: 8, VERTEX: 16, UNIFORM: 32, STORAGE: 64 } },
    GPUTextureUsage: { configurable: true, value: { COPY_DST: 2, TEXTURE_BINDING: 4, RENDER_ATTACHMENT: 16 } },
    GPUShaderStage: { configurable: true, value: { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 } },
  });
  const draws: MockDraw[] = [];
  const buffers: Array<{ size: number; destroyCount: number; destroy(): void }> = [];
  let resolveLost!: () => void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => {
    resolveLost = () => resolve({ message: 'test loss' } as GPUDeviceLostInfo);
  });
  const queue = {
    writeBuffer() {}, writeTexture() {}, copyExternalImageToTexture() {}, submit() {},
    async onSubmittedWorkDone() {},
  };
  const device = {
    limits: {
      maxBufferSize: 1 << 24, maxStorageBufferBindingSize: 1 << 23, maxUniformBufferBindingSize: 1 << 16,
      maxVertexBuffers: 8, maxVertexAttributes: 16, maxVertexBufferArrayStride: 2048, maxColorAttachments: 8,
      maxBindGroups: 4, maxStorageBuffersPerShaderStage: 8, maxComputeWorkgroupsPerDimension: 65535,
      maxTextureDimension2D: 4096,
    },
    lost, queue, pushErrorScope() {}, async popErrorScope() { return null; },
    createBuffer(descriptor: GPUBufferDescriptor) {
      const buffer = { size: descriptor.size, destroyCount: 0, destroy() { this.destroyCount += 1; } };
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
    createShaderModule() { return { async getCompilationInfo() { return { messages: [] }; } }; },
    createBindGroupLayout() { return {}; },
    createPipelineLayout() { return {}; },
    createBindGroup(descriptor: GPUBindGroupDescriptor) { return { entries: descriptor.entries } as MockGroup; },
    createRenderPipeline(descriptor: GPURenderPipelineDescriptor) { return { descriptor } as MockPipeline; },
    createCommandEncoder() {
      const state: MockDraw = {};
      return {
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
  const context = {
    configure() {}, unconfigure() {},
    getCurrentTexture() { return { createView() { return {}; } }; },
  } as unknown as GPUCanvasContext;
  const canvas = { clientWidth: 32, clientHeight: 32, width: 32, height: 32, getContext() { return context; } } as unknown as HTMLCanvasElement;
  return { device, context, canvas, draws, buffers, resolveLost };
}

const frame = {
  viewProjectionMatrix: new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
  cameraPosition: [0, 0, 5] as const,
};

function assertSingleRoute(draw: MockDraw, expectedSize: number, label: string) {
  const binding = draw.material?.entries.find((entry) => entry.binding === 0)?.resource as GPUBufferBinding | undefined;
  assert.ok(binding, 'material group must bind a material uniform');
  assert.equal(binding.size, expectedSize);
  assert.ok(draw.pipeline?.descriptor.label?.includes(label));
}

test('public renderer routes IOR-only GLBs to the selected material ABI for all opt-in combinations', async (t) => {
  for (const scenario of [
    { kind: 'ior' as const, options: { iorClearcoat: 'factor-only-direct' as const }, size: 192, route: 'IOR + clearcoat' },
    { kind: 'ior' as const, options: { iorSpecular: 'factor-only-direct' as const }, size: 176, route: 'IOR + specular' },
    { kind: 'ior' as const, options: { iorClearcoat: 'factor-only-direct' as const, iorSpecular: 'factor-only-direct' as const }, size: 176, route: 'IOR + specular' },
  ]) {
    const mock = makeMockGpu();
    const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
      device: mock.device, context: mock.context, format: 'rgba8unorm', ...scenario.options,
    });
    t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
    await renderer.setScene(buildIorVariant(scenario.kind));
    assert.equal(renderer.activeDrawCount, 2, scenario.kind);
    renderer.render(frame);
    assert.equal(mock.draws.length, 2, scenario.kind);
    for (const draw of mock.draws) assertSingleRoute(draw, scenario.size, scenario.route);
  }
});

test('public renderer rejects same-material specular plus clearcoat and keeps the committed IOR-only scene', async (t) => {
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm',
    iorClearcoat: 'factor-only-direct', iorSpecular: 'factor-only-direct',
  });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });

  await renderer.setScene(buildIorVariant('ior'));
  await assert.rejects(renderer.setScene(buildIorVariant('both')), /specular.*clearcoat|clearcoat.*specular/i);
  assert.equal(renderer.activeDrawCount, 2);
  renderer.render(frame);
  assert.equal(mock.draws.length, 2);
  for (const draw of mock.draws) assertSingleRoute(draw, 176, 'IOR + specular');
});
