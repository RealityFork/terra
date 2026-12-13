import assert from 'node:assert/strict';
import test from 'node:test';
import { createTerraStaticGlbRenderer } from '../src/terra/renderer/static/static-glb-renderer.ts';
import { buildStaticRendererMixedIorSpecularGlb } from './terra-static-scene-ior-specular-fixture.ts';

type MockGroup = GPUBindGroup & { entries: GPUBindGroupEntry[] };
type MockPipeline = GPURenderPipeline & { descriptor: GPURenderPipelineDescriptor };
type MockDraw = { material?: MockGroup; pipeline?: MockPipeline };

function makeMockGpu() {
  Object.defineProperties(globalThis, {
    GPUBufferUsage: { configurable: true, value: { MAP_READ: 1, COPY_SRC: 2, COPY_DST: 4, INDEX: 8, VERTEX: 16, UNIFORM: 32, STORAGE: 64 } },
    GPUTextureUsage: { configurable: true, value: { COPY_DST: 2, TEXTURE_BINDING: 4, RENDER_ATTACHMENT: 16 } },
    GPUShaderStage: { configurable: true, value: { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 } },
  });
  const draws: MockDraw[] = [];
  let resolveLost!: () => void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => {
    resolveLost = () => resolve({ message: 'mock device loss' } as GPUDeviceLostInfo);
  });
  const queue = {
    writeBuffer(buffer: { bytes: Uint8Array }, offset: number, value: ArrayBuffer | ArrayBufferView, dataOffset = 0, size?: number) {
      const source = value instanceof ArrayBuffer
        ? new Uint8Array(value, dataOffset, size ?? value.byteLength - dataOffset)
        : new Uint8Array(value.buffer, value.byteOffset + dataOffset, size ?? value.byteLength - dataOffset);
      buffer.bytes.set(source, offset);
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
    lost, queue, pushErrorScope() {}, async popErrorScope() { return null; },
    createBuffer(descriptor: GPUBufferDescriptor) {
      return { size: descriptor.size, bytes: new Uint8Array(descriptor.size), destroy() {} };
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
    createBindGroup(descriptor: GPUBindGroupDescriptor) {
      return { entries: descriptor.entries } as MockGroup;
    },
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
    configure() {},
    unconfigure() {},
    getCurrentTexture() { return { createView() { return {}; } }; },
  } as unknown as GPUCanvasContext;
  const canvas = { clientWidth: 32, clientHeight: 32, width: 32, height: 32, getContext() { return context; } } as unknown as HTMLCanvasElement;
  return { device, context, canvas, draws, resolveLost };
}

const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
const frame = { viewProjectionMatrix: identity, cameraPosition: [0, 0, 5] as const };

function materialBufferSize(group: MockGroup | undefined): number {
  assert.ok(group);
  const entry = group.entries.find((item) => item.binding === 0);
  assert.ok(entry);
  return (entry.resource as GPUBufferBinding).size ?? ((entry.resource as GPUBufferBinding).buffer as GPUBuffer).size;
}

test('public renderer routes mixed baseline and IOR/specular materials through 160B and 176B direct pipelines', async (t) => {
  const mock = makeMockGpu();
  const renderer = await createTerraStaticGlbRenderer(mock.canvas, {
    device: mock.device, context: mock.context, format: 'rgba8unorm', iorSpecular: 'factor-only-direct',
  });
  t.after(async () => { mock.resolveLost(); await renderer.dispose(); });
  await renderer.setScene(buildStaticRendererMixedIorSpecularGlb());
  assert.equal(renderer.activeDrawCount, 2);
  renderer.render(frame);
  assert.equal(mock.draws.length, 2);
  const sizes = mock.draws.map((draw) => materialBufferSize(draw.material)).sort((a, b) => a - b);
  assert.deepEqual(sizes, [160, 176]);
  assert.equal(mock.draws.filter((draw) => draw.pipeline?.descriptor.label?.includes('IOR + specular')).length, 1);
  assert.equal(mock.draws.filter((draw) => !draw.pipeline?.descriptor.label?.includes('IOR + specular')).length, 1);
});
