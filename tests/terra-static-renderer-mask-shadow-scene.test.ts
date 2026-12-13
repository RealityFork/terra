import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { importGltfScene } from '../src/terra/gltf/gltf-scene.ts';
import { createTerraStaticMaskShadowScene } from '../src/terra/renderer/static/static-renderer-mask-shadow-scene.ts';
import { prepareViewerCsmMaskCasters } from '../src/terra/viewer/lighting/viewer-csm-mask-casters.ts';
import type { StaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';

async function fixture() {
  const bytes = new Uint8Array(await readFile(new URL('./fixtures/public/terra-test-alpha-mask.glb', import.meta.url)));
  const parsed = parseGLB(bytes);
  const mesh = parseStaticGLB(bytes, { sceneHandling: 'external', textureHandling: 'external' });
  const scene: StaticSceneGLB = { scene: importGltfScene(parsed.json), primitives: mesh.primitives, materials: mesh.materials };
  return { scene, document: parsed.json };
}
function makeDevice() {
  Object.assign(globalThis, { GPUShaderStage: { VERTEX: 1, FRAGMENT: 2 },
    GPUBufferUsage: { VERTEX: 1, COPY_DST: 2, UNIFORM: 4 } });
  const buffers: any[] = [], groups: any[] = [];
  let done: Promise<void> = Promise.resolve();
  const device = {
    limits: { minUniformBufferOffsetAlignment: 256, maxUniformBufferBindingSize: 65536,
      maxBufferSize: 1 << 24, maxBindGroups: 4, maxVertexBuffers: 8, maxVertexAttributes: 16,
      maxVertexBufferArrayStride: 2048, maxDynamicUniformBuffersPerPipelineLayout: 8,
      maxUniformBuffersPerShaderStage: 12, maxSampledTexturesPerShaderStage: 16,
      maxSamplersPerShaderStage: 16, maxBindingsPerBindGroup: 1000 },
    pushErrorScope() {}, async popErrorScope() { return null; },
    createShaderModule() { return { async getCompilationInfo() { return { messages: [] }; } }; },
    createBindGroupLayout() { return {}; }, createPipelineLayout() { return {}; }, createRenderPipeline() { return {}; },
    createBindGroup(value: any) { groups.push(value); return value; },
    createBuffer(value: GPUBufferDescriptor) {
      const buffer = { size: value.size, data: new Uint8Array(value.size), destroyed: 0,
        destroy() { this.destroyed += 1; } };
      buffers.push(buffer); return buffer;
    },
    queue: { writeBuffer(buffer: any, offset: number, value: ArrayBuffer | ArrayBufferView, start = 0, size?: number) {
      const source = value instanceof ArrayBuffer ? new Uint8Array(value, start, size) :
        new Uint8Array(value.buffer, value.byteOffset + start, size ?? value.byteLength - start);
      buffer.data.set(source, offset);
    }, onSubmittedWorkDone() { return done; } },
  } as unknown as GPUDevice;
  return { device, buffers, groups, setFence(value: Promise<void>) { done = value; } };
}

test('real MASK GLB builds borrowed-texture alpha depth draws and retires behind fence', async () => {
  const { scene, document } = await fixture();
  const prepared = prepareViewerCsmMaskCasters(scene, document);
  assert.ok(prepared.draws.length > 0);
  const mock = makeDevice();
  const view = {} as GPUTextureView, sampler = {} as GPUSampler;
  const result = await createTerraStaticMaskShadowScene(mock.device, {
    scene, document, opaqueDraws: [], lightMatrixLayout: {} as GPUBindGroupLayout,
    resolveTexture: () => ({ view, sampler }), maxCasterBytes: 16 * 1024 * 1024, isCurrent: () => true,
  });
  assert.equal(result.state, 'ready', result.state === 'fallback' ? result.reason : '');
  if (result.state !== 'ready') return;
  assert.equal(result.opaqueVertexCount, 0);
  assert.ok(result.radius > 0);
  const draws: number[] = [];
  result.encodeMask({ setPipeline() {}, setBindGroup() {}, setVertexBuffer() {},
    draw(count: number) { draws.push(count); } } as unknown as GPURenderPassEncoder, {} as GPUBindGroup);
  assert.deepEqual(draws, prepared.draws.map(draw => draw.vertexCount));
  assert.ok(mock.groups.some(group => group.entries.some((entry: any) => entry.resource === view)));
  let release!: () => void;
  mock.setFence(new Promise<void>(resolve => { release = resolve; }));
  const disposing = result.dispose();
  assert.ok(mock.buffers.every(buffer => buffer.destroyed === 0));
  release();
  await disposing;
  assert.ok(mock.buffers.every(buffer => buffer.destroyed === 1));
});

test('MASK preflight rejects small budget before allocating GPU resources', async () => {
  const { scene, document } = await fixture();
  const mock = makeDevice();
  const result = await createTerraStaticMaskShadowScene(mock.device, {
    scene, document, opaqueDraws: [], lightMatrixLayout: {} as GPUBindGroupLayout,
    resolveTexture: () => ({ view: {} as GPUTextureView, sampler: {} as GPUSampler }),
    maxCasterBytes: 16, isCurrent: () => true,
  });
  assert.equal(result.state, 'fallback');
  assert.equal(mock.buffers.length, 0);
});
