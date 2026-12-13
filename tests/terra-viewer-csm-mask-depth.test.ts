import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { importGltfScene } from '../src/terra/gltf/gltf-scene.ts';
import { prepareViewerCsmMaskCasters } from '../src/terra/viewer/lighting/viewer-csm-mask-casters.ts';
import {
  createViewerCsmMaskDepthEncoder,
  prepareViewerCsmMaskDepthPlan,
  ViewerCsmMaskDepthError,
  type ViewerCsmMaskDepthLimits,
} from '../src/terra/viewer/lighting/viewer-csm-mask-depth.ts';
import type { StaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';

const limits: ViewerCsmMaskDepthLimits = {
  minUniformBufferOffsetAlignment: 256,
  maxUniformBufferBindingSize: 64 * 1024,
  maxBufferSize: 256 * 1024 * 1024,
  maxBindGroups: 4,
  maxVertexBuffers: 8,
  maxVertexAttributes: 16,
  maxVertexBufferArrayStride: 2048,
  maxDynamicUniformBuffersPerPipelineLayout: 8,
  maxUniformBuffersPerShaderStage: 12,
  maxSampledTexturesPerShaderStage: 16,
  maxSamplersPerShaderStage: 16,
  maxBindingsPerBindGroup: 1000,
};

async function loadMaskScene(): Promise<{ scene: StaticSceneGLB; document: Record<string, unknown> }> {
  const bytes = new Uint8Array(await readFile(new URL('./fixtures/public/terra-test-alpha-mask.glb', import.meta.url)));
  const parsed = parseGLB(bytes);
  const mesh = parseStaticGLB(bytes, { sceneHandling: 'external', textureHandling: 'external' });
  return {
    scene: { scene: importGltfScene(parsed.json), primitives: mesh.primitives, materials: mesh.materials },
    document: parsed.json,
  };
}

test('depth plan snapshots real MASK adapter output and aligns each draw uniform', async () => {
  const { scene, document } = await loadMaskScene();
  const prepared = prepareViewerCsmMaskCasters(scene, document);
  const plan = prepareViewerCsmMaskDepthPlan(prepared, limits);

  assert.equal(plan.vertexCount, prepared.vertexCount);
  assert.equal(plan.byteLength, prepared.byteLength);
  assert.equal(plan.uniformStride, 256);
  assert.equal(plan.uniformByteLength, prepared.draws.length * 256);
  assert.deepEqual(plan.textureIndices, [...new Set(prepared.draws.map((draw) => draw.textureIndex))]);
  assert.equal(plan.draws[0]!.firstVertex, 0);
  assert.equal(plan.draws.reduce((sum, draw) => sum + draw.vertexCount, 0), plan.vertexCount);
  assert.ok(plan.draws.every((draw, index) => index === 0 ||
    draw.firstVertex === plan.draws[index - 1]!.firstVertex + plan.draws[index - 1]!.vertexCount));

  const firstValue = plan.vertices[0]!;
  prepared.vertices[0] = firstValue + 100;
  assert.equal(plan.vertices[0], firstValue);
  assert.ok(plan.drawUniforms.every(Number.isFinite));
});

test('depth plan rejects gaps, overlap, out-of-bounds ranges, and unsupported limits', async () => {
  const { scene, document } = await loadMaskScene();
  const prepared = prepareViewerCsmMaskCasters(scene, document);
  const first = prepared.draws[0]!;
  assert.ok(prepared.draws.length > 1);

  const gapDraws = prepared.draws.map((draw, index) => index === 1
    ? { ...draw, firstVertex: draw.firstVertex + 3 }
    : draw);
  assert.throws(
    () => prepareViewerCsmMaskDepthPlan({ ...prepared, draws: gapDraws }, limits),
    ViewerCsmMaskDepthError,
  );

  const overlapDraws = prepared.draws.map((draw, index) => index === 1
    ? { ...draw, firstVertex: draw.firstVertex - 3 }
    : draw);
  assert.throws(
    () => prepareViewerCsmMaskDepthPlan({ ...prepared, draws: overlapDraws }, limits),
    /partition|invalid vertex range/,
  );

  const outOfBoundsDraws = prepared.draws.map((draw, index) => index === 0
    ? { ...draw, vertexCount: prepared.vertexCount + 3 }
    : draw);
  assert.throws(
    () => prepareViewerCsmMaskDepthPlan({ ...prepared, draws: outOfBoundsDraws }, limits),
    /invalid vertex range/,
  );

  assert.throws(
    () => prepareViewerCsmMaskDepthPlan(prepared, { ...limits, maxVertexAttributes: 2 }),
    /WebGPU limits/,
  );
  assert.ok(first.vertexCount > 0);
});

test('parallel encoder setup drains per-device error scopes synchronously without interleaving', async () => {
  const previousShaderStage = globalThis.GPUShaderStage;
  const previousBufferUsage = globalThis.GPUBufferUsage;
  Object.assign(globalThis, {
    GPUShaderStage: { VERTEX: 1, FRAGMENT: 2 },
    GPUBufferUsage: { VERTEX: 1, COPY_DST: 2, UNIFORM: 4 },
  });
  const events: string[] = [];
  const stack: string[] = [];
  const fakeDevice = {
    limits,
    pushErrorScope(filter: string) { stack.push(filter); events.push('push:' + filter); },
    popErrorScope() {
      const filter = stack.pop();
      if (!filter) throw new Error('unexpected error-scope underflow');
      events.push('pop:' + filter);
      return Promise.resolve(null);
    },
    createShaderModule() {
      return { getCompilationInfo: () => Promise.resolve({ messages: [] }) };
    },
    createBindGroupLayout: () => ({}),
    createPipelineLayout: () => ({}),
    createRenderPipeline: () => ({}),
    createBuffer: () => ({ destroy() {} }),
    createBindGroup: () => ({}),
    queue: { writeBuffer() {} },
  } as unknown as GPUDevice;
  const prepared = {
    vertices: new Float32Array(18),
    draws: [{
      firstVertex: 0, vertexCount: 3, meshIndex: 0, primitiveIndex: 0, nodeIndex: 0,
      materialIndex: 0, textureIndex: 1, baseColorFactorAlpha: 1, alphaCutoff: 0.5,
      uvTransform: { offset: [0, 0] as const, rotation: 0, scale: [1, 1] as const, texCoord: 0 },
    }],
    vertexCount: 3,
    byteLength: 18 * Float32Array.BYTES_PER_ELEMENT,
  };
  const resolveTexture = () => ({ view: {} as GPUTextureView, sampler: {} as GPUSampler });
  try {
    const [a, b] = await Promise.all([
      createViewerCsmMaskDepthEncoder(fakeDevice, {} as GPUBindGroupLayout, prepared, resolveTexture),
      createViewerCsmMaskDepthEncoder(fakeDevice, {} as GPUBindGroupLayout, prepared, resolveTexture),
    ]);
    assert.deepEqual(events, [
      'push:validation', 'push:out-of-memory', 'pop:out-of-memory', 'pop:validation',
      'push:validation', 'push:out-of-memory', 'pop:out-of-memory', 'pop:validation',
    ]);
    assert.equal(stack.length, 0);
    a.dispose();
    b.dispose();
  } finally {
    if (previousShaderStage === undefined) delete (globalThis as { GPUShaderStage?: unknown }).GPUShaderStage;
    else Object.assign(globalThis, { GPUShaderStage: previousShaderStage });
    if (previousBufferUsage === undefined) delete (globalThis as { GPUBufferUsage?: unknown }).GPUBufferUsage;
    else Object.assign(globalThis, { GPUBufferUsage: previousBufferUsage });
  }
});

test('opt-in MASK depth chooses sided pipelines and rejects missing metadata', async () => {
  const { scene, document } = await loadMaskScene();
  const prepared = prepareViewerCsmMaskCasters(scene, document);
  assert.ok(prepared.draws.length >= 3);
  const options = [
    { doubleSided: false, mirrored: false },
    { doubleSided: false, mirrored: true },
    { doubleSided: true, mirrored: true },
  ];
  const input = { ...prepared, draws: prepared.draws.map((draw, index) => ({ ...draw, ...options[index % 3]! })) };
  const previousShaderStage = globalThis.GPUShaderStage, previousBufferUsage = globalThis.GPUBufferUsage;
  Object.assign(globalThis, { GPUShaderStage: { VERTEX: 1, FRAGMENT: 2 }, GPUBufferUsage: { VERTEX: 1, COPY_DST: 2, UNIFORM: 4 } });
  const selected: GPURenderPipelineDescriptor[] = [];
  const device = {
    limits, pushErrorScope() {}, async popErrorScope() { return null; },
    createShaderModule() { return { async getCompilationInfo() { return { messages: [] }; } }; },
    createBindGroupLayout: () => ({}), createPipelineLayout: () => ({}),
    createRenderPipeline: (descriptor: GPURenderPipelineDescriptor) => descriptor,
    createBuffer: () => ({ destroy() {} }), createBindGroup: () => ({}), queue: { writeBuffer() {} },
  } as unknown as GPUDevice;
  const pass = { setPipeline(pipeline: GPURenderPipelineDescriptor) { selected.push(pipeline); }, setBindGroup() {}, setVertexBuffer() {}, draw() {} } as unknown as GPURenderPassEncoder;
  const resolveTexture = () => ({ view: {} as GPUTextureView, sampler: {} as GPUSampler });
  try {
    const encoder = await createViewerCsmMaskDepthEncoder(device, {} as GPUBindGroupLayout, input, resolveTexture, { respectSidedness: true });
    encoder.encode(pass, {} as GPUBindGroup);
    assert.deepEqual(selected.slice(0, 3).map(p => [p.primitive?.cullMode, p.primitive?.frontFace]), [
      ['back', 'ccw'], ['back', 'cw'], ['none', 'ccw'],
    ]);
    encoder.dispose();
    const missing = { ...input, draws: input.draws.map(draw => ({ ...draw, mirrored: undefined })) };
    await assert.rejects(createViewerCsmMaskDepthEncoder(device, {} as GPUBindGroupLayout, missing, resolveTexture, { respectSidedness: true }), /sidedness/);
  } finally {
    if (previousShaderStage === undefined) delete (globalThis as { GPUShaderStage?: unknown }).GPUShaderStage;
    else Object.assign(globalThis, { GPUShaderStage: previousShaderStage });
    if (previousBufferUsage === undefined) delete (globalThis as { GPUBufferUsage?: unknown }).GPUBufferUsage;
    else Object.assign(globalThis, { GPUBufferUsage: previousBufferUsage });
  }
});

test('empty MASK scene creates a valid zero-work plan', async () => {
  const { scene, document } = await loadMaskScene();
  const opaqueScene: StaticSceneGLB = {
    ...scene,
    materials: scene.materials.map((material) => ({ ...material, alphaMode: 'OPAQUE' as const })),
  };
  const prepared = prepareViewerCsmMaskCasters(opaqueScene, document);
  assert.equal(prepared.vertexCount, 0);
  assert.equal(prepared.draws.length, 0);
  const plan = prepareViewerCsmMaskDepthPlan(prepared, limits);
  assert.equal(plan.vertexCount, 0);
  assert.equal(plan.draws.length, 0);
  assert.equal(plan.uniformByteLength, 0);
});
