import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { importViewerGlb } from '../src/terra/viewer/viewer-glb-import.ts';
import { prepareInstanceTransforms } from '../src/terra/viewer/viewer-scene-geometry.ts';
import { createViewerSceneGpuStage } from '../src/terra/viewer/viewer-scene-gpu-stage.ts';
import { createViewerSkinningGlbFixture } from './support/terra/fixtures/viewer-skinning-glb-fixture.ts';

const options = { gpuMorphEnabled: false, gpuSkinningEnabled: false, textureTransformEnabled: false,
  pbrUv1Enabled: false, normalOcclusionUvEnabled: false, maxStorageBufferBindingSize: 1 << 20 };
async function fixture() {
  const bytes = await readFile(new URL('./fixtures/public/terra-test.glb', import.meta.url));
  const input = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
  const imported = await importViewerGlb(input, options);
  const transforms = prepareInstanceTransforms(imported.parsed).transforms;
  return { primitive: imported.parsed.primitives[0]!, transform: transforms[0]! };
}
function mockDevice(settings: { failMapAt?: number; onUnmap?: (index: number) => void; failBind?: boolean } = {}) {
  let count = 0;
  const destroyed: number[] = [], labels: string[] = [];
  const uploads = new Map<string, Uint8Array>();
  const device: any = {
    limits: { maxStorageBufferBindingSize: 1 << 20 },
    createBuffer(descriptor: any) {
      const index = ++count;
      labels.push(descriptor.label);
      const mapped = new ArrayBuffer(descriptor.size);
      return {
        getMappedRange() { if (settings.failMapAt === index) throw new Error('mapping failed'); return mapped; },
        unmap() { uploads.set(descriptor.label, new Uint8Array(mapped).slice()); settings.onUnmap?.(index); },
        destroy() { destroyed.push(index); },
      };
    },
    createBindGroup() { if (settings.failBind) throw new Error('bind failed'); return {}; },
  };
  return { device, destroyed, labels, uploads };
}
const withUsage = async (fn: () => Promise<void>) => {
  const previous = globalThis.GPUBufferUsage;
  (globalThis as any).GPUBufferUsage = { VERTEX: 32, INDEX: 16, UNIFORM: 64, COPY_DST: 8 };
  try { await fn(); } finally { (globalThis as any).GPUBufferUsage = previous; }
};

test('scene GPU stage creates mesh and model resources and transfers ownership without destroying them', async () => withUsage(async () => {
  const { primitive, transform } = await fixture();
  const mock = mockDevice();
  const stage = createViewerSceneGpuStage({ device: mock.device, modelLayout: {} as GPUBindGroupLayout, isCurrentRequest: () => true });
  const geometry = stage.prepareGeometry([primitive], new Map()).get(primitive)!;
  const instance = stage.prepareInstance(transform);
  assert.equal(geometry.indexCount, primitive.indices.length);
  assert.equal(instance.node, transform.node);
  assert.equal(instance.visible, !transform.singular);
  assert.deepEqual(mock.labels, [
    `GLB mesh ${primitive.meshIndex} vertex data`, `GLB mesh ${primitive.meshIndex} indices`,
    `GLB node ${transform.nodeIndex} model uniforms`,
  ]);
  stage.transferOwnership();
  stage.rollback();
  assert.equal(stage.state, 'committed');
  assert.deepEqual(mock.destroyed, []);
}));

test('stage preserves PBR UV1 geometry and its sidecar over normal-occlusion fallback', async () => withUsage(async () => {
  const { primitive } = await fixture();
  const mock = mockDevice();
  const stage = createViewerSceneGpuStage({ device: mock.device, modelLayout: {} as GPUBindGroupLayout, isCurrentRequest: () => true });
  const vertices = new Float32Array([1, 2, 3, 4]), indices = new Uint32Array([0, 1, 2]);
  const pbrUv = new Float32Array([0.2, 0.4]), otherUv = new Float32Array([0.7, 0.9]);
  const pbr = new Map([[primitive, { geometry: { vertices, indices }, texcoord1: pbrUv } as any]]);
  const normal = new Map([[primitive, { texcoord1: otherUv } as any]]);
  const geometry = stage.prepareGeometry([primitive], new Map(), pbr, normal).get(primitive)!;
  assert.equal(geometry.indexCount, 3);
  assert.ok(geometry.uv1VertexBuffer);
  assert.deepEqual([...mock.uploads.get(`GLB mesh ${primitive.meshIndex} vertex data`)!], [...new Uint8Array(vertices.buffer)]);
  assert.deepEqual([...mock.uploads.get(`GLB mesh ${primitive.meshIndex} TEXCOORD_1`)!], [...new Uint8Array(pbrUv.buffer)]);
  stage.rollback();
  assert.deepEqual(mock.destroyed, [1, 2, 3]);
}));

test('stage creates the skin pose for a real imported skinned node', async () => withUsage(async () => {
  const bytes = createViewerSkinningGlbFixture();
  const input = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
  const imported = await importViewerGlb(input, { ...options, gpuSkinningEnabled: true });
  const transform = prepareInstanceTransforms(imported.parsed).transforms[0]!;
  const skinned = imported.skinnedScene!.meshInstances.find(item => item.nodeIndex === transform.nodeIndex)!;
  const mock = mockDevice();
  const stage = createViewerSceneGpuStage({ device: mock.device, modelLayout: {} as GPUBindGroupLayout, isCurrentRequest: () => true });
  const instance = stage.prepareInstance(transform, skinned);
  assert.ok(instance.skinPose);
  assert.equal(instance.node, skinned.node);
  stage.rollback();
  assert.deepEqual(mock.destroyed, [1]);
}));

test('failed mapped upload destroys partial buffer and rolls back all previously staged buffers once', async () => withUsage(async () => {
  const { primitive } = await fixture();
  const mock = mockDevice({ failMapAt: 2 });
  const stage = createViewerSceneGpuStage({ device: mock.device, modelLayout: {} as GPUBindGroupLayout, isCurrentRequest: () => true });
  assert.throws(() => stage.prepareGeometry([primitive], new Map()), /mapping failed/);
  stage.rollback();
  stage.rollback();
  assert.deepEqual(mock.destroyed, [2, 1]);
  assert.equal(stage.state, 'rolled-back');
}));

test('request cancellation during upload stops staging and leaves allocated geometry for rollback', async () => withUsage(async () => {
  const { primitive } = await fixture();
  let current = true;
  const mock = mockDevice({ onUnmap() { current = false; } });
  const stage = createViewerSceneGpuStage({ device: mock.device, modelLayout: {} as GPUBindGroupLayout, isCurrentRequest: () => current });
  assert.throws(() => stage.prepareGeometry([primitive], new Map()), /cancelled by a newer request/);
  assert.equal(mock.labels.length, 1);
  stage.rollback();
  assert.deepEqual(mock.destroyed, [1]);
}));

test('model bind-group failure leaves the model buffer owned by the stage for rollback', async () => withUsage(async () => {
  const { transform } = await fixture();
  const mock = mockDevice({ failBind: true });
  const stage = createViewerSceneGpuStage({ device: mock.device, modelLayout: {} as GPUBindGroupLayout, isCurrentRequest: () => true });
  assert.throws(() => stage.prepareInstance(transform), /bind failed/);
  stage.rollback();
  assert.deepEqual(mock.destroyed, [1]);
}));
