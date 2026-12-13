import test from 'node:test';
import assert from 'node:assert/strict';
import { createViewerAttributeAwareLodFixtureGlb } from './support/terra/fixtures/viewer-attribute-aware-lod-fixture.ts';
import { importViewerGlb } from '../src/terra/viewer/viewer-glb-import.ts';
import { prepareInstanceTransforms } from '../src/terra/viewer/viewer-scene-geometry.ts';
import { prepareGltfClusterScene } from '../src/terra/gltf/gltf-cluster-scene.ts';
import { createViewerClusterStage, releaseViewerClusterState, releaseViewerWorkgroupCompactState } from '../src/terra/viewer/geometry/viewer-cluster-stage.ts';

const importOptions = { gpuMorphEnabled: false, gpuSkinningEnabled: false, textureTransformEnabled: false,
  pbrUv1Enabled: false, normalOcclusionUvEnabled: false, maxStorageBufferBindingSize: 1 << 20 };
async function fixture() {
  const bytes = createViewerAttributeAwareLodFixtureGlb();
  const input = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
  const imported = await importViewerGlb(input, importOptions);
  const transform = prepareInstanceTransforms(imported.parsed).transforms[0]!;
  const primitive = imported.parsed.primitives[0]!;
  const item: any = { primitive, instance: { nodeIndex: transform.nodeIndex, visible: true },
    material: { alphaMode: 'OPAQUE' } };
  const parsed = { ...imported.parsed, scene: { ...imported.parsed.scene, meshInstances: [imported.parsed.scene.meshInstances[0]!] } };
  const state: any = { device: {}, parsed, usedPrimitives: new Set([primitive]),
    drawItems: [item], instanceCount: 1, hasSkin: false, sceneHasMorphTargets: false,
    sceneHasPbrUv1: false, sceneHasNormalOcclusionUv: false, getFrustumPlanes: () => [], isCurrentRequest: () => true };
  return { state, item };
}
function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(done => { resolve = done; });
  return { promise, resolve };
}
function setup(options: any = {}) {
  const destroyed: string[] = [];
  const factories: any = {
    prepareScene: prepareGltfClusterScene,
    makeBuffer(_device: any, _data: any, _usage: any, label: string) {
      return { destroy() { destroyed.push('index:' + label); } };
    },
    async createCull() { return { destroy() { destroyed.push('cull'); } }; },
    async createCompact() { return { destroy() { destroyed.push('compact'); } }; },
    ...options,
  };
  return { factories, destroyed };
}
const withUsage = async (fn: () => Promise<void>) => {
  const previous = globalThis.GPUBufferUsage;
  (globalThis as any).GPUBufferUsage = { INDEX: 16 };
  try { await fn(); } finally { (globalThis as any).GPUBufferUsage = previous; }
};

test('cluster and compact resources preserve the imported instance mapping and transfer ownership', async () => withUsage(async () => {
  const { state, item } = await fixture();
  const mock = setup();
  const stage = createViewerClusterStage(state, mock.factories);
  await stage.prepare();
  const { cluster, compact } = stage.transferOwnership();
  assert.ok(cluster, stage.clusterFailureReason);
  assert.ok(compact, stage.compactFailureReason);
  assert.equal(compact!.drawItem, item);
  assert.ok(cluster!.draws.length > 0);
  assert.ok(cluster!.draws.every(draw => draw.drawItem === item));
  stage.rollback();
  assert.deepEqual(mock.destroyed, []);
  releaseViewerClusterState(cluster);
  releaseViewerWorkgroupCompactState(compact);
  assert.equal(mock.destroyed.filter(value => value === 'cull').length, 1);
  assert.equal(mock.destroyed.filter(value => value === 'compact').length, 1);
  assert.equal(mock.destroyed.filter(value => value.startsWith('index:')).length, cluster!.indexBuffers.length);
}));

test('GPU cluster setup failure releases packed indices and retains independent compact fallback', async () => withUsage(async () => {
  const { state } = await fixture();
  const mock = setup({ async createCull() { throw new Error('cull failure'); } });
  const stage = createViewerClusterStage(state, mock.factories);
  await stage.prepare();
  assert.match(stage.clusterFailureReason, /cull failure/);
  const { cluster, compact } = stage.transferOwnership();
  assert.equal(cluster, undefined);
  assert.ok(compact, 'compact can use successfully prepared CPU clusters');
  assert.ok(mock.destroyed.some(value => value.startsWith('index:')));
  releaseViewerWorkgroupCompactState(compact);
}));

test('compact allocation is gated by deformation, animation, instance count, opacity and normals', async () => withUsage(async () => {
  const cases: Array<{ label: string; mutate(state: any): void; reason: RegExp }> = [
    { label: 'skin', mutate: state => { state.hasSkin = true; }, reason: /skinned/ },
    { label: 'animation', mutate: state => { state.parsed = { ...state.parsed, animations: [{}] }; }, reason: /animation/ },
    { label: 'instances', mutate: state => { state.instanceCount = 2; }, reason: /exactly one mesh instance/ },
    { label: 'draw count', mutate: state => { state.drawItems = []; }, reason: /exactly one used/ },
    { label: 'transparent', mutate: state => { state.drawItems[0].material.alphaMode = 'BLEND'; }, reason: /OPAQUE/ },
    { label: 'normals', mutate: state => { state.drawItems[0].primitive.normals = null; }, reason: /FLOAT VEC3 NORMAL/ },
    { label: 'singular', mutate: state => { state.drawItems[0].instance.visible = false; }, reason: /non-singular visible/ },
  ];
  for (const entry of cases) {
    const { state } = await fixture();
    entry.mutate(state);
    let compactCalls = 0;
    const mock = setup({ async createCompact() { compactCalls += 1; return {}; } });
    const stage = createViewerClusterStage(state, mock.factories);
    await stage.prepare();
    assert.match(stage.compactFailureReason, entry.reason, entry.label);
    assert.equal(compactCalls, 0, entry.label + ' must not allocate compact GPU resources');
    stage.rollback();
  }
}));

test('cancellation during pending cull destroys its late resources and never starts compaction', async () => withUsage(async () => {
  const { state } = await fixture();
  const pending = deferred<any>(), mock = setup({ createCull: () => pending.promise });
  let compactCalls = 0;
  mock.factories.createCompact = async () => { compactCalls += 1; return {}; };
  const stage = createViewerClusterStage(state, mock.factories);
  const preparing = stage.prepare();
  stage.rollback();
  pending.resolve({ destroy() { mock.destroyed.push('late-cull'); } });
  await assert.rejects(preparing, /cancelled or closed/);
  assert.ok(mock.destroyed.includes('late-cull'));
  assert.ok(mock.destroyed.some(value => value.startsWith('index:')));
  assert.equal(compactCalls, 0);
}));

test('cancellation during compaction releases existing cluster and late compaction', async () => withUsage(async () => {
  const { state } = await fixture();
  const pending = deferred<any>(), mock = setup({ createCompact: () => pending.promise });
  const stage = createViewerClusterStage(state, mock.factories);
  const preparing = stage.prepare();
  await Promise.resolve();
  stage.rollback();
  pending.resolve({ destroy() { mock.destroyed.push('late-compact'); } });
  await assert.rejects(preparing, /cancelled or closed/);
  assert.ok(mock.destroyed.includes('cull'));
  assert.ok(mock.destroyed.includes('late-compact'));
  assert.ok(mock.destroyed.some(value => value.startsWith('index:')));
}));
