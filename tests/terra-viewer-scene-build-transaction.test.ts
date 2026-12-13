import assert from 'node:assert/strict';
import test from 'node:test';
import { readFile } from 'node:fs/promises';
import { createViewerSceneBuildTransaction, prepareViewerSceneBuild } from '../src/terra/viewer/viewer-scene-build-transaction.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(done => { resolve = done; });
  return { promise, resolve };
}
function fixture() {
  const events: string[] = [];
  const primitive = { meshIndex: 0 };
  const geometry = { indexCount: 3 };
  const instance = { visible: true };
  const texture = { destroy() { events.push('texture-destroy'); } };
  const materialGate = deferred<any>();
  let delayed = false, current = true, rejectPop = false;
  const device = { pushErrorScope(value: string) { events.push('push-' + value); },
    async popErrorScope() { events.push('pop'); if (rejectPop) { rejectPop = false; throw new Error('pop failed'); } return null; } } as unknown as GPUDevice;
  const imported: any = { parsed: { materials: [] }, textureDescriptors: [], emissiveStrengthDescriptors: { defaultMaterial: { emissiveStrength: 1 } },
    emissiveStrengthF32: 1, skinnedPrimitiveByStatic: new Map(), skinnedPntPreparedByStatic: new Map(), sceneHasMorphTargets: false };
  const sceneLoad: any = { usedPrimitives: new Set([primitive]), prepared: { transforms: [{ nodeIndex: 0, meshIndex: 0 }] },
    primitivesByMesh: new Map([[0, [primitive]]]), baseColorUvTransforms: new Map(), pbrTextureUvTransforms: new Map() };
  const factories: any = {
    createGpu: () => ({ trackBuffer() {}, prepareGeometry: () => new Map([[primitive, geometry]]),
      prepareInstance: () => instance, transferOwnership() { events.push('gpu-transfer'); }, rollback() { events.push('gpu-rollback'); } }),
    createTextures: () => ({ textures: new Set([texture]), maskTextures: new Map(), getTexture() {},
      initializeFallbacks: () => ({ white: texture, normal: texture }) }),
    createMaterials: () => ({ async getMaterial() { return delayed ? await materialGate.promise : {}; },
      transferOwnership() { events.push('material-transfer'); }, rollback() { events.push('material-rollback'); } }),
    createDraws: () => ({ async prepareDraw(value: any) { return value; },
      transferOwnership() { events.push('draw-transfer'); return { value: 1 }; }, rollback() { events.push('draw-rollback'); } }),
    createClusters: () => ({ async prepare() {}, clusterFailureReason: '', compactFailureReason: '',
      transferOwnership() { events.push('cluster-transfer'); return { value: 2 }; }, rollback() { events.push('cluster-rollback'); } }),
  };
  const options: any = {
    device, modelLayout: {}, materialLayout: {}, fileBytes: new ArrayBuffer(0), imported, sceneLoad,
    deformation: { morphPlanEntries: new Map(), morphWeightChannels: new Map() },
    generatedTangentsByPrimitive: new Map(), getResolvedTextures: () => undefined, getFrustumPlanes: () => [],
    isCurrentRequest: () => current, acquireDeviceBuildQueue: async () => () => events.push('unlock'),
    ensureUnlitPipelines: async () => {},
  };
  const tx = createViewerSceneBuildTransaction(options, factories);
  return { tx, events, materialGate, delay() { delayed = true; }, invalidate() { current = false; }, rejectNextPop() { rejectPop = true; } };
}

test('prepared scene build rolls back a stale async candidate and disposes both decoded image owners', async () => {
  const gate = deferred<void>();
  const events: string[] = [];
  let current = true;
  const options: any = {
    request: { state: 'ready', fileBytes: new ArrayBuffer(0), gpu: { device: {}, modelLayout: {}, materialLayout: {} },
      imported: { textureScene: { textureImages: { textures: [] }, dispose() { events.push('texture'); } },
        skinnedTextureImages: { dispose() { events.push('skin'); } }, textureDescriptors: [] },
      sceneLoad: { usedPrimitives: new Set() } },
    pntPipelinesReady: false, allowGeneratedTangents: false, isCurrentRequest: () => current,
    getFrustumPlanes: () => [], acquireDeviceBuildQueue: async () => () => {}, ensureUnlitPipelines: async () => {},
    onDeformation: () => events.push('plan'),
  };
  const factories: any = { deformation: () => ({}), tangents: () => ({ tangents: new Map(), generatedCount: 0 }),
    transaction: () => ({ prepare: () => gate.promise, rollback() { events.push('rollback'); } }) };
  const pending = prepareViewerSceneBuild(options, factories);
  current = false;
  gate.resolve();
  assert.equal((await pending).state, 'stale');
  assert.deepEqual(events, ['plan', 'rollback', 'texture', 'skin']);
});

test('staged build transfers all owners once after scoped work and preserves texture ownership', async () => {
  const env = fixture();
  await env.tx.prepare();
  assert.equal(env.tx.state, 'ready');
  assert.equal(env.tx.drawItems.length, 1);
  assert.deepEqual(env.events.slice(0, 5), ['push-out-of-memory', 'push-validation', 'pop', 'pop', 'unlock']);
  assert.deepEqual(env.tx.transferDrawOwnership(), { value: 1 });
  assert.deepEqual(env.tx.transferClusterOwnership(), { value: 2 });
  env.tx.rollback();
  assert.equal(env.tx.state, 'transferred');
  assert.ok(!env.events.includes('texture-destroy'));
});

test('failure between draw and cluster transfer rolls back only untransferred cluster', async () => {
  const env = fixture();
  await env.tx.prepare();
  env.tx.transferDrawOwnership();
  env.tx.rollback();
  assert.equal(env.tx.state, 'rolled-back');
  assert.equal(env.events.filter(event => event === 'cluster-rollback').length, 1);
  assert.ok(!env.events.includes('draw-rollback'));
  assert.ok(!env.events.includes('gpu-rollback'));
  assert.ok(!env.events.includes('material-rollback'));
  assert.ok(!env.events.includes('texture-destroy'));
});

test('viewer adopts fallback textures immediately after draw transfer before activation can fail', async () => {
  const source = await readFile(new URL('./support/terra/viewer/glb-viewer.ts', import.meta.url), 'utf8');
  const commitSource = await readFile(new URL('../src/terra/viewer/viewer-scene-build-transaction.ts', import.meta.url), 'utf8');
  assert.match(source, /commitViewerSceneBuild\(\{/);
  assert.match(commitSource, /const resources = transaction\.transferDrawOwnership\(\);\s*drawOwner\.install\(drawItems, textures, instances\);/);
  const env = fixture();
  await env.tx.prepare();
  env.tx.transferDrawOwnership();
  const activeTextures = [...env.tx.textures];
  try {
    throw new Error('activation failed before cluster transfer');
  } catch {
    env.tx.rollback();
    for (const texture of activeTextures) texture.destroy();
  }
  assert.equal(env.events.filter(event => event === 'texture-destroy').length, 1);
  assert.equal(env.events.filter(event => event === 'cluster-rollback').length, 1);
});

test('rejected scope pop closes remaining scope without popping the same scope twice', async () => {
  const env = fixture();
  env.rejectNextPop();
  await assert.rejects(env.tx.prepare(), /pop failed/);
  assert.equal(env.tx.state, 'rolled-back');
  assert.equal(env.events.filter(event => event === 'pop').length, 2);
  assert.equal(env.events.filter(event => event === 'unlock').length, 1);
});

test('late cancelled material preparation rolls back each owner and closes scopes once', async () => {
  const env = fixture();
  env.delay();
  const pending = env.tx.prepare();
  await new Promise<void>(resolve => setImmediate(resolve));
  env.invalidate();
  env.tx.rollback();
  env.materialGate.resolve({});
  await assert.rejects(pending, /cancelled/);
  assert.equal(env.tx.state, 'rolled-back');
  assert.equal(env.events.filter(event => event === 'texture-destroy').length, 1);
  assert.equal(env.events.filter(event => event === 'gpu-rollback').length, 1);
  assert.equal(env.events.filter(event => event === 'material-rollback').length, 1);
  assert.equal(env.events.filter(event => event === 'draw-rollback').length, 1);
  assert.equal(env.events.filter(event => event === 'pop').length, 2);
  assert.equal(env.events.filter(event => event === 'unlock').length, 1);
});
