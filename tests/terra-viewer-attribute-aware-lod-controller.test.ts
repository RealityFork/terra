import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { repackAttributeAwareLodSetForViewer } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-repack.ts';
import { createViewerAttributeAwareLodController } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-controller.ts';
import { buildSharedAttributeAwareLodGlb } from './terra-attribute-aware-lod-import-fixture.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(done => { resolve = done; });
  return { promise, resolve };
}
function fixture() {
  const bytes = buildSharedAttributeAwareLodGlb();
  const parsed = parseStaticSceneGLB(bytes);
  const primitive = parsed.primitives[0]!;
  const material = resolveGltfMaterialDescriptors(parseGLB(bytes).json, 0);
  const source = { vertexBuffer: {} as GPUBuffer, indexBuffer: {} as GPUBuffer, indexCount: primitive.indices.length };
  const drawItems = parsed.scene.meshInstances.map(instance => ({
    primitive, geometry: source, instance: { node: instance.node, visible: true } as any, attributeAwareLod: undefined,
  }));
  const gate = { enabled: true, sceneHasAnimation: false, sceneHasSkin: false, sceneHasMorphTargets: false,
    ssaoEnabled: false, shadowsEnabled: false, clusterEnabled: false, compactEnabled: false };
  const device = {} as GPUDevice;
  const view = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  let token = 1, status = '', sceneItems = drawItems;
  const retirement = deferred<void>();
  const released: string[] = [];
  const worker = {
    retainedBytes: 0,
    async prepare(input: any, options: any) {
      const prepared = prepareAttributeAwareLods(input, options);
      return { prepared, repacked: repackAttributeAwareLodSetForViewer(prepared), release() { released.push('result'); } };
    },
    dispose() { released.push('worker'); },
  };
  const cache = { usedBytes: 123,
    async acquire(levels: readonly any[]) {
      return { levels: levels.map(level => ({ ...level, vertexBuffer: {} as GPUBuffer, indexBuffer: {} as GPUBuffer })),
        release() { released.push('lease'); } };
    },
    dispose() { released.push('cache'); },
  };
  const controller = createViewerAttributeAwareLodController({
    read: () => ({ gate, sceneToken: token, device, deviceActive: true, materials: material, drawItems: sceneItems,
      view, boundsRadius: 10, canvasWidth: 640, canvasHeight: 480, cameraIdentity: {}, pixelTolerance: 2, hysteresis: true }),
    setStatus: value => { status = value; }, retireHiZ: () => retirement.promise,
    acquireDeviceBuildQueue: async () => () => {},
  }, { createCache: () => cache as any, createWorker: () => worker as any });
  return { controller, source, drawItems, gate, retirement, released, worker, cache,
    status: () => status, setToken(value: number) { token = value; }, clearDraws() { sceneItems = []; } };
}

test('controller restores shared source draws and waits Hi-Z retirement before releasing LOD resources', async () => {
  const env = fixture();
  await env.controller.ensure();
  assert.ok(env.controller.scene);
  assert.ok(env.drawItems.every(item => item.attributeAwareLod));
  env.controller.update();
  env.gate.ssaoEnabled = true;
  env.controller.update();
  assert.ok(env.drawItems.every(item => item.geometry === env.source));
  assert.match(env.status(), /SSAO/);
  env.clearDraws();
  env.controller.release();
  assert.ok(env.drawItems.every(item => item.geometry === env.source && !item.attributeAwareLod));
  assert.deepEqual(env.released, []);
  env.retirement.resolve();
  await new Promise<void>(resolve => setImmediate(resolve));
  assert.deepEqual(env.released, ['lease', 'result', 'worker', 'cache']);
});

test('cancelled pending worker cannot publish stale scene and cleans candidate', async () => {
  const env = fixture();
  const pending = deferred<any>();
  const original = env.worker.prepare;
  env.worker.prepare = async (...args: any[]) => { await pending.promise; return original(...args as [any, any]); };
  const building = env.controller.ensure();
  env.setToken(2);
  env.controller.cancelPending(2);
  pending.resolve(undefined);
  await building;
  assert.equal(env.controller.scene, undefined);
  assert.ok(env.drawItems.every(item => !item.attributeAwareLod));
  assert.ok(env.released.includes('worker'));
  assert.ok(env.released.includes('cache'));
});
