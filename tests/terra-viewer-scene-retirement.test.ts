import { test } from 'node:test';
import assert from 'node:assert/strict';
import { captureViewerSceneResources } from '../src/terra/viewer/viewer-scene-retirement.ts';

function deferred() {
  let resolve!: () => void;
  let reject!: (error: Error) => void;
  const promise = new Promise<void>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

test('captures old scene, deduplicates resources and waits for both fences even after rejection', async () => {
  const calls: string[] = [];
  const resource = (name: string, throws = false) => ({
    destroy() { calls.push(name); if (throws) throw new Error(name); },
  });
  const vertex = resource('vertex', true);
  const index = resource('index');
  const model = resource('model');
  const materialBuffer = resource('material');
  const texture = resource('texture');
  const extraTexture = resource('extra');
  const newVertex = resource('new');
  const item = {
    geometry: { vertexBuffer: vertex, indexBuffer: index },
    instance: { modelBuffer: model },
    material: { materialBuffer, textures: [texture] },
  };
  const scene: any[] = [item, item];
  const textures: any[] = [texture, extraTexture];
  const capture = captureViewerSceneResources(scene, textures);
  scene.splice(0, scene.length, { ...item, geometry: { ...item.geometry, vertexBuffer: newVertex } });
  textures.length = 0;
  const geometry = deferred();
  const mask = deferred();
  const finished = capture.release(mask.promise, geometry.promise);
  assert.equal(capture.release(), finished);
  mask.reject(new Error('mask failure'));
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(calls, []);
  geometry.reject(new Error('geometry failure'));
  await finished;
  assert.deepEqual(calls, ['vertex', 'index', 'material', 'model', 'texture', 'extra']);
});

test('immediate cleanup tolerates reentrancy and material owners', async () => {
  const calls: string[] = [];
  let capture: ReturnType<typeof captureViewerSceneResources>;
  const vertex = { destroy() { calls.push('vertex'); void capture.release(); } };
  const item: any = {
    geometry: { vertexBuffer: vertex, indexBuffer: { destroy() { calls.push('index'); } } },
    instance: { modelBuffer: { destroy() { calls.push('model'); } } },
    material: {
      materialBuffer: { destroy() { throw new Error('owner holds this buffer'); } },
      normalOcclusionOwner: { dispose() { calls.push('owner'); throw new Error('dispose'); } },
      textures: [{ destroy() { calls.push('texture'); } }],
    },
  };
  capture = captureViewerSceneResources([item]);
  await capture.release();
  assert.deepEqual(calls, ['vertex', 'index', 'model', 'owner', 'texture']);
});
