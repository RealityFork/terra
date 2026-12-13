import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createViewerDrawSceneOwner } from '../src/terra/viewer/viewer-draw-scene-owner.ts';

test('retirement detaches old scene before fences and leaves a newly installed scene intact', async () => {
  const calls: string[] = [];
  const item = (name: string): any => ({
    geometry: { vertexBuffer: { destroy: () => calls.push(name + '-vertex') }, indexBuffer: { destroy: () => calls.push(name + '-index') } },
    material: { materialBuffer: { destroy: () => calls.push(name + '-material') }, textures: [] },
    instance: { modelBuffer: { destroy: () => calls.push(name + '-model') } },
  });
  const old = item('old');
  const next = item('new');
  const texture: any = { destroy: () => calls.push('old-texture') };
  const owner = createViewerDrawSceneOwner();
  const oldInstances: any[] = [old.instance];
  owner.install([old], [texture], oldInstances);
  assert.equal(owner.instances, oldInstances);
  let resolveGeometry!: () => void;
  let resolveMask!: () => void;
  const geometry = new Promise<void>(resolve => { resolveGeometry = resolve; });
  const mask = new Promise<void>(resolve => { resolveMask = resolve; });
  const retirement = owner.retire(mask, geometry);
  assert.equal(owner.drawItems.length, 0);
  owner.install([next], [], [next.instance]);
  resolveGeometry();
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(calls, ['old-vertex', 'old-index', 'old-material', 'old-model']);
  assert.equal(owner.drawItems[0], next);
  resolveMask();
  await retirement;
  assert.equal(calls.at(-1), 'old-texture');
  assert.equal(owner.drawItems[0], next);
});
