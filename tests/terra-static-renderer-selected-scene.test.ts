import test from 'node:test';
import assert from 'node:assert/strict';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { selectStaticSceneResources } from '../src/terra/renderer/static/static-renderer-selected-scene.ts';
import { prepareGltfClusterScene } from '../src/terra/gltf/gltf-cluster-scene.ts';
import { createViewerHiZGltfClusterAdapter } from '../src/terra/viewer/geometry/viewer-hiz-gltf-cluster-adapter.ts';
import { selectedScenesLodFixture } from './terra-public-selected-scenes-lod-fixture.ts';
import { buildMultiMaterialPrimitiveGlb } from './terra-attribute-aware-lod-multi-primitive-fixture.ts';

function twoScenes(invalidUnusedMaterial = false): Uint8Array {
  const original = parseGLB(buildMultiMaterialPrimitiveGlb());
  assert.ok(original.bin);
  const json = structuredClone(original.json) as Record<string, any>;
  json.meshes.push({ primitives: [{ ...json.meshes[0].primitives[1] }] });
  json.nodes.push({ mesh: 1 });
  json.scenes.push({ nodes: [2] });
  if (invalidUnusedMaterial) json.meshes[0].primitives[0].material = 999;
  const text = new TextEncoder().encode(JSON.stringify(json));
  const length = Math.ceil(text.length / 4) * 4;
  const result = new Uint8Array(28 + length + original.bin.length);
  const view = new DataView(result.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, result.length, true);
  view.setUint32(12, length, true); view.setUint32(16, 0x4e4f534a, true);
  result.fill(0x20, 20, 20 + length); result.set(text, 20);
  view.setUint32(20 + length, original.bin.length, true); view.setUint32(24 + length, 0x004e4942, true);
  result.set(original.bin, 28 + length);
  return result;
}
const limits = { maxPrimitives: 3, maxMaterials: 2, maxInstances: 2, maxDraws: 4 };

test('strict parsed multi-scene resources retain original primitive and material indices', () => {
  const bytes = twoScenes();
  const first = parseStaticSceneGLB(bytes, 0);
  const second = parseStaticSceneGLB(bytes, 1);
  const a = selectStaticSceneResources(first, limits);
  const b = selectStaticSceneResources(second, limits);
  assert.deepEqual(a.primitives.map(p => p.sourceIndex), [0, 1]);
  assert.deepEqual(a.materialIndices, [0, 1]);
  assert.equal(a.drawCount, 4);
  assert.deepEqual(b.primitives.map(p => p.sourceIndex), [2]);
  assert.deepEqual(b.materialIndices, [1]);
  assert.equal(b.primitives[0]!.primitive, second.primitives[2]);
  assert.equal(b.drawCount, 1);
  assert.ok(Object.isFrozen(b) && Object.isFrozen(b.primitives) && Object.isFrozen(b.materialIndices));
  assert.throws(() => parseStaticSceneGLB(twoScenes(true), 1), /material/i);
});

test('cluster indices retain compact prepared index and original source index across selected scenes', () => {
  const bytes = selectedScenesLodFixture();
  for (const [sceneIndex, sourceIndices] of [[0, [0, 1]], [1, [0, 2]]] as const) {
    const prepared = prepareGltfClusterScene(parseStaticSceneGLB(bytes, sceneIndex));
    assert.deepEqual(prepared.primitives.map(item => item.sourcePrimitiveIndex), sourceIndices);
    for (const cluster of prepared.clusters) {
      assert.equal(prepared.primitives[cluster.primitiveArrayIndex], cluster.primitiveClusters);
      assert.equal(sourceIndices[cluster.primitiveArrayIndex], cluster.primitiveClusters.sourcePrimitiveIndex);
    }
    const update = createViewerHiZGltfClusterAdapter(prepared).updateWorldBounds();
    assert.equal(update.state, 'ready');
    if (update.state === 'ready') assert.deepEqual([...new Set(update.commands.map(c => c.sourcePrimitiveIndex))], sourceIndices);
  }
});

test('selection rejects insufficient traversal and instance draw caps', () => {
  const scene = parseStaticSceneGLB(twoScenes(), 0);
  for (const options of [
    { ...limits, maxPrimitives: 2 }, { ...limits, maxMaterials: 1 },
    { ...limits, maxInstances: 1 }, { ...limits, maxDraws: 3 },
    { ...limits, maxDraws: Number.NaN },
  ]) assert.throws(() => selectStaticSceneResources(scene, options));
  const bad = { ...scene, primitives: scene.primitives.map((p, i) => i === 0 ? { ...p, materialIndex: 99 } : p) };
  assert.throws(() => selectStaticSceneResources(bad, limits), /material index/);
});
