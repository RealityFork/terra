import assert from 'node:assert/strict';
import test from 'node:test';
import { prepareGltfClusterScene } from '../src/terra/gltf/gltf-cluster-scene.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { createViewerAttributeAwareLodFixtureGlb } from './support/terra/fixtures/viewer-attribute-aware-lod-fixture.ts';
import {
  bindViewerHiZGltfClustersToDrawItems,
  type ViewerHiZViewerDrawItemLike,
} from '../src/terra/viewer/geometry/viewer-hiz-draw-bindings.ts';
import { createViewerHiZGltfClusterAdapter } from '../src/terra/viewer/geometry/viewer-hiz-gltf-cluster-adapter.ts';

function gpu<T extends object>(tag: string): T {
  return { tag } as T;
}

function makeFixture() {
  const imported = parseStaticSceneGLB(createViewerAttributeAwareLodFixtureGlb());
  const prepared = prepareGltfClusterScene(imported, { maxTrianglesPerCluster: 12 });
  const drawItems: ViewerHiZViewerDrawItemLike[] = imported.scene.meshInstances.map((instance) => ({
    primitive: imported.primitives.find((primitive) => primitive.meshIndex === instance.meshIndex)!,
    instance: {
      nodeIndex: instance.nodeIndex,
      visible: true,
      modelBindGroup: gpu<GPUBindGroup>('model-' + instance.nodeIndex),
    },
    geometry: { vertexBuffer: gpu<GPUBuffer>('vertex-' + instance.nodeIndex) },
    material: {
      alphaMode: 'OPAQUE',
      materialBindGroup: gpu<GPUBindGroup>('material-' + instance.nodeIndex),
    },
  }));
  const packedIndexBuffers = new Map<number, GPUBuffer>(
    prepared.primitives.map((primitive) => [
      primitive.sourcePrimitiveIndex,
      gpu<GPUBuffer>('indices-' + primitive.sourcePrimitiveIndex),
    ]),
  );
  const update = createViewerHiZGltfClusterAdapter(prepared).updateWorldBounds();
  return { imported, prepared, drawItems, packedIndexBuffers, update };
}

test('cluster bindings preserve command order and select exact instance/material/index buffer', () => {
  const { prepared, drawItems, packedIndexBuffers, update } = makeFixture();
  const result = bindViewerHiZGltfClustersToDrawItems(prepared, update, drawItems, packedIndexBuffers);
  assert.equal(result.state, 'ready');
  if (result.state !== 'ready') return;
  assert.equal(result.bindings.length, prepared.clusters.length);
  for (const binding of result.bindings) {
    const draw = drawItems.find((item) => item.instance.nodeIndex === binding.cluster.nodeIndex &&
      item.primitive === binding.cluster.primitive);
    assert.equal(binding.drawItem, draw);
    assert.equal(binding.vertexBuffer, draw!.geometry.vertexBuffer);
    assert.equal(binding.indexBuffer, packedIndexBuffers.get(binding.cluster.primitiveClusters.sourcePrimitiveIndex));
    assert.equal(binding.indexFormat, 'uint32');
    assert.equal(binding.indexCount, binding.cluster.indexCount);
    assert.equal(binding.indirectOffset, binding.command.commandIndex * 20);
    assert.equal(binding.drawItem.material.materialBindGroup, draw!.material.materialBindGroup);
    assert.equal(binding.drawItem.instance.modelBindGroup, draw!.instance.modelBindGroup);
  }
});

test('binding construction is all-or-nothing on missing or ambiguous material/resource links', () => {
  const base = makeFixture();
  const missingItem = bindViewerHiZGltfClustersToDrawItems(
    base.prepared, base.update, base.drawItems.slice(1), base.packedIndexBuffers,
  );
  assert.deepEqual(missingItem, { state: 'fallback', reason: 'missing-draw-item', bindings: [] });

  const first = base.drawItems[0]!;
  const duplicateItem = bindViewerHiZGltfClustersToDrawItems(
    base.prepared, base.update, [...base.drawItems, first], base.packedIndexBuffers,
  );
  assert.deepEqual(duplicateItem, { state: 'fallback', reason: 'ambiguous-draw-item', bindings: [] });

  const nonOpaque = base.drawItems.map((item, index) => index === 0
    ? { ...item, material: { ...item.material, alphaMode: 'MASK' as const } }
    : item);
  assert.deepEqual(
    bindViewerHiZGltfClustersToDrawItems(base.prepared, base.update, nonOpaque, base.packedIndexBuffers),
    { state: 'fallback', reason: 'unsupported-material', bindings: [] },
  );

  const noIndices = new Map(base.packedIndexBuffers);
  noIndices.clear();
  assert.deepEqual(
    bindViewerHiZGltfClustersToDrawItems(base.prepared, base.update, base.drawItems, noIndices),
    { state: 'fallback', reason: 'missing-index-buffer', bindings: [] },
  );
});
