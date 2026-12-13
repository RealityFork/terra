import assert from 'node:assert/strict';
import test from 'node:test';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { prepareGltfClusterScene } from '../src/terra/gltf/gltf-cluster-scene.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { buildMultiMaterialPrimitiveGlb } from './terra-attribute-aware-lod-multi-primitive-fixture.ts';
import { createViewerHiZGltfClusterAdapter } from '../src/terra/viewer/geometry/viewer-hiz-gltf-cluster-adapter.ts';
import { buildViewerHiZLodGltfDrawBounds } from '../src/terra/viewer/geometry/viewer-hiz-lod-gltf-draw-bounds.ts';

function makeScene() {
  const loaded = parseAnimatedSceneGLB(buildMultiMaterialPrimitiveGlb());
  const prepared = prepareGltfClusterScene({
    scene: loaded.scene,
    primitives: loaded.primitives,
    materials: loaded.materials,
  }, { maxTrianglesPerCluster: 16 });
  const adapter = createViewerHiZGltfClusterAdapter(prepared);
  const pairs: Array<{ primitive: (typeof prepared.primitives)[number]['primitive']; node: (typeof loaded.scene.meshInstances)[number]['node'] }> = [];
  const seen = new Map<object, Set<object>>();
  for (const cluster of prepared.clusters) {
    let primitives = seen.get(cluster.node);
    if (!primitives) { primitives = new Set(); seen.set(cluster.node, primitives); }
    if (!primitives.has(cluster.primitive)) {
      primitives.add(cluster.primitive);
      pairs.push({ primitive: cluster.primitive, node: cluster.node });
    }
  }
  const drawItems = pairs.map(pair => {
    const preparedLodSet = prepareAttributeAwareLods(
      adaptStaticPrimitiveForAttributeAwareLod(pair.primitive),
      { targetTriangleCounts: [180, 120, 60] },
    );
    const levels = preparedLodSet.levels.map(cpuLevel => ({
      geometryIdentity: cpuLevel,
      vertexBuffer: { size: cpuLevel.positions.byteLength, usage: 0x20 } as GPUBuffer,
      indexBuffer: { size: cpuLevel.indices.byteLength, usage: 0x10 } as GPUBuffer,
      indexFormat: 'uint32' as const,
      indexCount: cpuLevel.indices.length,
      triangleCount: cpuLevel.triangleCount,
      objectSpaceErrorBound: cpuLevel.objectSpaceErrorBound,
    }));
    return {
      drawItemIdentity: {},
      primitive: pair.primitive,
      node: pair.node,
      worldMatrix: pair.node.getWorldMatrix(),
      preparedLodSet,
      levels,
    };
  });
  return { loaded, prepared, adapter, drawItems };
}

test('rejects understated error metadata even when GPU records carry authentic CPU level identities', () => {
  const source = makeScene();
  assert.ok(source.drawItems.some(item => item.preparedLodSet.levels.length > 1),
    'fixture must include an actual reduced LOD');
  const understated = source.drawItems.map(item => ({
    ...item,
    levels: item.levels.map(level => ({ ...level, objectSpaceErrorBound: 0 })),
  }));
  const result = buildViewerHiZLodGltfDrawBounds({
    prepared: source.prepared,
    clusterAdapter: source.adapter,
    drawItems: understated,
  });
  assert.deepEqual(result, { state: 'fallback', reason: 'invalid-lod-error-bound' });
});

test('rejects a cluster adapter whose matching command metadata belongs to another scene', () => {
  const source = makeScene();
  const other = makeScene();
  for (const instance of other.loaded.scene.meshInstances) {
    const matrix = instance.node.localMatrix;
    matrix[12] += 10_000;
    instance.node.setLocalMatrix(matrix);
  }

  const result = buildViewerHiZLodGltfDrawBounds({
    prepared: source.prepared,
    clusterAdapter: other.adapter,
    drawItems: source.drawItems,
  });

  assert.deepEqual(result, { state: 'fallback', reason: 'invalid-prepared-scene' });
});
