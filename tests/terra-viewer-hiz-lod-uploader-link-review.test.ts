import assert from 'node:assert/strict';
import test from 'node:test';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { prepareGltfClusterScene } from '../src/terra/gltf/gltf-cluster-scene.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { repackAttributeAwareLodSetForViewer } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-repack.ts';
import { ViewerAttributeAwareLodSceneCache } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-scene-cache.ts';
import { createViewerHiZGltfClusterAdapter } from '../src/terra/viewer/geometry/viewer-hiz-gltf-cluster-adapter.ts';
import { buildViewerHiZLodGltfDrawBounds } from '../src/terra/viewer/geometry/viewer-hiz-lod-gltf-draw-bounds.ts';
import { buildMultiMaterialPrimitiveGlb } from './terra-attribute-aware-lod-multi-primitive-fixture.ts';

function fakeBuffer(size: number, usage: number): GPUBuffer {
  return { size, usage, destroy() {} } as unknown as GPUBuffer;
}

function cacheDevice() {
  let creates = 0;
  const pending = new Promise<GPUDeviceLostInfo>(() => {});
  const device = {
    limits: { maxBufferSize: 1024 * 1024 },
    lost: pending,
    pushErrorScope() {},
    popErrorScope: async () => null,
    createBuffer(descriptor: GPUBufferDescriptor) {
      creates += 1;
      return fakeBuffer(descriptor.size, descriptor.usage);
    },
    queue: { writeBuffer() {} },
  } as unknown as GPUDevice;
  return { device, get creates() { return creates; } };
}

function setup() {
  const loaded = parseAnimatedSceneGLB(buildMultiMaterialPrimitiveGlb());
  const scene = prepareGltfClusterScene({
    scene: loaded.scene,
    primitives: loaded.primitives,
    materials: loaded.materials,
  }, { maxTrianglesPerCluster: 16 });
  const clusterAdapter = createViewerHiZGltfClusterAdapter(scene);
  const source = scene.clusters[0]!;
  const primitive = source.primitive;
  const node = source.node;
  const adapted = adaptStaticPrimitiveForAttributeAwareLod(primitive);
  // The worker returns copied source arrays after validating the request snapshot.
  const preparedLodSet = prepareAttributeAwareLods(
    { ...adapted, positions: adapted.positions.slice(), indices: adapted.indices.slice() },
    { targetTriangleCounts: [180, 120, 60] },
  );
  assert.notEqual(preparedLodSet.levels[0]!.positions, primitive.positions);
  assert.ok(preparedLodSet.levels.length > 1);
  const repacked = repackAttributeAwareLodSetForViewer(preparedLodSet);
  return { scene, clusterAdapter, primitive, node, preparedLodSet, repacked };
}

test('trusted repack and cache lease preserve the exact CPU LOD identities used by Hi-Z bounds', async () => {
  const fixture = setup();
  const mock = cacheDevice();
  const cache = new ViewerAttributeAwareLodSceneCache(mock.device);
  // The viewer already owns source geometry. Only reduced levels enter the LOD cache.
  const lease = await cache.acquire(fixture.repacked.slice(1));
  assert.deepEqual(lease.levels.map(level => level.sourceLevelIndex),
    fixture.preparedLodSet.levels.slice(1).map((_, index) => index + 1));
  assert.deepEqual(lease.levels.map(level => level.geometryIdentity),
    fixture.preparedLodSet.levels.slice(1));

  const sourceLevel = fixture.preparedLodSet.levels[0]!;
  const sourceRecord = {
    sourceLevelIndex: 0,
    geometryIdentity: sourceLevel,
    vertexBuffer: fakeBuffer(sourceLevel.positions.byteLength * 16 / 3, 0x20),
    indexBuffer: fakeBuffer(sourceLevel.indices.byteLength, 0x10),
    indexFormat: 'uint32' as const,
    indexCount: sourceLevel.indices.length,
    triangleCount: sourceLevel.triangleCount,
    objectSpaceErrorBound: sourceLevel.objectSpaceErrorBound,
  };
  const drawLevels = [sourceRecord, ...lease.levels.map(level => ({
    ...level,
    indexFormat: 'uint32' as const,
  }))];
  const result = buildViewerHiZLodGltfDrawBounds({
    prepared: fixture.scene,
    clusterAdapter: fixture.clusterAdapter,
    drawItems: [{
      drawItemIdentity: {},
      primitive: fixture.primitive,
      node: fixture.node,
      worldMatrix: fixture.node.getWorldMatrix(),
      preparedLodSet: fixture.preparedLodSet,
      levels: drawLevels,
    }],
  });
  assert.equal(result.state, 'ready');
  const saved = fixture.primitive.positions[0]!;
  fixture.primitive.positions[0] = saved + 1;
  const mismatched = buildViewerHiZLodGltfDrawBounds({
    prepared: fixture.scene, clusterAdapter: fixture.clusterAdapter,
    drawItems: [{ drawItemIdentity: {}, primitive: fixture.primitive, node: fixture.node,
      worldMatrix: fixture.node.getWorldMatrix(), preparedLodSet: fixture.preparedLodSet, levels: drawLevels }],
  });
  fixture.primitive.positions[0] = saved;
  assert.equal(mismatched.state, 'fallback');
  if (result.state === 'ready') {
    const cluster = fixture.clusterAdapter.updateWorldBounds();
    assert.equal(cluster.state, 'ready');
    if (cluster.state === 'ready') {
      const sourceBounds = cluster.commands
        .filter(command => command.sourcePrimitiveIndex === fixture.scene.clusters[0]!.primitiveClusters.sourcePrimitiveIndex &&
          command.nodeIndex === fixture.scene.clusters[0]!.nodeIndex)
        .flatMap(command => [command.bounds]);
      assert.ok(sourceBounds.length > 0);
      const maxError = fixture.preparedLodSet.levels.at(-1)!.objectSpaceErrorBound;
      assert.ok(result.drawItems[0]!.worldBounds.min[0]! <= Math.min(...sourceBounds.map(bounds => bounds.min[0]!)) - maxError);
      assert.ok(result.drawItems[0]!.worldBounds.max[0]! >= Math.max(...sourceBounds.map(bounds => bounds.max[0]!)) + maxError);
    }
  }
  lease.release();
  cache.dispose();
});

test('cache rejects substituted packed POSITION before allocating GPU buffers', async () => {
  const fixture = setup();
  const mock = cacheDevice();
  const reduced = fixture.repacked.slice(1);
  const first = reduced[0]!;
  const corruptedVertices = first.vertices.slice();
  corruptedVertices[0] += 1;
  const tampered = [
    Object.freeze({ ...first, vertices: corruptedVertices }),
    ...reduced.slice(1),
  ];
  const cache = new ViewerAttributeAwareLodSceneCache(mock.device);
  await assert.rejects(cache.acquire(tampered), /repacked POSITION differs from its prepared geometry identity/);
  assert.equal(mock.creates, 0);
  assert.equal(cache.usedBytes, 0);
  cache.dispose();
});

test('cache rejects reordered reduced levels before allocating GPU buffers', async () => {
  const fixture = setup();
  const mock = cacheDevice();
  const reversed = [...fixture.repacked.slice(1)].reverse();
  const cache = new ViewerAttributeAwareLodSceneCache(mock.device);
  await assert.rejects(cache.acquire(reversed), /malformed geometry or unordered metadata/);
  assert.equal(mock.creates, 0);
  assert.equal(cache.usedBytes, 0);
  cache.dispose();
});
