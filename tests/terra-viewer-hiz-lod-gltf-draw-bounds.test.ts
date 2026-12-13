import assert from 'node:assert/strict';
import test from 'node:test';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { prepareGltfClusterScene } from '../src/terra/gltf/gltf-cluster-scene.ts';
import { buildMultiMaterialPrimitiveGlb } from './terra-attribute-aware-lod-multi-primitive-fixture.ts';
import { createViewerHiZGltfClusterAdapter } from '../src/terra/viewer/geometry/viewer-hiz-gltf-cluster-adapter.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import {
  buildViewerHiZLodGltfDrawBounds,
  type ViewerHiZLodGltfDrawBoundsInput,
} from '../src/terra/viewer/geometry/viewer-hiz-lod-gltf-draw-bounds.ts';
import type { Node } from '../src/terra/scene/scene-graph.ts';
import type { StaticPrimitive } from '../src/terra/gltf/gltf-static-mesh.ts';

function setup() {
  const loaded = parseAnimatedSceneGLB(buildMultiMaterialPrimitiveGlb());
  const prepared = prepareGltfClusterScene({
    scene: loaded.scene,
    primitives: loaded.primitives,
    materials: loaded.materials,
  }, { maxTrianglesPerCluster: 16 });
  const adapter = createViewerHiZGltfClusterAdapter(prepared);
  const pairs: Array<{ primitive: StaticPrimitive; node: Node }> = [];
  const byNode = new Map<Node, Set<StaticPrimitive>>();
  for (const cluster of prepared.clusters) {
    let primitives = byNode.get(cluster.node);
    if (!primitives) {
      primitives = new Set<StaticPrimitive>();
      byNode.set(cluster.node, primitives);
    }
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
    const levels = preparedLodSet.levels.map((cpuLevel, sourceLevelIndex) => ({
      geometryIdentity: cpuLevel,
      sourceLevelIndex,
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
  const input: ViewerHiZLodGltfDrawBoundsInput = { prepared, clusterAdapter: adapter, drawItems };
  return { loaded, prepared, adapter, pairs, drawItems, input };
}

test('unions trusted imported cluster AABBs into each draw item primitive/node bound', () => {
  const { prepared, adapter, pairs, input } = setup();
  const update = adapter.updateWorldBounds();
  assert.equal(update.state, 'ready');
  if (update.state !== 'ready') return;
  const result = buildViewerHiZLodGltfDrawBounds(input);
  assert.equal(result.state, 'ready');
  if (result.state !== 'ready') return;
  assert.equal(result.drawItems.length, 4);
  assert.deepEqual(result.drawItems.map(draw => draw.drawItemIdentity), input.drawItems.map(draw => draw.drawItemIdentity));

  for (let drawIndex = 0; drawIndex < result.drawItems.length; drawIndex += 1) {
    const resultDraw = result.drawItems[drawIndex]!;
    const pair = pairs[drawIndex]!;
    assert.strictEqual(resultDraw.primitive, pair.primitive);
    assert.strictEqual(resultDraw.node, pair.node);
    const sourceClusters = prepared.clusters.filter(cluster =>
      cluster.primitive === pair.primitive && cluster.node === pair.node);
    assert.ok(sourceClusters.length > 1, 'fixture exercises union of multiple clusters');
    for (const cluster of sourceClusters) {
      const command = update.commands[cluster.commandIndex]!;
      for (let axis = 0; axis < 3; axis += 1) {
        assert.ok(
          resultDraw.worldBounds.min[axis]! <= command.bounds.min[axis]! - 0.25,
          `expanded lower axis=${axis} bound=${resultDraw.worldBounds.min[axis]} command=${command.bounds.min[axis]}`,
        );
        assert.ok(
          resultDraw.worldBounds.max[axis]! >= command.bounds.max[axis]! + 0.25,
          `expanded upper axis=${axis} bound=${resultDraw.worldBounds.max[axis]} command=${command.bounds.max[axis]}`,
        );
      }
    }
  }
});

test('source-only draw uses cluster bounds and rejects untrusted source metadata', () => {
  const { input, drawItems } = setup();
  const first = drawItems[0]!;
  const source = { ...first.levels[0]!, geometryIdentity: first.primitive, sourceLevelIndex: 0,
    indexCount: first.primitive.indices.length, triangleCount: first.primitive.indices.length / 3,
    objectSpaceErrorBound: 0 };
  const item = { ...first, preparedLodSet: undefined, sourceOnly: true, levels: [source] };
  const items = [item, ...drawItems.slice(1)];
  const valid = buildViewerHiZLodGltfDrawBounds({ ...input, drawItems: items });
  assert.equal(valid.state, 'ready');
  for (const badLevel of [
    { ...source, geometryIdentity: {} },
    { ...source, indexCount: source.indexCount - 3 },
    { ...source, objectSpaceErrorBound: 0.01 },
  ]) {
    assert.deepEqual(buildViewerHiZLodGltfDrawBounds({ ...input,
      drawItems: [{ ...item, levels: [badLevel] }, ...drawItems.slice(1)] }),
      { state: 'fallback', reason: 'invalid-lod-error-bound' });
  }
});

test('shared source geometry is checked once per build and revalidated on rebuild', () => {
  const { input, drawItems } = setup();
  const first = drawItems[0]!;
  const secondIndex = drawItems.findIndex((item, index) => index > 0 && item.primitive === first.primitive);
  assert.ok(secondIndex > 0);
  const sharedItems = drawItems.map((item, index) => index === secondIndex
    ? { ...item, preparedLodSet: first.preparedLodSet, levels: first.levels } : item);
  const positions = first.preparedLodSet.levels[0]!.positions;
  const originalSome = positions.some;
  let scans = 0;
  positions.some = function (...args: Parameters<Float32Array['some']>) {
    scans += 1;
    return originalSome.apply(this, args);
  };
  try {
    assert.equal(buildViewerHiZLodGltfDrawBounds({ ...input, drawItems: sharedItems }).state, 'ready');
    assert.equal(scans, 1);
    const badLevels = [...first.levels];
    badLevels[0] = { ...badLevels[0]!, indexCount: badLevels[0]!.indexCount - 3 };
    const badItems = sharedItems.map((item, index) => index === secondIndex ? { ...item, levels: badLevels } : item);
    assert.deepEqual(buildViewerHiZLodGltfDrawBounds({ ...input, drawItems: badItems }),
      { state: 'fallback', reason: 'invalid-lod-error-bound' });
    assert.equal(buildViewerHiZLodGltfDrawBounds({ ...input, drawItems: sharedItems }).state, 'ready');
    assert.equal(scans, 3, 'each new build must revalidate shared source geometry');
  } finally { positions.some = originalSome; }
});

test('rejects stale transformed snapshots and command order mismatch', () => {
  const { loaded, prepared, adapter, pairs, drawItems } = setup();
  const movedNode = pairs[0]!.node;
  const local = movedNode.localMatrix;
  local[12] += 5;
  movedNode.setLocalMatrix(local);
  const stale = buildViewerHiZLodGltfDrawBounds({
    prepared,
    clusterAdapter: adapter,
    drawItems,
  });
  assert.deepEqual(stale, { state: 'fallback', reason: 'changed-instance-transform' });

  const movedItems = drawItems.map(item => ({
    ...item,
    worldMatrix: item.node.getWorldMatrix(),
  }));
  const reversedCommands = Object.freeze({
    state: 'ready' as const,
    commands: Object.freeze([...adapter.updateWorldBounds().commands].reverse()),
    failOpenCommandCount: 0,
  });
  const badOrder = buildViewerHiZLodGltfDrawBounds({
    prepared,
    clusterAdapter: { preparedScene: prepared, updateWorldBounds: () => reversedCommands },
    drawItems: movedItems,
  });
  assert.deepEqual(badOrder, { state: 'fallback', reason: 'command-mismatch' });

  // The rebuilt transform and current per-command bounds recover without
  // rebuilding clustered geometry.
  const fresh = buildViewerHiZLodGltfDrawBounds({
    prepared,
    clusterAdapter: adapter,
    drawItems: movedItems,
  });
  assert.equal(fresh.state, 'ready');
  if (fresh.state === 'ready') assert.ok(fresh.drawItems[0]!.worldBounds.min[0]! > -100);
});

test('unbounded matching clusters and configured caps request direct fallback', () => {
  const { loaded, prepared, pairs, drawItems } = setup();
  const unbounded = createViewerHiZGltfClusterAdapter(prepared, {
    morphedMeshIndices: [pairs[0]!.node === loaded.scene.meshInstances[0]!.node ? 0 : 1],
  }).updateWorldBounds();
  assert.equal(unbounded.state, 'ready');
  const unsupported = buildViewerHiZLodGltfDrawBounds({
    prepared,
    clusterAdapter: { preparedScene: prepared, updateWorldBounds: () => unbounded },
    drawItems: [drawItems[0]!],
  });
  assert.deepEqual(unsupported, { state: 'fallback', reason: 'unbounded-cluster' });

  const regular = createViewerHiZGltfClusterAdapter(prepared).updateWorldBounds();
  assert.equal(regular.state, 'ready');
  if (regular.state !== 'ready') return;
  const capped = buildViewerHiZLodGltfDrawBounds({
    prepared,
    clusterAdapter: { preparedScene: prepared, updateWorldBounds: () => regular },
    drawItems,
    maxClusters: 1,
  });
  assert.deepEqual(capped, { state: 'fallback', reason: 'cluster-count-cap' });
});

test('expands source cluster bounds under nonuniform reflected and sheared transforms', () => {
  const { prepared, adapter, pairs, drawItems } = setup();
  const node = pairs[0]!.node;
  node.setLocalMatrix(new Float32Array([
    -2, 0.25, 0, 0,
    0.5, 1.5, 0.2, 0,
    0, 0, 3, 0,
    4, -1, -8, 1,
  ]));
  const currentDraws = drawItems.map(draw => ({
    ...draw,
    worldMatrix: draw.node.getWorldMatrix(),
  }));
  const sourceUpdate = adapter.updateWorldBounds();
  assert.equal(sourceUpdate.state, 'ready');
  if (sourceUpdate.state !== 'ready') return;
  const result = buildViewerHiZLodGltfDrawBounds({
    prepared,
    clusterAdapter: adapter,
    drawItems: currentDraws,
  });
  assert.equal(result.state, 'ready');
  if (result.state !== 'ready') return;

  const pair = pairs[0]!;
  const sourceCommands = prepared.clusters
    .filter(cluster => cluster.primitive === pair.primitive && cluster.node === pair.node)
    .map(cluster => sourceUpdate.commands[cluster.commandIndex]!);
  const sourceMin = [0, 1, 2].map(axis =>
    Math.min(...sourceCommands.map(command => command.bounds.min[axis]!)));
  const sourceMax = [0, 1, 2].map(axis =>
    Math.max(...sourceCommands.map(command => command.bounds.max[axis]!)));
  const world = node.getWorldMatrix();
  const stretch = Math.sqrt(
    world[0]! ** 2 + world[1]! ** 2 + world[2]! ** 2 +
    world[4]! ** 2 + world[5]! ** 2 + world[6]! ** 2 +
    world[8]! ** 2 + world[9]! ** 2 + world[10]! ** 2,
  );
  const authenticLevelSet = currentDraws[0]!.preparedLodSet;
  assert.ok(authenticLevelSet.levels.length > 1, 'fixture exercises authentic reduced levels');
  const expectedExpansion = authenticLevelSet.levels.at(-1)!.objectSpaceErrorBound * stretch;
  for (let axis = 0; axis < 3; axis += 1) {
    assert.ok(result.drawItems[0]!.worldBounds.min[axis]! <= sourceMin[axis]! - expectedExpansion);
    assert.ok(result.drawItems[0]!.worldBounds.max[axis]! >= sourceMax[axis]! + expectedExpansion);
  }
});

test('rejects forged lower GPU error metadata and unregistered prepared LOD sets', () => {
  const { prepared, adapter, drawItems } = setup();
  const changedLevels = drawItems[0]!.levels.map(level => ({
    ...level,
    objectSpaceErrorBound: 0,
  }));
  const forgedError = buildViewerHiZLodGltfDrawBounds({
    prepared,
    clusterAdapter: adapter,
    drawItems: [{ ...drawItems[0]!, levels: changedLevels }],
  });
  assert.deepEqual(forgedError, { state: 'fallback', reason: 'invalid-lod-error-bound' });

  const clonedSet = Object.freeze({
    ...drawItems[0]!.preparedLodSet,
    levels: Object.freeze([...drawItems[0]!.preparedLodSet.levels]),
  });
  const clonedSetResult = buildViewerHiZLodGltfDrawBounds({
    prepared,
    clusterAdapter: adapter,
    drawItems: [{ ...drawItems[0]!, preparedLodSet: clonedSet }],
  });
  assert.deepEqual(clonedSetResult, { state: 'fallback', reason: 'invalid-lod-error-bound' });
});

test('rejects a cluster adapter produced from another otherwise identical GLB scene', () => {
  const a = setup();
  const b = setup();
  const foreignNode = b.pairs[0]!.node;
  const moved = foreignNode.localMatrix;
  moved[12] += 100;
  foreignNode.setLocalMatrix(moved);

  const result = buildViewerHiZLodGltfDrawBounds({
    prepared: a.prepared,
    clusterAdapter: b.adapter,
    drawItems: a.drawItems,
  });
  assert.deepEqual(result, { state: 'fallback', reason: 'invalid-prepared-scene' });
});
