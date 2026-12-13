import assert from 'node:assert/strict';
import test from 'node:test';
import {
  adaptViewerHiZLodDrawItems,
  type ViewerHiZLodDrawItemAdapterInput,
  type ViewerHiZLodDrawItemSnapshot,
} from '../src/terra/viewer/geometry/viewer-hiz-lod-draw-item-adapter.ts';
import type { ViewerHiZLodSceneLevel } from '../src/terra/viewer/geometry/viewer-hiz-lod-scene-owner.ts';

function matrix(x: number, y = 0, z = -5): Float32Array {
  return new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    x, y, z, 1,
  ]);
}

function level(id: object, count: number, error: number): ViewerHiZLodSceneLevel {
  return Object.freeze({
    geometryIdentity: id,
    vertexBuffer: { size: 1024, usage: 0x20 } as GPUBuffer,
    indexBuffer: { size: 512, usage: 0x10 } as GPUBuffer,
    indexFormat: 'uint32',
    indexCount: count,
    triangleCount: count / 3,
    objectSpaceErrorBound: error,
  });
}

function item(
  order: number,
  primitive: object,
  material: object,
  instance: object,
  x: number,
  doubleSided = false,
  levels: readonly ViewerHiZLodSceneLevel[] = Object.freeze([level({}, 12, 0), level({}, 6, 0.25)]),
): ViewerHiZLodDrawItemSnapshot {
  return Object.freeze({
    drawOrderIndex: order,
    drawItemIdentity: {},
    primitiveIdentity: primitive,
    materialBindingIdentity: material,
    instanceIdentity: instance,
    alphaMode: 'OPAQUE',
    visible: true,
    directOpaquePipeline: true,
    animated: false,
    skinned: false,
    morphed: false,
    levels,
    worldMatrix: matrix(x),
    localSphere: Object.freeze({ center: Object.freeze([0, 0, 0] as const), radius: 1 }),
    worldBounds: Object.freeze({
      min: Object.freeze([x - 2, -2, -7] as const),
      max: Object.freeze([x + 2, 2, -3] as const),
    }),
    doubleSided,
  });
}

function validInput(drawItems: readonly ViewerHiZLodDrawItemSnapshot[]): ViewerHiZLodDrawItemAdapterInput {
  return {
    sceneIdentity: {},
    sceneGeneration: 7,
    width: 640,
    height: 480,
    initialClipFromWorld: matrix(0, 0, 0),
    gate: {
      enabled: true,
      directPath: true,
      staticScene: true,
      opaqueMaterials: true,
      animationActive: false,
      skinActive: false,
      morphActive: false,
      ssaoActive: false,
      shadowsActive: false,
      punctualLightsActive: false,
      clusterActive: false,
      compactActive: false,
      sourceBuffersStable: true,
    },
    drawItems,
  };
}

test('adapts interleaved primitive/material/instance draws into exact owner groups and aligned depth order', () => {
  const primitiveA = {};
  const primitiveB = {};
  const materialA = {};
  const materialB = {};
  const instanceA = {};
  const instanceB = {};
  const levelsA = Object.freeze([level({}, 12, 0), level({}, 6, 0.25)]);
  const levelsB = Object.freeze([level({}, 18, 0), level({}, 9, 0.5)]);
  const draws = Object.freeze([
    item(0, primitiveA, materialA, instanceA, -3, false, levelsA),
    item(1, primitiveB, materialB, instanceA, -3, true, levelsB),
    item(2, primitiveA, materialA, instanceB, 3, false, levelsA),
    item(3, primitiveB, materialB, instanceB, 3, true, levelsB),
  ]);
  const result = adaptViewerHiZLodDrawItems(validInput(draws));
  assert.equal(result.state, 'ready');
  if (result.state !== 'ready') return;
  assert.equal(result.buildInput.groups.length, 2);
  assert.deepEqual(result.buildInput.groups.map(group => group.primitiveIdentity), [primitiveA, primitiveB]);
  assert.deepEqual(result.buildInput.groups.map(group => group.materialBindingIdentity), [materialA, materialB]);
  assert.deepEqual(result.buildInput.groups.map(group => group.instances.length), [2, 2]);
  assert.deepEqual(result.groupDoubleSided, [false, true]);
  assert.ok(Object.isFrozen(result.groupDoubleSided));
  assert.deepEqual(result.mapping.map(entry => entry.drawOrderIndex), [0, 2, 1, 3]);
  assert.deepEqual(result.mapping.map(entry => entry.clusterIndex), [0, 1, 2, 3]);
  assert.deepEqual(result.buildInput.depthDraws.map(draw => draw.indexCount), [12, 12, 18, 18]);
  assert.deepEqual(result.buildInput.depthDraws.map(draw => draw.doubleSided), [false, false, true, true]);
  assert.deepEqual(result.buildInput.depthDraws.map(draw => draw.modelMatrix[12]), [-3, 3, -3, 3]);
  assert.deepEqual(result.buildInput.clusters.map(cluster => cluster.bounds.min[0]), [-5, 1, -5, 1]);
  assert.equal(result.validateCurrent(draws), undefined);
});

test('UV1 groups require matching level streams and invalidate changed identity', () => {
  const prior = Object.getOwnPropertyDescriptor(globalThis, 'GPUBufferUsage');
  Object.defineProperty(globalThis, 'GPUBufferUsage', { configurable: true, value: { VERTEX: 32 } });
  try {
    const uv = { size: 128, usage: 32 } as GPUBuffer;
    const levels = [level({}, 12, 0), level({}, 6, .25)].map(value => ({ ...value, uv1VertexBuffer: uv, uv1VertexCount: 16 }));
    const first = { ...item(0, {}, {}, {}, -1, false, levels), usesUv1: true };
    const second = item(1, {}, {}, {}, 1);
    const result = adaptViewerHiZLodDrawItems(validInput([first, second]));
    assert.equal(result.state, 'ready');
    if (result.state !== 'ready') return;
    assert.deepEqual(result.groupUsesUv1, [true, false]);
    assert.ok(Object.isFrozen(result.groupUsesUv1));
    assert.equal(result.buildInput.groups[0]!.usesUv1, true);
    assert.equal(result.validateCurrent([first, second]), undefined);
    const changed = { ...first, levels: levels.map(value => ({ ...value, uv1VertexBuffer: { size: 128, usage: 32 } as GPUBuffer })) };
    assert.equal(result.validateCurrent([changed, second]), 'source-geometry-changed');
    assert.equal(result.validateCurrent([{ ...first, usesUv1: false }, second]), 'source-geometry-changed');
    for (const bad of [
      { ...levels[0]!, uv1VertexBuffer: undefined }, { ...levels[0]!, uv1VertexCount: 15 },
      { ...levels[0]!, uv1VertexBuffer: { size: 120, usage: 32 } as GPUBuffer },
      { ...levels[0]!, uv1VertexBuffer: { size: 128, usage: 0 } as GPUBuffer },
    ]) assert.equal(adaptViewerHiZLodDrawItems(validInput([{ ...first, levels: [bad, levels[1]!] }])).state, 'fallback');
    const conflict = { ...first, drawOrderIndex: 1, drawItemIdentity: {}, instanceIdentity: {}, usesUv1: false };
    assert.deepEqual(adaptViewerHiZLodDrawItems(validInput([first, conflict])), { state: 'fallback', reason: 'material-binding-changed' });
  } finally { if (prior) Object.defineProperty(globalThis, 'GPUBufferUsage', prior); else Reflect.deleteProperty(globalThis, 'GPUBufferUsage'); }
});

test('rejects conflicting sidedness in a shared material group and invalidates later changes', () => {
  const primitive = {}, material = {};
  const levels = Object.freeze([level({}, 12, 0), level({}, 6, 0.25)]);
  const first = item(0, primitive, material, {}, -1, false, levels);
  const second = item(1, primitive, material, {}, 1, true, levels);
  assert.deepEqual(adaptViewerHiZLodDrawItems(validInput([first, second])),
    { state: 'fallback', reason: 'material-binding-changed' });
  const matching = { ...second, doubleSided: false };
  const result = adaptViewerHiZLodDrawItems(validInput([first, matching]));
  assert.equal(result.state, 'ready');
  if (result.state !== 'ready') return;
  assert.deepEqual(result.groupDoubleSided, [false]);
  assert.equal(result.validateCurrent([first, second]), 'source-geometry-changed');
  assert.deepEqual(result.groupDoubleSided, [false], 'later mutation cannot change group metadata');
});

test('rejects bad initial viewer order and detects later order or transform changes', () => {
  const primitive = {};
  const material = {};
  const sharedLevels = Object.freeze([level({}, 12, 0), level({}, 6, 0.25)]);
  const a = item(0, primitive, material, {}, -1, false, sharedLevels);
  const b = item(1, primitive, material, {}, 1, false, sharedLevels);
  const invalidOrder = adaptViewerHiZLodDrawItems(validInput([item(1, primitive, material, {}, 0)]));
  assert.deepEqual(invalidOrder, { state: 'fallback', reason: 'invalid-draw-order' });

  const result = adaptViewerHiZLodDrawItems(validInput([a, b]));
  assert.equal(result.state, 'ready');
  if (result.state !== 'ready') return;
  const reordered = [
    Object.freeze({ ...b, drawOrderIndex: 0 }),
    Object.freeze({ ...a, drawOrderIndex: 1 }),
  ];
  assert.equal(result.validateCurrent(reordered), 'draw-order-changed');

  const moved = Object.freeze({ ...a, worldMatrix: matrix(-0.5) });
  assert.equal(result.validateCurrent([moved, b]), 'instance-transform-changed');
});

test('fails closed for material, visibility, deformer, and global render-mode blockers', () => {
  const primitive = {};
  const material = {};
  const good = item(0, primitive, material, {}, 0);
  const replacements: Array<[ViewerHiZLodDrawItemSnapshot, string]> = [
    [Object.freeze({ ...good, alphaMode: 'BLEND' }), 'non-opaque-material'],
    [Object.freeze({ ...good, visible: false }), 'unsupported-draw-item'],
    [Object.freeze({ ...good, directOpaquePipeline: false }), 'unsupported-draw-item'],
    [Object.freeze({ ...good, animated: true }), 'unsupported-draw-item'],
    [Object.freeze({ ...good, skinned: true }), 'unsupported-draw-item'],
    [Object.freeze({ ...good, morphed: true }), 'unsupported-draw-item'],
  ];
  for (const [draw, reason] of replacements) {
    assert.deepEqual(adaptViewerHiZLodDrawItems(validInput([draw])), { state: 'fallback', reason });
  }
  const blockedGate = { ...validInput([good]), gate: { ...validInput([good]).gate, shadowsActive: true } };
  assert.deepEqual(adaptViewerHiZLodDrawItems(blockedGate), {
    state: 'fallback',
    reason: 'unsupported-scene-gate',
  });
});

test('rejects non-conservative bounds and inconsistent levels for shared draw groups', () => {
  const primitive = {};
  const material = {};
  const sharedLevels = Object.freeze([level({}, 12, 0), level({}, 6, 0.25)]);
  const a = item(0, primitive, material, {}, 0, false, sharedLevels);
  const badBounds = Object.freeze({ ...a, worldBounds: { min: [2, 0, 0], max: [1, 1, 1] } });
  assert.deepEqual(adaptViewerHiZLodDrawItems(validInput([badBounds])), {
    state: 'fallback',
    reason: 'invalid-cluster-bounds',
  });

  const b = item(1, primitive, material, {}, 1, false, sharedLevels);
  const mismatched = Object.freeze({
    ...b,
    levels: Object.freeze([level({}, 12, 0), level({}, 9, 0.3)]),
  });
  assert.deepEqual(adaptViewerHiZLodDrawItems(validInput([a, mismatched])), {
    state: 'fallback',
    reason: 'source-geometry-changed',
  });
});
