import assert from 'node:assert/strict';
import test from 'node:test';
import {
  adaptViewerHiZLodDrawItems,
  type ViewerHiZLodDrawItemAdapterInput,
  type ViewerHiZLodDrawItemSnapshot,
} from '../src/terra/viewer/geometry/viewer-hiz-lod-draw-item-adapter.ts';
import type { ViewerHiZLodSceneLevel } from '../src/terra/viewer/geometry/viewer-hiz-lod-scene-owner.ts';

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

const levels = Object.freeze([level({}, 12, 0), level({}, 6, 0.25)]);

function makeDraw(overrides: Partial<ViewerHiZLodDrawItemSnapshot> = {}): ViewerHiZLodDrawItemSnapshot {
  return Object.freeze({
    drawOrderIndex: 0,
    drawItemIdentity: {},
    primitiveIdentity: {},
    materialBindingIdentity: {},
    instanceIdentity: {},
    alphaMode: 'OPAQUE',
    visible: true,
    directOpaquePipeline: true,
    animated: false,
    skinned: false,
    morphed: false,
    levels,
    worldMatrix: new Float64Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0.1, -0.2, -5.1, 1,
    ]),
    localSphere: Object.freeze({ center: new Float64Array([0.1, -0.2, 0.3]), radius: 0.7 }),
    worldBounds: Object.freeze({
      min: new Float64Array([-1.1, -1.2, -6.1]),
      max: new Float64Array([1.3, 0.8, -4.1]),
    }),
    doubleSided: false,
    ...overrides,
  });
}

function input(draw: ViewerHiZLodDrawItemSnapshot): ViewerHiZLodDrawItemAdapterInput {
  return {
    sceneIdentity: {},
    sceneGeneration: 1,
    width: 640,
    height: 480,
    initialClipFromWorld: new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, 0, 1,
    ]),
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
    drawItems: [draw],
  };
}

test('unchanged Float64 world transform validates after the adapter captures a Float32 snapshot', () => {
  const draw = makeDraw();
  const result = adaptViewerHiZLodDrawItems(input(draw));
  assert.equal(result.state, 'ready');
  if (result.state !== 'ready') return;
  assert.equal(result.validateCurrent([draw]), undefined);
});

test('unchanged Float64 local sphere validates after the adapter captures a Float32 snapshot', () => {
  const draw = makeDraw({
    worldMatrix: new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, -5, 1,
    ]),
    worldBounds: Object.freeze({
      min: new Float32Array([-1, -1, -6]),
      max: new Float32Array([1, 1, -4]),
    }),
  });
  const result = adaptViewerHiZLodDrawItems(input(draw));
  assert.equal(result.state, 'ready');
  if (result.state !== 'ready') return;
  assert.equal(result.validateCurrent([draw]), undefined);
});

test('unchanged Float64 world bounds validate after the adapter captures a Float32 snapshot', () => {
  const draw = makeDraw({
    worldMatrix: new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, -5, 1,
    ]),
    localSphere: Object.freeze({ center: new Float32Array([0, 0, 0]), radius: 1 }),
  });
  const result = adaptViewerHiZLodDrawItems(input(draw));
  assert.equal(result.state, 'ready');
  if (result.state !== 'ready') return;
  assert.equal(result.validateCurrent([draw]), undefined);
});

test('captured cluster AABBs round outward and continue to contain source Float64 bounds', () => {
  const sourceBounds = Object.freeze({
    min: new Float64Array([0.1, -1, -1]),
    max: new Float64Array([1, -0.1, 1]),
  });
  const draw = makeDraw({
    worldMatrix: new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, -5, 1,
    ]),
    localSphere: Object.freeze({ center: new Float32Array([0, 0, 0]), radius: 1 }),
    worldBounds: sourceBounds,
  });
  const result = adaptViewerHiZLodDrawItems(input(draw));
  assert.equal(result.state, 'ready');
  if (result.state !== 'ready') return;
  const captured = result.buildInput.clusters[0]!.bounds;
  assert.ok(captured.min[0]! <= sourceBounds.min[0]!, 'x minimum must not round inward');
  assert.ok(captured.max[1]! >= sourceBounds.max[1]!, 'y maximum must not round inward');
});
