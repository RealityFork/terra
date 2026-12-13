import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ViewerHiZOccluderSelectionCache,
  type ViewerHiZOccluderSelectionCacheInput,
} from '../src/terra/viewer/geometry/viewer-hiz-occluder-selection-cache.ts';
import { ViewerHiZOccluderSelectionError } from '../src/terra/viewer/geometry/viewer-hiz-occluder-selection.ts';
import type { ViewerHiZOccluderCandidate } from '../src/terra/viewer/geometry/viewer-hiz-occluder-selection.ts';
import type { ViewerHiZStaticDepthDraw } from '../src/terra/viewer/geometry/viewer-hiz-depth-prepass.ts';

const identity = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);
const scene = {};
const device = {};
const options = {
  viewportWidth: 100,
  viewportHeight: 100,
  minProjectedAreaPixels: 0,
  maxSelectedDraws: 1,
  maxSelectedTriangles: 100,
};

function draw(indexCount = 6, patch: Partial<ViewerHiZStaticDepthDraw> = {}): ViewerHiZStaticDepthDraw {
  return {
    visible: true,
    alphaMode: 'OPAQUE',
    doubleSided: true,
    vertexBuffer: {} as GPUBuffer,
    indexBuffer: {} as GPUBuffer,
    indexFormat: 'uint32',
    indexCount,
    modelMatrix: Float32Array.from(identity),
    ...patch,
  };
}

function candidate(drawValue: ViewerHiZStaticDepthDraw, halfExtent: number): ViewerHiZOccluderCandidate {
  return {
    draw: drawValue,
    worldBounds: {
      min: [-halfExtent, -halfExtent, 0.3],
      max: [halfExtent, halfExtent, 0.6],
    },
  };
}

function input(
  candidates: readonly ViewerHiZOccluderCandidate[],
  patch: Partial<ViewerHiZOccluderSelectionCacheInput> = {},
): ViewerHiZOccluderSelectionCacheInput {
  return {
    sceneIdentity: scene,
    deviceIdentity: device,
    geometryGeneration: 0,
    frameNumber: 0,
    refreshIntervalFrames: 100,
    candidates,
    clipFromWorld: identity,
    options,
    ...patch,
  };
}

test('reuses ranking through the interval, but only references current draw objects', () => {
  const firstDraw = draw();
  const secondDraw = draw();
  const candidates = [candidate(firstDraw, 0.8), candidate(secondDraw, 0.3)];
  const cache = new ViewerHiZOccluderSelectionCache();

  const initial = cache.select(input(candidates, { refreshIntervalFrames: 2 }));
  assert.equal(initial.refreshed, true);
  assert.equal(initial.selection.draws[0], firstDraw);

  candidates[0] = candidate(firstDraw, 0.2);
  candidates[1] = candidate(secondDraw, 0.9);
  const reused = cache.select(input(candidates, { frameNumber: 1, refreshIntervalFrames: 2 }));
  assert.equal(reused.refreshed, false);
  assert.equal(reused.ageFrames, 1);
  assert.equal(reused.selection, initial.selection);
  assert.equal(reused.selection.draws[0], candidates[0]!.draw);
  assert.equal(reused.selection.draws.includes(secondDraw), false);

  const refreshed = cache.select(input(candidates, { frameNumber: 2, refreshIntervalFrames: 2 }));
  assert.equal(refreshed.refreshed, true);
  assert.equal(refreshed.selection.draws[0], secondDraw);
  cache.dispose();
});

test('scene, device, generation, draw metadata, and selection option changes invalidate', () => {
  const cache = new ViewerHiZOccluderSelectionCache();
  let candidates = [candidate(draw(), 0.7)];
  let result = cache.select(input(candidates, { frameNumber: 0 }));
  assert.equal(result.refreshed, true);
  result = cache.select(input(candidates, { frameNumber: 1 }));
  assert.equal(result.refreshed, false);

  const scene2 = {};
  result = cache.select(input(candidates, { frameNumber: 2, sceneIdentity: scene2 }));
  assert.equal(result.refreshed, true);
  const device2 = {};
  result = cache.select(input(candidates, { frameNumber: 3, sceneIdentity: scene2, deviceIdentity: device2 }));
  assert.equal(result.refreshed, true);
  result = cache.select(input(candidates, {
    frameNumber: 4,
    sceneIdentity: scene2,
    deviceIdentity: device2,
    geometryGeneration: 1,
  }));
  assert.equal(result.refreshed, true);

  const replacement = draw();
  candidates = [candidate(replacement, 0.7)];
  result = cache.select(input(candidates, {
    frameNumber: 5,
    sceneIdentity: scene2,
    deviceIdentity: device2,
    geometryGeneration: 1,
  }));
  assert.equal(result.refreshed, true);

  replacement.indexCount = 9;
  result = cache.select(input(candidates, {
    frameNumber: 6,
    sceneIdentity: scene2,
    deviceIdentity: device2,
    geometryGeneration: 1,
  }));
  assert.equal(result.refreshed, true);

  result = cache.select(input(candidates, {
    frameNumber: 7,
    sceneIdentity: scene2,
    deviceIdentity: device2,
    geometryGeneration: 1,
    options: { ...options, viewportWidth: 120 },
  }));
  assert.equal(result.refreshed, true);

  cache.invalidate();
  result = cache.select(input(candidates, {
    frameNumber: 8,
    sceneIdentity: scene2,
    deviceIdentity: device2,
    geometryGeneration: 1,
  }));
  assert.equal(result.refreshed, true);
  cache.dispose();
});

test('material/visibility and malformed current matrices never survive a cache hit', () => {
  const cache = new ViewerHiZOccluderSelectionCache();
  const first = draw();
  const second = draw();
  const candidates = [candidate(first, 0.8), candidate(second, 0.7)];
  const initial = cache.select(input(candidates, { refreshIntervalFrames: 10 }));
  assert.equal(initial.selection.draws[0], first);

  first.alphaMode = 'BLEND';
  const materialChanged = cache.select(input(candidates, { frameNumber: 1, refreshIntervalFrames: 10 }));
  assert.equal(materialChanged.refreshed, true);
  assert.equal(materialChanged.selection.draws[0], second);
  assert.equal(materialChanged.selection.draws.includes(first), false);

  second.modelMatrix[0] = Number.NaN;
  const invalidMatrix = cache.select(input(candidates, { frameNumber: 1, refreshIntervalFrames: 10 }));
  assert.equal(invalidMatrix.refreshed, true);
  assert.equal(invalidMatrix.selection.draws.length, 0);
  cache.dispose();
});

test('a malformed current camera transform cannot reuse an earlier subset', () => {
  const cache = new ViewerHiZOccluderSelectionCache();
  const candidates = [candidate(draw(), 0.6)];
  const clip = Float32Array.from(identity);
  const initial = cache.select(input(candidates, { clipFromWorld: clip, refreshIntervalFrames: 10 }));
  assert.equal(initial.selection.draws.length, 1);

  clip[0] = Number.NaN;
  const malformed = cache.select(input(candidates, {
    frameNumber: 1,
    clipFromWorld: clip,
    refreshIntervalFrames: 10,
  }));
  assert.equal(malformed.refreshed, true);
  assert.equal(malformed.selection.draws.length, 0);

  clip[0] = 1;
  const restored = cache.select(input(candidates, {
    frameNumber: 1,
    clipFromWorld: clip,
    refreshIntervalFrames: 10,
  }));
  assert.equal(restored.refreshed, true);
  assert.equal(restored.selection.draws.length, 1);
  cache.dispose();
});

test('frame rewind refreshes, cache limits are validated, and disposed cache rejects use', () => {
  const cache = new ViewerHiZOccluderSelectionCache();
  const candidates = [candidate(draw(), 0.6)];
  assert.equal(cache.select(input(candidates, { frameNumber: 5 })).refreshed, true);
  assert.equal(cache.select(input(candidates, { frameNumber: 2 })).refreshed, true);
  assert.throws(() => cache.select(input(candidates, { refreshIntervalFrames: 0 })), ViewerHiZOccluderSelectionError);
  assert.throws(() => cache.select(input(candidates, { sceneIdentity: null as unknown as object })), ViewerHiZOccluderSelectionError);
  cache.dispose();
  assert.throws(() => cache.select(input(candidates)), ViewerHiZOccluderSelectionError);
});
