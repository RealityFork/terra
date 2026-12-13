import assert from 'node:assert/strict';
import test from 'node:test';
import {
  captureViewerAlphaPickRequest,
  isViewerAlphaPickRequestCurrent,
  type ViewerAlphaPickRequestState,
} from '../src/terra/viewer/picking/viewer-alpha-pick-request.ts';

function state(overrides: Partial<ViewerAlphaPickRequestState> = {}): ViewerAlphaPickRequestState {
  return {
    sequence: 4,
    picker: {},
    sceneGeneration: 2,
    drawItems: [],
    enabled: true,
    cursor: [32, 48],
    viewport: { x: 10, y: 20, width: 800, height: 600 },
    inverseViewProjection: new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, 0, 1,
    ]),
    ...overrides,
  };
}

test('accepts a matching alpha-pick request and copies mutable camera values', () => {
  const current = state();
  const stamp = captureViewerAlphaPickRequest(current);
  assert.equal(isViewerAlphaPickRequestCurrent(stamp, current), true);
  (current.inverseViewProjection as Float32Array)[0] = 2;
  assert.equal(isViewerAlphaPickRequestCurrent(stamp, current), false);
});

test('rejects stale requests after mode, sequence, picker, scene, or draw list changes', () => {
  const original = state();
  const stamp = captureViewerAlphaPickRequest(original);
  const stale = [
    { ...original, enabled: false },
    { ...original, sequence: original.sequence + 1 },
    { ...original, picker: {} },
    { ...original, sceneGeneration: original.sceneGeneration + 1 },
    { ...original, drawItems: [] },
  ];
  for (const current of stale) assert.equal(isViewerAlphaPickRequestCurrent(stamp, current), false);
});

test('rejects camera, pointer and viewport changes while lazy decoding is pending', () => {
  const original = state();
  const stamp = captureViewerAlphaPickRequest(original);
  const changedCamera = new Float32Array(original.inverseViewProjection);
  changedCamera[12] = 0.25;
  assert.equal(isViewerAlphaPickRequestCurrent(stamp, {
    ...original,
    inverseViewProjection: changedCamera,
  }), false);
  assert.equal(isViewerAlphaPickRequestCurrent(stamp, {
    ...original,
    cursor: [33, 48],
  }), false);
  assert.equal(isViewerAlphaPickRequestCurrent(stamp, {
    ...original,
    viewport: { ...original.viewport, width: 801 },
  }), false);
});

test('refuses invalid request snapshots before asynchronous work starts', () => {
  assert.throws(() => captureViewerAlphaPickRequest(state({ inverseViewProjection: [1, 2] })), /16 matrix values/);
  const nonFinite = new Float32Array(16);
  nonFinite[7] = Number.NaN;
  assert.throws(() => captureViewerAlphaPickRequest(state({ inverseViewProjection: nonFinite })), /finite matrix values/);
  assert.throws(() => captureViewerAlphaPickRequest(state({ enabled: false })), /active alpha-pick request/);
});
