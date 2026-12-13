import assert from 'node:assert/strict';
import test from 'node:test';
import { prepareViewerFrameVisibility, type ViewerFrameVisibilityInput } from '../src/terra/viewer/viewer-frame-visibility.ts';
import type { ViewerPreparedDrawItem } from '../src/terra/viewer/viewer-scene-draw-stage.ts';

function fixture() {
  const events: string[] = [];
  const prepass = { render(draws: unknown[]) { events.push('ssao ' + draws.length); } };
  const compact = { resources: { setFrustum() { events.push('compact frustum'); } } };
  const cluster = { prepared: { cullInputs: [], updateWorldBounds() { events.push('bounds'); } },
    culling: { updateClusters() { events.push('clusters'); }, setFrustum() { events.push('cluster frustum'); } } };
  const item = { instance: { visible: true, mirrored: false, modelBindGroup: {} },
    material: { alphaMode: 'OPAQUE', hasNormalMap: false, doubleSided: false },
    geometry: { vertexBuffer: {}, indexBuffer: {}, indexCount: 3 } } as unknown as ViewerPreparedDrawItem;
  const m = new Float32Array(16);
  const input = {
    drawItems: [item], ssao: { requested: true, animationActive: false, prepass, initializing: false,
      projection: m, inverseProjection: m, view: m, viewProjection: m,
      release() { events.push('release ssao'); }, ensure() { events.push('ensure ssao'); },
      disableAfterError() { events.push('disable ssao'); }, updateStatus() { events.push('status'); } },
    deforming: false, compactEnabled: true, clusterEnabled: true, compact, cluster, frustumPlanes: [],
    onCompactFailure() { events.push('compact fail'); }, onClusterFailure() { events.push('cluster fail'); },
  } as unknown as ViewerFrameVisibilityInput<ViewerPreparedDrawItem>;
  return { events, input };
}
test('SSAO precedes compact and cluster updates, with static gates', () => {
  const f = fixture();
  assert.deepEqual(prepareViewerFrameVisibility(f.input), { useWorkgroupCompactDraw: true, useClusterDraw: true });
  assert.deepEqual(f.events, ['ssao 1', 'status', 'compact frustum', 'bounds', 'clusters', 'cluster frustum']);
  f.events.length = 0;
  const result = prepareViewerFrameVisibility({ ...f.input, deforming: true, ssao: { ...f.input.ssao, animationActive: true } });
  assert.deepEqual(result, { useWorkgroupCompactDraw: false, useClusterDraw: false });
  assert.deepEqual(f.events, ['release ssao', 'status']);
});
test('failed culling modes independently fall back to direct rendering', () => {
  const f = fixture();
  const result = prepareViewerFrameVisibility({ ...f.input, frustumPlanes: undefined });
  assert.deepEqual(result, { useWorkgroupCompactDraw: false, useClusterDraw: false });
  assert.deepEqual(f.events, ['ssao 1', 'status', 'compact fail', 'cluster fail']);
});
