import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { formatAvailableDrawModes } from '../src/terra/gpu/draw-mode-availability.ts';

const root = new URL('../', import.meta.url);

test('details lists only draw modes whose resources are prepared', () => {
  assert.equal(formatAvailableDrawModes(true, true), 'Direct / Cluster / Workgroup Compact');
  assert.equal(formatAvailableDrawModes(true, false), 'Direct / Cluster');
  assert.equal(formatAvailableDrawModes(false, false), 'Direct');
});

test('viewer uses the cluster stage and reports compact fallback in its existing UI', async () => {
  const viewer = await readFile(new URL('tests/support/terra/viewer/glb-viewer.ts', root), 'utf8');
  const transaction = await readFile(new URL('src/terra/viewer/viewer-scene-build-transaction.ts', root), 'utf8');
  assert.match(viewer, /prepareViewerSceneBuild\(\{/);
  assert.match(transaction, /factories\.transaction\(\{/);
  assert.match(viewer, /commitViewerSceneBuild\(\{/);
  assert.match(transaction, /transaction\.transferClusterOwnership\(\)/);
  assert.match(transaction, /factories\.createClusters\(\{/);
  assert.match(transaction, /await clusters\.prepare\(\)/);
  assert.match(transaction, /clusters\.transferOwnership\(\)/);
  const activation = await readFile(new URL('src/terra/viewer/viewer-scene-activation.ts', root), 'utf8');
  const owner = await readFile(new URL('src/terra/viewer/geometry/viewer-cluster-scene-owner.ts', root), 'utf8');
  assert.match(transaction, /clusterOwner\.install\(\{/);
  assert.match(owner, /prepareViewerSceneClusterActivation\(input\)/);
  assert.match(viewer, /formatViewerSceneLoadReport\(\{/);
  assert.match(activation, /Workgroup compaction unavailable:/);
  assert.match(activation, /Direct\/Cluster modes retained/);
  assert.match(activation, /formatAvailableDrawModes\(input\.clusterAvailable, compactAvailable\)/);
});
test('compact viewer mode shares the existing draw item and releases compact GPU resources', async () => {
  const viewer = await readFile(new URL('tests/support/terra/viewer/glb-viewer.ts', root), 'utf8');
  const geometry = await readFile(new URL('src/terra/viewer/viewer-frame-geometry.ts', root), 'utf8');
  const directFrame = await readFile(new URL('src/terra/viewer/viewer-direct-frame-submission.ts', root), 'utf8');
  assert.match(viewer, /submitViewerDirectFrame\(\{/);
  assert.match(viewer, /compact: useWorkgroupCompactDraw \? clusterOwner\.state\.activeWorkgroupCompactState/);
  assert.match(directFrame, /input\.compact\.encode\(encoder\)/);
  assert.match(directFrame, /encodeViewerFrameGeometry\(input\.makeGeometryInput/);
  assert.match(geometry, /pass\.drawIndexedIndirect\(input\.compact\.resources\.indirectBuffer,\s*0\)/);
  assert.match(viewer, /clusterOwner\.releaseCompact\(geometryFence\(\)\)/);
  assert.match(viewer, /clusterOwner\.retire\(geometryRetirement\)/);
  assert.match(viewer, /additionalBufferBytes/);
});

test('browser A/B fixture verifies imported geometry, GPU indices, pixels and controls', async () => {
  const fixture = await readFile(new URL('tests/support/terra/gltf-workgroup-compaction-browser-test.ts', root), 'utf8');
  assert.match(fixture, /parseAnimatedSceneGLB/);
  assert.match(fixture, /prepareGltfClusterScene/);
  assert.match(fixture, /createClusterIndexWorkgroupCompactionResources/);
  assert.match(fixture, /buildCpuCompactReference/);
  assert.match(fixture, /assertSameGroups/);
  assert.match(fixture, /readTexture/);
  assert.match(fixture, /overflow=0/);
  assert.match(fixture, /all visible/);
  assert.match(fixture, /center only/);
  assert.match(fixture, /Pixel comparisons use separated triangles/);
});

test('browser fixture page documents the tested path and its compute/draw boundary', async () => {
  const html = await readFile(new URL('tests/browser/terra-glb-workgroup-compaction-test.html', root), 'utf8');
  assert.match(html, /gltf-workgroup-compaction-browser-test\.ts/);
  assert.match(html, /two GPU compute passes/);
  assert.match(html, /depth ties/);
});
