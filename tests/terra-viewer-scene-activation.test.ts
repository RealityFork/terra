import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { prepareGltfClusterScene } from '../src/terra/gltf/gltf-cluster-scene.ts';
import { prepareViewerSceneClusterActivation, formatViewerSceneLoadReport } from '../src/terra/viewer/viewer-scene-activation.ts';

test('cluster activation maps imported primitive source indices to borrowed buffers', async () => {
  const bytes = new Uint8Array(await readFile(new URL('./fixtures/public/terra-test.glb', import.meta.url)));
  const parsed = parseStaticSceneGLB(bytes);
  const prepared = prepareGltfClusterScene(parsed);
  const buffers = prepared.primitives.map(() => ({} as GPUBuffer));
  const result = prepareViewerSceneClusterActivation({
    cluster: { prepared, indexBuffers: buffers, culling: {} as any, draws: [] },
    compact: undefined, clusterFailureReason: '', compactFailureReason: 'no compaction',
  });
  assert.equal(result.sceneIdentity, prepared);
  assert.ok(result.adapter);
  assert.equal(result.hiz?.disabled, false);
  for (let index = 0; index < prepared.primitives.length; index += 1) {
    assert.equal(result.indexBuffers?.get(prepared.primitives[index]!.sourcePrimitiveIndex), buffers[index]);
  }
  assert.match(result.compactUnavailableReason, /no compaction/);
});

test('scene report preserves unavailable cluster as status and describes actual counts', () => {
  const report = formatViewerSceneLoadReport({
    fileName: 'scene.glb', primitives: new Set([{ meshIndex: 1, primitiveIndex: 2, name: 'part' } as any]),
    materialCount: 2, animationCount: 0, instanceCount: 2, visibleInstanceCount: 1, skippedSingularInstanceCount: 1,
    transparentDrawCount: 1, transparencyLimitations: 'sort limitation', generatedTangentPrimitiveCount: 0,
    sceneHasSkins: false, sceneHasMorphTargets: false, activeMorphHasAnimation: false, hasClip: false,
    skinningPnCount: 0, skinningPntCount: 0, morphDeformerCount: 0, clusterAvailable: false,
    clusterUnavailableReason: 'Direct rendering retained. Cluster culling unavailable: blocked',
    compactUnavailableReason: 'compact unavailable',
    bounds: { center: [1, 2, 3], radius: 4, min: new Float64Array(3), max: new Float64Array(3) },
    csmUnavailableReason: 'no CSM',
  });
  assert.match(report.details, /mesh 1 \/ primitive 2 \(part\)/);
  assert.match(report.details, /Transparent draw items: 1/);
  assert.match(report.details, /Bounds center: 1.000, 2.000, 3.000/);
  assert.match(report.status, /Skipped 1 singular instance/);
  assert.match(report.status, /\nDirect rendering retained/);
});
