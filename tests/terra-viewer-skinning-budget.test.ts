import assert from 'node:assert/strict';
import test from 'node:test';
import { createViewerSkinningGlbFixture } from './support/terra/fixtures/viewer-skinning-glb-fixture.ts';
import { parseSkinnedSceneGLB } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';
import {
  createViewerSkinningBudgetInput,
  estimateViewerSkinningSceneBudget,
  ViewerSkinningBudgetError,
} from '../src/terra/viewer/animation/viewer-skinning-budget.ts';

const primitives = [{ id: 'mesh0/primitive0', vertexCount: 4, indexCount: 6, hasTexcoords0: true }];
const skins = [{ id: 'skin0', jointCount: 2 }];

test('estimates one skin instance from owned source, pose, snapshot, staging and GPU buffers', () => {
  const estimate = estimateViewerSkinningSceneBudget(primitives, skins, [
    { skinId: 'skin0', primitiveIds: ['mesh0/primitive0'] },
  ]);
  assert.deepEqual(estimate, {
    sourceCpuBytes: 576,
    deformerSnapshotCpuBytes: 264,
    poseAndInverseBindCpuBytes: 640,
    peakPackedStagingCpuBytes: 64,
    cpuBytes: 1544,
    sourceGeometryGpuBytes: 280,
    deformerGpuBytes: 596,
    gpuBytes: 876,
    deformerCount: 1,
  });
});

test('shares source geometry once but budgets palettes and deformers per instance', () => {
  const estimate = estimateViewerSkinningSceneBudget(primitives, skins, [
    { skinId: 'skin0', primitiveIds: ['mesh0/primitive0'] },
    { skinId: 'skin0', primitiveIds: ['mesh0/primitive0'] },
  ]);
  assert.equal(estimate.sourceCpuBytes, 576);
  assert.equal(estimate.sourceGeometryGpuBytes, 280);
  assert.equal(estimate.deformerSnapshotCpuBytes, 528);
  assert.equal(estimate.poseAndInverseBindCpuBytes, 1152);
  assert.equal(estimate.deformerGpuBytes, 1192);
  assert.equal(estimate.gpuBytes, 1472);
  assert.equal(estimate.deformerCount, 2);
});

test('rejects a per-deformer snapshot over its limit before GPU setup', () => {
  assert.throws(
    () => estimateViewerSkinningSceneBudget(
      primitives,
      skins,
      [{ skinId: 'skin0', primitiveIds: ['mesh0/primitive0'] }],
      { maxDeformerSnapshotBytes: 263 },
    ),
    ViewerSkinningBudgetError,
  );
});

test('rejects aggregate CPU and GPU caps', () => {
  assert.throws(
    () => estimateViewerSkinningSceneBudget(primitives, skins, [
      { skinId: 'skin0', primitiveIds: ['mesh0/primitive0'] },
    ], { maxCpuBytes: 1543 }),
    /CPU payload exceeds/,
  );
  assert.throws(
    () => estimateViewerSkinningSceneBudget(primitives, skins, [
      { skinId: 'skin0', primitiveIds: ['mesh0/primitive0'] },
    ], { maxGpuBytes: 875 }),
    /GPU buffers exceed/,
  );
});

test('rejects sparse, duplicate and unresolved scene records', () => {
  const sparse = new Array(1);
  assert.throws(
    () => estimateViewerSkinningSceneBudget(sparse, skins, [
      { skinId: 'skin0', primitiveIds: ['mesh0/primitive0'] },
    ]),
    /must not be sparse/,
  );
  assert.throws(
    () => estimateViewerSkinningSceneBudget(
      [{ ...primitives[0]!, id: 'duplicate' }, { ...primitives[0]!, id: 'duplicate' }],
      skins,
      [{ skinId: 'skin0', primitiveIds: ['duplicate'] }],
    ),
    /primitive IDs must be unique/,
  );
  assert.throws(
    () => estimateViewerSkinningSceneBudget(primitives, skins, [
      { skinId: 'missing', primitiveIds: ['mesh0/primitive0'] },
    ]),
    /unknown skin/,
  );
  assert.throws(
    () => estimateViewerSkinningSceneBudget(primitives, skins, [
      { skinId: 'skin0', primitiveIds: ['missing'] },
    ]),
    /unknown primitive/,
  );
  assert.throws(
    () => estimateViewerSkinningSceneBudget(primitives, skins, [
      { skinId: 'skin0', primitiveIds: ['mesh0/primitive0', 'mesh0/primitive0'] },
    ]),
    /must be unique/,
  );
});

test('rejects malformed counts and invalid limits', () => {
  assert.throws(
    () => estimateViewerSkinningSceneBudget([{ id: 'x', vertexCount: 0, indexCount: 3, hasTexcoords0: false }], skins, [
      { skinId: 'skin0', primitiveIds: ['x'] },
    ]),
    /vertexCount must be a positive safe integer/,
  );
  assert.throws(
    () => estimateViewerSkinningSceneBudget(primitives, skins, [
      { skinId: 'skin0', primitiveIds: ['mesh0/primitive0'] },
    ], { maxCpuBytes: -1 }),
    /maxCpuBytes must be a nonnegative safe integer/,
  );
});

test('maps the production two-instance skinned GLB to one shared source and two deformers', () => {
  const scene = parseSkinnedSceneGLB(createViewerSkinningGlbFixture());
  const input = createViewerSkinningBudgetInput(scene);
  assert.equal(input.primitives.length, 1);
  assert.equal(input.instances.length, 2);
  assert.equal(input.instances[0]!.primitiveIds[0], input.instances[1]!.primitiveIds[0]);
  const estimate = estimateViewerSkinningSceneBudget(input.primitives, input.skins, input.instances);
  assert.equal(estimate.deformerCount, 2);
  assert.equal(estimate.sourceGeometryGpuBytes, input.primitives[0]!.vertexCount * 64 + input.primitives[0]!.indexCount * 4);
  assert.equal(estimate.poseAndInverseBindCpuBytes, 128 + 2 * input.skins[0]!.jointCount * 256);
});
