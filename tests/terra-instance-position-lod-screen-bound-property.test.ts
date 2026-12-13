import assert from 'node:assert/strict';
import test from 'node:test';
import { mat4 } from '../src/math.ts';
import { adaptAttributeAwareLodSet } from '../src/terra/geometry/attribute-aware-instance-lod.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { PerInstancePositionLodSelector } from '../src/terra/geometry/instance-position-lod.ts';
import { buildSharedAttributeAwareLodGlb } from './terra-attribute-aware-lod-import-fixture.ts';

type Matrix = Float32Array;

function matrixFromColumns(
  x: readonly [number, number, number],
  y: readonly [number, number, number],
  z: readonly [number, number, number],
  translation: readonly [number, number, number],
): Matrix {
  return new Float32Array([
    x[0], x[1], x[2], 0,
    y[0], y[1], y[2], 0,
    z[0], z[1], z[2], 0,
    translation[0], translation[1], translation[2], 1,
  ]);
}

function transformPoint(matrix: ArrayLike<number>, point: readonly [number, number, number]): [number, number, number] {
  const [x, y, z] = point;
  return [
    matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]!,
    matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]!,
    matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]!,
  ];
}

function projectPixel(
  point: readonly [number, number, number],
  fov: number,
  height: number,
  aspect: number,
): [number, number] {
  const depth = -point[2];
  assert.ok(depth > 0);
  const focal = height / (2 * Math.tan(fov / 2));
  const width = height * aspect;
  return [width / 2 + focal * point[0] / depth, height / 2 - focal * point[1] / depth];
}

function randomSource(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state ^ (state >>> 15), state | 1) + 0x6d2b79f5) | 0;
    state ^= state + Math.imul(state ^ (state >>> 7), state | 61);
    return ((state ^ (state >>> 14)) >>> 0) / 0x1_0000_0000;
  };
}

function sampleUnit(random: () => number): [number, number, number] {
  for (;;) {
    const vector: [number, number, number] = [random() * 2 - 1, random() * 2 - 1, random() * 2 - 1];
    const length = Math.hypot(...vector);
    if (length > 1e-6 && length <= 1) return vector.map((value) => value / length) as [number, number, number];
  }
}

function sourceRadius(positions: Float32Array): number {
  let radius = 0;
  for (let index = 0; index < positions.length; index += 3) {
    radius = Math.max(radius, Math.hypot(positions[index]!, positions[index + 1]!, positions[index + 2]!));
  }
  return radius;
}

test('screen-space LOD bounds contain projected displacement under signed nonuniform scale and shear', () => {
  const imported = parseAnimatedSceneGLB(buildSharedAttributeAwareLodGlb());
  const primitive = imported.primitives[0]!;
  const prepared = prepareAttributeAwareLods(adaptStaticPrimitiveForAttributeAwareLod(primitive), {
    targetTriangleCounts: [220, 180, 120, 60],
  });
  assert.ok(prepared.levels.length >= 2);
  const selectorSet = adaptAttributeAwareLodSet(prepared);
  const sphere = { center: [0, 0, 0] as const, radius: sourceRadius(primitive.positions) };

  const modelWorldMatrices = [
    matrixFromColumns([-0.75, 0.2, 0.08], [0.45, 1.8, 0.35], [0.1, -0.3, 0.5], [3, -2, -55]),
    matrixFromColumns([2, 0.2, -0.1], [0.7, 0.35, 0.2], [-0.3, 0.5, -1.1], [-4, 3, -110]),
    matrixFromColumns([-0.4, 0, 0], [0.3, 2.6, 0], [0.7, 0.2, 0.9], [8, -5, -80]),
    matrixFromColumns([1.2, 0.4, -0.3], [-0.25, 0.7, 0.5], [0.45, -0.6, 1.5], [-12, 6, -140]),
  ];
  const cameras = [
    { fov: 0.48, height: 180, aspect: 0.65, near: 0.05, eye: [0, 0, 0] as const, focus: [0, 0, -1] as const },
    { fov: 0.85, height: 720, aspect: 1.4, near: 0.2, eye: [2, -1, 1] as const, focus: [1, 0, -20] as const },
    { fov: 1.55, height: 1440, aspect: 2.1, near: 1.5, eye: [-3, 2, 0] as const, focus: [-3, 2, -1] as const },
  ];

  let caseNumber = 0;
  for (const modelWorld of modelWorldMatrices) {
    for (const viewCase of cameras) {
      const view = mat4.create();
      mat4.lookAt(view, viewCase.eye, viewCase.focus, [0, 1, 0]);
      const modelView = mat4.create();
      mat4.multiply(modelView, view, modelWorld);
      const camera = {
        verticalFovRadians: viewCase.fov,
        viewportHeightPixels: viewCase.height,
        nearPlane: viewCase.near,
      };
      const selected = new PerInstancePositionLodSelector().select(
        selectorSet,
        sphere,
        modelView,
        camera,
        { pixelTolerance: 1e12 },
      );
      assert.ok(selected.selection.levelIndex > 0, 'test case must select a reduced level');
      assert.ok(Number.isFinite(selected.selection.screenSpaceErrorBound));
      assert.ok(selected.selection.screenSpaceErrorBound <= selected.selection.pixelTolerance);

      const localError = selected.selection.suppliedErrorBound;
      const worldError = selected.selection.worldSpaceErrorBound;
      const random = randomSource(0xa341316c + caseNumber * 31);
      for (let sample = 0; sample < 120; sample += 1) {
        const radius = sphere.radius * Math.cbrt(random());
        const direction = sampleUnit(random);
        const sourceLocal: [number, number, number] = [
          direction[0] * radius,
          direction[1] * radius,
          direction[2] * radius,
        ];
        const displacement = sampleUnit(random);
        const distance = localError * Math.cbrt(random());
        const lodLocal: [number, number, number] = [
          sourceLocal[0] + displacement[0] * distance,
          sourceLocal[1] + displacement[1] * distance,
          sourceLocal[2] + displacement[2] * distance,
        ];
        const sourceCamera = transformPoint(modelView, sourceLocal);
        const lodCamera = transformPoint(modelView, lodLocal);
        const sourcePixel = projectPixel(sourceCamera, viewCase.fov, viewCase.height, viewCase.aspect);
        const lodPixel = projectPixel(lodCamera, viewCase.fov, viewCase.height, viewCase.aspect);
        const sourceDepth = -sourceCamera[2];
        const lodDepth = -lodCamera[2];
        // This finite-bound path is only meaningful when the whole expanded
        // sphere is beyond near; each sampled correspondence must satisfy that.
        assert.ok(sourceDepth > viewCase.near && lodDepth > viewCase.near);
        const observedPixels = Math.hypot(sourcePixel[0] - lodPixel[0], sourcePixel[1] - lodPixel[1]);
        assert.ok(
          observedPixels <= selected.selection.screenSpaceErrorBound * (1 + 2e-10) + 2e-8,
          `case=${caseNumber} sample=${sample} observed=${observedPixels} bound=${selected.selection.screenSpaceErrorBound} e=${localError} worldE=${worldError}`,
        );
      }
      assert.ok(worldError >= localError * (1 - 1e-12));
      caseNumber += 1;
    }
  }
  assert.equal(caseNumber, modelWorldMatrices.length * cameras.length);
});

test('near-plane crossing under a large sheared scale never selects a reduced LOD', () => {
  const imported = parseAnimatedSceneGLB(buildSharedAttributeAwareLodGlb());
  const primitive = imported.primitives[0]!;
  const prepared = prepareAttributeAwareLods(adaptStaticPrimitiveForAttributeAwareLod(primitive), {
    targetTriangleCounts: [220, 180, 120, 60],
  });
  const selectorSet = adaptAttributeAwareLodSet(prepared);
  const sphere = { center: [0, 0, 0] as const, radius: sourceRadius(primitive.positions) };
  const modelView = matrixFromColumns(
    [-2, 0, 0],
    [1.5, 3, 0],
    [0.25, 0.5, 0.5],
    [0, 0, -9],
  );
  const selected = new PerInstancePositionLodSelector().select(
    selectorSet,
    sphere,
    modelView,
    { verticalFovRadians: 0.6, viewportHeightPixels: 1080, nearPlane: 0.1 },
    { pixelTolerance: 1e9 },
  );
  assert.equal(selected.selection.levelIndex, 0);
  assert.equal(selected.selection.screenSpaceErrorBound, 0);
  assert.equal(selected.selection.nearPlaneUnbounded, true);
});
