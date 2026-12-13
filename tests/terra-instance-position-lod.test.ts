import assert from 'node:assert/strict';
import test from 'node:test';
import { prepareViewerPositionOnlyLods } from '../src/terra/viewer/geometry/viewer-position-lod.ts';
import {
  PerInstancePositionLodSelector,
  transformLocalSphereToCamera,
} from '../src/terra/geometry/instance-position-lod.ts';

function grid(size: number) {
  const positions = new Float32Array(size * size * 3);
  const indices: number[] = [];
  for (let y = 0; y < size; y += 1) for (let x = 0; x < size; x += 1) {
    const i = (y * size + x) * 3;
    positions[i] = x - (size - 1) / 2;
    positions[i + 1] = y - (size - 1) / 2;
    positions[i + 2] = 0.25 * Math.sin(x * 0.8) * Math.cos(y * 0.7);
  }
  for (let y = 0; y < size - 1; y += 1) for (let x = 0; x < size - 1; x += 1) {
    const a = y * size + x, b = a + 1, d = a + size, c = d + 1;
    indices.push(a, b, c, a, c, d);
  }
  const primitive = {
    mode: 4,
    positions,
    indices: new Uint32Array(indices),
    normals: null,
    attributes: { POSITION: { count: size * size, componentsPerElement: 3 } },
  };
  const result = prepareViewerPositionOnlyLods(primitive, {
    isStatic: true, hasSkin: false, hasMorphTargets: false,
  }, [73, 49, 24]);
  assert.equal(result.status, 'prepared');
  if (result.status !== 'prepared') throw new Error(result.detail);
  return result.prepared;
}

function translateZ(depth: number): Float32Array {
  const matrix = new Float32Array(16);
  matrix[0] = matrix[5] = matrix[10] = matrix[15] = 1;
  matrix[14] = -depth;
  return matrix;
}

const camera = {
  verticalFovRadians: Math.PI / 3,
  viewportHeightPixels: 600,
  nearPlane: 0.1,
};

test('independent instances at different camera depths choose different LODs', () => {
  const prepared = grid(8);
  const sphere = { center: [0, 0, 0] as const, radius: 5 };
  const probe = new PerInstancePositionLodSelector();
  const nearError = probe.select(prepared, sphere, translateZ(12), camera, { pixelTolerance: 1e9 }).selection.screenSpaceErrorBound;
  const farError = probe.select(prepared, sphere, translateZ(180), camera, { pixelTolerance: 1e9 }).selection.screenSpaceErrorBound;
  assert.ok(nearError > farError);
  const tolerance = Math.sqrt(nearError * farError);
  const coarseNear = new PerInstancePositionLodSelector();
  const coarseFar = new PerInstancePositionLodSelector();
  const near = coarseNear.select(prepared, sphere, translateZ(12), camera, { pixelTolerance: tolerance });
  const far = coarseFar.select(prepared, sphere, translateZ(180), camera, { pixelTolerance: tolerance });
  assert.ok(near.level.triangleCount > far.level.triangleCount);
  assert.equal(near.resetPreviousLevel, false);
  assert.equal(far.resetPreviousLevel, false);
});

test('animated modelView matrix is consumed on every selection', () => {
  const prepared = grid(8);
  const selector = new PerInstancePositionLodSelector();
  const sphere = { center: [0, 0, 0] as const, radius: 5 };
  const first = selector.select(prepared, sphere, translateZ(12), camera, { pixelTolerance: 4 });
  const movedMatrix = translateZ(180);
  const moved = selector.select(prepared, sphere, movedMatrix, camera, { pixelTolerance: 4 });
  assert.ok(moved.level.triangleCount <= first.level.triangleCount);
  assert.ok(moved.selection.screenSpaceErrorBound <= first.selection.screenSpaceErrorBound);
});

test('rigid Float32 camera rotation keeps local sphere radius close to its true radius', () => {
  const angle = 0.731;
  const cosine = Math.fround(Math.cos(angle));
  const sine = Math.fround(Math.sin(angle));
  const rotation = new Float32Array([
    cosine, sine, 0, 0,
    -sine, cosine, 0, 0,
    0, 0, 1, 0,
    0, 0, -20, 1,
  ]);
  const transformed = transformLocalSphereToCamera({ center: [0, 0, 0], radius: 2 }, rotation);
  assert.ok(transformed.conservativeMaxStretch >= 1);
  assert.ok(transformed.conservativeMaxStretch < 1.00001);
  assert.ok(transformed.sphere.radius < 2.00003);
  assert.equal(transformed.sphere.centerDepth, 20);
});

test('uniform mild scale keeps the tighter existing bound when the Gram candidate is looser', () => {
  const scale = Math.fround(1.1);
  const transform = new Float32Array([
    scale, 0, 0, 0,
    0, scale, 0, 0,
    0, 0, scale, 0,
    0, 0, -10, 1,
  ]);
  const transformed = transformLocalSphereToCamera({ center: [0, 0, 0], radius: 1 }, transform);
  assert.ok(transformed.conservativeMaxStretch >= scale);
  assert.ok(transformed.conservativeMaxStretch <= scale * (1 + Number.EPSILON * 40));
});

test('signed, nonuniform and sheared transforms have a conservative stretch and transformed center', () => {
  const shear = new Float32Array([
    -2, 0, 0, 0,
    1.5, 3, 0, 0,
    0.25, 0.5, 0.5, 0,
    4, 5, -10, 1,
  ]);
  const transformed = transformLocalSphereToCamera({
    center: [1, 2, 3],
    radius: 2,
  }, shear);
  assert.deepEqual(
    [transformed.sphere.centerX, transformed.sphere.centerY, transformed.sphere.centerDepth],
    [5.75, 12.5, 8.5],
  );
  for (const vector of [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, -2, 0.5]]) {
    const [x, y, z] = vector;
    const length = Math.hypot(
      shear[0]! * x + shear[4]! * y + shear[8]! * z,
      shear[1]! * x + shear[5]! * y + shear[9]! * z,
      shear[2]! * x + shear[6]! * y + shear[10]! * z,
    );
    assert.ok(length <= transformed.conservativeMaxStretch * Math.hypot(x, y, z) + 1e-10);
  }
  assert.ok(transformed.sphere.radius >= 2 * transformed.conservativeMaxStretch);
});

test('random signed affine matrices keep the spectral stretch bound conservative across scales', () => {
  let state = 0x6d2b79f5;
  const random = (): number => {
    state = (Math.imul(state ^ (state >>> 15), state | 1) + 0x6d2b79f5) | 0;
    state ^= state + Math.imul(state ^ (state >>> 7), state | 61);
    return ((state ^ (state >>> 14)) >>> 0) / 0x1_0000_0000;
  };
  const exponents = [-320, -200, -120, -40, 0, 40, 120, 200];
  for (let trial = 0; trial < 280; trial += 1) {
    const scale = 10 ** exponents[trial % exponents.length]!;
    const matrix = new Array<number>(16).fill(0);
    for (const index of [0, 1, 2, 4, 5, 6, 8, 9, 10]) {
      matrix[index] = (random() * 2 - 1) * scale;
    }
    matrix[15] = 1;
    const transformed = transformLocalSphereToCamera({ center: [0, 0, 0], radius: 1 }, matrix);
    for (let sample = 0; sample < 12; sample += 1) {
      const vector = [random() * 2 - 1, random() * 2 - 1, random() * 2 - 1];
      const length = Math.hypot(...vector);
      const [x, y, z] = vector.map((component) => component / length);
      const transformedLength = Math.hypot(
        matrix[0]! * x + matrix[4]! * y + matrix[8]! * z,
        matrix[1]! * x + matrix[5]! * y + matrix[9]! * z,
        matrix[2]! * x + matrix[6]! * y + matrix[10]! * z,
      );
      assert.ok(
        transformedLength <= transformed.conservativeMaxStretch * (1 + 1e-12),
        `trial=${trial}, sample=${sample}, scale=${scale}`,
      );
    }
  }
});

test('transformed sphere includes center arithmetic error for large offsets', () => {
  let state = 0x13579bdf;
  const random = (): number => {
    state = (Math.imul(state ^ (state >>> 16), state | 1) + 0x6d2b79f5) | 0;
    state ^= state + Math.imul(state ^ (state >>> 7), state | 61);
    return ((state ^ (state >>> 14)) >>> 0) / 0x1_0000_0000;
  };
  for (let trial = 0; trial < 180; trial += 1) {
    const magnitude = 10 ** (trial % 9 * 30 - 120);
    const matrix = new Array<number>(16).fill(0);
    for (const index of [0, 1, 2, 4, 5, 6, 8, 9, 10]) {
      matrix[index] = (random() * 2 - 1) * 0.04;
    }
    matrix[15] = 1;
    matrix[12] = (random() * 2 - 1) * magnitude;
    matrix[13] = (random() * 2 - 1) * magnitude;
    matrix[14] = (random() * 2 - 1) * magnitude;
    const center = [
      (random() * 2 - 1) * magnitude,
      (random() * 2 - 1) * magnitude,
      (random() * 2 - 1) * magnitude,
    ];
    const localRadius = magnitude * 1e-15;
    const transformed = transformLocalSphereToCamera({ center, radius: localRadius }, matrix);
    for (let sample = 0; sample < 8; sample += 1) {
      const direction = [random() * 2 - 1, random() * 2 - 1, random() * 2 - 1];
      const length = Math.hypot(...direction);
      const point = center.map((value, axis) => value + direction[axis]! / length * localRadius);
      const cameraPoint = [
        matrix[0]! * point[0]! + matrix[4]! * point[1]! + matrix[8]! * point[2]! + matrix[12]!,
        matrix[1]! * point[0]! + matrix[5]! * point[1]! + matrix[9]! * point[2]! + matrix[13]!,
        matrix[2]! * point[0]! + matrix[6]! * point[1]! + matrix[10]! * point[2]! + matrix[14]!,
      ];
      const distance = Math.hypot(
        cameraPoint[0]! - transformed.sphere.centerX,
        cameraPoint[1]! - transformed.sphere.centerY,
        cameraPoint[2]! + transformed.sphere.centerDepth,
      );
      assert.ok(distance <= transformed.sphere.radius * (1 + 1e-12), `trial=${trial}, sample=${sample}`);
    }
  }
});

test('zero-scale singular affine transform has zero stretch and remains finite', () => {
  const zeroScale = new Array<number>(16).fill(0);
  zeroScale[15] = 1;
  const transformed = transformLocalSphereToCamera({ center: [2, -3, 4], radius: 5 }, zeroScale);
  assert.equal(transformed.conservativeMaxStretch, 0);
  assert.ok(Number.isFinite(transformed.sphere.radius));
  assert.equal(transformed.sphere.centerDepth, 0);
});

test('rejects non-affine matrices even when projective terms are small', () => {
  const almostAffine = translateZ(10);
  almostAffine[3] = 1e-7;
  assert.throws(
    () => transformLocalSphereToCamera({ center: [1e8, 0, 0], radius: 1 }, almostAffine),
    /must be affine/,
  );
});

test('near-plane crossing chooses source and a changed LOD set resets previous-level state', () => {
  const prepared = grid(8);
  const selector = new PerInstancePositionLodSelector();
  const sphere = { center: [0, 0, 0] as const, radius: 5 };
  const coarse = selector.select(prepared, sphere, translateZ(20), camera, { pixelTolerance: 1e9 });
  assert.ok(coarse.selection.levelIndex > 0);
  const crossing = selector.select(prepared, sphere, translateZ(4.9), camera, { pixelTolerance: 1e9 });
  assert.equal(crossing.selection.levelIndex, 0);
  assert.equal(crossing.selection.nearPlaneUnbounded, true);
  selector.select(prepared, sphere, translateZ(180), camera, { pixelTolerance: 1e9 });

  const sourceOnly = prepareViewerPositionOnlyLods({
    mode: 4,
    positions: new Float32Array([
      -1, -1, 0, 1, -1, 0,
      -1, 1, 0, 1, 1, 0,
    ]),
    indices: new Uint32Array([0, 1, 3, 0, 3, 2]),
    normals: null,
    attributes: { POSITION: { count: 4, componentsPerElement: 3 } },
  }, { isStatic: true, hasSkin: false, hasMorphTargets: false }, [0]);
  assert.equal(sourceOnly.status, 'fallback');
  if (sourceOnly.status !== 'fallback' || !sourceOnly.prepared) throw new Error('expected source-only replacement set');
  const reset = selector.select(sourceOnly.prepared, sphere, translateZ(180), camera, { pixelTolerance: 1e9 });
  assert.equal(reset.resetPreviousLevel, true);
  assert.equal(reset.selection.levelIndex, 0);
});
