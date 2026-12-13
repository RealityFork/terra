import assert from 'node:assert/strict';
import test from 'node:test';
import {
  preparePositionLodSet,
  selectPreparedPositionLod,
  PositionLodPreparationError,
  choosePositionLodErrorBound,
} from '../src/terra/geometry/mesh-lod-preparation.ts';
import { simplifyIndexedMesh } from '../src/terra/geometry/mesh-simplify.ts';
import { representativeDisplacementBound } from '../src/terra/geometry/mesh-simplify-representative-bound.ts';

function grid(size: number): { positions: Float32Array; indices: Uint32Array } {
  const positions = new Float32Array(size * size * 3);
  const indices: number[] = [];
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      const vertex = y * size + x;
      positions[vertex * 3] = x;
      positions[vertex * 3 + 1] = y;
    }
  }
  for (let y = 0; y < size - 1; y += 1) {
    for (let x = 0; x < size - 1; x += 1) {
      const a = y * size + x;
      const b = a + 1;
      const d = (y + 1) * size + x;
      const c = d + 1;
      indices.push(a, b, c, a, c, d);
    }
  }
  return { positions, indices: new Uint32Array(indices) };
}

function roughHeightGrid(size: number): { positions: Float32Array; indices: Uint32Array } {
  const mesh = grid(size);
  for (let vertex = 0; vertex < size * size; vertex += 1) {
    const x = mesh.positions[vertex * 3]!;
    const y = mesh.positions[vertex * 3 + 1]!;
    mesh.positions[vertex * 3 + 2] =
      0.65 * Math.sin(x * 0.7) * Math.cos(y * 0.8) +
      0.12 * Math.sin((x + y) * 1.1);
  }
  return mesh;
}

type Vec3 = readonly [number, number, number];

function subtract(a: Vec3, b: Vec3): [number, number, number] {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function pointDistance(a: Vec3, b: Vec3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function pointSegmentDistance(point: Vec3, a: Vec3, b: Vec3): number {
  const ab = subtract(b, a);
  const denominator = dot(ab, ab);
  const t = denominator === 0 ? 0 : Math.max(0, Math.min(1, dot(subtract(point, a), ab) / denominator));
  return pointDistance(point, [a[0] + t * ab[0], a[1] + t * ab[1], a[2] + t * ab[2]]);
}

function pointTriangleDistance(point: Vec3, a: Vec3, b: Vec3, c: Vec3): number {
  const ab = subtract(b, a);
  const ac = subtract(c, a);
  const ap = subtract(point, a);
  const normal: Vec3 = [
    ab[1] * ac[2] - ab[2] * ac[1],
    ab[2] * ac[0] - ab[0] * ac[2],
    ab[0] * ac[1] - ab[1] * ac[0],
  ];
  const normalSquared = dot(normal, normal);
  const signed = dot(ap, normal);
  const projected: Vec3 = [
    point[0] - normal[0] * signed / normalSquared,
    point[1] - normal[1] * signed / normalSquared,
    point[2] - normal[2] * signed / normalSquared,
  ];
  const vFromA = subtract(projected, a);
  const d00 = dot(ab, ab), d01 = dot(ab, ac), d11 = dot(ac, ac);
  const d20 = dot(vFromA, ab), d21 = dot(vFromA, ac);
  const denominator = d00 * d11 - d01 * d01;
  const v = (d11 * d20 - d01 * d21) / denominator;
  const w = (d00 * d21 - d01 * d20) / denominator;
  const u = 1 - v - w;
  if (u >= -1e-10 && v >= -1e-10 && w >= -1e-10) {
    return Math.abs(signed) / Math.sqrt(normalSquared);
  }
  return Math.min(
    pointSegmentDistance(point, a, b),
    pointSegmentDistance(point, b, c),
    pointSegmentDistance(point, c, a),
  );
}

function sampleSurface(positions: Float32Array, indices: Uint32Array, divisions: number): Vec3[] {
  const samples: Vec3[] = [];
  for (let offset = 0; offset < indices.length; offset += 3) {
    const vertices = [0, 1, 2].map((corner) => {
      const base = indices[offset + corner]! * 3;
      return [positions[base]!, positions[base + 1]!, positions[base + 2]!] as const;
    });
    for (let i = 0; i <= divisions; i += 1) {
      for (let j = 0; j <= divisions - i; j += 1) {
        const a = i / divisions, b = j / divisions, c = 1 - a - b;
        samples.push([
          a * vertices[0]![0] + b * vertices[1]![0] + c * vertices[2]![0],
          a * vertices[0]![1] + b * vertices[1]![1] + c * vertices[2]![1],
          a * vertices[0]![2] + b * vertices[1]![2] + c * vertices[2]![2],
        ]);
      }
    }
  }
  return samples;
}

function maximumSampledDistance(samples: readonly Vec3[], positions: Float32Array, indices: Uint32Array): number {
  let maximum = 0;
  for (const point of samples) {
    let nearest = Infinity;
    for (let offset = 0; offset < indices.length; offset += 3) {
      const triangle = [0, 1, 2].map((corner) => {
        const base = indices[offset + corner]! * 3;
        return [positions[base]!, positions[base + 1]!, positions[base + 2]!] as const;
      });
      nearest = Math.min(nearest, pointTriangleDistance(point, triangle[0]!, triangle[1]!, triangle[2]!));
    }
    maximum = Math.max(maximum, nearest);
  }
  return maximum;
}

test('position LOD preparation uses the tighter same-result bound and preserves monotonicity', () => {
  const source = grid(8);
  const targets = [73, 49];
  const prepared = preparePositionLodSet(source.positions, source.indices, targets);
  let priorBound = 0;
  for (let index = 0; index < targets.length; index += 1) {
    const target = targets[index]!;
    const raw = simplifyIndexedMesh(source.positions, source.indices, { targetTriangleCount: target });
    const representative = representativeDisplacementBound(source.positions, source.indices, raw);
    assert.ok(raw.objectSpaceErrorBound !== null);
    assert.ok(representative !== null);
    const attempt = prepared.attempts.find((item) => item.requestedTargetTriangleCount === target)!;
    assert.ok(attempt.levelIndex !== null);
    const level = prepared.levels[attempt.levelIndex]!;
    const expected = Math.max(priorBound, Math.min(raw.objectSpaceErrorBound, representative));
    assert.equal(level.errorBound, expected);
    assert.ok(level.errorBound <= raw.objectSpaceErrorBound);
    assert.ok(level.errorBound >= priorBound);
    assert.ok(level.errorBound < raw.objectSpaceErrorBound, 'representative bound reduces the published LOD bound');
    priorBound = level.errorBound;
  }
});

test('falls back to a valid accumulated bound when representative provenance is unavailable', () => {
  assert.equal(choosePositionLodErrorBound(12.5, null), 12.5);
  assert.equal(choosePositionLodErrorBound(12.5, Number.NaN), 12.5);
  assert.equal(choosePositionLodErrorBound(12.5, Number.POSITIVE_INFINITY), 12.5);
  assert.equal(choosePositionLodErrorBound(12.5, 8), 8);
  assert.equal(choosePositionLodErrorBound(null, 8), null);
});

test('prepares multiple measured levels and selects matching geometry at near and far distances', () => {
  const source = grid(8);
  const prepared = preparePositionLodSet(source.positions, source.indices, [73, 49, 24]);

  assert.equal(prepared.levels.length, 4, 'source plus three distinct simplified outputs');
  assert.equal(prepared.lodSet.errorSpace, 'object');
  assert.equal(prepared.levels[0]!.triangleCount, source.indices.length / 3);
  assert.equal(prepared.levels[0]!.errorBound, 0);
  for (let index = 1; index < prepared.levels.length; index += 1) {
    const prior = prepared.levels[index - 1]!;
    const level = prepared.levels[index]!;
    assert.ok(level.triangleCount < prior.triangleCount);
    assert.ok(level.errorBound >= prior.errorBound);
    assert.equal(level.indices.length / 3, level.triangleCount);
    assert.ok(level.errorBound > 0);
  }

  const unreachable = prepared.attempts.find((attempt) => attempt.requestedTargetTriangleCount === 24)!;
  assert.equal(unreachable.targetReached, false, 'the actual 44-triangle result is not reported as target 24');
  assert.equal(unreachable.outputTriangleCount, 44);
  assert.equal(unreachable.outcome, 'included', 'the real reduction is retained with its actual count');

  const sphereAt = (centerDepth: number) => ({
    centerX: 0,
    centerY: 0,
    centerDepth,
    radius: Math.sqrt(3.5 * 3.5 * 2),
  });
  const camera = {
    verticalFovRadians: Math.PI / 3,
    viewportHeightPixels: 720,
    nearPlane: 0.1,
    conservativeMaxStretch: 1,
  };
  const close = selectPreparedPositionLod(prepared, sphereAt(20), camera, { pixelTolerance: 20 });
  const distant = selectPreparedPositionLod(prepared, sphereAt(2000), camera, { pixelTolerance: 20 });

  assert.equal(close.selection.levelIndex, 0);
  assert.equal(distant.selection.levelIndex, prepared.levels.length - 1);
  assert.ok(close.selection.screenSpaceErrorBound <= 20);
  assert.ok(distant.selection.screenSpaceErrorBound <= 20);
  assert.deepEqual(close.level.indices, prepared.levels[0]!.indices);
  assert.deepEqual(distant.level.indices, prepared.levels[distant.selection.levelIndex]!.indices);
  assert.equal(distant.level.indices.length / 3, distant.selection.triangleCount);
});

test('sampled 3D surface distances stay below each of two levels object-space bounds', () => {
  const source = roughHeightGrid(8);
  let minimumZ = Infinity;
  let maximumZ = -Infinity;
  for (let vertex = 0; vertex < source.positions.length / 3; vertex += 1) {
    const z = source.positions[vertex * 3 + 2]!;
    minimumZ = Math.min(minimumZ, z);
    maximumZ = Math.max(maximumZ, z);
  }
  assert.ok(maximumZ - minimumZ > 0.5, 'test mesh has visible 3D height variation');

  const prepared = preparePositionLodSet(source.positions, source.indices, [73, 49, 24]);
  const sourceSamples = sampleSurface(source.positions, source.indices, 4);
  for (const levelIndex of [1, 2]) {
    const level = prepared.levels[levelIndex]!;
    const sourceToLevel = maximumSampledDistance(sourceSamples, level.positions, level.indices);
    const levelSamples = sampleSurface(level.positions, level.indices, 4);
    const levelToSource = maximumSampledDistance(levelSamples, source.positions, source.indices);
    const slack = 1e-5;

    assert.ok(sourceToLevel <= level.errorBound + slack, `source to level ${levelIndex} sampled distance`);
    assert.ok(levelToSource <= level.errorBound + slack, `level ${levelIndex} to source sampled distance`);
  }
});

test('records unreachable requests and omits targets that do not reduce the actual triangle count', () => {
  const source = grid(5);
  const prepared = preparePositionLodSet(source.positions, source.indices, [0]);

  assert.equal(prepared.levels.length, 2);
  assert.equal(prepared.levels[1]!.triangleCount, 22);
  assert.equal(prepared.levels[1]!.targetReached, false);
  assert.equal(prepared.attempts[0]!.targetReached, false);
  assert.equal(prepared.attempts[0]!.outcome, 'included');
  assert.equal(prepared.attempts[0]!.outputTriangleCount, 22);
});

test('rejects empty meshes and invalid requested targets', () => {
  assert.throws(
    () => preparePositionLodSet(new Float32Array(), new Uint32Array(), []),
    PositionLodPreparationError,
  );
  const source = grid(3);
  assert.throws(
    () => preparePositionLodSet(source.positions, source.indices, [source.indices.length / 3]),
    /below the source triangle count/,
  );
  assert.throws(
    () => preparePositionLodSet(source.positions, source.indices, [-1]),
    /nonnegative integer/,
  );
  assert.throws(
    () => preparePositionLodSet(new Float32Array([0, 0]), new Uint32Array([0, 1, 2]), [0]),
    /Float32Array of xyz vertices/,
  );
});
