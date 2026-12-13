import assert from 'node:assert/strict';
import test from 'node:test';
import { simplifyIndexedMesh, MeshSimplifyError } from '../src/terra/geometry/mesh-simplify.ts';

function grid(size: number) {
  const positions = new Float32Array(size * size * 3);
  const indices: number[] = [];
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      const vertex = y * size + x;
      positions[vertex * 3] = x;
      positions[vertex * 3 + 1] = y;
      positions[vertex * 3 + 2] = 0;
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

function faceNormalZ(positions: Float32Array, indices: Uint32Array, offset: number): number {
  const a = indices[offset]! * 3;
  const b = indices[offset + 1]! * 3;
  const c = indices[offset + 2]! * 3;
  const abx = positions[b]! - positions[a]!;
  const aby = positions[b + 1]! - positions[a + 1]!;
  const acx = positions[c]! - positions[a]!;
  const acy = positions[c + 1]! - positions[a + 1]!;
  return abx * acy - aby * acx;
}

function boundaryPositions(size: number, positions: Float32Array): string[] {
  const result: string[] = [];
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      if (x === 0 || y === 0 || x === size - 1 || y === size - 1) {
        const offset = (y * size + x) * 3;
        result.push([positions[offset], positions[offset + 1], positions[offset + 2]].join(','));
      }
    }
  }
  return result;
}

function sub(a: readonly number[], b: readonly number[]): [number, number, number] {
  return [a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!];
}

function dot(a: readonly number[], b: readonly number[]): number {
  return a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
}

function distance(a: readonly number[], b: readonly number[]): number {
  return Math.hypot(a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!);
}

function pointSegmentDistance(point: readonly number[], a: readonly number[], b: readonly number[]): number {
  const ab = sub(b, a);
  const denominator = dot(ab, ab);
  const t = denominator === 0 ? 0 : Math.max(0, Math.min(1, dot(sub(point, a), ab) / denominator));
  return distance(point, [a[0]! + t * ab[0], a[1]! + t * ab[1], a[2]! + t * ab[2]]);
}

function pointTriangleDistance(point: readonly number[], a: readonly number[], b: readonly number[], c: readonly number[]): number {
  const ab = sub(b, a), ac = sub(c, a), ap = sub(point, a);
  const normal = [
    ab[1] * ac[2] - ab[2] * ac[1],
    ab[2] * ac[0] - ab[0] * ac[2],
    ab[0] * ac[1] - ab[1] * ac[0],
  ];
  const normalLengthSquared = dot(normal, normal);
  const signedNumerator = dot(ap, normal);
  const projected = [
    point[0]! - normal[0]! * signedNumerator / normalLengthSquared,
    point[1]! - normal[1]! * signedNumerator / normalLengthSquared,
    point[2]! - normal[2]! * signedNumerator / normalLengthSquared,
  ];
  const projectedFromA = sub(projected, a);
  const d00 = dot(ab, ab), d01 = dot(ab, ac), d11 = dot(ac, ac);
  const d20 = dot(projectedFromA, ab), d21 = dot(projectedFromA, ac);
  const denominator = d00 * d11 - d01 * d01;
  const v = (d11 * d20 - d01 * d21) / denominator;
  const w = (d00 * d21 - d01 * d20) / denominator;
  const u = 1 - v - w;
  if (u >= 0 && v >= 0 && w >= 0) return Math.abs(signedNumerator) / Math.sqrt(normalLengthSquared);
  return Math.min(
    pointSegmentDistance(point, a, b),
    pointSegmentDistance(point, b, c),
    pointSegmentDistance(point, c, a),
  );
}

function sampleSurface(positions: Float32Array, indices: Uint32Array, divisions: number): number[][] {
  const samples: number[][] = [];
  for (let offset = 0; offset < indices.length; offset += 3) {
    const points = [0, 1, 2].map((corner) => {
      const base = indices[offset + corner]! * 3;
      return [positions[base]!, positions[base + 1]!, positions[base + 2]!];
    });
    for (let i = 0; i <= divisions; i += 1) {
      for (let j = 0; j <= divisions - i; j += 1) {
        const a = i / divisions, b = j / divisions, c = 1 - a - b;
        samples.push([
          a * points[0]![0]! + b * points[1]![0]! + c * points[2]![0]!,
          a * points[0]![1]! + b * points[1]![1]! + c * points[2]![1]!,
          a * points[0]![2]! + b * points[1]![2]! + c * points[2]![2]!,
        ]);
      }
    }
  }
  return samples;
}

function maxSampledDistance(from: number[][], positions: Float32Array, indices: Uint32Array): number {
  let maximum = 0;
  for (const point of from) {
    let nearest = Infinity;
    for (let offset = 0; offset < indices.length; offset += 3) {
      const triangle = [0, 1, 2].map((corner) => {
        const base = indices[offset + corner]! * 3;
        return [positions[base]!, positions[base + 1]!, positions[base + 2]!];
      });
      nearest = Math.min(nearest, pointTriangleDistance(point, triangle[0]!, triangle[1]!, triangle[2]!));
    }
    maximum = Math.max(maximum, nearest);
  }
  return maximum;
}

test('reduces a regular grid through legal interior collapses and returns valid oriented faces', () => {
  const source = grid(5);
  const result = simplifyIndexedMesh(source.positions, source.indices, { targetTriangleCount: 24 });

  assert.equal(result.inputTriangleCount, 32);
  assert.ok(result.outputTriangleCount < result.inputTriangleCount);
  assert.ok(result.outputTriangleCount <= result.inputTriangleCount);
  assert.equal(result.outputTriangleCount, result.indices.length / 3);
  assert.equal(result.collapseCount, (result.inputTriangleCount - result.outputTriangleCount) / 2);
  assert.equal(result.screenErrorBound, null);
  assert.equal(result.attributesPreserved, false);
  assert.equal(result.selfIntersectionChecksPerformed, false);
  assert.equal(result.targetReached, result.outputTriangleCount <= result.targetTriangleCount);
  assert.equal(result.indices.length % 3, 0);
  for (const index of result.indices) assert.ok(index < result.positions.length / 3);

  const boundary = boundaryPositions(5, source.positions);
  const outputPositions = new Set<string>();
  for (let vertex = 0; vertex < result.positions.length / 3; vertex += 1) {
    const offset = vertex * 3;
    outputPositions.add([result.positions[offset], result.positions[offset + 1], result.positions[offset + 2]].join(','));
  }
  for (const position of boundary) assert.ok(outputPositions.has(position), 'boundary vertex remains fixed');

  for (let offset = 0; offset < result.indices.length; offset += 3) {
    assert.ok(faceNormalZ(result.positions, result.indices, offset) > 0, 'no face flipped or became zero-area');
  }
});

test('is deterministic and does not mutate caller position/index arrays', () => {
  const source = grid(5);
  const positionsBefore = source.positions.slice();
  const indicesBefore = source.indices.slice();

  const first = simplifyIndexedMesh(source.positions, source.indices, { targetTriangleCount: 20 });
  const second = simplifyIndexedMesh(source.positions, source.indices, { targetTriangleCount: 20 });

  assert.deepEqual(first.positions, second.positions);
  assert.deepEqual(first.indices, second.indices);
  assert.equal(first.collapseCount, second.collapseCount);
  assert.deepEqual(source.positions, positionsBefore);
  assert.deepEqual(source.indices, indicesBefore);
});

test('preserves a coarse target when no legal interior edge exists', () => {
  const triangle = {
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
    indices: new Uint32Array([0, 1, 2]),
  };
  const result = simplifyIndexedMesh(triangle.positions, triangle.indices, { targetTriangleCount: 0 });
  assert.equal(result.outputTriangleCount, 1);
  assert.equal(result.targetReached, false);
  assert.deepEqual(result.indices, triangle.indices);
});

test('empty input does not claim a Hausdorff bound for an empty surface', () => {
  const result = simplifyIndexedMesh(new Float32Array(), new Uint32Array(), { targetTriangleCount: 0 });
  assert.equal(result.objectSpaceErrorBound, null);
});

test('object-space bound contains sampled distances in both directions after multiple collapses', () => {
  const source = grid(5);
  const result = simplifyIndexedMesh(source.positions, source.indices, { targetTriangleCount: 20 });
  assert.ok(result.collapseCount >= 2, 'exercise accumulated per-collapse bounds');
  assert.ok(result.objectSpaceErrorBound !== null);
  assert.ok(result.objectSpaceErrorBound > 0);

  const sourceSamples = sampleSurface(source.positions, source.indices, 5);
  const outputSamples = sampleSurface(result.positions, result.indices, 5);
  const sourceToOutput = maxSampledDistance(sourceSamples, result.positions, result.indices);
  const outputToSource = maxSampledDistance(outputSamples, source.positions, source.indices);
  const roundingSlack = 1e-5;
  assert.ok(sourceToOutput <= result.objectSpaceErrorBound + roundingSlack);
  assert.ok(outputToSource <= result.objectSpaceErrorBound + roundingSlack);
});

test('closed tetrahedron may stop above an unreachable target without inventing an error bound', () => {
  const tetrahedron = {
    positions: new Float32Array([
      1, 1, 1,
      -1, -1, 1,
      -1, 1, -1,
      1, -1, -1,
    ]),
    indices: new Uint32Array([
      0, 2, 1,
      0, 1, 3,
      0, 3, 2,
      1, 2, 3,
    ]),
  };
  const result = simplifyIndexedMesh(tetrahedron.positions, tetrahedron.indices, { targetTriangleCount: 0 });

  assert.equal(result.inputTriangleCount, 4);
  assert.equal(result.outputTriangleCount, 4);
  assert.equal(result.targetReached, false);
  assert.equal(result.screenErrorBound, null);
  assert.equal(result.objectSpaceErrorBound, 0);
  assert.equal(result.attributesPreserved, false);
  assert.equal(result.selfIntersectionChecksPerformed, false);
});

test('rejects non-manifold, degenerate, seam-ambiguous, malformed, and non-finite input', () => {
  const nonManifold = {
    positions: new Float32Array([
      0, 0, 0, 1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1,
    ]),
    indices: new Uint32Array([0, 1, 2, 1, 0, 3, 0, 1, 4]),
  };
  assert.throws(() => simplifyIndexedMesh(nonManifold.positions, nonManifold.indices, { targetTriangleCount: 1 }), /non-manifold edge/);

  assert.throws(
    () => simplifyIndexedMesh(new Float32Array([0, 0, 0]), new Uint32Array([0, 0, 0]), { targetTriangleCount: 0 }),
    /repeated-index degenerate/,
  );
  assert.throws(
    () => simplifyIndexedMesh(new Float32Array([0, 0, 0, 1, 0, 0, 2, 0, 0]), new Uint32Array([0, 1, 2]), { targetTriangleCount: 0 }),
    /zero-area degenerate/,
  );
  assert.throws(
    () => simplifyIndexedMesh(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0]), new Uint32Array([0, 1, 2, 0, 1, 3]), { targetTriangleCount: 1 }),
    /coincident separately indexed vertices/,
  );
  assert.throws(
    () => simplifyIndexedMesh(new Float32Array([0, 0]), new Uint32Array(), { targetTriangleCount: 0 }),
    MeshSimplifyError,
  );
  const nonFinite = new Float32Array([0, 0, 0, 1, 0, 0, 0, Number.NaN, 0]);
  assert.throws(() => simplifyIndexedMesh(nonFinite, new Uint32Array([0, 1, 2]), { targetTriangleCount: 0 }), /finite/);
  assert.throws(
    () => simplifyIndexedMesh(new Float32Array([0, 0, 0]), new Uint32Array([0, 0, 1]), { targetTriangleCount: 0 }),
    /missing vertex/,
  );
});
