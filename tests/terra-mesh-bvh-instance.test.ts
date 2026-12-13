import assert from 'node:assert/strict';
import test from 'node:test';
import { rayPickIndexedMesh } from '../src/terra/interaction/ray-picking.ts';
import { buildIndexedMeshBvh } from '../src/terra/geometry/mesh-bvh.ts';
import { MeshBvhInstanceError, rayPickBvhInstance, type MeshBvhInstanceRayOptions } from '../src/terra/geometry/mesh-bvh-instance.ts';

const positions = new Float32Array([
  -1, -1, 0,
  1, -1, 0,
  0, 1, 0,
]);
const indices = new Uint32Array([0, 1, 2]);
const bvh = buildIndexedMeshBvh(positions, indices);

function close(actual: number, expected: number, tolerance = 1e-5): void {
  assert.ok(Math.abs(actual - expected) <= tolerance, `expected ${expected}, got ${actual}`);
}

function matrix(
  sx: number,
  sy: number,
  sz: number,
  angle: number,
  tx: number,
  ty: number,
  tz: number,
): Float32Array {
  const c = Math.cos(angle), s = Math.sin(angle);
  return new Float32Array([
    c * sx, s * sx, 0, 0,
    -s * sy, c * sy, 0, 0,
    0, 0, sz, 0,
    tx, ty, tz, 1,
  ]);
}

function compareToBrute(
  transform: ArrayLike<number>,
  origin: ArrayLike<number>,
  direction: ArrayLike<number>,
  options: MeshBvhInstanceRayOptions = {},
) {
  const accelerated = rayPickBvhInstance(bvh, transform, origin, direction, options);
  const brute = rayPickIndexedMesh({
    positions,
    indices,
    worldMatrix: transform,
    origin,
    direction,
    backfaceCulling: options.backfaceCulling,
    frontFace: options.frontFace,
  });
  assert.equal(accelerated === undefined, brute === undefined);
  if (accelerated === undefined || brute === undefined) return accelerated;
  assert.equal(accelerated.triangleIndex, brute.triangleIndex);
  close(accelerated.distance, brute.distance);
  for (let i = 0; i < 3; i += 1) {
    close(accelerated.point[i]!, brute.point[i]!);
    close(accelerated.barycentric[i]!, brute.barycentric[i]!);
  }
  return accelerated;
}

test('matches brute-force world picking under translation and normalized world distance', () => {
  const transform = matrix(1, 1, 1, 0, 2, -3, 4);
  const hit = compareToBrute(transform, [2, -3, 8], [0, 0, -4]);
  assert.ok(hit);
  close(hit.distance, 4);
  assert.deepEqual(hit.point, [2, -3, 4]);
});

test('matches brute force for rotation, nonuniform scale, and negative scale', () => {
  const transform = matrix(-2, 3, -4, Math.PI / 2, 4, -2, 5);
  const hit = compareToBrute(transform, [3, -2.5, 8], [0, 0, -7]);
  assert.ok(hit);
  close(hit.distance, 3);
  close(hit.point[0], 3);
  close(hit.point[1], -2.5);
  close(hit.point[2], 5);
  close(hit.barycentric[0], 1 / 24);
  close(hit.barycentric[1], 7 / 24);
  close(hit.barycentric[2], 2 / 3);
});

function deterministicRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6D2B79F5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function shearTransform(
  sx: number, sy: number, sz: number, angle: number,
  shXY: number, shXZ: number, shYZ: number,
  tx: number, ty: number, tz: number,
): Float32Array {
  const c = Math.cos(angle), s = Math.sin(angle);
  return new Float32Array([
    c * sx, s * sx, 0, 0,
    (c * shXY - s) * sy, (s * shXY + c) * sy, 0, 0,
    (c * shXZ - s * shYZ) * sz, (s * shXZ + c * shYZ) * sz, sz, 0,
    tx, ty, tz, 1,
  ]);
}

function transformPoint(matrix: ArrayLike<number>, point: readonly [number, number, number]): [number, number, number] {
  return [
    matrix[0]! * point[0] + matrix[4]! * point[1] + matrix[8]! * point[2] + matrix[12]!,
    matrix[1]! * point[0] + matrix[5]! * point[1] + matrix[9]! * point[2] + matrix[13]!,
    matrix[2]! * point[0] + matrix[6]! * point[1] + matrix[10]! * point[2] + matrix[14]!,
  ];
}

function transformVector(matrix: ArrayLike<number>, vector: readonly [number, number, number]): [number, number, number] {
  return [
    matrix[0]! * vector[0] + matrix[4]! * vector[1] + matrix[8]! * vector[2],
    matrix[1]! * vector[0] + matrix[5]! * vector[1] + matrix[9]! * vector[2],
    matrix[2]! * vector[0] + matrix[6]! * vector[1] + matrix[10]! * vector[2],
  ];
}

test('matches brute-force results for 128 deterministic sheared affine transforms and hits/misses', () => {
  const random = deterministicRandom(0xBEEF2026);
  let positiveDeterminants = 0;
  let negativeDeterminants = 0;
  for (let index = 0; index < 128; index += 1) {
    const sx = (0.25 + random() * 2.5) * (index % 2 === 0 ? -1 : 1);
    const sy = (0.25 + random() * 2.5) * (index % 3 === 0 ? -1 : 1);
    const sz = (0.25 + random() * 2.5) * (index % 5 === 0 ? -1 : 1);
    const transform = shearTransform(
      sx, sy, sz, random() * Math.PI * 2,
      random() * 0.8 - 0.4, random() * 0.8 - 0.4, random() * 0.8 - 0.4,
      random() * 20 - 10, random() * 20 - 10, random() * 20 - 10,
    );
    const translation: [number, number, number] = [transform[12]!, transform[13]!, transform[14]!];
    const determinant =
      transform[0]! * (transform[5]! * transform[10]! - transform[9]! * transform[6]!)
      - transform[4]! * (transform[1]! * transform[10]! - transform[9]! * transform[2]!)
      + transform[8]! * (transform[1]! * transform[6]! - transform[5]! * transform[2]!);
    if (determinant > 0) positiveDeterminants += 1;
    else negativeDeterminants += 1;
    assert.ok(transform[4] !== 0 || transform[8] !== 0 || transform[9] !== 0, 'generated transforms include shear');

    const aboveOrigin = [translation[0], translation[1], translation[2] + 3];
    const hit = compareToBrute(transform, aboveOrigin, [0, 0, -1]);
    assert.ok(hit, `expected transformed center hit at sample ${index}`);
    close(hit.distance, 3);
    for (let axis = 0; axis < 3; axis += 1) close(hit.point[axis]!, translation[axis]!);

    for (const [rayOrigin, rayDirection] of [
      [aboveOrigin, [0, 0, -1]],
      [[translation[0], translation[1], translation[2] - 3], [0, 0, 1]],
    ] as const) {
      let acceptedWindings = 0;
      for (const frontFace of ['ccw', 'cw'] as const) {
        if (compareToBrute(transform, rayOrigin, rayDirection, { backfaceCulling: true, frontFace }) !== undefined) {
          acceptedWindings += 1;
        }
      }
      assert.equal(acceptedWindings, 1, `exactly one face winding accepts sample ${index}`);
    }

    const missLocalOrigin: [number, number, number] = [2.5, 2, 2];
    const missOrigin = transformPoint(transform, missLocalOrigin);
    const missDirection = transformVector(transform, [0, 0, -1]);
    assert.equal(compareToBrute(transform, missOrigin, missDirection), undefined, `expected miss at sample ${index}`);
  }
  assert.ok(positiveDeterminants > 0 && negativeDeterminants > 0, 'generated transforms include both determinant signs');
});

test('front-face culling matches world winding for mirrored and non-mirrored instances', () => {
  const ordinary = matrix(1, 1, 1, 0, 0, 0, 0);
  const mirrored = matrix(-1, 1, 1, 0, 0, 0, 0);

  for (const [transform, expectedFront] of [[ordinary, 'ccw'], [mirrored, 'cw']] as const) {
    const front = compareToBrute(transform, [0, 0, 2], [0, 0, -1], {
      backfaceCulling: true, frontFace: expectedFront,
    });
    assert.ok(front);
    const otherWinding = expectedFront === 'ccw' ? 'cw' : 'ccw';
    assert.equal(compareToBrute(transform, [0, 0, 2], [0, 0, -1], {
      backfaceCulling: true, frontFace: otherWinding,
    }), undefined);
  }

  for (const [transform, expectedFront] of [[ordinary, 'cw'], [mirrored, 'ccw']] as const) {
    assert.ok(compareToBrute(transform, [0, 0, -2], [0, 0, 1], {
      backfaceCulling: true, frontFace: expectedFront,
    }));
    const otherWinding = expectedFront === 'ccw' ? 'cw' : 'ccw';
    assert.equal(compareToBrute(transform, [0, 0, -2], [0, 0, 1], {
      backfaceCulling: true, frontFace: otherWinding,
    }), undefined);
  }
});

test('reports comparable world distances across instances with different depth scales', () => {
  const worldRayOrigin = [0, 0, 5];
  const worldRayDirection = [0, 0, -1];
  const farther = rayPickBvhInstance(bvh, matrix(1, 1, 4, 0, 0, 0, 1), worldRayOrigin, worldRayDirection);
  const closer = rayPickBvhInstance(bvh, matrix(2, 0.5, 0.5, 0, 0, 0, 2), worldRayOrigin, worldRayDirection);
  assert.ok(farther && closer);
  close(farther.distance, 4);
  close(closer.distance, 3);
  assert.ok(closer.distance < farther.distance);
});

test('matches brute force for deterministic affine transforms and boundary rays', () => {
  const transforms = [
    matrix(0.25, 3, 1.5, 0.2, -2, 1, -3),
    matrix(2, 0.5, 0.75, 0.8, 1, -4, 2),
    matrix(-1.25, 0.8, 2.5, -1.1, 3, 2, -1),
    matrix(4, -2, -0.5, 2.2, -4, -2, 1),
  ];
  for (const transform of transforms) {
    const hit = compareToBrute(transform, [transform[12]!, transform[13]!, transform[14]! + 10], [0, 0, -1]);
    assert.ok(hit);
  }

  const identity = matrix(1, 1, 1, 0, 0, 0, 0);
  const boundaryHit = compareToBrute(identity, [-1, -1, 2], [0, 0, -1]);
  assert.ok(boundaryHit);
  close(boundaryHit.barycentric[0], 1);
});

test('returns no hit for a triangle behind the world ray', () => {
  assert.equal(rayPickBvhInstance(bvh, matrix(1, 1, 1, 0, 0, 0, 4), [0, 0, 0], [0, 0, -1]), undefined);
});

test('rejects singular, nearly singular, non-affine, and malformed transforms', () => {
  assert.throws(() => rayPickBvhInstance(bvh, matrix(0, 1, 1, 0, 0, 0, 0), [0, 0, 2], [0, 0, -1]), /singular/);
  assert.throws(() => rayPickBvhInstance(bvh, matrix(1e-16, 1, 1, 0, 0, 0, 0), [0, 0, 2], [0, 0, -1]), /near-singular/);
  const projective = matrix(1, 1, 1, 0, 0, 0, 0);
  projective[3] = 0.1;
  assert.throws(() => rayPickBvhInstance(bvh, projective, [0, 0, 2], [0, 0, -1]), /must be affine/);
  assert.throws(() => rayPickBvhInstance(bvh, new Float32Array(15), [0, 0, 2], [0, 0, -1]), MeshBvhInstanceError);
  assert.throws(() => rayPickBvhInstance(
    bvh, matrix(1, 1, 1, 0, 0, 0, 0), [0, 0, 2], [0, 0, -1],
    { frontFace: 'inside' as unknown as 'ccw' },
  ), /frontFace/);
  assert.throws(() => rayPickBvhInstance(bvh, matrix(1, 1, 1, 0, 0, 0, 0), [0, 0, 0], [0, 0, 0]), /non-zero finite length/);
});
