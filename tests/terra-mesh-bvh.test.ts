import assert from 'node:assert/strict';
import test from 'node:test';
import { rayPickIndexedMesh } from '../src/terra/interaction/ray-picking.ts';
import { buildIndexedMeshBvh, intersectIndexedMeshBvh, MeshBvhError } from '../src/terra/geometry/mesh-bvh.ts';

const identity = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);

function close(actual: number, expected: number, tolerance = 1e-6): void {
  assert.ok(Math.abs(actual - expected) <= tolerance, `expected ${expected}, got ${actual}`);
}

test('returns nearest local hit with normalized direction, barycentrics, and source triangle index', () => {
  const bvh = buildIndexedMeshBvh(
    new Float32Array([
      -1, -1, 0, 1, -1, 0, 0, 1, 0,
      -1, -1, -2, 1, -1, -2, 0, 1, -2,
    ]),
    new Uint32Array([0, 1, 2, 3, 4, 5]),
    { leafTriangleLimit: 1 },
  );
  const hit = intersectIndexedMeshBvh(bvh, [0, 0, 3], [0, 0, -8]);
  assert.ok(hit);
  assert.equal(hit.triangleIndex, 0);
  close(hit.distance, 3);
  assert.deepEqual(hit.point, [0, 0, 0]);
  close(hit.barycentric[0], 0.25);
  close(hit.barycentric[1], 0.25);
  close(hit.barycentric[2], 0.5);
});

test('resolves equal-distance overlaps to the lowest original triangle index', () => {
  const positions = new Float32Array([
    -0.8, -0.8, 0, 1.2, -0.8, 0, 0.2, 1.2, 0,
    -1.2, -0.8, 0, 0.8, -0.8, 0, -0.2, 1.2, 0,
  ]);
  const indices = new Uint32Array([0, 1, 2, 3, 4, 5]);
  const bvh = buildIndexedMeshBvh(positions, indices, { leafTriangleLimit: 1 });
  const hit = intersectIndexedMeshBvh(bvh, [0, 0, 1], [0, 0, -1]);
  const reference = rayPickIndexedMesh({
    positions, indices, worldMatrix: identity, origin: [0, 0, 1], direction: [0, 0, -1],
  });
  assert.ok(hit);
  assert.equal(hit.triangleIndex, 0);
  assert.equal(hit.triangleIndex, reference?.triangleIndex);
});

test('handles rays parallel to AABB axes and rejects an outside parallel ray', () => {
  const bvh = buildIndexedMeshBvh(
    new Float32Array([0, -1, -1, 0, 1, -1, 0, 0, 1]),
    new Uint32Array([0, 1, 2]),
  );
  const hit = intersectIndexedMeshBvh(bvh, [-1, 0, 0], [5, 0, 0]);
  assert.ok(hit);
  close(hit.distance, 1);
  assert.deepEqual(hit.point, [0, 0, 0]);
  assert.equal(intersectIndexedMeshBvh(bvh, [-1, 2, 0], [1, 0, 0]), undefined);
});

test('includes triangle boundary hits and handles degenerate centroid sets without recursion loops', () => {
  const bvh = buildIndexedMeshBvh(
    new Float32Array([
      -1, -1, 0, 1, -1, 0, 0, 1, 0,
      0, 0, 1, 1, 0, 1, 2, 0, 1,
    ]),
    new Uint32Array([3, 4, 5, 0, 1, 2]),
    { leafTriangleLimit: 1 },
  );
  const hit = intersectIndexedMeshBvh(bvh, [-1, -1, 2], [0, 0, -1]);
  assert.ok(hit);
  assert.equal(hit.triangleIndex, 1);
  close(hit.distance, 2);
  close(hit.barycentric[0], 1);
  close(hit.barycentric[1], 0);
  close(hit.barycentric[2], 0);

  const repeatedDegenerate = buildIndexedMeshBvh(
    new Float32Array([0, 0, 0, 1, 0, 0, 2, 0, 0]),
    new Uint32Array(Array.from({ length: 12 }, () => [0, 1, 2]).flat()),
    { leafTriangleLimit: 2 },
  );
  assert.equal(repeatedDegenerate.triangleCount, 12);
  assert.equal(intersectIndexedMeshBvh(repeatedDegenerate, [1, 0, 1], [0, 0, -1]), undefined);
});

test('supports two-sided queries and ccw/cw local front-face culling', () => {
  const reversed = buildIndexedMeshBvh(
    new Float32Array([-1, -1, 0, 1, -1, 0, 0, 1, 0]),
    new Uint32Array([0, 2, 1]),
  );
  assert.ok(intersectIndexedMeshBvh(reversed, [0, 0, 1], [0, 0, -1]));
  assert.equal(intersectIndexedMeshBvh(reversed, [0, 0, 1], [0, 0, -1], { backfaceCulling: true }), undefined);
  assert.ok(intersectIndexedMeshBvh(reversed, [0, 0, 1], [0, 0, -1], {
    backfaceCulling: true, frontFace: 'cw',
  }));

  const ccw = buildIndexedMeshBvh(
    new Float32Array([-1, -1, 0, 1, -1, 0, 0, 1, 0]),
    new Uint32Array([0, 1, 2]),
  );
  assert.ok(intersectIndexedMeshBvh(ccw, [0, 0, 1], [0, 0, -1], {
    backfaceCulling: true, frontFace: 'ccw',
  }));
  assert.equal(intersectIndexedMeshBvh(ccw, [0, 0, 1], [0, 0, -1], {
    backfaceCulling: true, frontFace: 'cw',
  }), undefined);
  assert.throws(() => intersectIndexedMeshBvh(ccw, [0, 0, 1], [0, 0, -1], {
    frontFace: 'sideways' as unknown as 'ccw',
  }), /frontFace/);
});

test('empty BVH returns no hit, and builder owns an immutable geometry snapshot', () => {
  const empty = buildIndexedMeshBvh(new Float32Array(), new Uint32Array());
  assert.equal(empty.triangleCount, 0);
  assert.equal(intersectIndexedMeshBvh(empty, [0, 0, 0], [0, 0, 1]), undefined);

  const positions = new Float32Array([-1, -1, 0, 1, -1, 0, 0, 1, 0]);
  const indices = new Uint32Array([0, 1, 2]);
  const bvh = buildIndexedMeshBvh(positions, indices);
  positions.fill(100);
  indices.fill(0);
  assert.ok(intersectIndexedMeshBvh(bvh, [0, 0, 1], [0, 0, -1]));
});

test('validates geometry, build options, and query rays', () => {
  assert.throws(() => buildIndexedMeshBvh([0, 0, Number.NaN], [0, 0, 0]), /finite Float32/);
  assert.throws(() => buildIndexedMeshBvh([0, 0, 0], [0, 0, 1]), /outside the vertex array/);
  assert.throws(() => buildIndexedMeshBvh([0, 0], []), /positions length/);
  assert.throws(() => buildIndexedMeshBvh([], [0, 0, 0]), /outside the vertex array/);
  assert.throws(() => buildIndexedMeshBvh([], [], { leafTriangleLimit: 0 }), /leafTriangleLimit/);
  const bvh = buildIndexedMeshBvh([], []);
  assert.throws(() => intersectIndexedMeshBvh(bvh, [0, 0], [0, 0, 1]), /exactly three/);
  assert.throws(() => intersectIndexedMeshBvh(bvh, [0, 0, 0], [0, 0, 0]), /non-zero finite length/);
  assert.throws(() => intersectIndexedMeshBvh(bvh, [0, 0, 0], [0, 0, 1], { backfaceCulling: 1 as unknown as boolean }), MeshBvhError);
});

function randomGenerator(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6D2B79F5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

test('matches brute-force hits on deterministic random meshes and rays', () => {
  const random = randomGenerator(0x5EED1234);
  const positions: number[] = [];
  const indices: number[] = [];
  const triangleCount = 64;
  const centers: Array<[number, number, number]> = [];
  for (let triangle = 0; triangle < triangleCount; triangle += 1) {
    const cx = random() * 10 - 5;
    const cy = random() * 10 - 5;
    const z = random() * 4 - 2;
    const radius = 0.15 + random() * 0.5;
    centers.push([cx, cy, z]);
    const base = triangle * 3;
    positions.push(cx - radius, cy - radius, z, cx + radius, cy - radius, z, cx, cy + radius, z);
    indices.push(base, base + 1, base + 2);
  }
  const positionArray = new Float32Array(positions);
  const indexArray = new Uint32Array(indices);
  const bvh = buildIndexedMeshBvh(positionArray, indexArray, { leafTriangleLimit: 3 });
  const rays: Array<{ origin: [number, number, number]; direction: [number, number, number] }> = [];
  for (const [x, y] of centers) rays.push({ origin: [x, y, 12], direction: [0, 0, -1] });
  for (let i = 0; i < 96; i += 1) {
    rays.push({
      origin: [random() * 14 - 7, random() * 14 - 7, 12],
      direction: [0, 0, -1],
    });
  }

  for (const ray of rays) {
    const accelerated = intersectIndexedMeshBvh(bvh, ray.origin, ray.direction);
    const reference = rayPickIndexedMesh({
      positions: positionArray,
      indices: indexArray,
      worldMatrix: identity,
      origin: ray.origin,
      direction: ray.direction,
    });
    assert.equal(accelerated?.triangleIndex, reference?.triangleIndex);
    if (accelerated === undefined || reference === undefined) continue;
    close(accelerated.distance, reference.distance, 1e-5);
    for (let i = 0; i < 3; i += 1) {
      close(accelerated.barycentric[i]!, reference.barycentric[i]!, 1e-5);
    }
  }
});
