import assert from 'node:assert/strict';
import test from 'node:test';
import { simplifyIndexedMesh } from '../src/terra/geometry/mesh-simplify.ts';
import { representativeDisplacementBound } from '../src/terra/geometry/mesh-simplify-representative-bound.ts';

function roughHeightGrid(size: number, seed = 0, scale = 1) {
  const positions = new Float32Array(size * size * 3);
  const indices: number[] = [];
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      const vertex = y * size + x;
      positions[vertex * 3] = x * scale;
      positions[vertex * 3 + 1] = y * scale;
      positions[vertex * 3 + 2] = scale * (
        0.65 * Math.sin((x + seed * 0.13) * 0.7) * Math.cos((y - seed * 0.17) * 0.8) +
        0.12 * Math.sin((x + y + seed * 0.11) * 1.1)
      );
    }
  }
  for (let y = 0; y < size - 1; y += 1) {
    for (let x = 0; x < size - 1; x += 1) {
      const a = y * size + x, b = a + 1;
      const d = (y + 1) * size + x, c = d + 1;
      indices.push(a, b, c, a, c, d);
    }
  }
  return { positions, indices: new Uint32Array(indices) };
}

type Vec3 = readonly [number, number, number];

function sub(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function dot(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function pointDistance(a: Vec3, b: Vec3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function pointSegmentDistance(point: Vec3, a: Vec3, b: Vec3): number {
  const ab = sub(b, a);
  const denominator = dot(ab, ab);
  const t = denominator === 0 ? 0 : Math.max(0, Math.min(1, dot(sub(point, a), ab) / denominator));
  return pointDistance(point, [a[0] + t * ab[0], a[1] + t * ab[1], a[2] + t * ab[2]]);
}

function pointTriangleDistance(point: Vec3, a: Vec3, b: Vec3, c: Vec3): number {
  const ab = sub(b, a), ac = sub(c, a), ap = sub(point, a);
  const normal: Vec3 = [
    ab[1] * ac[2] - ab[2] * ac[1],
    ab[2] * ac[0] - ab[0] * ac[2],
    ab[0] * ac[1] - ab[1] * ac[0],
  ];
  const normalSquared = dot(normal, normal);
  const signed = dot(ap, normal);
  const projection: Vec3 = [
    point[0] - normal[0] * signed / normalSquared,
    point[1] - normal[1] * signed / normalSquared,
    point[2] - normal[2] * signed / normalSquared,
  ];
  const rel = sub(projection, a);
  const d00 = dot(ab, ab), d01 = dot(ab, ac), d11 = dot(ac, ac);
  const d20 = dot(rel, ab), d21 = dot(rel, ac);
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
  const result: Vec3[] = [];
  for (let offset = 0; offset < indices.length; offset += 3) {
    const points = [0, 1, 2].map((corner) => {
      const base = indices[offset + corner]! * 3;
      return [positions[base]!, positions[base + 1]!, positions[base + 2]!] as const;
    });
    for (let i = 0; i <= divisions; i += 1) {
      for (let j = 0; j <= divisions - i; j += 1) {
        const a = i / divisions, b = j / divisions, c = 1 - a - b;
        result.push([
          a * points[0]![0] + b * points[1]![0] + c * points[2]![0],
          a * points[0]![1] + b * points[1]![1] + c * points[2]![1],
          a * points[0]![2] + b * points[1]![2] + c * points[2]![2],
        ]);
      }
    }
  }
  return result;
}

function maxSampleDistance(samples: readonly Vec3[], positions: Float32Array, indices: Uint32Array): number {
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

function sortedKey(values: readonly number[]): string {
  return [...values].sort((a, b) => a - b).join(',');
}

function assertRepresentativeFaceImages(
  sourceIndices: Uint32Array,
  result: ReturnType<typeof simplifyIndexedMesh>,
  context: string,
): Set<'face' | 'edge' | 'vertex'> {
  const outputFaces = new Set<string>();
  const outputEdges = new Set<string>();
  const outputVertices = new Set<number>();
  for (let offset = 0; offset < result.indices.length; offset += 3) {
    const face = [result.indices[offset]!, result.indices[offset + 1]!, result.indices[offset + 2]!];
    outputFaces.add(sortedKey(face));
    for (let corner = 0; corner < 3; corner += 1) {
      const a = face[corner]!;
      const b = face[(corner + 1) % 3]!;
      outputEdges.add(sortedKey([a, b]));
      outputVertices.add(a);
    }
  }

  const observed = new Set<'face' | 'edge' | 'vertex'>();
  for (let offset = 0; offset < sourceIndices.length; offset += 3) {
    const mapped = [
      result.sourceVertexToOutputVertex[sourceIndices[offset]!]!,
      result.sourceVertexToOutputVertex[sourceIndices[offset + 1]!]!,
      result.sourceVertexToOutputVertex[sourceIndices[offset + 2]!]!,
    ];
    const unique = [...new Set(mapped)];
    const message = `${context}, source triangle ${offset / 3}`;
    if (unique.length === 3) {
      assert.ok(outputFaces.has(sortedKey(unique)), message + ': mapped face is absent');
      observed.add('face');
    } else if (unique.length === 2) {
      assert.ok(outputEdges.has(sortedKey(unique)), message + ': mapped edge is absent');
      observed.add('edge');
    } else {
      assert.ok(outputVertices.has(unique[0]!), message + ': mapped vertex is absent');
      observed.add('vertex');
    }
  }
  return observed;
}

test('representative bound is tighter than the accumulated sum and covers sampled 3D surfaces both ways', () => {
  const source = roughHeightGrid(8);
  let minZ = Infinity, maxZ = -Infinity;
  for (let vertex = 0; vertex < source.positions.length / 3; vertex += 1) {
    const z = source.positions[vertex * 3 + 2]!;
    minZ = Math.min(minZ, z);
    maxZ = Math.max(maxZ, z);
  }
  assert.ok(maxZ - minZ > 0.5, 'input has non-planar relief');

  const sourceSamples = sampleSurface(source.positions, source.indices, 4);
  for (const target of [73, 49]) {
    const result = simplifyIndexedMesh(source.positions, source.indices, { targetTriangleCount: target });
    const representativeBound = representativeDisplacementBound(source.positions, source.indices, result);
    assert.ok(representativeBound !== null && representativeBound > 0);
    assert.ok(result.objectSpaceErrorBound !== null);
    assert.ok(representativeBound < result.objectSpaceErrorBound * 0.4,
      'representative displacement is materially smaller than the per-collapse sum');

    for (const vertex of new Set(source.indices)) {
      const mapped = result.sourceVertexToOutputVertex[vertex]!;
      assert.ok(mapped < result.positions.length / 3, 'every referenced source vertex has an output representative');
    }
    const sourceToOutput = maxSampleDistance(sourceSamples, result.positions, result.indices);
    const outputSamples = sampleSurface(result.positions, result.indices, 4);
    const outputToSource = maxSampleDistance(outputSamples, source.positions, source.indices);
    const samplingSlack = 1e-5;
    assert.ok(sourceToOutput <= representativeBound + samplingSlack);
    assert.ok(outputToSource <= representativeBound + samplingSlack);
  }
});

test('deterministic rough manifold grids preserve face-image lineage and sampled bounds across levels', () => {
  let distinctLevelCount = 0;
  const observedImages = new Set<'face' | 'edge' | 'vertex'>();
  for (let seed = 1; seed <= 6; seed += 1) {
    const size = 6 + (seed % 4);
    const source = roughHeightGrid(size, seed);
    const triangleCount = source.indices.length / 3;
    const targets = [
      Math.floor(triangleCount * 0.72),
      Math.floor(triangleCount * 0.5),
      Math.floor(triangleCount * 0.25),
    ];
    const sourceSamples = sampleSurface(source.positions, source.indices, 2);
    const actualCounts = new Set<number>([triangleCount]);

    for (const target of targets) {
      const context = `seed=${seed}, size=${size}, target=${target}`;
      const result = simplifyIndexedMesh(source.positions, source.indices, { targetTriangleCount: target });
      const bound = representativeDisplacementBound(source.positions, source.indices, result);
      assert.ok(bound !== null && Number.isFinite(bound), context + ': finite representative bound');
      const observed = assertRepresentativeFaceImages(source.indices, result, context);
      for (const kind of observed) observedImages.add(kind);
      actualCounts.add(result.outputTriangleCount);

      const sourceToOutput = maxSampleDistance(sourceSamples, result.positions, result.indices);
      const outputSamples = sampleSurface(result.positions, result.indices, 2);
      const outputToSource = maxSampleDistance(outputSamples, source.positions, source.indices);
      const slack = Math.max(1e-12, bound * 1e-5);
      assert.ok(sourceToOutput <= bound + slack, context + ': source surface to output');
      assert.ok(outputToSource <= bound + slack, context + ': output surface to source');
    }
    distinctLevelCount += actualCounts.size;
    assert.ok(actualCounts.size >= 3, `seed=${seed}: source plus at least two actual reduced levels`);
  }

  assert.ok(distinctLevelCount >= 18, 'multiple actual levels were exercised across all generated meshes');
  assert.ok(observedImages.has('face'), 'some source faces map to surviving output faces');
  assert.ok(observedImages.has('edge'), 'some source faces map to output edges');
  assert.ok(observedImages.has('vertex'), 'some source faces map to output vertices after multiple collapses');
});

test('zero-collapse identity mapping and extreme Float32 scales preserve the bound', () => {
  const identitySource = roughHeightGrid(5, 9);
  const identity = simplifyIndexedMesh(
    identitySource.positions,
    identitySource.indices,
    { targetTriangleCount: identitySource.indices.length / 3 },
  );
  assert.equal(identity.collapseCount, 0);
  assert.equal(identity.objectSpaceErrorBound, 0);
  assert.equal(representativeDisplacementBound(identitySource.positions, identitySource.indices, identity), 0);
  assertRepresentativeFaceImages(identitySource.indices, identity, 'zero-collapse identity');

  for (const scale of [1e-15, 1e15]) {
    const source = roughHeightGrid(6, 4, scale);
    const result = simplifyIndexedMesh(source.positions, source.indices, { targetTriangleCount: 25 });
    const bound = representativeDisplacementBound(source.positions, source.indices, result);
    assert.ok(bound !== null && Number.isFinite(bound), `scale=${scale}: bound is finite`);
    assertRepresentativeFaceImages(source.indices, result, `scale=${scale}`);
    const sourceSamples = sampleSurface(source.positions, source.indices, 2);
    const outputSamples = sampleSurface(result.positions, result.indices, 2);
    const slack = Math.max(1e-30, bound * 1e-5);
    assert.ok(maxSampleDistance(sourceSamples, result.positions, result.indices) <= bound + slack);
    assert.ok(maxSampleDistance(outputSamples, source.positions, source.indices) <= bound + slack);
  }
});

test('representative bound uses the largest displacement of a single vertex', () => {
  const positions = new Float32Array([0, 0, 0, 5, 0, 0, 0, 5, 0]);
  const output = {
    positions: new Float32Array([3, 4, 0, 5, 0, 4, 0, 5, 0]),
    sourceVertexToOutputVertex: new Uint32Array([0, 1, 2]),
  };
  const error = representativeDisplacementBound(positions, new Uint32Array([0, 1, 2]), output)!;
  assert.ok(error >= 5 && error < 5.000001);
});

test('unused input vertices use a sentinel and do not affect the surface bound', () => {
  const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 9, 8, 7]);
  const indices = new Uint32Array([0, 1, 2]);
  const result = simplifyIndexedMesh(positions, indices, { targetTriangleCount: 1 });
  assert.equal(result.sourceVertexToOutputVertex[3], 0xffff_ffff);
  assert.equal(representativeDisplacementBound(positions, indices, result), 0);
});
