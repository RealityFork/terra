import assert from 'node:assert/strict';
import test from 'node:test';
import { simplifyAttributeAwareMesh, type AttributeAwareMeshInput } from '../src/terra/geometry/mesh-simplify-attributes.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { surfaceCoverBound } from '../src/terra/geometry/mesh-surface-cover-bound.ts';
import { representativeDisplacementBound } from '../src/terra/geometry/mesh-simplify-representative-bound.ts';

type V3 = readonly [number, number, number];

function grid(size: number, scale: number, heightMode: number): AttributeAwareMeshInput {
  const positions = new Float32Array(size * size * 3);
  const normals = new Float32Array(size * size * 3);
  const uvs = new Float32Array(size * size * 2);
  const colors = new Float32Array(size * size * 3);
  const indices: number[] = [];
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      const vertex = y * size + x;
      const p = vertex * 3, uv = vertex * 2;
      const px = (x - (size - 1) * 0.5) * scale;
      const py = (y - (size - 1) * 0.5) * scale;
      const wave = Math.sin(x * 1.37 + heightMode) * Math.cos(y * 0.91 - heightMode);
      const ridge = ((x + 2 * y + heightMode) % 4) * 0.025;
      positions[p] = px;
      positions[p + 1] = py;
      positions[p + 2] = scale * (heightMode === 0 ? 0 : 0.12 * wave + ridge);
      normals[p] = 0;
      normals[p + 1] = 0;
      normals[p + 2] = 1;
      uvs[uv] = x / (size - 1);
      uvs[uv + 1] = y / (size - 1);
      colors[p] = x / (size - 1);
      colors[p + 1] = y / (size - 1);
      colors[p + 2] = 0.25;
    }
  }
  for (let y = 0; y < size - 1; y += 1) {
    for (let x = 0; x < size - 1; x += 1) {
      const a = y * size + x, b = a + 1, d = a + size, c = d + 1;
      if ((x + y + heightMode) % 2 === 0) indices.push(a, b, c, a, c, d);
      else indices.push(a, b, d, b, c, d);
    }
  }
  return {
    positions,
    indices: new Uint32Array(indices),
    attributes: { NORMAL: normals, TEXCOORD_0: uvs, COLOR_0: colors },
  };
}

function touchingSeamGrid(size: number): AttributeAwareMeshInput {
  const positions: number[] = [], normals: number[] = [], uvs: number[] = [];
  const indices: number[] = [];
  for (let side = 0; side < 2; side += 1) {
    const base = positions.length / 3;
    for (let y = 0; y < size; y += 1) {
      for (let x = 0; x < size; x += 1) {
        const px = (side === 0 ? x - size + 1 : x) / (size - 1);
        positions.push(px, y / (size - 1), 0);
        normals.push(0, 0, 1);
        uvs.push((side === 0 ? 0 : 10) + x / (size - 1), y / (size - 1));
      }
    }
    for (let y = 0; y < size - 1; y += 1) {
      for (let x = 0; x < size - 1; x += 1) {
        const a = base + y * size + x, b = a + 1, d = a + size, c = d + 1;
        indices.push(a, b, c, a, c, d);
      }
    }
  }
  return {
    positions: new Float32Array(positions),
    indices: new Uint32Array(indices),
    attributes: { NORMAL: new Float32Array(normals), TEXCOORD_0: new Float32Array(uvs) },
  };
}

function readTriangle(positions: Float32Array, indices: Uint32Array, offset: number): [V3, V3, V3] {
  return [0, 1, 2].map((corner) => {
    const base = indices[offset + corner]! * 3;
    return [positions[base]!, positions[base + 1]!, positions[base + 2]!] as const;
  }) as [V3, V3, V3];
}

function edgeKey(a: number, b: number): string {
  return a < b ? a + ',' + b : b + ',' + a;
}

function faceKey(values: readonly number[]): string {
  return [...values].sort((a, b) => a - b).join(',');
}

function assertFaceImages(input: AttributeAwareMeshInput, output: ReturnType<typeof simplifyAttributeAwareMesh>): void {
  const outputFaces = new Set<string>();
  const outputEdges = new Set<string>();
  const outputVertices = new Set<number>();
  const faceImages = new Set<string>();
  for (let offset = 0; offset < output.indices.length; offset += 3) {
    const face = [output.indices[offset]!, output.indices[offset + 1]!, output.indices[offset + 2]!];
    outputFaces.add(faceKey(face));
    faceImages.add(faceKey(face));
    for (let corner = 0; corner < 3; corner += 1) {
      outputEdges.add(edgeKey(face[corner]!, face[(corner + 1) % 3]!));
      outputVertices.add(face[corner]!);
    }
  }
  for (let offset = 0; offset < input.indices.length; offset += 3) {
    const image = [
      output.sourceVertexToOutputVertex[input.indices[offset]!]!,
      output.sourceVertexToOutputVertex[input.indices[offset + 1]!]!,
      output.sourceVertexToOutputVertex[input.indices[offset + 2]!]!,
    ];
    assert.ok(image.every((vertex) => vertex !== 0xffff_ffff), 'every referenced source vertex has an output representative');
    const unique = [...new Set(image)];
    if (unique.length === 3) assert.ok(outputFaces.has(faceKey(unique)), 'source face image is an output face');
    else if (unique.length === 2) assert.ok(outputEdges.has(edgeKey(unique[0]!, unique[1]!)), 'source face image is a surviving output edge');
    else assert.ok(outputVertices.has(unique[0]!), 'source face image is an output vertex');
    faceImages.add(faceKey(unique));
  }
  for (const outputFace of outputFaces) assert.ok(faceImages.has(outputFace), 'each output face has an input-face preimage');
}

function subtract(a: V3, b: V3): V3 { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function dot(a: V3, b: V3): number { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function distance(a: V3, b: V3): number { return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]); }

function pointSegmentDistance(point: V3, a: V3, b: V3): number {
  const ab = subtract(b, a);
  const lengthSquared = dot(ab, ab);
  const t = lengthSquared === 0 ? 0 : Math.max(0, Math.min(1, dot(subtract(point, a), ab) / lengthSquared));
  return distance(point, [a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t]);
}

function pointTriangleDistance(point: V3, [a, b, c]: [V3, V3, V3]): number {
  const ab = subtract(b, a), ac = subtract(c, a), ap = subtract(point, a);
  const normal: V3 = [
    ab[1] * ac[2] - ab[2] * ac[1],
    ab[2] * ac[0] - ab[0] * ac[2],
    ab[0] * ac[1] - ab[1] * ac[0],
  ];
  const normalSquared = dot(normal, normal);
  const signed = dot(ap, normal);
  const projected: V3 = [
    point[0] - normal[0] * signed / normalSquared,
    point[1] - normal[1] * signed / normalSquared,
    point[2] - normal[2] * signed / normalSquared,
  ];
  const relative = subtract(projected, a);
  const d00 = dot(ab, ab), d01 = dot(ab, ac), d11 = dot(ac, ac);
  const d20 = dot(relative, ab), d21 = dot(relative, ac);
  const denominator = d00 * d11 - d01 * d01;
  const v = (d11 * d20 - d01 * d21) / denominator;
  const w = (d00 * d21 - d01 * d20) / denominator;
  const u = 1 - v - w;
  if (u >= -1e-10 && v >= -1e-10 && w >= -1e-10) return Math.abs(signed) / Math.sqrt(normalSquared);
  return Math.min(pointSegmentDistance(point, a, b), pointSegmentDistance(point, b, c), pointSegmentDistance(point, c, a));
}

function surfaceSamples(positions: Float32Array, indices: Uint32Array, divisions = 3): V3[] {
  const points: V3[] = [];
  for (let offset = 0; offset < indices.length; offset += 3) {
    const [a, b, c] = readTriangle(positions, indices, offset);
    for (let i = 0; i <= divisions; i += 1) {
      for (let j = 0; j <= divisions - i; j += 1) {
        const u = i / divisions, v = j / divisions, w = 1 - u - v;
        points.push([
          u * a[0] + v * b[0] + w * c[0],
          u * a[1] + v * b[1] + w * c[1],
          u * a[2] + v * b[2] + w * c[2],
        ]);
      }
    }
  }
  return points;
}

function directedSampledDistance(points: readonly V3[], targetPositions: Float32Array, targetIndices: Uint32Array): number {
  let maximum = 0;
  for (const point of points) {
    let nearest = Infinity;
    for (let offset = 0; offset < targetIndices.length; offset += 3) {
      nearest = Math.min(nearest, pointTriangleDistance(point, readTriangle(targetPositions, targetIndices, offset)));
    }
    maximum = Math.max(maximum, nearest);
  }
  return maximum;
}

function assertBound(input: AttributeAwareMeshInput, targetTriangleCount: number): void {
  const output = simplifyAttributeAwareMesh(input, { targetTriangleCount });
  const tightBound = representativeDisplacementBound(input.positions, input.indices, output);
  assert.ok(tightBound !== null && Number.isFinite(tightBound) && tightBound >= 0);
  assertFaceImages(input, output);

  const originalSamples = surfaceSamples(input.positions, input.indices);
  const reducedSamples = surfaceSamples(output.positions, output.indices);
  const forward = directedSampledDistance(originalSamples, output.positions, output.indices);
  const reverse = directedSampledDistance(reducedSamples, input.positions, input.indices);
  const extent = Math.hypot(
    Math.max(...Array.from(input.positions).filter((_, i) => i % 3 === 0)) -
      Math.min(...Array.from(input.positions).filter((_, i) => i % 3 === 0)),
    Math.max(...Array.from(input.positions).filter((_, i) => i % 3 === 1)) -
      Math.min(...Array.from(input.positions).filter((_, i) => i % 3 === 1)),
    Math.max(...Array.from(input.positions).filter((_, i) => i % 3 === 2)) -
      Math.min(...Array.from(input.positions).filter((_, i) => i % 3 === 2)),
  );
  const tolerance = Math.max(Number.MIN_VALUE, extent * 2e-5, tightBound * 2e-5);
  assert.ok(forward <= tightBound + tolerance, 'sampled source-to-output distance exceeds representative bound');
  assert.ok(reverse <= tightBound + tolerance, 'sampled output-to-source distance exceeds representative bound');
  const cover = surfaceCoverBound(input, output, tightBound);
  assert.ok(cover <= tightBound);
  assert.ok(forward <= cover + tolerance, 'surface cover must include input-to-output distances');
  assert.ok(reverse <= cover + tolerance, 'surface cover must include output-to-input distances');
}

test('deterministic generated meshes preserve lineage and symmetric bound across scales and triangulations', () => {
  for (const [size, scale, heightMode, targetRatio] of [
    [5, 1e-3, 0, 0.5],
    [7, 1, 1, 0.6],
    [8, 1e3, 2, 0.5],
  ] as const) {
    const input = grid(size, scale, heightMode);
    const target = Math.floor((input.indices.length / 3) * targetRatio);
    const output = simplifyAttributeAwareMesh(input, { targetTriangleCount: target });
    assertBound(input, target);
    assert.ok(output.collapseCount > 0, 'fixture must exercise successful edge collapses');
  }
});

test('touching position-duplicate seam charts keep distinct lineages and satisfy the geometry bound', () => {
  const input = touchingSeamGrid(7);
  const output = simplifyAttributeAwareMesh(input, { targetTriangleCount: 100 });
  assert.ok(output.collapseCount > 0);
  assert.ok(output.protectedSeamVertexCount >= 14);
  assertBound(input, 100);
});

test('surface coverage tightens a planar bound while reversed witnesses keep the original bound', () => {
  const input = grid(8, 1, 0);
  const output = simplifyAttributeAwareMesh(input, { targetTriangleCount: 48 });
  const original = representativeDisplacementBound(input.positions, input.indices, output)!;
  assert.ok(original > 0);
  assert.ok(surfaceCoverBound(input, output, original) < original);
  const flipped = output.indices.slice();
  for (let i = 0; i < flipped.length; i += 3) {
    [flipped[i+1], flipped[i+2]] = [flipped[i+2]!, flipped[i+1]!];
  }
  assert.equal(surfaceCoverBound(input, { ...output, indices: flipped }, original), original);
});

test('surface LODs preserve source face orientation across successive collapses on a folded patch', () => {
  const positions: number[] = [], indices: number[] = [];
  for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) {
    positions.push(x, y, 4 * Math.sin(x * 1.37 + .4) * Math.cos(y * .91 - .3));
    if (x && y) {
      const c = y * 8 + x, b = c - 8, a = b - 1, d = c - 1;
      indices.push(a, b, c, a, c, d);
    }
  }
  const input = { positions: Float32Array.from(positions), indices: Uint32Array.from(indices), attributes: {} };
  const lod = prepareAttributeAwareLods(input, { targetTriangleCounts: [32], retainSourceVertexMapping: true,
    refineSurfaceError: true }).levels[1]!;
  assert.ok(lod.triangleCount < indices.length / 3);
  const mapped = input.indices.map(v => lod.sourceVertexToOutputVertex![v]!);
  function faceNormal([a, b, c]: [V3, V3, V3]): V3 {
    const u = subtract(b, a), v = subtract(c, a);
    return [u[1]*v[2] - u[2]*v[1], u[2]*v[0] - u[0]*v[2], u[0]*v[1] - u[1]*v[0]];
  }
  for (let i = 0; i < mapped.length; i += 3) {
    if (new Set(mapped.subarray(i, i + 3)).size < 3) continue;
    const source = faceNormal(readTriangle(input.positions, input.indices, i));
    const reduced = faceNormal(readTriangle(lod.positions, mapped, i));
    assert.ok(dot(source, reduced) > 0, 'surviving face must still face its original hemisphere');
  }
});

test('target above input triangle count exercises the identity geometry bound', () => {
  const input = grid(5, 2, 0);
  const output = simplifyAttributeAwareMesh(input, { targetTriangleCount: input.indices.length / 3 });
  assert.equal(output.collapseCount, 0);
  assert.equal(representativeDisplacementBound(input.positions, input.indices, output), 0);
  assertFaceImages(input, output);
});
