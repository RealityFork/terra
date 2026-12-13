import assert from 'node:assert/strict';
import test from 'node:test';
import { simplifyAttributeAwareMesh } from '../src/terra/geometry/mesh-simplify-attributes.ts';
import { representativeDisplacementBound } from '../src/terra/geometry/mesh-simplify-representative-bound.ts';
import { createAttributeAwareLodFixture } from './terra-attribute-aware-lod-gpu.browser.ts';

type Vec3 = readonly [number, number, number];
const key = (values: readonly number[]) => [...values].sort((a, b) => a - b).join(',');

function triangle(positions: Float32Array, indices: Uint32Array, offset: number): [Vec3, Vec3, Vec3] {
  return [0, 1, 2].map((corner) => {
    const base = indices[offset + corner]! * 3;
    return [positions[base]!, positions[base + 1]!, positions[base + 2]!] as const;
  }) as [Vec3, Vec3, Vec3];
}

function samples(positions: Float32Array, indices: Uint32Array, divisions: number): Vec3[] {
  const result: Vec3[] = [];
  for (let offset = 0; offset < indices.length; offset += 3) {
    const [a, b, c] = triangle(positions, indices, offset);
    for (let i = 0; i <= divisions; i += 1) {
      for (let j = 0; j <= divisions - i; j += 1) {
        const u = i / divisions, v = j / divisions, w = 1 - u - v;
        result.push([
          u * a[0] + v * b[0] + w * c[0],
          u * a[1] + v * b[1] + w * c[1],
          u * a[2] + v * b[2] + w * c[2],
        ]);
      }
    }
  }
  return result;
}

function pointTriangleDistance(p: Vec3, [a, b, c]: [Vec3, Vec3, Vec3]): number {
  const sub = (x: Vec3, y: Vec3): Vec3 => [x[0] - y[0], x[1] - y[1], x[2] - y[2]];
  const dot = (x: Vec3, y: Vec3) => x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
  const dist = (x: Vec3, y: Vec3) => Math.hypot(x[0] - y[0], x[1] - y[1], x[2] - y[2]);
  const segment = (x: Vec3, u: Vec3, v: Vec3) => {
    const d = sub(v, u), denominator = dot(d, d);
    const t = denominator === 0 ? 0 : Math.max(0, Math.min(1, dot(sub(x, u), d) / denominator));
    return dist(x, [u[0] + t * d[0], u[1] + t * d[1], u[2] + t * d[2]]);
  };
  const ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
  const n: Vec3 = [ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0]];
  const n2 = dot(n, n), signed = dot(ap, n);
  const projected: Vec3 = [p[0] - n[0] * signed / n2, p[1] - n[1] * signed / n2, p[2] - n[2] * signed / n2];
  const rel = sub(projected, a), d00 = dot(ab, ab), d01 = dot(ab, ac), d11 = dot(ac, ac);
  const d20 = dot(rel, ab), d21 = dot(rel, ac), denominator = d00 * d11 - d01 * d01;
  const v = (d11 * d20 - d01 * d21) / denominator, w = (d00 * d21 - d01 * d20) / denominator;
  const u = 1 - v - w;
  if (u >= -1e-10 && v >= -1e-10 && w >= -1e-10) return Math.abs(signed) / Math.sqrt(n2);
  return Math.min(segment(p, a, b), segment(p, b, c), segment(p, c, a));
}

function maxSurfaceSampleDistance(points: readonly Vec3[], positions: Float32Array, indices: Uint32Array): number {
  let maximum = 0;
  for (const point of points) {
    let nearest = Infinity;
    for (let offset = 0; offset < indices.length; offset += 3) {
      nearest = Math.min(nearest, pointTriangleDistance(point, triangle(positions, indices, offset)));
    }
    maximum = Math.max(maximum, nearest);
  }
  return maximum;
}

function assertFaceImages(
  sourceIndices: Uint32Array,
  sourceToOutput: Uint32Array,
  outputIndices: Uint32Array,
): void {
  const outputFaces = new Set<string>(), outputEdges = new Set<string>(), outputVertices = new Set<number>();
  for (let offset = 0; offset < outputIndices.length; offset += 3) {
    const face = [outputIndices[offset]!, outputIndices[offset + 1]!, outputIndices[offset + 2]!];
    outputFaces.add(key(face));
    for (let i = 0; i < 3; i += 1) {
      outputEdges.add(key([face[i]!, face[(i + 1) % 3]!]));
      outputVertices.add(face[i]!);
    }
  }
  const mappedFaceImages = new Set<string>();
  for (let offset = 0; offset < sourceIndices.length; offset += 3) {
    const image = [
      sourceToOutput[sourceIndices[offset]!]!,
      sourceToOutput[sourceIndices[offset + 1]!]!,
      sourceToOutput[sourceIndices[offset + 2]!]!,
    ];
    const unique = [...new Set(image)];
    if (unique.length === 3) {
      assert.ok(outputFaces.has(key(unique)), 'source face maps onto an output face');
      mappedFaceImages.add(key(unique));
    } else if (unique.length === 2) {
      assert.ok(outputEdges.has(key(unique)), 'deleted source face maps onto a surviving output edge');
      mappedFaceImages.add(key(unique));
    } else {
      assert.ok(outputVertices.has(unique[0]!), 'deleted source face maps onto an output vertex');
      mappedFaceImages.add(key(unique));
    }
  }
  for (const face of outputFaces) assert.ok(mappedFaceImages.has(face), 'every output face has a source-face preimage');
}

test('attribute-aware representative bound satisfies face-image and sampled symmetric surface checks', () => {
  const input = createAttributeAwareLodFixture(12).input;
  const sourceSamples = samples(input.positions, input.indices, 3);
  for (const targetTriangleCount of [121, 60]) {
    const result = simplifyAttributeAwareMesh(input, { targetTriangleCount });
    const bound = representativeDisplacementBound(input.positions, input.indices, result);
    assert.ok(bound !== null && bound > 0);
    assert.ok(bound < result.objectSpaceErrorBound * 0.2, 'tight bound should materially improve the accumulated diagnostic');
    assertFaceImages(input.indices, result.sourceVertexToOutputVertex, result.indices);

    const reducedSamples = samples(result.positions, result.indices, 3);
    const sourceToReduced = maxSurfaceSampleDistance(sourceSamples, result.positions, result.indices);
    const reducedToSource = maxSurfaceSampleDistance(reducedSamples, input.positions, input.indices);
    const slack = Math.max(1e-5, bound * 1e-5);
    assert.ok(sourceToReduced <= bound + slack, 'sampled source surface stays within the tight bound');
    assert.ok(reducedToSource <= bound + slack, 'sampled reduced surface stays within the tight bound');
  }
});
