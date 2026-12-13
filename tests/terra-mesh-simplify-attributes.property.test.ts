import assert from 'node:assert/strict';
import test from 'node:test';
import { simplifyAttributeAwareMesh, type AttributeAwareMeshInput } from '../src/terra/geometry/mesh-simplify-attributes.ts';

type V3 = readonly [number, number, number];
function dot(a: V3, b: V3): number { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function sub(a: V3, b: V3): V3 { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function segmentDistance(p: V3, a: V3, b: V3): number {
  const d = sub(b, a), q = sub(p, a), n = dot(d, d);
  const t = n === 0 ? 0 : Math.max(0, Math.min(1, dot(q, d) / n));
  return Math.hypot(p[0] - a[0] - d[0] * t, p[1] - a[1] - d[1] * t, p[2] - a[2] - d[2] * t);
}
function triangleDistance(p: V3, a: V3, b: V3, c: V3): number {
  const ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
  const n: V3 = [ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0]];
  const n2 = dot(n, n);
  const signed = dot(ap, n);
  const projected: V3 = [p[0] - n[0] * signed / n2, p[1] - n[1] * signed / n2, p[2] - n[2] * signed / n2];
  const rel = sub(projected, a);
  const d00 = dot(ab, ab), d01 = dot(ab, ac), d11 = dot(ac, ac), d20 = dot(rel, ab), d21 = dot(rel, ac);
  const denom = d00 * d11 - d01 * d01;
  const v = (d11 * d20 - d01 * d21) / denom, w = (d00 * d21 - d01 * d20) / denom, u = 1 - v - w;
  if (u >= 0 && v >= 0 && w >= 0) return Math.abs(signed) / Math.sqrt(n2);
  return Math.min(segmentDistance(p, a, b), segmentDistance(p, b, c), segmentDistance(p, c, a));
}
function readVertex(positions: Float32Array, indices: Uint32Array, offset: number): V3 {
  const i = indices[offset]! * 3;
  return [positions[i]!, positions[i + 1]!, positions[i + 2]!];
}
function nearestSurfaceDistance(p: V3, positions: Float32Array, indices: Uint32Array): number {
  let best = Infinity;
  for (let i = 0; i < indices.length; i += 3) {
    best = Math.min(best, triangleDistance(p, readVertex(positions, indices, i), readVertex(positions, indices, i + 1), readVertex(positions, indices, i + 2)));
  }
  return best;
}
function randomSurfaceSamples(positions: Float32Array, indices: Uint32Array, seed: number, perTriangle: number): V3[] {
  let state = seed >>> 0;
  const rand = (): number => { state = (Math.imul(state, 1664525) + 1013904223) >>> 0; return state / 0x1_0000_0000; };
  const result: V3[] = [];
  for (let i = 0; i < indices.length; i += 3) {
    const a = readVertex(positions, indices, i), b = readVertex(positions, indices, i + 1), c = readVertex(positions, indices, i + 2);
    for (let sample = 0; sample < perTriangle; sample += 1) {
      let u = rand(), v = rand();
      if (u + v > 1) { u = 1 - u; v = 1 - v; }
      const w = 1 - u - v;
      result.push([w * a[0] + u * b[0] + v * c[0], w * a[1] + u * b[1] + v * c[1], w * a[2] + u * b[2] + v * c[2]]);
    }
  }
  return result;
}
function heightField(seed: number, size = 7): AttributeAwareMeshInput {
  let state = seed >>> 0;
  const rand = (): number => { state = (Math.imul(state, 1664525) + 1013904223) >>> 0; return state / 0x1_0000_0000; };
  const positions = new Float32Array(size * size * 3), normals = new Float32Array(size * size * 3), tangents = new Float32Array(size * size * 4);
  const indices: number[] = [];
  for (let y = 0; y < size; y += 1) for (let x = 0; x < size; x += 1) {
    const i = y * size + x, p = i * 3, t = i * 4;
    positions[p] = x; positions[p + 1] = y; positions[p + 2] = (rand() - 0.5) * 0.22;
    normals[p + 2] = 1;
    tangents[t] = 1; tangents[t + 3] = 1;
  }
  for (let y = 0; y < size - 1; y += 1) for (let x = 0; x < size - 1; x += 1) {
    const a = y * size + x, b = a + 1, d = a + size, c = d + 1;
    indices.push(a, b, c, a, c, d);
  }
  return { positions, indices: new Uint32Array(indices), attributes: { NORMAL: normals, TANGENT: tangents } };
}

test('random height fields have sampled bidirectional surface displacement under the reported bound', () => {
  for (const seed of [1, 7, 0x1234abcd, 0xdecafbad, 0xabcdef01]) {
    const input = heightField(seed);
    const output = simplifyAttributeAwareMesh(input, { targetTriangleCount: 28 });
    assert.ok(output.collapseCount > 0, 'fixture should exercise actual collapses');
    const sourceSamples = randomSurfaceSamples(input.positions, input.indices, seed ^ 0xa5a5a5a5, 8);
    const outputSamples = randomSurfaceSamples(output.positions, output.indices, seed ^ 0x5a5a5a5a, 8);
    const sourceToOutput = Math.max(...sourceSamples.map((p) => nearestSurfaceDistance(p, output.positions, output.indices)));
    const outputToSource = Math.max(...outputSamples.map((p) => nearestSurfaceDistance(p, input.positions, input.indices)));
    assert.ok(sourceToOutput <= output.objectSpaceErrorBound + 1e-5, `seed ${seed}: source→output ${sourceToOutput} > bound ${output.objectSpaceErrorBound}`);
    assert.ok(outputToSource <= output.objectSpaceErrorBound + 1e-5, `seed ${seed}: output→source ${outputToSource} > bound ${output.objectSpaceErrorBound}`);
  }
});

test('preserves every original boundary vertex and deterministically locks tangent handedness transitions', () => {
  const input = heightField(42, 7);
  const tangent = input.attributes.TANGENT!.slice();
  for (let y = 0; y < 7; y += 1) for (let x = 4; x < 7; x += 1) tangent[(y * 7 + x) * 4 + 3] = -1;
  const withHandedness = { ...input, attributes: { ...input.attributes, TANGENT: tangent } };
  const a = simplifyAttributeAwareMesh(withHandedness, { targetTriangleCount: 28 });
  const b = simplifyAttributeAwareMesh(withHandedness, { targetTriangleCount: 28 });
  assert.deepEqual(a.positions, b.positions);
  assert.deepEqual(a.indices, b.indices);
  assert.deepEqual(a.attributes.NORMAL, b.attributes.NORMAL);
  assert.deepEqual(a.attributes.TANGENT, b.attributes.TANGENT);
  assert.deepEqual(a.sourceVertexToOutputVertex, b.sourceVertexToOutputVertex);
  assert.ok(a.collapseCount > 0);

  const remap = a.sourceVertexToOutputVertex;
  for (let y = 0; y < 7; y += 1) for (let x = 0; x < 7; x += 1) {
    const source = y * 7 + x, boundary = x === 0 || y === 0 || x === 6 || y === 6;
    if (boundary) {
      const output = remap[source]!;
      assert.notEqual(output, 0xffff_ffff);
      assert.deepEqual(
        [a.positions[output * 3], a.positions[output * 3 + 1], a.positions[output * 3 + 2]],
        [input.positions[source * 3], input.positions[source * 3 + 1], input.positions[source * 3 + 2]],
      );
    }
  }
  for (let y = 1; y < 6; y += 1) {
    const left = remap[y * 7 + 3]!, right = remap[y * 7 + 4]!;
    assert.notEqual(left, right, 'opposite tangent handedness must not be interpolated together');
    assert.equal(a.attributes.TANGENT![left * 4 + 3], 1);
    assert.equal(a.attributes.TANGENT![right * 4 + 3], -1);
  }
  for (let i = 0; i < a.positions.length / 3; i += 1) {
    const p = i * 3, t = i * 4, n = a.attributes.NORMAL!, tangentOut = a.attributes.TANGENT!;
    assert.ok(Math.abs(Math.hypot(n[p]!, n[p + 1]!, n[p + 2]!) - 1) < 1e-5);
    assert.ok(Math.abs(Math.hypot(tangentOut[t]!, tangentOut[t + 1]!, tangentOut[t + 2]!) - 1) < 1e-5);
    assert.ok(Math.abs(n[p]! * tangentOut[t]! + n[p + 1]! * tangentOut[t + 1]! + n[p + 2]! * tangentOut[t + 2]!) < 1e-5);
    assert.ok(Math.abs(Math.abs(tangentOut[t + 3]!) - 1) < 1e-6);
  }
});
