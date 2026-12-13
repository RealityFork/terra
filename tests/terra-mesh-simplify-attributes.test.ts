import assert from 'node:assert/strict';
import test from 'node:test';
import {
  AttributeAwareSimplifyError,
  AttributeAwareWorkBudget,
  createAttributeAwareSimplifierSession,
  simplifyAttributeAwareMesh,
  type AttributeAwareMeshInput,
} from '../src/terra/geometry/mesh-simplify-attributes.ts';

function flatGrid(size: number): AttributeAwareMeshInput {
  const positions = new Float32Array(size * size * 3);
  const normals = new Float32Array(size * size * 3);
  const uvs = new Float32Array(size * size * 2);
  const colors = new Float32Array(size * size * 4);
  const tangents = new Float32Array(size * size * 4);
  const indices: number[] = [];
  for (let y = 0; y < size; y += 1) for (let x = 0; x < size; x += 1) {
    const vertex = y * size + x;
    const p = vertex * 3, uv = vertex * 2, rgba = vertex * 4;
    const fx = x - (size - 1) / 2, fy = y - (size - 1) / 2;
    positions[p] = fx; positions[p + 1] = fy;
    normals[p + 2] = 1;
    uvs[uv] = fx; uvs[uv + 1] = fy;
    colors[rgba] = fx; colors[rgba + 1] = fy; colors[rgba + 2] = 0.25; colors[rgba + 3] = 1;
    tangents[rgba] = 1; tangents[rgba + 3] = 1;
  }
  for (let y = 0; y < size - 1; y += 1) for (let x = 0; x < size - 1; x += 1) {
    const a = y * size + x, b = a + 1, d = a + size, c = d + 1;
    indices.push(a, b, c, a, c, d);
  }
  return {
    positions,
    indices: new Uint32Array(indices),
    attributes: {
      NORMAL: normals,
      TEXCOORD_0: uvs,
      COLOR_0: colors,
      TANGENT: tangents,
    },
  };
}

test('progressive snapshots match independent source runs byte-for-byte for grids and protected seams', () => {
  for (const input of [flatGrid(12), seamGrid(13).input]) {
    const source=input.indices.length/3, targets=[source,Math.floor(source*.9),Math.floor(source*.7),Math.floor(source*.7),Math.floor(source*.45),1];
    const session=createAttributeAwareSimplifierSession(input);
    let prior:Float32Array | undefined;
    for(const target of targets){
      const actual=session.snapshot(target), expected=simplifyAttributeAwareMesh(input,{targetTriangleCount:target});
      assert.deepEqual(actual,expected, 'geometry, attributes, representative mapping and bounds match independent run at '+target);
      if(prior) assert.notEqual(actual.positions,prior,'snapshots own detached output arrays');
      prior=actual.positions;
    }
    assert.throws(()=>session.snapshot(source),/descending/);
  }
});

test('progressive traversal charges less repeated work while preserving typed budget exhaustion', () => {
  const input=flatGrid(16), source=input.indices.length/3, targets=[source,Math.floor(source*.9),Math.floor(source*.7),Math.floor(source*.5)];
  class CountingBudget extends AttributeAwareWorkBudget { total=0; override charge(units:number){super.charge(units);this.total+=units;} }
  const progressive=new CountingBudget(), session=createAttributeAwareSimplifierSession(input,progressive);
  for(const target of targets)session.snapshot(target);
  const independent=new CountingBudget();for(const target of targets)simplifyAttributeAwareMesh(input,{targetTriangleCount:target,workBudget:independent});
  assert.ok(progressive.total<independent.total,'shared candidate traversal removes repeated charged work');
  const limited=new AttributeAwareWorkBudget(1);
  assert.throws(()=>createAttributeAwareSimplifierSession(input,limited),/budget exceeded/);
});

function seamGrid(size: number): { input: AttributeAwareMeshInput; leftSeam: number[]; rightSeam: number[] } {
  const positions: number[] = [], normals: number[] = [], uvs: number[] = [], colors: number[] = [], tangents: number[] = [];
  const indices: number[] = [];
  const leftSeam: number[] = [], rightSeam: number[] = [];
  const addVertex = (x: number, y: number, rightChart: boolean): number => {
    const id = positions.length / 3;
    const px = x - (size - 1) / 2, py = y - (size - 1) / 2;
    positions.push(px, py, 0);
    normals.push(0, 0, 1);
    uvs.push(px + (rightChart ? 100 : 0), py);
    colors.push(px + (rightChart ? 100 : 0), py, 0.5, 1);
    tangents.push(1, 0, 0, 1);
    return id;
  };
  const left: number[][] = [];
  const right: number[][] = [];
  for (let y = 0; y < size; y += 1) {
    left[y] = [];
    right[y] = [];
    for (let x = 0; x <= Math.floor((size - 1) / 2); x += 1) {
      left[y]![x] = addVertex(x, y, false);
    }
    for (let x = Math.floor((size - 1) / 2); x < size; x += 1) {
      right[y]![x] = addVertex(x, y, true);
    }
    leftSeam.push(left[y]![Math.floor((size - 1) / 2)]!);
    rightSeam.push(right[y]![Math.floor((size - 1) / 2)]!);
  }
  const middle = Math.floor((size - 1) / 2);
  for (let y = 0; y < size - 1; y += 1) {
    for (let x = 0; x < middle; x += 1) {
      const a = left[y]![x]!, b = left[y]![x + 1]!, d = left[y + 1]![x]!, c = left[y + 1]![x + 1]!;
      indices.push(a, b, c, a, c, d);
    }
    for (let x = middle; x < size - 1; x += 1) {
      const a = right[y]![x]!, b = right[y]![x + 1]!, d = right[y + 1]![x]!, c = right[y + 1]![x + 1]!;
      indices.push(a, b, c, a, c, d);
    }
  }
  return {
    input: {
      positions: new Float32Array(positions),
      indices: new Uint32Array(indices),
      attributes: {
        NORMAL: new Float32Array(normals),
        TEXCOORD_0: new Float32Array(uvs),
        COLOR_0: new Float32Array(colors),
        TANGENT: new Float32Array(tangents),
      },
    },
    leftSeam,
    rightSeam,
  };
}

type V3 = readonly [number, number, number];
function sub(a: V3, b: V3): V3 { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function dot(a: V3, b: V3): number { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function dist(a: V3, b: V3): number { return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]); }
function segmentDistance(p: V3, a: V3, b: V3): number {
  const ab = sub(b, a), ap = sub(p, a);
  const denom = dot(ab, ab);
  const t = denom === 0 ? 0 : Math.max(0, Math.min(1, dot(ap, ab) / denom));
  return dist(p, [a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t]);
}
function triangleDistance(p: V3, a: V3, b: V3, c: V3): number {
  const ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
  const n: V3 = [
    ab[1] * ac[2] - ab[2] * ac[1],
    ab[2] * ac[0] - ab[0] * ac[2],
    ab[0] * ac[1] - ab[1] * ac[0],
  ];
  const n2 = dot(n, n), signed = dot(ap, n);
  const projected: V3 = [p[0] - n[0] * signed / n2, p[1] - n[1] * signed / n2, p[2] - n[2] * signed / n2];
  const rel = sub(projected, a);
  const d00 = dot(ab, ab), d01 = dot(ab, ac), d11 = dot(ac, ac);
  const d20 = dot(rel, ab), d21 = dot(rel, ac);
  const denom = d00 * d11 - d01 * d01;
  const v = (d11 * d20 - d01 * d21) / denom;
  const w = (d00 * d21 - d01 * d20) / denom;
  const u = 1 - v - w;
  if (u >= 0 && v >= 0 && w >= 0) return Math.abs(signed) / Math.sqrt(n2);
  return Math.min(segmentDistance(p, a, b), segmentDistance(p, b, c), segmentDistance(p, c, a));
}
function maxSampleDistance(from: Float32Array, fromIndices: Uint32Array, to: Float32Array, toIndices: Uint32Array): number {
  let maximum = 0;
  for (let offset = 0; offset < fromIndices.length; offset += 3) {
    const points = [0, 1, 2].map((corner) => {
      const base = fromIndices[offset + corner]! * 3;
      return [from[base]!, from[base + 1]!, from[base + 2]!] as const;
    });
    const samples: V3[] = [
      points[0]!, points[1]!, points[2]!,
      [
        (points[0]![0] + points[1]![0] + points[2]![0]) / 3,
        (points[0]![1] + points[1]![1] + points[2]![1]) / 3,
        (points[0]![2] + points[1]![2] + points[2]![2]) / 3,
      ],
    ];
    for (const sample of samples) {
      let nearest = Infinity;
      for (let target = 0; target < toIndices.length; target += 3) {
        const read = (corner: number): V3 => {
          const base = toIndices[target + corner]! * 3;
          return [to[base]!, to[base + 1]!, to[base + 2]!];
        };
        nearest = Math.min(nearest, triangleDistance(sample, read(0), read(1), read(2)));
      }
      maximum = Math.max(maximum, nearest);
    }
  }
  return maximum;
}

test('interpolates supported attributes and keeps tangent frames valid through real collapses', () => {
  const input = flatGrid(8);
  const before = {
    positions: input.positions.slice(),
    indices: input.indices.slice(),
    normal: input.attributes.NORMAL!.slice(),
    uv: input.attributes.TEXCOORD_0!.slice(),
    color: input.attributes.COLOR_0!.slice(),
    tangent: input.attributes.TANGENT!.slice(),
  };
  const result = simplifyAttributeAwareMesh(input, { targetTriangleCount: 48 });
  assert.ok(result.collapseCount > 0);
  assert.ok(result.outputTriangleCount < result.inputTriangleCount);
  assert.equal(result.attributesPreserved, true);
  assert.equal(result.attributes.NORMAL!.length, result.positions.length);
  assert.equal(result.attributes.TEXCOORD_0!.length, result.positions.length / 3 * 2);
  assert.equal(result.attributes.COLOR_0!.length, result.positions.length / 3 * 4);
  assert.equal(result.attributes.TANGENT!.length, result.positions.length / 3 * 4);

  for (let vertex = 0; vertex < result.positions.length / 3; vertex += 1) {
    const p = vertex * 3, uv = vertex * 2, rgba = vertex * 4;
    const n = result.attributes.NORMAL!, t = result.attributes.TANGENT!;
    const normalLength = Math.hypot(n[p]!, n[p + 1]!, n[p + 2]!);
    const tangentLength = Math.hypot(t[rgba]!, t[rgba + 1]!, t[rgba + 2]!);
    const orthogonality = n[p]! * t[rgba]! + n[p + 1]! * t[rgba + 1]! + n[p + 2]! * t[rgba + 2]!;
    assert.ok(Math.abs(normalLength - 1) < 1e-5);
    assert.ok(Math.abs(tangentLength - 1) < 1e-5);
    assert.ok(Math.abs(orthogonality) < 1e-5);
    assert.equal(t[rgba + 3], 1);
    assert.ok(Math.abs(result.attributes.TEXCOORD_0![uv]! - result.positions[p]!) < 1e-5);
    assert.ok(Math.abs(result.attributes.TEXCOORD_0![uv + 1]! - result.positions[p + 1]!) < 1e-5);
    assert.ok(Math.abs(result.attributes.COLOR_0![rgba]! - result.positions[p]!) < 1e-5);
    assert.ok(Math.abs(result.attributes.COLOR_0![rgba + 1]! - result.positions[p + 1]!) < 1e-5);
  }
  assert.deepEqual(input.positions, before.positions);
  assert.deepEqual(input.indices, before.indices);
  assert.deepEqual(input.attributes.NORMAL, before.normal);
  assert.deepEqual(input.attributes.TEXCOORD_0, before.uv);
  assert.deepEqual(input.attributes.COLOR_0, before.color);
  assert.deepEqual(input.attributes.TANGENT, before.tangent);
});

test('locks UV/color seam cohorts while simplifying interiors of both charts', () => {
  const { input, leftSeam, rightSeam } = seamGrid(8);
  const result = simplifyAttributeAwareMesh(input, { targetTriangleCount: 60 });
  assert.ok(result.collapseCount > 0);
  assert.ok(result.protectedSeamVertexCount >= leftSeam.length + rightSeam.length);
  const uv = result.attributes.TEXCOORD_0!;
  for (let y = 0; y < leftSeam.length; y += 1) {
    const left = result.sourceVertexToOutputVertex[leftSeam[y]!]!;
    const right = result.sourceVertexToOutputVertex[rightSeam[y]!]!;
    assert.notEqual(left, 0xffff_ffff);
    assert.notEqual(right, 0xffff_ffff);
    assert.notEqual(left, right, 'the two chart copies must remain distinct vertices');
    assert.deepEqual(
      [result.positions[left * 3], result.positions[left * 3 + 1], result.positions[left * 3 + 2]],
      [result.positions[right * 3], result.positions[right * 3 + 1], result.positions[right * 3 + 2]],
    );
    assert.equal(uv[left * 2]! + 100, uv[right * 2]);
  }
});

test('sampled geometric displacement in both directions remains below the position bound', () => {
  const input = flatGrid(8);
  const result = simplifyAttributeAwareMesh(input, { targetTriangleCount: 48 });
  assert.ok(result.collapseCount > 0);
  assert.ok(Number.isFinite(result.objectSpaceErrorBound) && result.objectSpaceErrorBound > 0);
  const sourceToResult = maxSampleDistance(input.positions, input.indices, result.positions, result.indices);
  const resultToSource = maxSampleDistance(result.positions, result.indices, input.positions, input.indices);
  assert.ok(sourceToResult <= result.objectSpaceErrorBound + 1e-5);
  assert.ok(resultToSource <= result.objectSpaceErrorBound + 1e-5);
});

test('rejects ambiguous duplicate positions and unsupported/malformed attributes', () => {
  const duplicate = {
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0]),
    indices: new Uint32Array([0, 1, 2, 3, 1, 2]),
    attributes: { NORMAL: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]) },
  };
  assert.throws(() => simplifyAttributeAwareMesh(duplicate, { targetTriangleCount: 1 }), /consistent winding|ambiguous/);

  const base = flatGrid(4);
  assert.throws(() => simplifyAttributeAwareMesh({
    ...base,
    attributes: { ...base.attributes, JOINTS_0: new Float32Array(4 * 4) } as never,
  }, { targetTriangleCount: 2 }), /unsupported vertex attribute/);
  assert.throws(() => simplifyAttributeAwareMesh({
    positions: base.positions,
    indices: base.indices,
    attributes: { TANGENT: base.attributes.TANGENT },
  }, { targetTriangleCount: 2 }), /TANGENT requires NORMAL/);

  const badTangent = base.attributes.TANGENT!.slice();
  badTangent[3] = 0.5;
  assert.throws(() => simplifyAttributeAwareMesh({
    ...base,
    attributes: { ...base.attributes, TANGENT: badTangent },
  }, { targetTriangleCount: 2 }), /handedness/);
});

test('rejects non-manifold and malformed topology', () => {
  const bad = {
    positions: new Float32Array([
      0, 0, 0, 1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1,
    ]),
    indices: new Uint32Array([0, 1, 2, 1, 0, 3, 0, 1, 4]),
    attributes: {},
  };
  assert.throws(() => simplifyAttributeAwareMesh(bad, { targetTriangleCount: 1 }), /non-manifold edge/);
});
