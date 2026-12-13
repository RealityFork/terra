import assert from 'node:assert/strict';
import test from 'node:test';
import type { StaticAttribute, StaticPrimitive } from '../src/terra/gltf/gltf-static-mesh.ts';
import { createInterleavedGeometry } from '../src/terra/viewer/viewer-geometry.ts';

function makeAttribute(values: number[], componentsPerElement: 2 | 3 | 4, componentType = 5126, normalized = false): StaticAttribute {
  return { values: new Float64Array(values), count: values.length / componentsPerElement, componentsPerElement, componentType, normalized };
}
function primitive(positions: number[], normals: number[] | null, indices: number[], color?: StaticAttribute): StaticPrimitive {
  return {
    meshIndex: 2, primitiveIndex: 1, mode: 4,
    positions: new Float32Array(positions),
    normals: normals === null ? null : new Float32Array(normals),
    indices: new Uint32Array(indices),
    attributes: color ? { COLOR_0: color } : {},
  };
}
function packedColor(vertices: Float32Array, vertex: number): number[] {
  return [...vertices.slice(vertex * 16 + 12, vertex * 16 + 16)];
}

test('indexed production packer writes normalized COLOR_0 RGBA at the 64-byte vertex stride', () => {
  const colors = makeAttribute([
    0.1, 0.2, 0.3, 0.4,
    0.5, 0.6, 0.7, 0.8,
    0.9, 0.8, 0.7, 0.6,
  ], 4, 5121, true);
  const packed = createInterleavedGeometry(
    primitive([0, 0, 0, 1, 0, 0, 0, 1, 0], [0, 0, 1, 0, 0, 1, 0, 0, 1], [0, 1, 2], colors),
  );
  assert.equal(packed.vertices.byteLength, 3 * 64);
  assert.deepEqual(packed.indices, new Uint32Array([0, 1, 2]));
  assert.deepEqual(packedColor(packed.vertices, 0).map((v) => Math.round(v * 100) / 100), [0.1, 0.2, 0.3, 0.4]);
  assert.deepEqual(packedColor(packed.vertices, 1).map((v) => Math.round(v * 100) / 100), [0.5, 0.6, 0.7, 0.8]);
  assert.deepEqual(packedColor(packed.vertices, 2).map((v) => Math.round(v * 100) / 100), [0.9, 0.8, 0.7, 0.6]);
});

test('flat-normal expansion copies color by source index and keeps sequential draw indices', () => {
  const colors = makeAttribute([
    1, 0, 0, 0.1,
    0, 1, 0, 0.2,
    0, 0, 1, 0.3,
    1, 1, 1, 0.4,
  ], 4);
  const packed = createInterleavedGeometry(primitive(
    [-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0],
    null,
    [0, 1, 2, 0, 2, 3],
    colors,
  ));
  assert.equal(packed.vertices.byteLength, 6 * 64);
  assert.deepEqual([...packed.indices], [0, 1, 2, 3, 4, 5]);
  const expectedSources = [0, 1, 2, 0, 2, 3];
  for (let vertex = 0; vertex < expectedSources.length; vertex += 1) {
    const source = expectedSources[vertex]!;
    assert.deepEqual(packedColor(packed.vertices, vertex).map((value) => Math.round(value * 100) / 100), [
      colors.values[source * 4]!,
      colors.values[source * 4 + 1]!,
      colors.values[source * 4 + 2]!,
      colors.values[source * 4 + 3]!,
    ]);
  }
});

test('missing COLOR_0 packs white for indexed and flat-expanded vertices', () => {
  const indexed = createInterleavedGeometry(primitive(
    [0, 0, 0, 1, 0, 0, 0, 1, 0], [0, 0, 1, 0, 0, 1, 0, 0, 1], [0, 1, 2],
  ));
  const expanded = createInterleavedGeometry(primitive([0, 0, 0, 1, 0, 0, 0, 1, 0], null, [0, 1, 2]));
  assert.deepEqual(packedColor(indexed.vertices, 0), [1, 1, 1, 1]);
  assert.deepEqual(packedColor(expanded.vertices, 2), [1, 1, 1, 1]);
});

test('flat faces keep source UVs and tangent signs even when a triangle is degenerate', () => {
  const mesh = primitive([0, 0, 0, 1, 0, 0, 0, 1, 0], null, [2, 0, 1, 1, 1, 1]);
  const uv = makeAttribute([0, 0, 1, 0, 0, 1], 2);
  const generated = new Float32Array([1, 0, 0, 1, 0, 1, 0, -1, 1, 0, 0, -1]);
  const { vertices } = createInterleavedGeometry({ ...mesh, attributes: { TEXCOORD_0: uv } }, generated);
  assert.deepEqual([...vertices.slice(0, 16)], [0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, -1, 1, 1, 1, 1]);
  assert.deepEqual([...vertices.slice(48, 64)], [1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, -1, 1, 1, 1, 1]);
});

test('invalid COLOR_0 is rejected by the same packer the viewer uses', () => {
  const invalid = makeAttribute([0, 0, 1.01, 0, 0, 0, 0, 0, 0], 3);
  assert.throws(() => createInterleavedGeometry(primitive(
    [0, 0, 0, 1, 0, 0, 0, 1, 0], [0, 0, 1, 0, 0, 1, 0, 0, 1], [0, 1, 2], invalid,
  )), /\[0, 1\]/);
});
