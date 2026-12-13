import assert from 'node:assert/strict';
import test from 'node:test';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import {
  repackAttributeAwareLodLevelForViewer,
  repackAttributeAwareLodSetForViewer,
  VIEWER_LOD_VERTEX_ATTRIBUTE_LAYOUT,
  VIEWER_LOD_VERTEX_FLOATS,
  VIEWER_LOD_VERTEX_OFFSETS,
  VIEWER_LOD_VERTEX_STRIDE_BYTES,
} from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-repack.ts';
import { VIEWER_VERTEX_LAYOUT } from '../src/terra/viewer/geometry/viewer-vertex-layout.ts';
import { createInterleavedGeometry } from '../src/terra/viewer/viewer-geometry.ts';
import type { StaticAttribute, StaticPrimitive } from '../src/terra/gltf/gltf-static-mesh.ts';
import { createAttributeAwareLodFixture } from './terra-attribute-aware-lod-gpu.browser.ts';

test('rigid pipeline addresses each packed attribute at the same byte offset as LOD vertices', () => {
  const { arrayStride, attributes } = VIEWER_VERTEX_LAYOUT;
  assert.equal(arrayStride, VIEWER_LOD_VERTEX_STRIDE_BYTES);
  assert.deepEqual(attributes.map(({ format }) => format), [
    'float32x3', 'float32x3', 'float32x2', 'float32x4', 'float32x4',
  ]);
  assert.deepEqual(attributes.map(({ shaderLocation }) => shaderLocation), [0, 1, 2, 3, 4]);
  for (const { semantic, shaderLocation } of VIEWER_LOD_VERTEX_ATTRIBUTE_LAYOUT) {
    assert.equal(attributes[shaderLocation].offset, VIEWER_LOD_VERTEX_OFFSETS[semantic] * Float32Array.BYTES_PER_ELEMENT);
  }
  assert.ok(Object.isFrozen(attributes) && attributes.every(Object.isFrozen));
});

function staticPrimitiveFromFixture(): StaticPrimitive {
  const source = createAttributeAwareLodFixture(8).input;
  const vertexCount = source.positions.length / 3;
  const tangents = new Float32Array(vertexCount * 4);
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    const nx = source.attributes.NORMAL![vertex * 3]!;
    const ny = source.attributes.NORMAL![vertex * 3 + 1]!;
    const nz = source.attributes.NORMAL![vertex * 3 + 2]!;
    const tx = 1 - nx * nx, ty = -nx * ny, tz = -nx * nz;
    const tangentLength = Math.hypot(tx, ty, tz);
    tangents[vertex * 4] = tx / tangentLength;
    tangents[vertex * 4 + 1] = ty / tangentLength;
    tangents[vertex * 4 + 2] = tz / tangentLength;
    tangents[vertex * 4 + 3] = 1;
  }
  const toStaticAttribute = (values: Float32Array, componentsPerElement: number): StaticAttribute => ({
    values: new Float64Array(values),
    count: vertexCount,
    componentsPerElement,
    componentType: 5126,
    normalized: false,
  });
  return {
    meshIndex: 0,
    primitiveIndex: 0,
    mode: 4,
    positions: source.positions,
    normals: source.attributes.NORMAL!,
    indices: source.indices,
    attributes: {
      POSITION: toStaticAttribute(source.positions, 3),
      NORMAL: toStaticAttribute(source.attributes.NORMAL!, 3),
      TEXCOORD_0: toStaticAttribute(source.attributes.TEXCOORD_0!, 2),
      COLOR_0: toStaticAttribute(source.attributes.COLOR_0!, 4),
      TANGENT: toStaticAttribute(tangents, 4),
    },
  };
}

test('source level repack matches production viewer geometry byte-for-byte', () => {
  const primitive = staticPrimitiveFromFixture();
  const prepared = prepareAttributeAwareLods({
    positions: primitive.positions,
    indices: primitive.indices,
    attributes: {
      NORMAL: new Float32Array(primitive.attributes.NORMAL!.values),
      TEXCOORD_0: new Float32Array(primitive.attributes.TEXCOORD_0!.values),
      COLOR_0: new Float32Array(primitive.attributes.COLOR_0!.values),
      TANGENT: new Float32Array(primitive.attributes.TANGENT!.values),
    },
  }, { targetTriangleCounts: [60, 40, 24] });
  const [source] = repackAttributeAwareLodSetForViewer(prepared);
  assert.ok(source);
  const production = createInterleavedGeometry(primitive);
  assert.deepEqual(source.vertices, production.vertices);
  assert.deepEqual(source.indices, production.indices);
  assert.equal(source.indexCount, primitive.indices.length);
  assert.equal(source.triangleCount, primitive.indices.length / 3);
  assert.equal(source.vertices.length, source.vertexCount * VIEWER_LOD_VERTEX_FLOATS);
  assert.equal(VIEWER_LOD_VERTEX_STRIDE_BYTES, 64);
  assert.deepEqual(VIEWER_LOD_VERTEX_OFFSETS, {
    POSITION: 0,
    NORMAL: 3,
    TEXCOORD_0: 6,
    TANGENT: 8,
    COLOR_0: 12,
  });
  assert.equal(prepared.levels.length > 1, true);
});

test('fills absent UV and tangent with zero and absent COLOR_0 with viewer white default', () => {
  const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  const normals = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]);
  const indices = new Uint32Array([0, 1, 2]);
  const prepared = prepareAttributeAwareLods({
    positions,
    indices,
    attributes: { NORMAL: normals },
  }, { targetTriangleCounts: [] });
  const level = repackAttributeAwareLodLevelForViewer(prepared.levels[0]!);
  assert.equal(level.vertexCount, 3);
  assert.equal(level.indexCount, 3);
  assert.deepEqual(level.indices, indices);
  assert.notEqual(level.indices, indices);
  for (let vertex = 0; vertex < 3; vertex += 1) {
    const base = vertex * VIEWER_LOD_VERTEX_FLOATS;
    assert.deepEqual(Array.from(level.vertices.slice(base, base + 3)), Array.from(positions.slice(vertex * 3, vertex * 3 + 3)));
    assert.deepEqual(Array.from(level.vertices.slice(base + 3, base + 6)), [0, 0, 1]);
    assert.deepEqual(Array.from(level.vertices.slice(base + 6, base + 12)), [0, 0, 0, 0, 0, 0]);
    assert.deepEqual(Array.from(level.vertices.slice(base + 12, base + 16)), [1, 1, 1, 1]);
  }
});

test('repack preserves every level index order and error metadata', () => {
  const primitive = staticPrimitiveFromFixture();
  const prepared = prepareAttributeAwareLods({
    positions: primitive.positions,
    indices: primitive.indices,
    attributes: {
      NORMAL: new Float32Array(primitive.attributes.NORMAL!.values),
      TEXCOORD_0: new Float32Array(primitive.attributes.TEXCOORD_0!.values),
      COLOR_0: new Float32Array(primitive.attributes.COLOR_0!.values),
    },
  }, { targetTriangleCounts: [60, 40, 24] });
  const repacked = repackAttributeAwareLodSetForViewer(prepared);
  assert.equal(repacked.length, prepared.levels.length);
  for (let index = 0; index < repacked.length; index += 1) {
    const original = prepared.levels[index]!;
    const level = repacked[index]!;
    assert.deepEqual(level.indices, original.indices);
    assert.equal(level.triangleCount, original.triangleCount);
    assert.equal(level.objectSpaceErrorBound, original.objectSpaceErrorBound);
    assert.equal(level.vertices.length, original.positions.length / 3 * 16);
  }
});

test('rejects missing/malformed normals, malformed optional attributes, colors outside viewer range, and invalid indices', () => {
  const base = {
    kind: 'source' as const,
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
    indices: new Uint32Array([0, 1, 2]),
    attributes: { NORMAL: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]) },
    triangleCount: 1,
    objectSpaceErrorBound: 0,
    requestedTargetTriangleCount: null,
    collapseCount: 0,
    targetReached: false,
  };
  assert.throws(() => repackAttributeAwareLodLevelForViewer({
    ...base,
    attributes: {},
  }), /NORMAL is required/);
  assert.throws(() => repackAttributeAwareLodLevelForViewer({
    ...base,
    attributes: { NORMAL: new Float32Array(6) },
  }), /expected vertex component count/);
  assert.throws(() => repackAttributeAwareLodLevelForViewer({
    ...base,
    attributes: { ...base.attributes, TEXCOORD_0: new Float32Array(3) },
  }), /TEXCOORD_0/);
  assert.throws(() => repackAttributeAwareLodLevelForViewer({
    ...base,
    attributes: { ...base.attributes, COLOR_0: new Float32Array([2, 0, 0, 2, 0, 0, 2, 0, 0]) },
  }), /COLOR_0 components/);
  const rgba = new Float32Array(12);
  rgba[11] = 1.01;
  assert.throws(() => repackAttributeAwareLodLevelForViewer({
    ...base, attributes: { ...base.attributes, COLOR_0: rgba },
  }), /COLOR_0 alpha components/);
  rgba[11] = Number.NaN;
  assert.throws(() => repackAttributeAwareLodLevelForViewer({
    ...base, attributes: { ...base.attributes, COLOR_0: rgba },
  }), /COLOR_0 contains non-finite/);
  const rgb = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  const packed = repackAttributeAwareLodLevelForViewer({
    ...base, attributes: { ...base.attributes, COLOR_0: rgb },
  });
  rgb.fill(0);
  assert.deepEqual([...packed.vertices.slice(44, 48)], [0, 0, 1, 1]);
  assert.throws(() => repackAttributeAwareLodLevelForViewer({
    ...base,
    attributes: { ...base.attributes, TANGENT: new Float32Array([1, 0, 0, 0.5, 1, 0, 0, 0.5, 1, 0, 0, 0.5]) },
  }), /handedness must be exactly/);
  assert.throws(() => repackAttributeAwareLodLevelForViewer({
    ...base,
    indices: new Uint32Array([0, 1, 3]),
  }), /index references a missing vertex/);
});
