import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB, type StaticPrimitive } from '../src/terra/gltf/gltf-static-mesh.ts';
import {
  createViewerTexcoord1Geometry,
  MAX_VIEWER_TEXCOORD1_VERTEX_BYTES,
} from '../src/terra/viewer/materials/viewer-texcoord1-geometry.ts';
import { createGltfTextureTransformGpuFixtureGlb } from './terra-gltf-texture-transform-gpu.browser.ts';

function importFixture(bytes = createGltfTextureTransformGpuFixtureGlb()): StaticPrimitive {
  const imported = parseStaticGLB(bytes, {
    textureHandling: 'external',
    textureTransformHandling: 'external',
  });
  assert.equal(imported.primitives.length, 1);
  return imported.primitives[0]!;
}

function repackGlb(document: Record<string, unknown>, bin: Uint8Array): Uint8Array {
  const align4 = (value: number) => Math.ceil(value / 4) * 4;
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = align4(json.length);
  const binLength = align4(bin.length);
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const output = new Uint8Array(totalLength);
  const view = new DataView(output.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  output.fill(0x20, 20, 20 + jsonLength);
  output.set(json, 20);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  output.set(bin, binHeader + 8);
  return output;
}

function mutateGlbDocument(
  bytes: Uint8Array,
  mutate: (document: Record<string, unknown>) => void,
): Uint8Array {
  const parsed = parseGLB(bytes);
  const document = structuredClone(parsed.json) as Record<string, unknown>;
  mutate(document);
  return repackGlb(document, parsed.bin ?? new Uint8Array());
}

function texcoord1Accessor(document: Record<string, unknown>): Record<string, unknown> {
  const meshes = document.meshes as Array<Record<string, unknown>>;
  const primitive = (meshes[0]!.primitives as Array<Record<string, unknown>>)[0]!;
  const attributes = primitive.attributes as Record<string, unknown>;
  const accessors = document.accessors as Array<Record<string, unknown>>;
  return accessors[attributes.TEXCOORD_1 as number]!;
}

test('decodes distinct UV0/UV1 from an actual GLB and packs UV1 in geometry vertex order', () => {
  const primitive = importFixture();
  assert.ok(primitive.attributes.TEXCOORD_0);
  assert.ok(primitive.attributes.TEXCOORD_1);
  const sourceUv0 = primitive.attributes.TEXCOORD_0!.values;
  const sourceUv1 = primitive.attributes.TEXCOORD_1!.values;
  assert.notDeepEqual(sourceUv0, sourceUv1, 'the GLB fixture must keep UV0 and UV1 distinguishable');

  const prepared = createViewerTexcoord1Geometry(primitive);
  assert.equal(prepared.vertexCount, prepared.geometry.vertices.length / 16);
  assert.equal(prepared.byteLength, prepared.vertexCount * 8);
  assert.equal(prepared.texcoord1.byteLength, prepared.byteLength);
  assert.equal(prepared.vertexCount, primitive.indices.length, 'missing normals expand triangles before UV1 packing');
  for (let outputVertex = 0; outputVertex < prepared.vertexCount; outputVertex += 1) {
    const sourceVertex = primitive.indices[outputVertex]!;
    assert.equal(prepared.texcoord1[outputVertex * 2], Math.fround(sourceUv1[sourceVertex * 2]!));
    assert.equal(prepared.texcoord1[outputVertex * 2 + 1], Math.fround(sourceUv1[sourceVertex * 2 + 1]!));
  }
  assert.notDeepEqual([...prepared.texcoord1], [...prepared.geometry.vertices.filter((_, index) => index % 16 === 6 || index % 16 === 7)]);
  assert.deepEqual(primitive.attributes.TEXCOORD_1!.values, sourceUv1, 'packing must not mutate imported accessors');
});

test('keeps one-to-one vertex order when source normals are present', () => {
  const source = importFixture();
  const primitive: StaticPrimitive = {
    ...source,
    normals: new Float32Array(source.positions.length),
  };
  const prepared = createViewerTexcoord1Geometry(primitive);
  assert.equal(prepared.vertexCount, primitive.positions.length / 3);
  assert.deepEqual(
    prepared.texcoord1,
    Float32Array.from(primitive.attributes.TEXCOORD_1!.values),
  );
});

test('rejects malformed TEXCOORD_1 accessor metadata and unsupported component encodings', () => {
  const base = createGltfTextureTransformGpuFixtureGlb();
  const malformedType = mutateGlbDocument(base, (document) => {
    texcoord1Accessor(document).type = 'VEC3';
  });
  assert.throws(
    () => importFixture(malformedType),
    /TEXCOORD_1|accessor/,
    'a malformed GLB accessor must be rejected during import',
  );

  const signedUv = importFixture(mutateGlbDocument(base, (document) => {
    const accessor = texcoord1Accessor(document);
    accessor.componentType = 5122;
    accessor.normalized = true;
  }));
  assert.throws(
    () => createViewerTexcoord1Geometry(signedUv),
    /FLOAT VEC2 or normalized UNSIGNED_BYTE\/UNSIGNED_SHORT/,
  );

  const countMismatch: StaticPrimitive = {
    ...importFixture(),
    attributes: {
      ...importFixture().attributes,
      TEXCOORD_1: { ...importFixture().attributes.TEXCOORD_1!, count: 1 },
    },
  };
  assert.throws(() => createViewerTexcoord1Geometry(countMismatch), /matching POSITION/);
});

test('rejects invalid float range, normalized values, and output above the explicit byte cap', () => {
  const source = importFixture();
  const sourceAttribute = source.attributes.TEXCOORD_1!;
  const badF32: StaticPrimitive = {
    ...source,
    attributes: {
      ...source.attributes,
      TEXCOORD_1: {
        ...sourceAttribute,
        values: new Float64Array(sourceAttribute.values.length).fill(Number.MAX_VALUE),
      },
    },
  };
  assert.throws(() => createViewerTexcoord1Geometry(badF32), /finite Float32/);

  const badNormalized: StaticPrimitive = {
    ...source,
    attributes: {
      ...source.attributes,
      TEXCOORD_1: {
        ...sourceAttribute,
        componentType: 5121,
        normalized: true,
        values: new Float64Array(sourceAttribute.values.length).fill(1.5),
      },
    },
  };
  assert.throws(() => createViewerTexcoord1Geometry(badNormalized), /normalized unsigned/);

  assert.throws(
    () => createViewerTexcoord1Geometry(source, { maxVertexBytes: 8 }),
    /at least 8 bytes|exceeds/,
  );
  assert.ok(MAX_VIEWER_TEXCOORD1_VERTEX_BYTES > source.indices.length * 8);
});
