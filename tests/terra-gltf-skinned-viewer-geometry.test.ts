import assert from 'node:assert/strict';
import test from 'node:test';
import type { GltfSkinnedPrimitive } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';
import { adaptSkinnedPrimitiveForViewerGeometry, GltfSkinnedViewerGeometryError } from '../src/terra/gltf/animation/gltf-skinned-viewer-geometry.ts';
import { createInterleavedGeometry } from '../src/terra/viewer/viewer-geometry.ts';

function primitive(overrides: Partial<GltfSkinnedPrimitive> = {}): GltfSkinnedPrimitive {
  return {
    meshIndex: 2,
    primitiveIndex: 1,
    positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
    indices: new Uint32Array([0, 1, 2]),
    texcoords0: new Float32Array([0, 0, 1, 0, 0, 1]),
    colors0: new Float32Array([
      1, 0.25, 0.5, 0.75,
      0.5, 1, 0.25, 0.5,
      0.25, 0.5, 1, 0.25,
    ]),
    tangents: null,
    materialIndex: 4,
    material: {} as GltfSkinnedPrimitive['material'],
    jointIndices0: new Uint32Array(12),
    weights0: new Float32Array(12),
    vertexCount: 3,
    triangleCount: 1,
    attributeAccessors: { position: 0, normal: 1, joints0: 2, weights0: 3 },
    ...overrides,
  };
}

test('adapts decoded COLOR_0 into the static primitive and viewer packing contract', () => {
  const source = primitive();
  const sourceSnapshot = {
    positions: [...source.positions],
    normals: [...source.normals],
    indices: [...source.indices],
    texcoords: [...source.texcoords0!],
    colors: [...source.colors0!],
  };
  const adapted = adaptSkinnedPrimitiveForViewerGeometry(source);

  assert.equal(adapted.mode, 4);
  assert.equal(adapted.meshIndex, source.meshIndex);
  assert.equal(adapted.primitiveIndex, source.primitiveIndex);
  assert.equal(adapted.materialIndex, source.materialIndex);
  assert.equal(adapted.positions, source.positions);
  assert.equal(adapted.normals, source.normals);
  assert.notEqual(adapted.indices, source.indices);
  assert.deepEqual([...adapted.indices], sourceSnapshot.indices);
  assert.deepEqual([...adapted.attributes.COLOR_0!.values], sourceSnapshot.colors);
  assert.equal(adapted.attributes.COLOR_0!.componentsPerElement, 4);
  assert.equal(adapted.attributes.COLOR_0!.componentType, 5126);
  assert.equal(adapted.attributes.TEXCOORD_0!.componentsPerElement, 2);

  const packed = createInterleavedGeometry(adapted);
  for (let vertex = 0; vertex < 3; vertex += 1) {
    const base = vertex * 16;
    assert.deepEqual(
      [...packed.vertices.slice(base + 12, base + 16)],
      sourceSnapshot.colors.slice(vertex * 4, vertex * 4 + 4),
    );
  }
  assert.deepEqual([...source.positions], sourceSnapshot.positions);
  assert.deepEqual([...source.normals], sourceSnapshot.normals);
  assert.deepEqual([...source.indices], sourceSnapshot.indices);
  assert.deepEqual([...source.texcoords0!], sourceSnapshot.texcoords);
  assert.deepEqual([...source.colors0!], sourceSnapshot.colors);
});

test('RGB COLOR_0 gets the viewer packer implicit alpha of one', () => {
  const source = primitive({
    colors0: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]),
  });
  const packed = createInterleavedGeometry(adaptSkinnedPrimitiveForViewerGeometry(source));
  assert.deepEqual([...packed.vertices.slice(12, 16)], [1, 0, 0, 1]);
  assert.deepEqual([...packed.vertices.slice(28, 32)], [0, 1, 0, 1]);
  assert.deepEqual([...packed.vertices.slice(44, 48)], [0, 0, 1, 1]);
});

test('tangent-bearing skinned geometry stays explicitly gated', () => {
  assert.throws(
    () => adaptSkinnedPrimitiveForViewerGeometry(primitive({
      tangents: new Float32Array([1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1]),
    })),
    (error: unknown) => error instanceof GltfSkinnedViewerGeometryError &&
      /TANGENT is gated.*deformer transforms tangent directions/.test(error.message),
  );
});

test('rejects malformed color and mismatched geometry before packing', () => {
  assert.throws(
    () => adaptSkinnedPrimitiveForViewerGeometry(primitive({ colors0: new Float32Array([1, 0, 0]) })),
    /COLOR_0 must contain three or four Float32 components per vertex/,
  );
  const outOfRange = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  outOfRange[2] = 1.1;
  assert.throws(
    () => adaptSkinnedPrimitiveForViewerGeometry(primitive({ colors0: outOfRange })),
    /COLOR_0\[2\] must be clamped to \[0, 1\]/,
  );
  assert.throws(
    () => adaptSkinnedPrimitiveForViewerGeometry(primitive({ indices: new Uint32Array([0, 1, 3]) })),
    /indices\[2\] references a missing vertex/,
  );
  assert.throws(
    () => adaptSkinnedPrimitiveForViewerGeometry(primitive({ texcoords0: new Float32Array([0, 0]) })),
    /TEXCOORD_0 must be a Float32Array with the expected vertex count/,
  );
});
