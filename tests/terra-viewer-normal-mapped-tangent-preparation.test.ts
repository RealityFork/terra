import { test } from 'node:test';
import assert from 'node:assert/strict';
import { prepareViewerNormalMappedTangents } from '../src/terra/viewer/materials/viewer-normal-mapped-tangent-preparation.ts';

function triangle() {
  const normals = new Float32Array([0,0,1, 0,0,1, 0,0,1]);
  const uvs = new Float32Array([0,0, 1,0, 0,1]);
  return { meshIndex: 0, primitiveIndex: 0, positions: new Float32Array([0,0,0, 1,0,0, 0,1,0]),
    normals, indices: new Uint32Array([0,1,2]), attributes: {
      NORMAL: { count: 3, componentsPerElement: 3, componentType: 5126, normalized: false, values: normals },
      TEXCOORD_0: { count: 3, componentsPerElement: 2, componentType: 5126, normalized: false, values: uvs },
    } } as any;
}
test('normal mapped triangle generates tangents only with explicit opt-in', () => {
  const primitive = triangle();
  const input = { primitives: new Set([primitive]), hasTextureScene: true, usesNormalTexture: () => true };
  assert.throws(() => prepareViewerNormalMappedTangents({ ...input, allowGeneratedTangents: false }), /experimental tangent-generation/);
  const result = prepareViewerNormalMappedTangents({ ...input, allowGeneratedTangents: true });
  assert.equal(result.generatedCount, 1);
  assert.equal(result.tangents.get(primitive)?.length, 12);
});
test('invalid explicit handedness rejects normal mapping before GPU staging', () => {
  const primitive = triangle();
  primitive.attributes.TANGENT = { count: 3, componentsPerElement: 4, componentType: 5126, normalized: false,
    values: new Float32Array([1,0,0,1, 1,0,0,-1, 1,0,0,1]) };
  assert.throws(() => prepareViewerNormalMappedTangents({ primitives: new Set([primitive]), hasTextureScene: true,
    allowGeneratedTangents: false, usesNormalTexture: () => true }), /inconsistent TANGENT handedness/);
});
