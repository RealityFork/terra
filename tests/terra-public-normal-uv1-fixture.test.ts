import test from 'node:test';
import assert from 'node:assert/strict';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { normalUv1Fixture } from './terra-public-normal-uv1-fixture.ts';

test('UV1 normal fixture preserves independent UV and transform controls', () => {
  const actual = parseGLB(normalUv1Fixture('uv1'));
  const reference = parseGLB(normalUv1Fixture('reference'));
  const wrong = parseGLB(normalUv1Fixture('wrong-uv'));
  const noTransform = parseGLB(normalUv1Fixture('no-transform'));
  const ao = parseGLB(normalUv1Fixture('occlusion-uv0'));
  const a = actual.json as any, r = reference.json as any, w = wrong.json as any;
  const n = noTransform.json as any, o = ao.json as any;
  const attr = a.meshes[0].primitives[0].attributes;
  assert.notEqual(attr.TEXCOORD_0, attr.TEXCOORD_1);
  assert.equal(a.materials[0].normalTexture.texCoord, 1);
  assert.equal(a.materials[0].occlusionTexture.texCoord, 1);
  assert.equal(r.meshes[0].primitives[0].attributes.TEXCOORD_0, attr.TEXCOORD_1);
  assert.equal(r.materials[0].normalTexture.texCoord, 0);
  assert.equal(w.materials[0].normalTexture.texCoord, 0);
  assert.equal(n.materials[0].normalTexture.extensions, undefined);
  assert.equal(o.materials[0].occlusionTexture.texCoord, 0);
  assert.deepEqual(r.materials[0].normalTexture.extensions, a.materials[0].normalTexture.extensions);
  const primitive = parseStaticGLB(normalUv1Fixture('uv1'), { textureHandling: 'external', textureTransformHandling: 'external' }).primitives[0]!;
  assert.notDeepEqual([...primitive.attributes.TEXCOORD_0!.values], [...primitive.attributes.TEXCOORD_1!.values]);
  assert.equal(primitive.attributes.NORMAL!.count, 3);
  assert.equal(primitive.attributes.TANGENT!.count, 3);
});
