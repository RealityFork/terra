import test from 'node:test';
import assert from 'node:assert/strict';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { shadowUvFixture } from './terra-public-pbr-uv0-shadow-fixture.ts';

test('PBR shadow fixture has an offset caster and independent normal/AO controls', () => {
  const actualBytes = shadowUvFixture('transformed');
  const actual = parseGLB(actualBytes).json as any;
  const normal = parseGLB(shadowUvFixture('normal-identity')).json as any;
  const ao = parseGLB(shadowUvFixture('ao-identity')).json as any;
  const zero = parseGLB(shadowUvFixture('ao-zero')).json as any;
  assert.equal(actual.meshes[0].primitives.length, 2);
  assert.deepEqual(actual.materials[0].normalTexture.extensions.KHR_texture_transform.offset, [0.5, 0]);
  assert.deepEqual(normal.materials[0].normalTexture.extensions.KHR_texture_transform.offset, [0, 0]);
  assert.deepEqual(ao.materials[0].occlusionTexture.extensions.KHR_texture_transform.offset, [0, 0]);
  assert.equal(zero.materials[0].occlusionTexture.strength, 0);
  const scene = parseStaticGLB(actualBytes, { textureHandling: 'external', textureTransformHandling: 'external' });
  assert.equal(scene.primitives.length, 2);
  assert.deepEqual([...scene.primitives[1]!.positions].filter((_, index) => index % 3 === 2), Array(6).fill(0.5));
  assert.ok([...scene.primitives[0]!.positions].filter((_, index) => index % 3 === 2).every(z => z === 0));
});
