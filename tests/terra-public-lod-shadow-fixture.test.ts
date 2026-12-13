import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { lodShadowFixture } from './terra-public-lod-shadow-fixture.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { viewerAttributeAwareLodTargets } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-runtime.ts';

test('combined LOD shadow fixture has planar receiver, raised caster and UV0 material transforms', () => {
  const bytes = lodShadowFixture(), doc = parseGLB(bytes).json as any;
  const scene = parseStaticGLB(bytes, { textureHandling: 'external', textureTransformHandling: 'external', sceneHandling: 'external' });
  assert.equal(scene.primitives.length, 2);
  assert.equal(scene.primitives[0]!.indices.length / 3, 242);
  assert.equal(scene.primitives[1]!.indices.length / 3, 2);
  assert.ok([...scene.primitives[0]!.positions].filter((_, i) => i % 3 === 2).every(z => z === 0));
  assert.ok([...scene.primitives[1]!.positions].filter((_, i) => i % 3 === 2).every(z => z === 2));
  assert.ok(scene.primitives.every(item => item.attributes.TANGENT));
  assert.equal(doc.materials[0].pbrMetallicRoughness.metallicFactor, 0);
  assert.ok(doc.materials[0].normalTexture.extensions.KHR_texture_transform);
  assert.ok(doc.materials[0].occlusionTexture.extensions.KHR_texture_transform);
  assert.deepEqual(doc.nodes[1].scale, [-1, 1, 1]);
  for (const primitive of scene.primitives) {
    const targetTriangleCounts = viewerAttributeAwareLodTargets(primitive.indices.length / 3, 'public-coarse');
    const result = prepareAttributeAwareLods(adaptStaticPrimitiveForAttributeAwareLod(primitive), { targetTriangleCounts });
    if (primitive === scene.primitives[0]) assert.ok(result.levels.length > 1, 'receiver must actually reduce');
    else assert.equal(result.levels.length, 1, 'caster retains source level');
  }
});
