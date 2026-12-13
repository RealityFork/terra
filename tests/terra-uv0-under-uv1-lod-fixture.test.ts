import test from 'node:test';
import assert from 'node:assert/strict';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { resolveGltfTextureTransform } from '../src/terra/gltf/materials/gltf-texture-transform.ts';
import { uv0UnderUv1LodFixture, type Uv0UnderUv1Slot } from './terra-uv0-under-uv1-lod-fixture.ts';

const slots: readonly Uv0UnderUv1Slot[] = ['baseColor','metallicRoughness','emissive','normal','occlusion'];
function slotInfos(material: any): any[] {
  return [material.pbrMetallicRoughness.baseColorTexture, material.pbrMetallicRoughness.metallicRoughnessTexture,
    material.emissiveTexture, material.normalTexture, material.occlusionTexture];
}
test('five slots have independent transforms and effective selector precedence', () => {
  const baseline = parseGLB(uv0UnderUv1LodFixture());
  const document = baseline.json as Record<string, any>;
  const infos = slotInfos(document.materials[0]);
  assert.equal(new Set(infos.map(info => info.extensions.KHR_texture_transform.offset[0])).size, 5);
  for (const slot of slots) for (const [core, override, expected] of [[0,undefined,0],[1,0,0],[0,1,1],[1,undefined,1]] as const) {
    const source = parseGLB(uv0UnderUv1LodFixture({ slot, coreTexCoord: core, overrideTexCoord: override }));
    const doc = source.json as Record<string, any>;
    assert.deepEqual(source.bin, baseline.bin, 'only texture selector changes');
    const actual = slotInfos(doc.materials[0]).map(info => resolveGltfTextureTransform(doc, info).texCoord);
    assert.deepEqual(actual, slots.map(name => name === slot ? expected : 0));
  }
  const parsed = parseStaticSceneGLB(uv0UnderUv1LodFixture(), undefined,
    { textureHandling: 'external', textureTransformHandling: 'external' });
  assert.equal(parsed.scene.meshInstances.length, 2);
  const primitive = parsed.primitives[0]!;
  const uv0 = primitive.attributes.TEXCOORD_0, uv1 = primitive.attributes.TEXCOORD_1;
  assert.ok(uv0 && uv1 && uv0.count === uv1.count);
  assert.notDeepEqual(Array.from(uv0.values), Array.from(uv1.values));
});
