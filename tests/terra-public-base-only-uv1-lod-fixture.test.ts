import test from 'node:test';
import assert from 'node:assert/strict';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { resolveGltfTextureTransform } from '../src/terra/gltf/materials/gltf-texture-transform.ts';
import { baseOnlyUv1LodFixture,type BaseOnlyLodVariant } from './terra-public-base-only-uv1-lod-fixture.ts';

test('base-only UV1 variants isolate texture slots and equivalent UV0 reference',()=>{
 const opts={textureHandling:'external',textureTransformHandling:'external',punctualLightsHandling:'external'} as const;
 const a=parseStaticSceneGLB(baseOnlyUv1LodFixture('override'),undefined,opts),b=parseStaticSceneGLB(baseOnlyUv1LodFixture('reference'),undefined,opts);
 assert.deepEqual(a.primitives[0]!.attributes.TEXCOORD_1!.values,b.primitives[0]!.attributes.TEXCOORD_0!.values);
 for(const variant of ['core','override','reference','wrong-uv','off','missing','malformed','requires-uv0'] as BaseOnlyLodVariant[]){
  const bytes=baseOnlyUv1LodFixture(variant),container=parseGLB(bytes),doc=container.json as Record<string,any>;
  const p=doc.meshes[0].primitives[0],m=doc.materials[0],info=m.pbrMetallicRoughness.baseColorTexture;
  assert.equal(m.normalTexture,undefined);assert.equal(m.emissiveTexture,undefined);assert.equal(m.pbrMetallicRoughness.metallicRoughnessTexture,undefined);
  assert.equal(m.occlusionTexture!==undefined,variant==='requires-uv0');
  assert.equal(p.attributes.TEXCOORD_0!==undefined,variant==='reference'||variant==='wrong-uv');
  assert.equal(p.attributes.TEXCOORD_1===undefined,variant==='reference'||variant==='missing');
  assert.equal(info===undefined,variant==='off');
  if(info)assert.equal(resolveGltfTextureTransform(doc,info).texCoord,variant==='reference'||variant==='wrong-uv'?0:1);
  if(variant==='malformed')assert.equal(doc.accessors[p.attributes.TEXCOORD_1].type,'SCALAR');
  if(['core','override','reference','wrong-uv','off'].includes(variant)){
   const scene=parseStaticSceneGLB(bytes,undefined,opts);assert.equal(scene.scene.meshInstances.length,2);
   assert.ok(scene.primitives[0]!.indices.length>scene.primitives[1]!.indices.length);
  }
 }
});
