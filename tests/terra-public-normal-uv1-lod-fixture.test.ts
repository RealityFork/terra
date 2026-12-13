import test from 'node:test';
import assert from 'node:assert/strict';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { resolveGltfTextureTransform } from '../src/terra/gltf/materials/gltf-texture-transform.ts';
import { normalUv1LodFixture } from './terra-public-normal-uv1-lod-fixture.ts';

test('normal UV1 controls preserve authored tangent, placement, light and effective selector',()=>{
 const options=[{}, {wrongUv:true}, {disableNormal:true}, {noTransform:true}];
 const base=parseGLB(normalUv1LodFixture()), doc0=base.json as Record<string,any>;
 for(const option of options){
  const bytes=normalUv1LodFixture(option), parsed=parseGLB(bytes), doc=parsed.json as Record<string,any>;
  assert.deepEqual(parsed.bin,base.bin); assert.deepEqual(doc.nodes,doc0.nodes);
  const scene=parseStaticSceneGLB(bytes,undefined,{textureHandling:'external',textureTransformHandling:'external',punctualLightsHandling:'external'});
  assert.equal(scene.scene.meshInstances.length,4);
  assert.equal(doc.materials[0].doubleSided,true);assert.equal(doc.materials[1].doubleSided,false);
  for(const mesh of doc.meshes){const attrs=mesh.primitives[0].attributes;assert.ok(attrs.NORMAL!==undefined&&attrs.TANGENT!==undefined&&attrs.TEXCOORD_0!==undefined&&attrs.TEXCOORD_1!==undefined);}
  for(const mat of doc.materials){
   assert.equal(mat.normalTexture.texCoord,0);
   assert.equal(resolveGltfTextureTransform(doc,mat.normalTexture).texCoord,option.wrongUv?0:1);
   assert.equal(mat.normalTexture.scale,option.disableNormal?0:.8);
   assert.deepEqual(mat.normalTexture.extensions.KHR_texture_transform.offset,option.noTransform?[0,0]:[.44,.12]);
  }
 }
});
