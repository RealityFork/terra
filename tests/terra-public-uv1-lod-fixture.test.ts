import test from 'node:test';
import assert from 'node:assert/strict';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { resolveGltfTextureTransform } from '../src/terra/gltf/materials/gltf-texture-transform.ts';
import { uv1LodFixture, type Uv1Control } from './terra-public-uv1-lod-fixture.ts';

test('UV1 fixture controls preserve geometry and select independent base and AO streams',()=>{
 const controls:Uv1Control[]=['baseline','wrong-base','wrong-ao','no-transform','ao-off'];
 const initial=parseGLB(uv1LodFixture()), doc0=initial.json as Record<string,any>;
 for(const control of controls){
   const bytes=uv1LodFixture(control), parsed=parseGLB(bytes), doc=parsed.json as Record<string,any>;
   assert.deepEqual(parsed.bin,initial.bin);assert.deepEqual(doc.nodes,doc0.nodes);
   const scene=parseStaticSceneGLB(bytes,undefined,{textureHandling:'external',textureTransformHandling:'external',punctualLightsHandling:'external'});
   assert.equal(scene.scene.meshInstances.length,2);
   const m=doc.materials[0],b=m.pbrMetallicRoughness.baseColorTexture,a=m.occlusionTexture;
   assert.equal(b.texCoord,0);assert.equal(a.texCoord,0);
   assert.equal(resolveGltfTextureTransform(doc,b).texCoord,control==='wrong-base'?0:1);
   assert.equal(resolveGltfTextureTransform(doc,a).texCoord,control==='wrong-ao'?0:1);
   assert.equal(resolveGltfTextureTransform(doc,m.normalTexture).texCoord,0);
   assert.equal(a.strength,control==='ao-off'?0:1);
   assert.deepEqual(b.extensions.KHR_texture_transform.offset,control==='no-transform'?[0,0]:[.11,.03]);
   assert.ok(doc.meshes[0].primitives.length>=2);
 }
});
