import test from 'node:test';
import assert from 'node:assert/strict';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { resolveGltfTextureTransform } from '../src/terra/gltf/materials/gltf-texture-transform.ts';
import { createTerraStaticShadowCasters,fitTerraStaticDirectionalShadow } from '../src/terra/renderer/static/static-renderer-shadow-casters.ts';
import { combinedUv1ShadowFixture,type CombinedUv1Control } from './terra-public-uv1-lod-shadow-fixture.ts';

test('UV1 controls use independent effective streams and preserve mixed scene geometry',()=>{
 const names:CombinedUv1Control[]=['baseline','wrong-base','wrong-normal','wrong-ao','flat-normal','ao-off','no-transform'];
 const base=parseGLB(combinedUv1ShadowFixture()),baseDoc=base.json as Record<string,any>;
 for(const name of names){
  const bytes=combinedUv1ShadowFixture(name), parsed=parseGLB(bytes),doc=parsed.json as Record<string,any>;
  assert.deepEqual(parsed.bin,base.bin);assert.deepEqual(doc.nodes,baseDoc.nodes);
  const scene=parseStaticSceneGLB(bytes,undefined,{textureHandling:'external',textureTransformHandling:'external'});
  assert.equal(scene.scene.meshInstances.length,6);
  for(const i of [0,2]){
   const m=doc.materials[i],b=m.pbrMetallicRoughness.baseColorTexture,n=m.normalTexture,a=m.occlusionTexture;
   assert.deepEqual([b,n,a].map(info=>resolveGltfTextureTransform(doc,info).texCoord),
     [name==='wrong-base'?0:1,name==='wrong-normal'?0:1,name==='wrong-ao'?0:1]);
   assert.equal(n.scale,name==='flat-normal'?0:.8);assert.equal(a.strength,name==='ao-off'?0:.65);
  }
  for(const mesh of doc.meshes)for(const primitive of mesh.primitives)if(primitive.material!==1){
   assert.ok(primitive.attributes.NORMAL!==undefined&&primitive.attributes.TANGENT!==undefined&&primitive.attributes.TEXCOORD_0!==undefined&&primitive.attributes.TEXCOORD_1!==undefined);
  }
 }
});
test('caster on/off preserves production shadow center, radius and lightVP',async()=>{
 Object.assign(globalThis,{GPUBufferUsage:{VERTEX:1,COPY_DST:2}});
 const device={limits:{maxBufferSize:1<<26},pushErrorScope(){},async popErrorScope(){return null;},
  createBuffer(){return {destroy(){}};},queue:{writeBuffer(){},async onSubmittedWorkDone(){}}} as unknown as GPUDevice;
 const scenes=[false,true].map(reverse=>parseStaticSceneGLB(combinedUv1ShadowFixture('baseline',reverse),undefined,{textureHandling:'external',textureTransformHandling:'external'}));
 assert.deepEqual([...scenes[0]!.primitives[1]!.indices],[0,1,2,0,2,3]);assert.deepEqual([...scenes[1]!.primitives[1]!.indices],[0,2,1,0,3,2]);
 const fits=[];
 for(const scene of scenes){
  const draws=scene.scene.meshInstances.flatMap(instance=>scene.primitives.filter(p=>p.meshIndex===instance.meshIndex).map(primitive=>({
   primitive,worldMatrix:instance.node.worldMatrix,doubleSided:scene.materials[primitive.materialIndex??0]?.doubleSided===true})));
  const result=await createTerraStaticShadowCasters(device,{draws,maxCpuBytes:1<<26,maxGpuBytes:1<<26,isCurrent:()=>true});
  assert.equal(result.state,'ready');if(result.state!=='ready')throw new Error(result.reason);
  fits.push([...result.center,result.radius,...fitTerraStaticDirectionalShadow(result.center,result.radius,[.7,0,1])]);await result.dispose();
 }
 assert.deepEqual(fits[0],fits[1]);
});
