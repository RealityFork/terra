import test from 'node:test';
import assert from 'node:assert/strict';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { lodShadowFixture } from './terra-public-lod-shadow-fixture.ts';
import { mixedSidedShadowFixture } from './terra-public-mixed-sided-lod-shadow-fixture.ts';
import { createTerraStaticShadowCasters, fitTerraStaticDirectionalShadow } from '../src/terra/renderer/static/static-renderer-shadow-casters.ts';

test('mixed shadow fixture retains receiver/caster and adds distinct sidedness panels',()=>{
 const before=parseGLB(lodShadowFixture()),bytes=mixedSidedShadowFixture(),after=parseGLB(bytes);
 assert.deepEqual(after.bin,before.bin);
 const doc=after.json as Record<string,any>,old=before.json as Record<string,any>;
 assert.deepEqual(doc.nodes.slice(0,2),old.nodes.slice(0,2));
 assert.equal(doc.meshes[0].primitives.length,2);
 const panels=doc.nodes.slice(2);assert.equal(panels.length,4);
 assert.deepEqual(panels.map((n:any)=>n.translation),[[5,7,-30],[10,7,-30],[5,-7,-30],[10,-7,-30]]);
 assert.ok(panels[2].scale[0]<0);
 assert.equal(doc.materials[doc.meshes[panels[0].mesh].primitives[0].material].doubleSided,true);
 assert.notEqual(doc.materials[doc.meshes[panels[3].mesh].primitives[0].material].doubleSided,true);
 const parsed=parseStaticSceneGLB(bytes,undefined,{textureHandling:'external',textureTransformHandling:'external'});
 assert.equal(parsed.scene.meshInstances.length,6);
});

test('reversing only caster winding preserves production shadow fit and light matrix',async()=>{
 Object.assign(globalThis,{GPUBufferUsage:{VERTEX:1,COPY_DST:2}});
 const device={limits:{maxBufferSize:1<<26},pushErrorScope(){},async popErrorScope(){return null;},
  createBuffer(){return {destroy(){}};},queue:{writeBuffer(){},async onSubmittedWorkDone(){}}} as unknown as GPUDevice;
 const scenes=[false,true].map(reverseCaster=>parseStaticSceneGLB(mixedSidedShadowFixture({reverseCaster}),undefined,{textureHandling:'external',textureTransformHandling:'external'}));
 assert.deepEqual([...scenes[0]!.primitives[1]!.indices],[0,1,2,0,2,3]);
 assert.deepEqual([...scenes[1]!.primitives[1]!.indices],[0,2,1,0,3,2]);
 const fits=[];
 for(const scene of scenes){
  const draws=scene.scene.meshInstances.flatMap(instance=>scene.primitives.filter(p=>p.meshIndex===instance.meshIndex).map(primitive=>({
    primitive,worldMatrix:instance.node.worldMatrix,doubleSided:scene.materials[primitive.materialIndex??0]?.doubleSided===true
  })));
  const result=await createTerraStaticShadowCasters(device,{draws,maxCpuBytes:1<<26,maxGpuBytes:1<<26,isCurrent:()=>true});
  assert.equal(result.state,'ready');if(result.state!=='ready')throw new Error(result.reason);
  fits.push([...result.center,result.radius,...fitTerraStaticDirectionalShadow(result.center,result.radius,[.7,0,1])]);
  await result.dispose();
 }
 assert.deepEqual(fits[0],fits[1]);
});
