import test from 'node:test';
import assert from 'node:assert/strict';
import { snapshotTerraProgrammaticScene } from '../src/terra/renderer/static/static-renderer-programmatic-scene.ts';
import { createTerraStaticShadowCasters,fitTerraStaticDirectionalShadow } from '../src/terra/renderer/static/static-renderer-shadow-casters.ts';
import { programmaticLodShadowFixture } from './terra-public-programmatic-lod-shadow-fixture.ts';

test('updated parent caster-on/off preserve exact production shadow fit and matrix',async()=>{
 Object.assign(globalThis,{GPUBufferUsage:{VERTEX:1,COPY_DST:2}});
 const device={limits:{maxBufferSize:1<<26},pushErrorScope(){},async popErrorScope(){return null;},createBuffer(){return {destroy(){}};},
  queue:{writeBuffer(){},async onSubmittedWorkDone(){}}} as unknown as GPUDevice;
 const inputs=[false,true].map(off=>programmaticLodShadowFixture(off)),fits=[];
 for(let i=0;i<inputs.length;i++){
  const input=inputs[i]!;
  const matrix=new Float32Array(input.roots[0]!.localMatrix);matrix[12]+=1;input.roots[0]!.setLocalMatrix(matrix);
  const snap=snapshotTerraProgrammaticScene(input);
  assert.equal(snap.parsed.scene.meshInstances.length,4);assert.deepEqual(input.meshBindings.slice(0,2).map(b=>b.meshIndex),[0,0]);
  assert.deepEqual([...input.meshes[2]!.indices],i===0?[0,1,2,0,2,3]:[0,2,1,0,3,2]);
  const draws=snap.parsed.scene.meshInstances.flatMap(instance=>snap.parsed.primitives.filter(p=>p.meshIndex===instance.meshIndex).map(primitive=>({
   primitive,worldMatrix:instance.node.worldMatrix,doubleSided:snap.parsed.materials[primitive.materialIndex??0]?.doubleSided===true})));
  const result=await createTerraStaticShadowCasters(device,{draws,maxCpuBytes:1<<26,maxGpuBytes:1<<26,isCurrent:()=>true});
  assert.equal(result.state,'ready');if(result.state!=='ready')throw new Error(result.reason);
  fits.push([...result.center,result.radius,...fitTerraStaticDirectionalShadow(result.center,result.radius,[1.6,0,1])]);await result.dispose();
 }
 assert.deepEqual(fits[0],fits[1]);
});
