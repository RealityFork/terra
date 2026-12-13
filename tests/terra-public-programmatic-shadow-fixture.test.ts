import test from 'node:test';
import assert from 'node:assert/strict';
import { snapshotTerraProgrammaticScene } from '../src/terra/renderer/static/static-renderer-programmatic-scene.ts';
import { createTerraStaticShadowCasters,fitTerraStaticDirectionalShadow } from '../src/terra/renderer/static/static-renderer-shadow-casters.ts';
import { programmaticShadowFixture } from './terra-public-programmatic-shadow-fixture.ts';

test('caster controls use identical production light fit with reversed winding and mirrored/double variants',async()=>{
 Object.assign(globalThis,{GPUBufferUsage:{VERTEX:1,COPY_DST:2}});
 const device={limits:{maxBufferSize:1<<26},pushErrorScope(){},async popErrorScope(){return null;},createBuffer(){return {destroy(){}};},
  queue:{writeBuffer(){},async onSubmittedWorkDone(){}}} as unknown as GPUDevice;
 let expected:number[]|undefined;
 for(const variant of ['front','front-off','mirrored-double','mirrored-off'] as const){
  const input=programmaticShadowFixture(variant),snapshot=snapshotTerraProgrammaticScene(input);
  assert.equal(snapshot.parsed.scene.meshInstances.length,2);assert.equal(snapshot.lights[0]!.kind,'point');
  assert.deepEqual([...input.meshes[1]!.indices],variant.endsWith('off')?[0,2,1,0,3,2]:[0,1,2,0,2,3]);
  const draws=snapshot.parsed.scene.meshInstances.flatMap(instance=>snapshot.parsed.primitives.filter(p=>p.meshIndex===instance.meshIndex).map(primitive=>({
   primitive,worldMatrix:instance.node.worldMatrix,doubleSided:snapshot.parsed.materials[primitive.materialIndex??0]?.doubleSided===true})));
  const result=await createTerraStaticShadowCasters(device,{draws,maxCpuBytes:1<<26,maxGpuBytes:1<<26,isCurrent:()=>true});
  assert.equal(result.state,'ready');if(result.state!=='ready')throw new Error(result.reason);
  const actual=[...result.center,result.radius,...fitTerraStaticDirectionalShadow(result.center,result.radius,[1.6,0,1])];
  if(expected)assert.deepEqual(actual,expected);else expected=actual;await result.dispose();
 }
});
