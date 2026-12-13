import test from 'node:test';
import assert from 'node:assert/strict';
import {parseStaticSceneGLB} from '../src/terra/gltf/gltf-static-scene.ts';
import {parseGLB} from '../src/terra/gltf/glb.ts';
import {resolveGltfMaterialDescriptors} from '../src/terra/gltf/materials/gltf-materials.ts';
import {createWorldGiSceneSource} from '../src/terra/gi/world/geometry/world-gi-bvh-scene-adapter.ts';
import {prepareWorldGiMixedDrawPlan} from '../src/terra/gi/world/world-gi-mixed-draw-plan.ts';
import {publicSparseMultiTexturedFixture} from './terra-public-sparse-multi-textured-fixture.ts';
const id=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
function fixture(){
 const bytes=publicSparseMultiTexturedFixture(new Uint8Array([1,2,3,4])),scene=parseStaticSceneGLB(bytes,undefined,{textureHandling:'external'});
 const materials=resolveGltfMaterialDescriptors(parseGLB(bytes).json,1).materials;
 const blend={...materials[0]!,parameters:{...materials[0]!.parameters,alphaMode:'BLEND' as const}};
 const ps=[scene.primitives[0]!,scene.primitives[0]!,scene.primitives[1]!],ms=[materials[0]!,blend,materials[1]!];
 const draws=ps.map((primitive,instanceId)=>({primitive,instanceId,model:id(),materialId:primitive.materialIndex!,material:ms[instanceId]!,
  drawIdentity:{},vertex:{} as GPUBuffer,index:{} as GPUBuffer,indexCount:primitive.indices.length,doubleSided:instanceId===2,blend:instanceId===1,unsupportedPipeline:false}));
 const source=createWorldGiSceneSource(draws.map(d=>({...d,alphaMode:d.material.parameters.alphaMode})));
 return {source,draws};
}
test('full opaque source remains while pulling/direct/BLEND preserve original draw IDs',()=>{
 const {source,draws}=fixture(),plan=prepareWorldGiMixedDrawPlan(source,draws,[true,false,false],{sceneGeneration:5,maxBytes:4096,isCurrent:()=>true});
 assert.equal(plan.fullSource,source);assert.equal(source.instances.length,2);assert.equal(source.instances[1]!.instanceId,2);
 assert.deepEqual(plan.opaque,[{instanceId:0,mode:'pulling'},{instanceId:2,mode:'direct'}]);assert.deepEqual(plan.blendInstanceIds,[1]);
 assert.deepEqual(plan.receiverView!.eligibleInstanceIds,[0]);assert.equal(plan.receiverView!.coverage.totalOpaqueTriangles,131);
 assert.equal(plan.receiverView!.coverage.eligibleTriangles,129);assert.equal(plan.receiverView!.coverage.unsupportedTriangles,2);
 assert.equal(plan.receiverView!.coverage.excludedBlendDraws,1);
});
test('no eligible receiver remains direct; invalid partition, stale and budget fail closed',()=>{
 const {source,draws}=fixture(),opts={sceneGeneration:5,maxBytes:4096,isCurrent:()=>true};
 const direct=prepareWorldGiMixedDrawPlan(source,draws,[false,false,false],opts);assert.equal(direct.receiverView,null);
 assert.throws(()=>prepareWorldGiMixedDrawPlan(source,draws,[true,true,false],opts),/BLEND/);
 assert.throws(()=>prepareWorldGiMixedDrawPlan(source,draws,[true,false,false],{...opts,maxBytes:1}),/budget/);
 const altered=draws.map((d,i)=>i===2?{...d,primitive:{...d.primitive,indices:new Uint32Array(d.primitive.indices)}}:d);
 assert.throws(()=>prepareWorldGiMixedDrawPlan(source,altered,[true,false,false],opts),/identity/);
 const wrongSide=draws.map((d,i)=>i===2?{...d,doubleSided:false}:d);
 assert.throws(()=>prepareWorldGiMixedDrawPlan(source,wrongSide,[true,false,false],opts),/identity/);
 const missing={...source,instances:source.instances.slice(0,1)};
 assert.throws(()=>prepareWorldGiMixedDrawPlan(missing,draws,[true,false,false],opts),/identity|coverage/);
 const defaultPrimitive={...draws[2]!.primitive,materialIndex:undefined},defaultMaterial={...draws[2]!.material,sourceIndex:null};
 const fallback=draws.map((d,i)=>i===2?{...d,primitive:defaultPrimitive,material:defaultMaterial,materialId:2}:d);
 const fallbackSource=createWorldGiSceneSource(fallback.map(d=>({...d,alphaMode:d.material.parameters.alphaMode})));
 assert.equal(prepareWorldGiMixedDrawPlan(fallbackSource,fallback,[true,false,false],opts).opaque[1]!.mode,'direct');
 assert.throws(()=>prepareWorldGiMixedDrawPlan(fallbackSource,fallback,[true,false,true],opts),/identity/);
 let calls=0;assert.throws(()=>prepareWorldGiMixedDrawPlan(source,draws,[false,false,false],{...opts,isCurrent:()=>++calls===1}),{name:'AbortError'});
});
