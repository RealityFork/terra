import test from 'node:test';
import assert from 'node:assert/strict';
import {parseStaticSceneGLB} from '../src/terra/gltf/gltf-static-scene.ts';
import {parseGLB} from '../src/terra/gltf/glb.ts';
import {resolveGltfMaterialDescriptors} from '../src/terra/gltf/materials/gltf-materials.ts';
import {createWorldGiSceneSource} from '../src/terra/gi/world/geometry/world-gi-bvh-scene-adapter.ts';
import {prepareWorldGiReceiverSelection} from '../src/terra/gi/world/world-gi-receiver-selection.ts';
import {prepareWorldGiSparseTexturedRecords} from '../src/terra/gi/world/world-gi-sparse-textured-records.ts';
import {publicSparseMultiTexturedFixture} from './terra-public-sparse-multi-textured-fixture.ts';
const id=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
function fixture(){
 const bytes=publicSparseMultiTexturedFixture(new Uint8Array([1,2,3,4])),scene=parseStaticSceneGLB(bytes,undefined,{textureHandling:'external'});
 const materials=resolveGltfMaterialDescriptors(parseGLB(bytes).json,1).materials;
 const draws=scene.primitives.map((primitive,instanceId)=>({primitive,instanceId,model:id(),materialId:primitive.materialIndex!,material:materials[primitive.materialIndex!]!,
  drawIdentity:{},vertex:{} as GPUBuffer,index:{} as GPUBuffer,indexCount:primitive.indices.length,doubleSided:false,blend:false,unsupportedPipeline:false}));
 const source=createWorldGiSceneSource(draws.map(d=>({...d,alphaMode:'OPAQUE' as const})));
 const selection=prepareWorldGiReceiverSelection(source,{sceneGeneration:7,maxSamples:1,maxBytes:10000,maxWork:10000,albedoByMaterial:new Map([[0,[.8,.7,.6]],[1,[.2,.9,.3]]]),isCurrent:()=>true});
 return {source,draws,selection};
}
test('selected original triangle yields 28f source UV and material without changing its world sample',()=>{
 const {source,draws,selection}=fixture();
 const out=prepareWorldGiSparseTexturedRecords(source,draws,selection,{sceneGeneration:7,maxBytes:112,isCurrent:()=>true});
 assert.equal(selection.receivers[0]!.originalTriangleId,65);
 assert.deepEqual([...out.slice(8,12)],[.125,.5,0,0]);
 assert.deepEqual([...out.slice(0,8)],[...selection.records.slice(0,8)]);
 assert.deepEqual([...out.slice(12,16)],[...selection.records.slice(12,16)]);
 assert.deepEqual([...out.slice(16)],[...new Float32Array(12)]);
});
test('budget, stale generation, wrong source and selected identities fail closed',()=>{
 const {source,draws,selection}=fixture(),opts={sceneGeneration:7,maxBytes:112,isCurrent:()=>true};
 assert.throws(()=>prepareWorldGiSparseTexturedRecords(source,draws,selection,{...opts,maxBytes:111}),/budget/);
 assert.throws(()=>prepareWorldGiSparseTexturedRecords(source,draws,selection,{...opts,sceneGeneration:8}),/budget/);
 const altered={...selection,receivers:[{...selection.receivers[0]!,geometryId:1}]};
 assert.throws(()=>prepareWorldGiSparseTexturedRecords(source,draws,altered,opts),/identity/);
 const other=draws.map((d,i)=>i?d:{...d,primitive:{...d.primitive,indices:new Uint32Array(d.primitive.indices)}});
 assert.throws(()=>prepareWorldGiSparseTexturedRecords(source,other,selection,opts),/identity/);
 let calls=0;assert.throws(()=>prepareWorldGiSparseTexturedRecords(source,draws,selection,{...opts,isCurrent:()=>++calls===1}),{name:'AbortError'});
});
