import test from 'node:test';
import assert from 'node:assert/strict';
import {parseStaticSceneGLB} from '../src/terra/gltf/gltf-static-scene.ts';
import {createWorldGiSceneSource} from '../src/terra/gi/world/geometry/world-gi-bvh-scene-adapter.ts';
import {createWorldGiReceiverView} from '../src/terra/gi/world/world-gi-receiver-view.ts';
import {prepareWorldGiReceiverSelection} from '../src/terra/gi/world/world-gi-receiver-selection.ts';
import {publicSparseMultiTexturedFixture} from './terra-public-sparse-multi-textured-fixture.ts';
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
function fixture(){
 const scene=parseStaticSceneGLB(publicSparseMultiTexturedFixture(new Uint8Array([1,2,3,4])),undefined,{textureHandling:'external'});
 return createWorldGiSceneSource(scene.primitives.map((primitive,i)=>({primitive,instanceId:i===0?2:7,model:identity(),materialId:i,doubleSided:i===1,alphaMode:'OPAQUE' as const})));
}
test('receiver view preserves full BVH source and original sparse instance IDs',()=>{
 const source=fixture(),view=createWorldGiReceiverView(source,[false,true],{sceneGeneration:9,maxBytes:1024,isCurrent:()=>true});
 assert.equal(view.fullSource,source);assert.equal(view.receiverSource.geometries[0],source.geometries[1]);
 assert.equal(view.receiverSource.instances[0],source.instances[1]);assert.deepEqual(view.eligibleInstanceIds,[7]);
 assert.deepEqual(view.coverage,{totalOpaqueTriangles:131,eligibleTriangles:2,unsupportedTriangles:129,eligibleDraws:1,unsupportedDraws:1,excludedBlendDraws:0,visibleCoverage:'unknown'});
 const result=prepareWorldGiReceiverSelection(view.receiverSource,{sceneGeneration:9,maxSamples:1,maxBytes:10000,maxWork:10000,albedoByMaterial:new Map([[1,[.2,.9,.3]]]),isCurrent:()=>true});
 assert.equal(result.receivers[0]!.instanceId,7);assert.equal(result.receivers[0]!.geometryId,1);assert.equal(result.receivers[0]!.originalTriangleId,1);
});
test('receiver view rejects budget, missing decisions, missing coverage, duplicate identity and staleness',()=>{
 const source=fixture(),options={sceneGeneration:9,maxBytes:1024,isCurrent:()=>true};
 assert.throws(()=>createWorldGiReceiverView(source,[true,false],{...options,maxBytes:1}),/budget/);
 assert.throws(()=>createWorldGiReceiverView(source,[true],options),/invalid/);
 assert.throws(()=>createWorldGiReceiverView(source,[false,false],options),/no eligible/);
 assert.throws(()=>createWorldGiReceiverView({...source,maskDraws:1},[true,true],options),/invalid/);
 const duplicate={...source,instances:[source.instances[0]!,source.instances[0]!]};
 assert.throws(()=>createWorldGiReceiverView(duplicate,[true,false],options),/instance/);
 let n=0;assert.throws(()=>createWorldGiReceiverView(source,[true,false],{...options,isCurrent:()=>++n===1}),{name:'AbortError'});
});
