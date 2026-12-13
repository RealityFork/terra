import test from 'node:test';
import assert from 'node:assert/strict';
import {parseStaticSceneGLB} from '../src/terra/gltf/gltf-static-scene.ts';
import {createWorldGiSceneSource} from '../src/terra/gi/world/geometry/world-gi-bvh-scene-adapter.ts';
import {prepareWorldGiCompactLookup} from '../src/terra/gi/world/world-gi-compact-lookup.ts';
import {publicWorldGiBounceFixture} from './terra-public-world-gi-bounce-fixture.ts';
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
const source=()=>{const scene=parseStaticSceneGLB(publicWorldGiBounceFixture());return createWorldGiSceneSource(scene.primitives.map((primitive,instanceId)=>({primitive,instanceId,model:identity(),materialId:0,doubleSided:false,alphaMode:'OPAQUE' as const})));};
const opts={sceneGeneration:3,maxSamples:1,maxCpuBytes:10000,maxLookupGpuBytes:1000,maxWork:10000,albedoByMaterial:new Map([[0,[.8,.7,.6]]]),isCurrent:()=>true};
test('parsed glTF lookup associates selected original triangle with its production bounce record',()=>{
 const scene=source(),v=prepareWorldGiCompactLookup(scene,opts);
 assert.equal(v.sourceIdentity,scene);assert.equal(v.sceneGeneration,3);assert.equal(v.selection.totalTriangles,2);
 assert.equal(v.selection.unselectedCount,1);assert.deepEqual([...v.entries],[0,0]);
 assert.deepEqual(v.draws.map(d=>[d.instanceId,d.firstEntry,d.entryCount]),[[0,0,0],[1,0,1]]);
 assert.equal(v.selection.receivers[0]!.instanceId,v.draws[1]!.instanceId);
 assert.equal(v.selection.records.length,20);assert.equal(v.gpuLookupBytes,8);
});
test('separate instances preserve distinct sample IDs; omitted triangle has no entry',()=>{
 const scene=source(),shared={...scene,instances:[scene.instances[0]!,{...scene.instances[0]!,instanceId:7}]};
 const v=prepareWorldGiCompactLookup(shared,{...opts,maxSamples:2});
 assert.deepEqual([...v.entries],[0,0,0,1]);assert.deepEqual(v.draws.map(d=>[d.instanceId,d.firstEntry,d.entryCount]),[[0,0,1],[7,1,1]]);
 assert.deepEqual(v.selection.receivers.map(x=>x.instanceId),[0,7]);
});
test('preflight and generation failures do not publish a lookup',()=>{
 const scene=source();
 assert.throws(()=>prepareWorldGiCompactLookup(scene,{...opts,maxCpuBytes:1}),/budget/);
 assert.throws(()=>prepareWorldGiCompactLookup(scene,{...opts,maxLookupGpuBytes:7}),/budget/);
 assert.throws(()=>prepareWorldGiCompactLookup(scene,{...opts,maxWork:1}),/budget/);
 assert.throws(()=>prepareWorldGiCompactLookup(scene,{...opts,isCurrent:()=>false}),/stale/);
 assert.throws(()=>prepareWorldGiCompactLookup({...scene,maskDraws:1},opts),/invalid/);
});
