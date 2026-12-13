import test from 'node:test';
import assert from 'node:assert/strict';
import {prepareWorldGiReceiverSelection} from '../src/terra/gi/world/world-gi-receiver-selection.ts';
const mat=(x=0,s=1)=>new Float32Array([s,0,0,0,0,1,0,0,0,0,1,0,x,0,0,1]);
const source=()=>({geometries:[{geometryId:5,primitiveId:9,materialId:3,doubleSided:false,
 positions:new Float32Array([0,0,0,1,0,0,0,1,0,1,1,0]),indices:new Uint32Array([0,1,2,1,3,2,0,1,2,1,3,2])}],
 instances:[{instanceId:10,geometryId:5,model:mat(),inverseModel:mat()},{instanceId:11,geometryId:5,model:mat(4,-1),inverseModel:mat()}],excludedBlendDraws:1,maskDraws:0});
const options={sceneGeneration:7,maxSamples:3,maxBytes:10000,maxWork:10000,albedoByMaterial:new Map([[3,[.8,.4,.2]]]),isCurrent:()=>true};
test('selects stable original triangle instances with explicit coverage and real production bounce records',()=>{
 const a=prepareWorldGiReceiverSelection(source(),options),b=prepareWorldGiReceiverSelection(source(),options);
 assert.equal(a.totalTriangles,8);assert.equal(a.selectedCount,3);assert.equal(a.unselectedCount,5);assert.equal(a.excludedBlendDraws,1);
 assert.deepEqual(a.receivers.map(x=>[x.sampleId,x.instanceId,x.geometryId,x.primitiveId,x.originalTriangleId,x.materialId]),[[0,10,5,9,1,3],[1,11,5,9,0,3],[2,11,5,9,2,3]]);
 assert.deepEqual(a.receivers,b.receivers);assert.deepEqual(a.records,b.records);
 assert.equal(a.records.length,60);assert.ok(Math.abs(a.records[0]!-2/3)<1e-6);assert.ok(Math.abs(a.records[1]!-2/3)<1e-6);
 assert.ok(Math.abs(a.records[20]!-11/3)<1e-6);assert.ok(Math.abs(a.records[26]!-1)<1e-6);
 assert.ok(Math.abs(a.records[8]!-.8)<1e-6);assert.equal(a.records[16],0);
});
test('fails closed on budgets, stale source, invalid topology and unsupported coverage',()=>{
 assert.throws(()=>prepareWorldGiReceiverSelection(source(),{...options,maxBytes:1}),/budget/);
 assert.throws(()=>prepareWorldGiReceiverSelection(source(),{...options,maxWork:1}),/budget/);
 assert.throws(()=>prepareWorldGiReceiverSelection(source(),{...options,isCurrent:()=>false}),/stale/);
 assert.throws(()=>prepareWorldGiReceiverSelection({...source(),maskDraws:1},options),/invalid/);
 const broken=source();broken.geometries[0]!.indices.fill(999);
 assert.throws(()=>prepareWorldGiReceiverSelection(broken,options),/outside/);
 const singular=source();singular.instances[0]!.model[0]=0;
 assert.throws(()=>prepareWorldGiReceiverSelection(singular,options),/singular/);
 assert.throws(()=>prepareWorldGiReceiverSelection(source(),{...options,albedoByMaterial:new Map()}),/albedo/);
});
test('small full coverage retains original IDs and does not read or alter unselected source geometry',()=>{
 const src=source(),before=[...src.geometries[0]!.indices];
 const selected=prepareWorldGiReceiverSelection(src,{...options,maxSamples:8});
 assert.equal(selected.unselectedCount,0);assert.deepEqual(selected.receivers.map(x=>x.originalTriangleId),[0,1,2,3,0,1,2,3]);
 assert.deepEqual([...src.geometries[0]!.indices],before);
});
