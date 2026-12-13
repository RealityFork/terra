import test from 'node:test';
import assert from 'node:assert/strict';
import {planWorldGiSceneSnapshot,snapshotWorldGiScene} from '../src/terra/gi/world/geometry/world-gi-bvh-scene-snapshot.ts';
import {estimateWorldGiBvhWorker} from '../src/terra/gi/world/geometry/world-gi-bvh-worker.ts';
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
const fixture=()=>({
 geometries:[{geometryId:1,primitiveId:7,materialId:4,doubleSided:true,
  positions:new Float32Array([99,0,0,0,1,0,0,0,1,0,99]).subarray(1,10),
  indices:new Uint32Array([0,1,2])}],
 instances:[{instanceId:10,geometryId:1,model:identity(),inverseModel:identity()}],
 excludedBlendDraws:2,maskDraws:0,
});
const limits={maxBytes:100000,maxTriangles:100,maxInstances:10,maxNodeBufferBytes:100000,leafSize:1};
test('preflight reserves before chunk copies and produces exclusive detached snapshot',async()=>{
 const source=fixture(),plan=planWorldGiSceneSnapshot(source,limits);let reserved=false,yields=0,released=0;
 const out=await snapshotWorldGiScene(source,limits,{isCurrent:()=>true,chunkElements:2,
  reserve:p=>{reserved=true;assert.deepEqual(p,plan);return {release(){released++;}};},
  yieldTurn:async()=>{assert.ok(reserved);yields++;}
 });
 assert.ok(yields>1);assert.equal(released,0);assert.equal(out.input.excludedBlendDraws,2);
 assert.notEqual(out.input.geometries[0]!.positions.buffer,source.geometries[0]!.positions.buffer);
 assert.deepEqual([...out.input.geometries[0]!.positions],[...source.geometries[0]!.positions]);
 assert.deepEqual(estimateWorldGiBvhWorker(out.input,limits).workerLogicalBytesUpperBound,plan.workerLogicalBytesUpperBound);
 out.reservation.release();assert.equal(released,1);
});
test('scene invalidation during copying fails and releases reservation without modifying source',async()=>{
 const source=fixture(),before=[...source.geometries[0]!.positions];let current=true,released=0;
 await assert.rejects(snapshotWorldGiScene(source,limits,{isCurrent:()=>current,chunkElements:2,
  reserve:()=>({release(){released++;}}),yieldTurn:async()=>{current=false;}}),{name:'AbortError'});
 assert.equal(released,1);assert.deepEqual([...source.geometries[0]!.positions],before);
});
test('unsupported MASK and insufficient budget reject before reservation',async()=>{
 const source=fixture();let reserved=0;const opts={isCurrent:()=>true,reserve:()=>{reserved++;return {release(){}};}};
 await assert.rejects(snapshotWorldGiScene({...source,maskDraws:1},limits,opts),/MASK/);
 await assert.rejects(snapshotWorldGiScene(source,{...limits,maxBytes:1},opts),/budget/);
 assert.equal(reserved,0);
});
