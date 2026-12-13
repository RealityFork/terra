import test from 'node:test';
import assert from 'node:assert/strict';
import {buildWorldGiBvhInWorker} from '../src/terra/gi/world/geometry/world-gi-bvh-builder.ts';
import {planWorldGiTriangleRanges,prepareWorldGiTriangleRange,prepareWorldGiTriangleRanges,preparePackedWorldGiTriangleRange,worldGiOriginalTriangleId} from '../src/terra/gi/world/geometry/world-gi-bvh-ranges.ts';
import {packWorldGiBvh} from '../src/terra/gi/world/geometry/world-gi-bvh-pack.ts';
import {resolveWorldGiChunkHits} from '../src/terra/gi/world/geometry/world-gi-bvh-chunks.ts';
import type {WorldGiBvhWorkerLike} from '../src/terra/gi/world/geometry/world-gi-bvh-worker.ts';
const id=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
const source=()=>{
 const indices=new Uint32Array([0,1,2,1,3,2,0,1,2,1,3,2,0,1,2,1,3,2,0,1,2]);
 return {geometries:[{geometryId:5,primitiveId:9,materialId:3,doubleSided:true,
  positions:new Float32Array([0,0,0,1,0,0,0,1,0,1,1,0]),indices}],
 instances:[{instanceId:11,geometryId:5,model:id(),inverseModel:id()},{instanceId:12,geometryId:5,model:id(),inverseModel:id()}],
 excludedBlendDraws:1,maskDraws:0};
};
const limits={maxBytes:1_000_000,maxTriangles:2,maxInstances:8,maxNodeBufferBytes:1_000_000,leafSize:1};
const options={limits,maxPackedBytes:1_000_000,maxBufferBytes:1_000_000,maxRanges:10};
const factory=():WorldGiBvhWorkerLike=>{
 const worker:WorldGiBvhWorkerLike={onmessage:null,onerror:null,onmessageerror:null,terminate(){},postMessage(message){
  queueMicrotask(()=>{const request=message as {input:Parameters<typeof buildWorldGiBvhInWorker>[0];limits:typeof limits};
   try{worker.onmessage?.({data:{type:'result',result:buildWorldGiBvhInWorker(request.input,request.limits)}});}
   catch(error){worker.onmessage?.({data:{type:'error',message:String(error)}});}});
 }};
 return worker;
};
test('ranges preserve all original triangles and remapped vertices across shared instances',async()=>{
 const src=source(),original=[...src.geometries[0]!.indices],plan=planWorldGiTriangleRanges(src,options);
 assert.equal(plan.plannedComplete,true);assert.deepEqual(plan.ranges.map(r=>[r.firstTriangle,r.triangleCount]),[[0,2],[2,2],[4,2],[6,1]]);
 let releases=0;
 for(const range of plan.ranges){
  const result=await prepareWorldGiTriangleRange(range,limits,{isCurrent:()=>true,workerFactory:factory,yieldTurn:async()=>{},
   reserve:(worker,remap)=>{assert.ok(worker>0&&remap>0);return {release(){releases++;}};}});
  const g=result.snapshot.geometries[0]!;
  for(let local=0;local<range.triangleCount;local++){
   const originalId=worldGiOriginalTriangleId(range,local);assert.equal(originalId,range.firstTriangle+local);
   for(let k=0;k<3;k++){
    const remapped=g.indices[local*3+k]!,sourceVertex=result.vertexSourceIndices[remapped]!;
    assert.equal(sourceVertex,original[originalId*3+k]);
    assert.deepEqual([...g.positions.subarray(remapped*4,remapped*4+3)],[...src.geometries[0]!.positions.subarray(sourceVertex*3,sourceVertex*3+3)]);
   }
  }
  assert.deepEqual(result.snapshot.instances.map(i=>i.instanceId),[11,12]);result.reservation.release();
 }
 assert.equal(releases,4);assert.deepEqual([...src.geometries[0]!.indices],original);assert.equal(plan.excludedBlendDraws,1);
});
test('incomplete coverage never reports hit or miss; complete chooses nearest',()=>{
 const chunks=[{index:3},{index:7}],partial={complete:false,chunks} as never,complete={complete:true,chunks} as never;
 assert.equal(resolveWorldGiChunkHits(partial,[{chunkIndex:3,result:{state:'hit',distance:1,value:'a'}},{chunkIndex:7,result:{state:'miss'}}]).state,'unavailable');
 assert.equal(resolveWorldGiChunkHits(complete,[{chunkIndex:3,result:{state:'miss'}}]).state,'unavailable');
 assert.equal(resolveWorldGiChunkHits(complete,[{chunkIndex:3,result:{state:'miss'}},{chunkIndex:3,result:{state:'miss'}}]).state,'unavailable');
 assert.equal(resolveWorldGiChunkHits(complete,[{chunkIndex:3,result:{state:'hit',distance:1,value:'a'}},{chunkIndex:9,result:{state:'miss'}}]).state,'unavailable');
 assert.deepEqual(resolveWorldGiChunkHits(complete,[{chunkIndex:7,result:{state:'hit',distance:5,value:'a'}},{chunkIndex:3,result:{state:'hit',distance:2,value:'b'}}]),{state:'hit',distance:2,value:'b'});
});
test('packed worker stage includes worker and packing overlap in reservation',async()=>{
 const range=planWorldGiTriangleRanges(source(),options).ranges[0]!;let reserved=0,released=0;
 const workerFactory=():WorldGiBvhWorkerLike=>{
  const worker:WorldGiBvhWorkerLike={onmessage:null,onerror:null,onmessageerror:null,terminate(){},postMessage(message){
   queueMicrotask(()=>{const r=message as {input:Parameters<typeof buildWorldGiBvhInWorker>[0];limits:typeof limits;maxPackedBytes:number;maxBufferBytes:number};
    try{const snapshot=buildWorldGiBvhInWorker(r.input,r.limits),result=packWorldGiBvh(snapshot,{maxBytes:r.maxPackedBytes,maxBufferBytes:r.maxBufferBytes});
     worker.onmessage?.({data:{type:'result',result}});}catch(error){worker.onmessage?.({data:{type:'error',message:String(error)}});}});
  }};return worker;
 };
 const maxPackedBytes=range.packBytesUpperBound,maxWorkerPeakBytes=range.workerLogicalBytesUpperBound+maxPackedBytes;
 const result=await preparePackedWorldGiTriangleRange(range,limits,{isCurrent:()=>true,workerFactory,yieldTurn:async()=>{},
  maxPackedBytes,maxBufferBytes:100000,maxWorkerPeakBytes,
  reserve:(worker,remap)=>{reserved=worker+remap;return {release(){released++;}};}});
 assert.ok(result.packed.bytes>0);assert.equal(reserved,maxWorkerPeakBytes+range.remapBytesUpperBound);result.reservation.release();assert.equal(released,1);
});
test('staging remains unpublished and invalidation rolls back all staged ranges',async()=>{
 const plan=planWorldGiTriangleRanges(source(),options);let current=true,released=0,rolled=0,staged=0;
 await assert.rejects(prepareWorldGiTriangleRanges(plan,limits,{isCurrent:()=>current,workerFactory:factory,yieldTurn:async()=>{},
  reserve:()=>({release(){released++;}}),stage:async()=>{staged++;current=false;},rollback:()=>{rolled++;}}),{name:'AbortError'});
 assert.equal(staged,1);assert.equal(released,1);assert.equal(rolled,1);
});
test('forged reservation is rejected before allocation',async()=>{
 const range=planWorldGiTriangleRanges(source(),options).ranges[0]!;let reserved=0;
 await assert.rejects(prepareWorldGiTriangleRange({...range,workerLogicalBytesUpperBound:1},limits,{
  isCurrent:()=>true,reserve:()=>{reserved++;return {release(){}};}}),/budget mismatch/);
 assert.equal(reserved,0);
});
test('range caps report uncovered and MASK rejects; cancelled preparation releases budget',async()=>{
 const src=source(),partial=planWorldGiTriangleRanges(src,{...options,maxRanges:1});
 assert.equal(partial.plannedComplete,false);assert.equal(partial.uncovered[0]!.firstTriangle,2);
 assert.throws(()=>planWorldGiTriangleRanges({...src,maskDraws:1},options),/MASK/);
 const controller=new AbortController();let released=0;
 const pending=prepareWorldGiTriangleRange(partial.ranges[0]!,limits,{isCurrent:()=>true,signal:controller.signal,workerFactory:factory,
  reserve:()=>({release(){released++;}})});
 controller.abort();await assert.rejects(pending,{name:'AbortError'});assert.equal(released,1);
});
