import type {WorldGiBvhInput,WorldGiBvhLimits,WorldGiBvhSnapshot,WorldGiGeometry,WorldGiInstance} from './world-gi-bvh-builder.ts';
import {buildWorldGiBvhAsync,WorldGiWorkerCancelled,type WorldGiBvhWorkerLike} from './world-gi-bvh-worker.ts';
import {buildPackedWorldGiBvhAsync} from './world-gi-bvh-packed-worker.ts';
import type {PackedWorldGiBvh} from './world-gi-bvh-pack.ts';
import type {WorldGiSceneSnapshotSource,WorldGiSnapshotReservation} from './world-gi-bvh-scene-snapshot.ts';

export interface WorldGiTriangleRange {
 readonly rangeId:number;readonly geometry:WorldGiGeometry;readonly instances:readonly WorldGiInstance[];
 readonly firstTriangle:number;readonly triangleCount:number;readonly maxVertices:number;
 readonly workerLogicalBytesUpperBound:number;readonly remapBytesUpperBound:number;readonly packBytesUpperBound:number;
}
export interface WorldGiRangePlan {
 readonly ranges:readonly WorldGiTriangleRange[];readonly excludedBlendDraws:number;
 readonly uncovered:readonly {geometryId:number;firstTriangle:number;triangleCount:number;reason:string}[];
 /** Planning coverage only; GPU traversal must still visit every published range. */
 readonly plannedComplete:boolean;
}
function uint(n:number,max:number){return Number.isSafeInteger(n)&&n>=0&&n<=max;}
/** Compute storage bounds without allocating or scanning vertex/index payloads. */
function requirements(t:number,v:number,sourceVertices:number,instances:number,leaf:number){
 const nodesFor=(n:number)=>n<=leaf?1:2*Math.floor(n/Math.floor((leaf+1)/2))-1;
 const nodes=nodesFor(t)+nodesFor(instances),nodeBytes=nodes*32;
 const inputBytes=v*12+t*12+instances*128;
 const workerBytes=nodeBytes+v*16+t*40+instances*204+inputBytes;
 const remapBytes=sourceVertices*4+v*4;
 const packBytes=nodeBytes+t*4+instances*4+32+v*16+t*12+instances*144+nodes+2*t+instances;
 return {nodes,nodeBytes,inputBytes,workerBytes,remapBytes,packBytes};
}
/**
 * Split per primitive into contiguous triangle ranges. Each range remaps only
 * referenced vertices; triangle order and geometry values remain unchanged.
 * Data capture is separate and requires an immutable source lease.
 */
export function planWorldGiTriangleRanges(source:WorldGiSceneSnapshotSource,options:{
 readonly limits:WorldGiBvhLimits;readonly maxPackedBytes:number;readonly maxBufferBytes:number;readonly maxRanges:number;
}):WorldGiRangePlan {
 if(!source||!options||!Array.isArray(source.geometries)||!Array.isArray(source.instances)||!options.limits)throw Error('invalid range source');
 const l=options.limits,leaf=l.leafSize??8;
 if(!uint(options.maxRanges,65536)||!options.maxRanges||!uint(options.maxPackedBytes,128*1024*1024)||!options.maxPackedBytes||
    !uint(options.maxBufferBytes,0x7fffffff)||!options.maxBufferBytes||!uint(l.maxBytes,1024**3)||!l.maxBytes||
    !uint(l.maxTriangles,8_000_000)||!l.maxTriangles||!uint(l.maxInstances,65536)||!l.maxInstances||
    !uint(l.maxNodeBufferBytes,0x7fffffff)||!l.maxNodeBufferBytes||!uint(leaf,256)||!leaf||
    !uint(source.excludedBlendDraws,0x7fffffff)||source.maskDraws!==0)throw Error('invalid budgets or unsupported MASK');
 if(source.geometries.length>65536||source.instances.length>65536)throw Error('scene count cap exceeded');
 const geomIds=new Set<number>(),instanceIds=new Set<number>(),byGeometry=new Map<number,WorldGiInstance[]>();
 for(const g of source.geometries){
  if(!uint(g.geometryId,0x7fffffff)||geomIds.has(g.geometryId)||!(g.positions instanceof Float32Array)||g.positions.length%3||
     !(g.indices instanceof Uint32Array)||!g.indices.length||g.indices.length%3)throw Error('invalid geometry');
  geomIds.add(g.geometryId);byGeometry.set(g.geometryId,[]);
 }
 for(const inst of source.instances){
  if(!uint(inst.instanceId,0x7fffffff)||instanceIds.has(inst.instanceId))throw Error('invalid instance identity');
  instanceIds.add(inst.instanceId);const group=byGeometry.get(inst.geometryId);if(!group)throw Error('unknown geometry');group.push(inst);
 }
 const ranges:WorldGiTriangleRange[]=[],uncovered:WorldGiRangePlan['uncovered'][number][]=[];
 for(const geometry of source.geometries){
  const total=geometry.indices.length/3,sourceVertices=geometry.positions.length/3,instances=byGeometry.get(geometry.geometryId)!;
  if(!uint(sourceVertices,12_000_000)||!uint(total,0x7fffffff))throw Error('source geometry exceeds range caps');
  let first=0;
  while(first<total){
   if(ranges.length>=options.maxRanges){uncovered.push({geometryId:geometry.geometryId,firstTriangle:first,triangleCount:total-first,reason:'range count cap exceeded'});break;}
   if(!instances.length||instances.length>Math.min(l.maxInstances,2048)){
    uncovered.push({geometryId:geometry.geometryId,firstTriangle:first,triangleCount:total-first,reason:'instance coverage unavailable'});break;
   }
   let count=Math.min(total-first,l.maxTriangles,32768,Math.floor(65536/3));
   let found:ReturnType<typeof requirements>|undefined,maxVertices=0;
   while(count>=1){
    maxVertices=Math.min(sourceVertices,count*3);const r=requirements(count,maxVertices,sourceVertices,instances.length,leaf);
    if(Number.isSafeInteger(r.workerBytes+r.remapBytes)&&r.workerBytes<=l.maxBytes&&r.workerBytes<=1024**3&&
       r.nodeBytes<=l.maxNodeBufferBytes&&r.nodeBytes<=options.maxBufferBytes&&r.packBytes<=options.maxPackedBytes&&
       Math.max(count*4,maxVertices*16,count*12,instances.length*144)<=options.maxBufferBytes){found=r;break;}
    count=Math.floor(count/2);
   }
   if(!found){uncovered.push({geometryId:geometry.geometryId,firstTriangle:first,triangleCount:total-first,reason:'range cannot fit budgets'});break;}
   ranges.push({rangeId:ranges.length,geometry,instances,firstTriangle:first,triangleCount:count,maxVertices,
    workerLogicalBytesUpperBound:found.workerBytes,remapBytesUpperBound:found.remapBytes,packBytesUpperBound:found.packBytes});
   first+=count;
  }
 }
 return {ranges,excludedBlendDraws:source.excludedBlendDraws,uncovered,plannedComplete:uncovered.length===0&&ranges.length>0};
}
function fixed(a:Float32Array|Uint32Array){
 if(!(a.buffer instanceof ArrayBuffer)||(a.buffer as ArrayBuffer&{resizable?:boolean}).resizable===true)throw Error('source must be fixed unshared memory');
 try{new Uint8Array(a.buffer,0,0);}catch{throw Error('source buffer detached');}
}
/**
 * A scene-wide answer cannot be ready until every planned range is built and
 * uploaded. The owner reserves active/retired and all staged GPU buffers before
 * calling; stage must not retain borrowed CPU arrays after it resolves. This
 * function does not publish: owner must recheck generation synchronously at commit.
 */
export async function prepareWorldGiTriangleRanges(plan:WorldGiRangePlan,limits:WorldGiBvhLimits,options:{
 readonly isCurrent:()=>boolean;readonly signal?:AbortSignal;
 readonly reserve:(workerBytes:number,remapBytes:number)=>WorldGiSnapshotReservation;
 readonly stage:(range:WorldGiTriangleRange,snapshot:WorldGiBvhSnapshot,vertexSourceIndices:Uint32Array,usedVertexCount:number)=>Promise<void>;
 readonly rollback:()=>Promise<void>|void;
 readonly workerFactory?:()=>WorldGiBvhWorkerLike;readonly yieldTurn?:()=>Promise<void>;
}):Promise<void>{
 const current=()=>{if(options.signal?.aborted||!options.isCurrent())throw new WorldGiWorkerCancelled();};
 try{
  current();if(!plan.plannedComplete||!plan.ranges.length)throw Error('incomplete range coverage');
  for(const range of plan.ranges){
   current();const result=await prepareWorldGiTriangleRange(range,limits,options);
   try{current();await options.stage(range,result.snapshot,result.vertexSourceIndices,result.usedVertexCount);current();}
   finally{result.reservation.release();}
  }
  current();
 }catch(error){await options.rollback();throw error;}
}
export function worldGiOriginalTriangleId(range:Pick<WorldGiTriangleRange,'firstTriangle'|'triangleCount'>,localId:number):number {
 if(!uint(localId,0x7fffffff)||localId>=range.triangleCount||!uint(range.firstTriangle,0x7fffffff)||
    range.firstTriangle+localId>0x7fffffff)throw Error('invalid original triangle ID');
 return range.firstTriangle+localId;
}
/** Caller reserves range worker + remap bytes and retains immutable source until settled. */
async function materializeWorldGiTriangleRange(range:WorldGiTriangleRange,limits:WorldGiBvhLimits,options:{
 readonly isCurrent:()=>boolean;readonly signal?:AbortSignal;
 readonly reserve:(workerBytes:number,remapBytes:number)=>WorldGiSnapshotReservation;
 readonly yieldTurn?:()=>Promise<void>;
}):Promise<{input:WorldGiBvhInput;vertexSourceIndices:Uint32Array;usedVertexCount:number;reservation:WorldGiSnapshotReservation}>{
 if(!range||!limits||!options||typeof options.isCurrent!=='function'||typeof options.reserve!=='function')throw Error('invalid range request');
 const current=()=>{if(options.signal?.aborted||!options.isCurrent())throw new WorldGiWorkerCancelled();};
 current();const g=range.geometry;
 if(!g||!(g.positions instanceof Float32Array)||g.positions.length%3||!(g.indices instanceof Uint32Array)||g.indices.length%3||
    !uint(range.firstTriangle,0x7fffffff)||!uint(range.triangleCount,21845)||range.triangleCount<1||
    range.firstTriangle+range.triangleCount>g.indices.length/3||!Array.isArray(range.instances)||!range.instances.length||
    range.instances.length>Math.min(limits.maxInstances,2048)||!uint(limits.leafSize??8,256)||(limits.leafSize??8)<1||
    range.maxVertices!==Math.min(g.positions.length/3,range.triangleCount*3))throw Error('invalid range bounds');
 const expected=requirements(range.triangleCount,range.maxVertices,g.positions.length/3,range.instances.length,limits.leafSize??8);
 if(!uint(g.positions.length/3,12_000_000)||range.workerLogicalBytesUpperBound!==expected.workerBytes||
    range.remapBytesUpperBound!==expected.remapBytes||range.packBytesUpperBound!==expected.packBytes||
    range.triangleCount>limits.maxTriangles||expected.workerBytes>limits.maxBytes||expected.nodeBytes>limits.maxNodeBufferBytes)
  throw Error('range budget mismatch');
 fixed(g.positions);fixed(g.indices);
 for(const instance of range.instances){if(!(instance.model instanceof Float32Array)||instance.model.length!==16||
   !(instance.inverseModel instanceof Float32Array)||instance.inverseModel.length!==16)throw Error('invalid range instance');
  fixed(instance.model);fixed(instance.inverseModel);}
 const reservation=options.reserve(range.workerLogicalBytesUpperBound,range.remapBytesUpperBound);
 if(!reservation||typeof reservation.release!=='function')throw Error('invalid range reservation');
 try{
  const lookup=new Uint32Array(g.positions.length/3),vertexSourceIndices=new Uint32Array(range.maxVertices);
  const positions=new Float32Array(range.maxVertices*3),indices=new Uint32Array(range.triangleCount*3);
  const yieldTurn=options.yieldTurn??(()=>new Promise<void>(resolve=>setTimeout(resolve,0)));let used=0;
  for(let i=0;i<indices.length;i++){
   if(i%12288===0){current();fixed(g.positions);fixed(g.indices);if(i){await yieldTurn();current();fixed(g.positions);fixed(g.indices);}}
   const sourceIndex=g.indices[range.firstTriangle*3+i]!;
   if(sourceIndex>=lookup.length)throw Error('source triangle index out of range');
   let compact=lookup[sourceIndex]!;
   if(!compact){
    if(used>=range.maxVertices)throw Error('range vertex cap exceeded');
    compact=++used;lookup[sourceIndex]=compact;vertexSourceIndices[compact-1]=sourceIndex;
    positions.set(g.positions.subarray(sourceIndex*3,sourceIndex*3+3),(compact-1)*3);
   }
   indices[i]=compact-1;
  }
  current();
  const geometry:WorldGiGeometry={...g,positions,indices};
  const instances=range.instances.map(i=>{fixed(i.model);fixed(i.inverseModel);return {...i,model:i.model.slice(),inverseModel:i.inverseModel.slice()};});
  const input:WorldGiBvhInput={geometries:[geometry],instances,excludedBlendDraws:0,maskDraws:0};
  current();return {input,vertexSourceIndices,usedVertexCount:used,reservation};
 }catch(error){reservation.release();throw error;}
}
/** Caller reserves range worker + remap bytes and retains immutable source until settled. */
export async function prepareWorldGiTriangleRange(range:WorldGiTriangleRange,limits:WorldGiBvhLimits,options:{
 readonly isCurrent:()=>boolean;readonly signal?:AbortSignal;
 readonly reserve:(workerBytes:number,remapBytes:number)=>WorldGiSnapshotReservation;
 readonly workerFactory?:()=>WorldGiBvhWorkerLike;readonly yieldTurn?:()=>Promise<void>;
}):Promise<{snapshot:WorldGiBvhSnapshot;vertexSourceIndices:Uint32Array;usedVertexCount:number;reservation:WorldGiSnapshotReservation}>{
 const staged=await materializeWorldGiTriangleRange(range,limits,options);
 try{
  const snapshot=await buildWorldGiBvhAsync(staged.input,limits,{isCurrent:options.isCurrent,signal:options.signal,workerFactory:options.workerFactory});
  if(options.signal?.aborted||!options.isCurrent())throw new WorldGiWorkerCancelled();
  return {snapshot,vertexSourceIndices:staged.vertexSourceIndices,usedVertexCount:staged.usedVertexCount,reservation:staged.reservation};
 }catch(error){staged.reservation.release();throw error;}
}
/** Build and pack off-thread; per-range reservation includes the packed overlap. */
export async function preparePackedWorldGiTriangleRange(range:WorldGiTriangleRange,limits:WorldGiBvhLimits,options:{
 readonly isCurrent:()=>boolean;readonly signal?:AbortSignal;
 readonly reserve:(workerAndPackedBytes:number,remapBytes:number)=>WorldGiSnapshotReservation;
 readonly maxPackedBytes:number;readonly maxBufferBytes:number;readonly maxWorkerPeakBytes:number;
 readonly workerFactory?:()=>WorldGiBvhWorkerLike;readonly yieldTurn?:()=>Promise<void>;
}):Promise<{packed:PackedWorldGiBvh;vertexSourceIndices:Uint32Array;usedVertexCount:number;reservation:WorldGiSnapshotReservation}>{
 if(!Number.isSafeInteger(options.maxPackedBytes)||options.maxPackedBytes<range.packBytesUpperBound||
    options.maxPackedBytes>128*1024*1024||!Number.isSafeInteger(options.maxWorkerPeakBytes)||
    range.workerLogicalBytesUpperBound+options.maxPackedBytes>options.maxWorkerPeakBytes)
  throw Error('packed range reservation insufficient');
 const staged=await materializeWorldGiTriangleRange(range,limits,{...options,
  reserve:(workerBytes,remapBytes)=>options.reserve(workerBytes+options.maxPackedBytes,remapBytes)});
 try{
  const packed=await buildPackedWorldGiBvhAsync(staged.input,limits,options);
  if(options.signal?.aborted||!options.isCurrent())throw new WorldGiWorkerCancelled();
  return {packed,vertexSourceIndices:staged.vertexSourceIndices,usedVertexCount:staged.usedVertexCount,reservation:staged.reservation};
 }catch(error){staged.reservation.release();throw error;}
}
