import type {WorldGiBvhInput,WorldGiBvhLimits,WorldGiGeometry,WorldGiInstance} from './world-gi-bvh-builder.ts';
import {estimateWorldGiBvhWorker,type WorldGiWorkerEstimate,WorldGiWorkerCancelled} from './world-gi-bvh-worker.ts';

/** References must stay immutable and scene-owned until this job settles. */
export interface WorldGiSceneSnapshotSource {
 readonly geometries:readonly WorldGiGeometry[];readonly instances:readonly WorldGiInstance[];
 readonly excludedBlendDraws:number;readonly maskDraws:number;
}
export interface WorldGiSnapshotReservation {release():void}
export interface WorldGiSnapshotPlan {
 readonly snapshotInputBytes:number;readonly workerLogicalBytesUpperBound:number;readonly nodeBufferBytes:number;
 readonly triangleCount:number;readonly vertexCount:number;readonly instanceCount:number;
}
function safe(n:number,max:number):boolean{return Number.isSafeInteger(n)&&n>=0&&n<=max;}
/** Counts only; source data and its ownership are validated by the caller/worker. */
export function planWorldGiSceneSnapshot(source:WorldGiSceneSnapshotSource,limits:WorldGiBvhLimits):WorldGiSnapshotPlan {
 if(!source||!limits||!Array.isArray(source.geometries)||!Array.isArray(source.instances))throw Error('invalid scene snapshot');
 const leaf=limits.leafSize??8,workLimit=limits.maxWorkUnits??1_000_000_000;
 if(!safe(limits.maxBytes,1024**3)||!safe(limits.maxNodeBufferBytes,0x7fffffff)||!safe(limits.maxTriangles,0x7fffffff)||
    !safe(limits.maxInstances,0x7fffffff)||!safe(workLimit,2_000_000_000)||!safe(leaf,256)||leaf<1||
    !safe(source.excludedBlendDraws,0x7fffffff)||source.maskDraws!==0)throw Error('invalid limits or unsupported MASK');
 if(!source.geometries.length||source.geometries.length>65536||!source.instances.length||
    source.instances.length>65536||source.instances.length>limits.maxInstances)throw Error('scene count cap exceeded');
 const maxNodes=(n:number)=>n<=leaf?1:2*Math.floor(n/Math.floor((leaf+1)/2))-1;
 let triangles=0,vertices=0,nodes=maxNodes(source.instances.length);
 for(const g of source.geometries){
  if(!(g.positions instanceof Float32Array)||!(g.indices instanceof Uint32Array)||g.positions.length%3||!g.indices.length||g.indices.length%3)throw Error('invalid geometry arrays');
  const t=g.indices.length/3,v=g.positions.length/3;triangles+=t;vertices+=v;nodes+=maxNodes(t);
  if(triangles>limits.maxTriangles||triangles>8_000_000||vertices>12_000_000)throw Error('geometry cap exceeded');
 }
 const snapshotInputBytes=vertices*12+triangles*12+source.instances.length*128;
 const nodeBufferBytes=nodes*32,workerLogicalBytesUpperBound=nodeBufferBytes+vertices*16+triangles*40+source.instances.length*204+snapshotInputBytes;
 const minimumWork=vertices*3+triangles*3+vertices+triangles+nodes+source.instances.length;
 if(!safe(nodes,0x7fffffff)||!safe(nodeBufferBytes,0x7fffffff)||nodeBufferBytes>limits.maxNodeBufferBytes)throw Error('node buffer cap exceeded');
 if(!safe(workerLogicalBytesUpperBound,1024**3)||workerLogicalBytesUpperBound>limits.maxBytes)throw Error('worker logical budget exceeded');
 if(!Number.isSafeInteger(minimumWork)||minimumWork>workLimit)throw Error('work budget exceeded');
 return {snapshotInputBytes,workerLogicalBytesUpperBound,nodeBufferBytes,triangleCount:triangles,vertexCount:vertices,instanceCount:source.instances.length};
}
function checkSourceBuffer(a:Float32Array|Uint32Array){
 const b=a.buffer;if(!(b instanceof ArrayBuffer)||(b as ArrayBuffer&{resizable?:boolean}).resizable===true)throw Error('source buffer must be fixed and unshared');
 try{new Uint8Array(b,0,0);}catch{throw Error('source buffer detached');}
}
/**
 * Copies in bounded chunks; caller's reserve must cover active/retired + plan,
 * packer and GPU resources. Inputs are not transferred or modified.
 * Yield/cancel is checked between chunks; ownership of returned arrays is private.
 */
export async function snapshotWorldGiScene(source:WorldGiSceneSnapshotSource,limits:WorldGiBvhLimits,options:{
 readonly isCurrent:()=>boolean;readonly signal?:AbortSignal;
 readonly reserve:(plan:WorldGiSnapshotPlan)=>WorldGiSnapshotReservation;
 readonly yieldTurn?:()=>Promise<void>;readonly chunkElements?:number;
}):Promise<{input:WorldGiBvhInput;plan:WorldGiSnapshotPlan;reservation:WorldGiSnapshotReservation}>{
 if(!options||typeof options.isCurrent!=='function'||typeof options.reserve!=='function')throw Error('snapshot requires current check and reservation');
 const plan=planWorldGiSceneSnapshot(source,limits),chunk=options.chunkElements??65536;
 if(!safe(chunk,262144)||chunk<1)throw Error('invalid chunkElements');
 const current=()=>{if(options.signal?.aborted||!options.isCurrent())throw new WorldGiWorkerCancelled();};
 current();
 // Capture shallow records synchronously; active scene must guarantee immutable payloads.
 const geometries=source.geometries.map(g=>({...g})),instances=source.instances.map(i=>({...i}));
 const excludedBlendDraws=source.excludedBlendDraws,maskDraws=source.maskDraws;
 for(const g of geometries){checkSourceBuffer(g.positions);checkSourceBuffer(g.indices);}
 for(const i of instances){if(!(i.model instanceof Float32Array)||!(i.inverseModel instanceof Float32Array)||i.model.length!==16||i.inverseModel.length!==16)throw Error('invalid matrix');checkSourceBuffer(i.model);checkSourceBuffer(i.inverseModel);}
 const reservation=options.reserve(plan);
 if(!reservation||typeof reservation.release!=='function')throw Error('invalid snapshot reservation');
 const yieldTurn=options.yieldTurn??(()=>new Promise<void>(resolve=>setTimeout(resolve,0)));
 try{
  const out:WorldGiGeometry[]=[];
  const copy=async<T extends Float32Array|Uint32Array>(a:T):Promise<T>=>{
   const b=(a instanceof Float32Array?new Float32Array(a.length):new Uint32Array(a.length)) as T;
   for(let offset=0;offset<a.length;offset+=chunk){current();checkSourceBuffer(a);b.set(a.subarray(offset,Math.min(offset+chunk,a.length)),offset);await yieldTurn();}
   current();return b;
  };
  for(const g of geometries){current();out.push({...g,positions:await copy(g.positions),indices:await copy(g.indices)});}
  const copies:WorldGiInstance[]=instances.map(i=>{checkSourceBuffer(i.model);checkSourceBuffer(i.inverseModel);return {...i,model:i.model.slice(),inverseModel:i.inverseModel.slice()};});current();
  const input:WorldGiBvhInput={geometries:out,instances:copies,excludedBlendDraws,maskDraws};
  const verified:WorldGiWorkerEstimate=estimateWorldGiBvhWorker(input,limits);
  if(verified.snapshotInputBytes!==plan.snapshotInputBytes||verified.workerLogicalBytesUpperBound!==plan.workerLogicalBytesUpperBound||
     verified.nodeBufferBytes!==plan.nodeBufferBytes)throw Error('snapshot preflight mismatch');
  current();return {input,plan,reservation};
 }catch(error){reservation.release();throw error;}
}
