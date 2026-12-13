import type { WorldGiBvhInput, WorldGiBvhLimits, WorldGiBvhSnapshot } from './world-gi-bvh-builder.ts';

/** Caller transfers an exclusive, private snapshot; never pass live scene buffers. */
export interface WorldGiBvhWorkerLike {
 onmessage:((event:{data:unknown})=>void)|null; onerror:((event:{message?:string})=>void)|null;
 onmessageerror:(()=>void)|null; postMessage(message:unknown,transfer:Transferable[]):void; terminate():void;
}
export class WorldGiWorkerCancelled extends Error {
 constructor(){super('world GI BVH build cancelled or stale');this.name='AbortError';}
}
export interface WorldGiWorkerEstimate {
 readonly snapshotInputBytes:number; readonly nodeBufferBytes:number; readonly workerLogicalBytesUpperBound:number;
 readonly triangleCount:number; readonly vertexCount:number; readonly instanceCount:number;
}
/** Metadata-only preflight; caller separately reserves live scene, JS heap, packer, GPU and retired resources. */
export function estimateWorldGiBvhWorker(input:WorldGiBvhInput,limits:WorldGiBvhLimits):WorldGiWorkerEstimate {
 return privatePreflight(input,limits).estimate;
}
function privatePreflight(input:WorldGiBvhInput,limits:WorldGiBvhLimits):{transfers:ArrayBuffer[];estimate:WorldGiWorkerEstimate}{
 if(!input||!Array.isArray(input.geometries)||!Array.isArray(input.instances)||!limits)throw Error('invalid snapshot');
 const safe=(n:number,max:number)=>Number.isSafeInteger(n)&&n>=0&&n<=max;
 if(!safe(limits.maxBytes,1024*1024*1024)||!safe(limits.maxTriangles,0x7fffffff)||
    !safe(limits.maxInstances,0x7fffffff)||!safe(limits.maxNodeBufferBytes,0x7fffffff)||
    !safe(input.excludedBlendDraws,0x7fffffff)||input.maskDraws!==0)throw Error('invalid limits or unsupported MASK');
 if(!input.geometries.length||!input.instances.length||input.geometries.length>65_536||
    input.instances.length>65_536||input.instances.length>limits.maxInstances)throw Error('worker scene count cap exceeded');
 const leaf=limits.leafSize??8,workLimit=limits.maxWorkUnits??1_000_000_000;
 if(!safe(leaf,256)||leaf<1||!safe(workLimit,2_000_000_000))throw Error('invalid work or leaf limit');
 const maxNodesFor=(n:number)=>n<=leaf?1:2*Math.floor(n/Math.floor((leaf+1)/2))-1;
 let triangles=0,vertices=0,inputBytes=0,nodes=maxNodesFor(input.instances.length),scanWork=0;
 const result:ArrayBuffer[]=[],seen=new Set<ArrayBuffer>();
 const add=(a:Float32Array|Uint32Array)=>{
  if(!(a instanceof Float32Array)&&!(a instanceof Uint32Array))throw Error('invalid owned snapshot buffer');
  const b=a.buffer;if(!(b instanceof ArrayBuffer)||(b as ArrayBuffer & {resizable?:boolean}).resizable===true||
   a.byteOffset!==0||a.byteLength!==b.byteLength||seen.has(b))throw Error('snapshot buffers must be fixed, unshared, full-span and exclusive');
  try{new Uint8Array(b,0,0);}catch{throw Error('snapshot buffer detached');}
  inputBytes+=b.byteLength;if(!Number.isSafeInteger(inputBytes)||inputBytes>limits.maxBytes)throw Error('snapshot input budget exceeded');
  seen.add(b);result.push(b);
 };
 for(const g of input.geometries){
  if(!(g.positions instanceof Float32Array)||!(g.indices instanceof Uint32Array)||g.positions.length%3||!g.indices.length||g.indices.length%3)throw Error('invalid geometry');
  vertices+=g.positions.length/3;triangles+=g.indices.length/3;
  nodes+=maxNodesFor(g.indices.length/3);scanWork+=g.positions.length+g.indices.length;
  if(vertices>12_000_000||triangles>8_000_000||triangles>limits.maxTriangles)throw Error('worker geometry cap exceeded');
  add(g.positions);add(g.indices);
 }
 for(const i of input.instances){add(i.model);add(i.inverseModel);}
 const nodeBufferBytes=nodes*32;
 const workerLogicalBytesUpperBound=nodeBufferBytes+vertices*16+triangles*(12+28)+input.instances.length*(4+128+48+24)+inputBytes;
 const minimumWork=scanWork+vertices+triangles+nodes+input.instances.length;
 if(!Number.isSafeInteger(nodes)||nodes>=0x80000000||!Number.isSafeInteger(nodeBufferBytes)||
    nodeBufferBytes>limits.maxNodeBufferBytes)throw Error('node buffer limit exceeded');
 if(!Number.isSafeInteger(workerLogicalBytesUpperBound)||workerLogicalBytesUpperBound>limits.maxBytes||
    workerLogicalBytesUpperBound>1024*1024*1024)throw Error('worker logical budget exceeded');
 if(!Number.isSafeInteger(minimumWork)||minimumWork>workLimit)throw Error('work budget exceeded');
 return {transfers:result,estimate:{snapshotInputBytes:inputBytes,nodeBufferBytes,workerLogicalBytesUpperBound,
  triangleCount:triangles,vertexCount:vertices,instanceCount:input.instances.length}};
}

/**
 * One independent worker per build. Ownership of all supplied array buffers
 * transfers to the worker on acceptance, even if build is cancelled/fails.
 * isCurrent must include scene generation/revision and is rechecked on result.
 * Caller reserves memory for live scene + snapshot + result + retired data.
 */
export function buildWorldGiBvhAsync(input:WorldGiBvhInput,limits:WorldGiBvhLimits,options:{
 readonly isCurrent:()=>boolean; readonly signal?:AbortSignal; readonly workerFactory?:()=>WorldGiBvhWorkerLike;
}):Promise<WorldGiBvhSnapshot>{
 if(!options||typeof options.isCurrent!=='function')return Promise.reject(Error('isCurrent is required'));
 if(options.signal?.aborted||!options.isCurrent())return Promise.reject(new WorldGiWorkerCancelled());
 let transfers:ArrayBuffer[];
 try{transfers=privatePreflight(input,limits).transfers;}catch(error){return Promise.reject(error);}
 const factory=options.workerFactory??(()=>new Worker(new URL('./world-gi-bvh-worker-entry.ts',import.meta.url),{type:'module'}) as unknown as WorldGiBvhWorkerLike);
 return new Promise((resolve,reject)=>{
  let worker:WorldGiBvhWorkerLike;
  try{worker=factory();}catch(error){reject(error);return;}
  let settled=false;
  const finish=(error:unknown,result?:WorldGiBvhSnapshot)=>{
   if(settled)return;settled=true;options.signal?.removeEventListener('abort',abort);
   worker.onmessage=null;worker.onerror=null;worker.onmessageerror=null;worker.terminate();
   if(error)reject(error);else resolve(result!);
  };
  const abort=()=>finish(new WorldGiWorkerCancelled());
  worker.onerror=e=>finish(Error(e.message||'world GI BVH worker error'));
  worker.onmessageerror=()=>finish(Error('world GI BVH worker message error'));
  worker.onmessage=e=>{
   const value=e.data as {type?:unknown;result?:WorldGiBvhSnapshot;message?:unknown}|null;
   try{
    if(!options.isCurrent()){abort();return;}
    if(value?.type==='error'){finish(Error(typeof value.message==='string'?value.message:'world GI BVH build failed'));return;}
    const r=value?.result;
    if(value?.type!=='result'||!r||!(r.nodes instanceof ArrayBuffer)||!(r.triangleOrder instanceof Uint32Array)||
       !(r.instanceOrder instanceof Uint32Array)||!Array.isArray(r.geometries)||!Array.isArray(r.instances))throw Error('invalid world GI BVH worker response');
    finish(null,r);
   }catch(error){finish(error);}
  };
  options.signal?.addEventListener('abort',abort,{once:true});
  try{
   if(options.signal?.aborted||!options.isCurrent()){abort();return;}
   worker.postMessage({type:'build',input,limits},transfers);
  }catch(error){finish(error);}
 });
}
