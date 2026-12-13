import type {StaticPrimitive} from '../../../gltf/gltf-static-mesh.ts';
import type {WorldGiSceneSnapshotSource} from './world-gi-bvh-scene-snapshot.ts';
import type {WorldGiBvhWorkerLike} from './world-gi-bvh-worker.ts';

/** Original arrays are scene-owned and must remain immutable while lease lives.
 * maxBytes is a logical aggregate budget including caller's active/candidate/
 * retired resources, plus this snapshot, upload staging, GPU, and metadata.
 * The contiguous ABI requires each separate binding to fit device limits. */
export interface WorldGiOriginalUvPlan {
 readonly vertices:number;readonly triangles:number;readonly geometries:number;
 readonly uvBytes:number;readonly indexBytes:number;readonly geometryBytes:number;
 readonly payloadBytes:number;readonly aggregateBytes:number;
}
type Entry={readonly geometryId:number;readonly primitive:StaticPrimitive};
const safe=(n:number,max:number)=>Number.isSafeInteger(n)&&n>=0&&n<=max;
const fixed=(a:ArrayBufferView)=>{const b=a.buffer;if(!(b instanceof ArrayBuffer)||(b as ArrayBuffer&{resizable?:boolean}).resizable===true)return false;
 try{new Uint8Array(b,0,0);return true;}catch{return false;}};
export function planWorldGiOriginalUvAsync(source:WorldGiSceneSnapshotSource,entries:readonly Entry[],options:{
 readonly maxBytes:number;readonly maxBufferBytes:number;readonly sceneReservedBytes:number;
}):WorldGiOriginalUvPlan {
 if(!source||!options||!Array.isArray(source.geometries)||!Array.isArray(entries)||source.maskDraws!==0||
    !source.geometries.length||source.geometries.length>4096||entries.length!==source.geometries.length||
    !safe(options.maxBytes,10*1024**3)||!safe(options.maxBufferBytes,128*1024*1024)||!options.maxBufferBytes||
    !safe(options.sceneReservedBytes,10*1024**3))throw Error('invalid original UV preflight');
 const byId=new Map<number,StaticPrimitive>();
 for(const entry of entries){if(!entry||!safe(entry.geometryId,0x7fffffff)||!entry.primitive||byId.has(entry.geometryId))throw Error('invalid original geometry identity');byId.set(entry.geometryId,entry.primitive);}
 const seen=new Set<number>();let vertices=0,triangles=0;
 for(const g of source.geometries){
  const p=byId.get(g.geometryId);
  if(!g||!safe(g.geometryId,0x7fffffff)||seen.has(g.geometryId)||!p||!safe(g.materialId,4095)||
     !(g.positions instanceof Float32Array)||!g.positions.length||g.positions.length%3||
     !(g.indices instanceof Uint32Array)||!g.indices.length||g.indices.length%3||
     p.positions!==g.positions||p.indices!==g.indices||p.materialIndex!==g.materialId||p.primitiveIndex!==g.primitiveId||p.mode!==4||
     !fixed(p.positions)||!fixed(p.indices))throw Error('original geometry identity mismatch');
  const uv=p.attributes.TEXCOORD_0,n=g.positions.length/3;
  if(!uv||!fixed(uv.values)||uv.count!==n||uv.componentsPerElement!==2||uv.values.length!==n*2||
     !((uv.componentType===5126&&!uv.normalized)||((uv.componentType===5121||uv.componentType===5123)&&uv.normalized)))
   throw Error('missing or unsupported TEXCOORD_0');
  seen.add(g.geometryId);vertices+=n;triangles+=g.indices.length/3;
  if(!safe(vertices,12_000_000)||!safe(triangles,8_000_000))throw Error('original UV geometry cap exceeded');
 }
 const uvBytes=vertices*8,indexBytes=triangles*12,geometryBytes=source.geometries.length*32;
 const payloadBytes=uvBytes+indexBytes+geometryBytes,aggregateBytes=options.sceneReservedBytes+3*payloadBytes+source.geometries.length*256;
 if(!safe(payloadBytes,0x7fffffff)||!safe(aggregateBytes,10*1024**3)||aggregateBytes>options.maxBytes||
    Math.max(uvBytes,indexBytes,geometryBytes)>options.maxBufferBytes)throw Error('original UV budget or contiguous binding cap exceeded');
 return Object.freeze({vertices,triangles,geometries:source.geometries.length,uvBytes,indexBytes,geometryBytes,payloadBytes,aggregateBytes});
}

/** Async private copy then worker validation. Never transfers active buffers.
 * reserve() must hold one aggregate reservation through consumer GPU retirement.
 * The returned lease must be released only after consumer fence or device loss. */
export async function snapshotWorldGiOriginalUvAsync(source:WorldGiSceneSnapshotSource,entries:readonly Entry[],options:{
 readonly sceneGeneration:number;readonly maxBytes:number;readonly maxBufferBytes:number;readonly sceneReservedBytes:number;
 readonly isCurrent:()=>boolean;readonly signal?:AbortSignal;readonly yieldTurn?:()=>Promise<void>;
 readonly reserve:(bytes:number)=>{release():void};readonly retainSource:()=>{release():void};
 readonly workerFactory?:()=>WorldGiBvhWorkerLike;
}):Promise<{readonly state:'ready';readonly sourceIdentity:WorldGiSceneSnapshotSource;readonly sceneGeneration:number;
 readonly uv:Float32Array;readonly indices:Uint32Array;readonly geometry:Uint32Array;readonly plan:WorldGiOriginalUvPlan;release():void}>{
 if(!options||!safe(options.sceneGeneration,Number.MAX_SAFE_INTEGER)||typeof options.isCurrent!=='function'||
    typeof options.reserve!=='function'||typeof options.retainSource!=='function')throw Error('invalid original UV snapshot options');
 const current=()=>{if(options.signal?.aborted||!options.isCurrent())throw new DOMException('Scene changed','AbortError');};
 current();const plan=planWorldGiOriginalUvAsync(source,entries,options);current();
 const reservation=options.reserve(plan.aggregateBytes);if(!reservation||typeof reservation.release!=='function')throw Error('invalid original UV reservation');
 let lease:{release():void}|undefined,released=false;
 const release=()=>{if(released)return;released=true;try{lease?.release();}finally{reservation.release();}};
 try{
  lease=options.retainSource();if(!lease||typeof lease.release!=='function')throw Error('invalid original UV source lease');current();
  const byId=new Map(entries.map(e=>[e.geometryId,e.primitive]));
  const uv=new Float32Array(plan.vertices*2),indices=new Uint32Array(plan.triangles*3),geometry=new Uint32Array(plan.geometries*8);
  const yieldTurn=options.yieldTurn??(()=>new Promise<void>(resolve=>setTimeout(resolve,0)));
  const wait=<T>(promise:Promise<T>)=>{const signal=options.signal;if(!signal)return promise;
   return new Promise<T>((resolve,reject)=>{const abort=()=>{signal.removeEventListener('abort',abort);reject(new DOMException('Scene changed','AbortError'));};
    if(signal.aborted){void promise.catch(()=>undefined);abort();return;}signal.addEventListener('abort',abort,{once:true});
    void promise.then(v=>{signal.removeEventListener('abort',abort);resolve(v);},e=>{signal.removeEventListener('abort',abort);reject(e);});});};
  let vertexBase=0,indexBase=0;
  for(let i=0;i<source.geometries.length;i++){
   current();const g=source.geometries[i]!,p=byId.get(g.geometryId)!;
   if(!p||p.positions!==g.positions||p.indices!==g.indices)throw Error('original geometry changed');
   const positions=g.positions,sourceIndices=g.indices,attribute=p.attributes.TEXCOORD_0!,values=attribute.values,count=positions.length/3,indexLength=sourceIndices.length;
   const checkBuffers=()=>{current();if(g.positions!==positions||g.indices!==sourceIndices||p.positions!==positions||p.indices!==sourceIndices||
    p.attributes.TEXCOORD_0!==attribute||attribute.values!==values||positions.length!==count*3||sourceIndices.length!==indexLength||values.length!==count*2||
    !fixed(positions)||!fixed(sourceIndices)||!fixed(values))throw Error('original geometry buffers changed');};
   checkBuffers();geometry.set([g.geometryId,indexBase,vertexBase,indexLength/3,count,g.materialId,0,0],i*8);
   for(let at=0;at<count*2;at+=65536){checkBuffers();const end=Math.min(count*2,at+65536);uv.set(values.subarray(at,end),vertexBase*2+at);if(end<count*2)await wait(yieldTurn());}
   for(let at=0;at<indexLength;at+=65536){checkBuffers();const end=Math.min(indexLength,at+65536);indices.set(sourceIndices.subarray(at,end),indexBase+at);if(end<indexLength)await wait(yieldTurn());}
   checkBuffers();vertexBase+=count;indexBase+=indexLength;
   if(i+1<source.geometries.length)await wait(yieldTurn());
  }
  current();
  const factory=options.workerFactory??(()=>new Worker(new URL('./world-gi-original-uv-worker-entry.ts',import.meta.url),{type:'module'}) as unknown as WorldGiBvhWorkerLike);
  const validated=await new Promise<{uv:Float32Array;indices:Uint32Array;geometry:Uint32Array}>((resolve,reject)=>{
   const worker=factory();let done=false;
   const finish=(error:unknown,value?:{uv:Float32Array;indices:Uint32Array;geometry:Uint32Array})=>{
    if(done)return;done=true;options.signal?.removeEventListener('abort',abort);
    worker.onmessage=null;worker.onerror=null;worker.onmessageerror=null;worker.terminate();if(error)reject(error);else resolve(value!);};
   const abort=()=>finish(new DOMException('Scene changed','AbortError'));
   worker.onerror=e=>finish(Error(e.message||'original UV worker error'));worker.onmessageerror=()=>finish(Error('original UV worker message error'));
   worker.onmessage=e=>{try{current();const v=e.data as {type?:unknown;message?:unknown;uv?:unknown;indices?:unknown;geometry?:unknown};
    if(v?.type==='error')throw Error(typeof v.message==='string'?v.message:'original UV worker failed');
    if(v?.type!=='ready'||!(v.uv instanceof Float32Array)||v.uv.byteLength!==plan.uvBytes||
       !(v.indices instanceof Uint32Array)||v.indices.byteLength!==plan.indexBytes||!(v.geometry instanceof Uint32Array)||v.geometry.byteLength!==plan.geometryBytes)
     throw Error('invalid original UV worker response');
    finish(null,{uv:v.uv,indices:v.indices,geometry:v.geometry});
   }catch(error){finish(error);}};
   options.signal?.addEventListener('abort',abort,{once:true});
   try{current();worker.postMessage({uv,indices,geometry},[uv.buffer,indices.buffer,geometry.buffer]);}catch(error){finish(error);}
  });
  current();return Object.freeze({state:'ready' as const,sourceIdentity:source,sceneGeneration:options.sceneGeneration,...validated,plan,release});
 }catch(error){release();throw error;}
}
