import { buildWorldGiBvhAsync, estimateWorldGiBvhWorker, type WorldGiBvhWorkerLike } from './world-gi-bvh-worker.ts';
import { packWorldGiBvh } from './world-gi-bvh-pack.ts';
import type { WorldGiBvhInput, WorldGiBvhLimits, WorldGiBvhSnapshot } from './world-gi-bvh-builder.ts';

export interface WorldGiSourceLease { release():void }
export interface WorldGiGpuBvh {
 readonly nodes:GPUBuffer;readonly triangleOrder:GPUBuffer;readonly instanceOrder:GPUBuffer;
 readonly geometries:GPUBuffer;readonly positions:GPUBuffer;readonly indices:GPUBuffer;readonly instances:GPUBuffer;
 readonly tlasRoot:number;readonly bytes:number;readonly sceneGeneration:number;
}
type Entry={snapshot:WorldGiGpuBvh;lease:WorldGiSourceLease};

/**
 * Internal single-flight owner. Input arrays are caller-owned private copies and
 * transfer to the worker. Caller reserves live scene bytes and returns a source
 * lease before transfer. No screen/world GI rendering is enabled by this owner.
 * Logical budget covers scene reservation, live/retired GPU copies, worker
 * upper bound and simultaneous packed CPU/GPU copies; not driver or JS overhead.
 */
export function createWorldGiBvhGpuOwner(device:GPUDevice,config:{
 readonly maxBytes:number;readonly sceneReservedBytes:number;readonly maxPackedBytes:number;
 readonly retainSource:()=>WorldGiSourceLease;
 readonly workerFactory?:()=>WorldGiBvhWorkerLike;
}){
 const safe=(n:number)=>Number.isSafeInteger(n)&&n>=0;
 if(!device||!config||!safe(config.maxBytes)||!config.maxBytes||!safe(config.sceneReservedBytes)||
    !safe(config.maxPackedBytes)||!config.maxPackedBytes||config.maxPackedBytes>128*1024*1024||
    config.sceneReservedBytes>config.maxBytes||typeof config.retainSource!=='function')throw new RangeError('Invalid world GI owner budget');
 if(!safe(device.limits.maxStorageBuffersPerShaderStage)||device.limits.maxStorageBuffersPerShaderStage<8||
    !safe(device.limits.maxBufferSize)||!device.limits.maxBufferSize||!safe(device.limits.maxStorageBufferBindingSize)||!device.limits.maxStorageBufferBindingSize)
  throw new Error('World GI needs eight storage buffers and valid device binding limits');
 let active:Entry|undefined,allocated=0,closing=false,lost=false,pending:Promise<WorldGiGpuBvh>|undefined,disposal:Promise<void>|undefined;
 let controller:AbortController|undefined;
 const retired=new Set<Promise<void>>();
 const lostSignal=device.lost.then(()=>{lost=true;controller?.abort();},()=>{lost=true;controller?.abort();});
 const valid=(isCurrent:()=>boolean)=>{if(closing)throw Error('World GI owner disposed');if(lost)throw Error('World GI device lost');if(!isCurrent())throw Error('World GI candidate stale');};
 const free=(entry:Entry)=>{
  for(const b of [entry.snapshot.nodes,entry.snapshot.triangleOrder,entry.snapshot.instanceOrder,entry.snapshot.geometries,entry.snapshot.positions,entry.snapshot.indices,entry.snapshot.instances])try{b.destroy();}catch{/* continue */}
  allocated-=entry.snapshot.bytes;entry.lease.release();
 };
 const retire=(entry:Entry)=>{
  let fence:Promise<unknown>;try{fence=device.queue.onSubmittedWorkDone();}catch{fence=lostSignal;}
  const task=Promise.race([fence.then(()=>undefined,()=>lostSignal),lostSignal]).then(()=>free(entry));
  retired.add(task);void task.then(()=>retired.delete(task),()=>retired.delete(task));
 };
 const prepare=(input:WorldGiBvhInput,limits:WorldGiBvhLimits,options:{sceneGeneration:number;isCurrent:()=>boolean;signal?:AbortSignal;onValidatedSnapshot?:(snapshot:WorldGiBvhSnapshot)=>void}):Promise<WorldGiGpuBvh>=>{
  if(pending)return Promise.reject(Error('World GI preparation already pending'));
  if(!options||!safe(options.sceneGeneration)||typeof options.isCurrent!=='function'||!limits||
     !safe(limits.maxBytes)||limits.maxBytes<1||limits.maxBytes>1024*1024*1024)return Promise.reject(new RangeError('Invalid world GI preparation'));
  let workerBudget:number;
  let expectedGeometries:Array<{id:number;primitive:number;material:number;vertices:number;triangles:number;doubleSided:boolean}>;
  let expectedInstances:Array<{id:number;geometry:number}>;
  try{
   valid(options.isCurrent);if(options.signal?.aborted)throw Error('World GI preparation aborted');
   const estimate=estimateWorldGiBvhWorker(input,limits);
   // The current validator/packer is synchronous. Reject large scenes until
   // segmented worker-side packing exists rather than freezing the UI.
   if(estimate.triangleCount>32768||estimate.vertexCount>65536||estimate.instanceCount>2048||input.geometries.length>4096)
    throw new RangeError('World GI synchronous pack cap exceeded; scene unavailable');
   workerBudget=estimate.workerLogicalBytesUpperBound;
   expectedGeometries=input.geometries.map(g=>({id:g.geometryId,primitive:g.primitiveId,material:g.materialId,
    vertices:g.positions.length/3,triangles:g.indices.length/3,doubleSided:g.doubleSided}));
   expectedInstances=input.instances.map(i=>({id:i.instanceId,geometry:i.geometryId}));
   const reservation=config.sceneReservedBytes+allocated+workerBudget+2*config.maxPackedBytes;
   if(!safe(reservation)||reservation>config.maxBytes)throw new RangeError('World GI candidate overlap exceeds logical budget');
  }catch(error){return Promise.reject(error);}
  let lease:WorldGiSourceLease;
  try{lease=config.retainSource();if(!lease||typeof lease.release!=='function')throw Error('Invalid world GI source lease');}
  catch(error){return Promise.reject(error);}
  controller=new AbortController();const abort=()=>controller?.abort();options.signal?.addEventListener('abort',abort,{once:true});
  const task=(async()=>{
   const created:GPUBuffer[]=[];let committed=false;
   try{
    const snapshot=await buildWorldGiBvhAsync(input,limits,{isCurrent:()=>!closing&&!lost&&options.isCurrent(),signal:controller!.signal,
     ...(config.workerFactory?{workerFactory:config.workerFactory}:{})});
    valid(options.isCurrent);if(options.signal?.aborted)throw Error('World GI preparation aborted');
    if(!Number.isSafeInteger(snapshot.logicalBytesUpperBound)||snapshot.logicalBytesUpperBound>workerBudget)throw Error('World GI worker exceeded reservation');
    if(snapshot.geometries.length!==expectedGeometries.length||snapshot.instances.length!==expectedInstances.length||
       snapshot.geometries.some((g,i)=>{const e=expectedGeometries[i]!;return g.geometryId!==e.id||g.primitiveId!==e.primitive||
        g.materialId!==e.material||g.doubleSided!==e.doubleSided||g.positions.length!==e.vertices*4||g.triangleCount!==e.triangles;})||
       snapshot.instances.some((instance,i)=>instance.instanceId!==expectedInstances[i]!.id||instance.geometryId!==expectedInstances[i]!.geometry))
     throw Error('World GI worker result identity mismatch');
    options.onValidatedSnapshot?.(snapshot);
    valid(options.isCurrent);
    const packed=packWorldGiBvh(snapshot,{maxBytes:config.maxPackedBytes,maxBufferBytes:Math.min(device.limits.maxBufferSize,device.limits.maxStorageBufferBindingSize)});
    valid(options.isCurrent);
    const payloads=[packed.nodes,packed.triangleOrder,packed.instanceOrder,packed.geometries,packed.positions,packed.indices,packed.instances];
    let scopeCount=0,failure:unknown;
    try{
     device.pushErrorScope('validation');scopeCount++;device.pushErrorScope('out-of-memory');scopeCount++;
     for(const payload of payloads){const buffer=device.createBuffer({label:'Terra world GI BVH storage',size:payload.byteLength,usage:GPUBufferUsage.STORAGE,mappedAtCreation:true});
      created.push(buffer);new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(payload));buffer.unmap();}
    }catch(error){failure=error;}
    const checks:Promise<GPUError|null>[]=[];
    while(scopeCount){scopeCount--;try{checks.push(device.popErrorScope());}catch(error){failure??=error;}}
    const results=await Promise.race([Promise.allSettled(checks),lostSignal.then(()=>undefined)]);
    if(results)for(const result of results){if(result.status==='rejected')failure??=result.reason;else if(result.value)failure??=result.value;}
    if(failure)throw Error('World GI GPU allocation failed',{cause:failure});
    valid(options.isCurrent);if(options.signal?.aborted)throw Error('World GI preparation aborted');
    if(created.length!==7)throw Error('World GI GPU allocation incomplete');
    const gpu=Object.freeze({nodes:created[0]!,triangleOrder:created[1]!,instanceOrder:created[2]!,geometries:created[3]!,
     positions:created[4]!,indices:created[5]!,instances:created[6]!,tlasRoot:packed.tlasRoot,bytes:packed.bytes,sceneGeneration:options.sceneGeneration});
    allocated+=gpu.bytes;const previous=active;active={snapshot:gpu,lease};committed=true;if(previous)retire(previous);return gpu;
   }finally{if(!committed){for(const b of created)try{b.destroy();}catch{/* continue */}lease.release();}}
  })();
  pending=task;
  void task.then(()=>{pending=undefined;controller=undefined;options.signal?.removeEventListener('abort',abort);},
   ()=>{pending=undefined;controller=undefined;options.signal?.removeEventListener('abort',abort);});
  return task;
 };
 return {get current(){return active?.snapshot;},get allocatedBytes(){return allocated;},prepare,
  dispose(){if(disposal)return disposal;closing=true;controller?.abort();disposal=(async()=>{
   try{await pending;}catch{/* failed candidate cleaned up */}
   const old=active;active=undefined;if(old)retire(old);await Promise.allSettled([...retired]);
  })();return disposal;}};
}
