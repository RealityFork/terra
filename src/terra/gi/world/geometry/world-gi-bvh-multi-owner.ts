import {planWorldGiTriangleRanges,preparePackedWorldGiTriangleRange,type WorldGiRangePlan} from './world-gi-bvh-ranges.ts';
import type {WorldGiBvhLimits} from './world-gi-bvh-builder.ts';
import type {WorldGiSceneSnapshotSource} from './world-gi-bvh-scene-snapshot.ts';
import {validateWorldGiMultiRangeManifest,type WorldGiGpuRange} from './world-gi-bvh-multi-traversal.ts';
import type {WorldGiBvhWorkerLike} from './world-gi-bvh-worker.ts';
import {packWorldGiMaskVertices} from '../world-gi-mask-vertices.ts';
import {packWorldGiMaskTextureParams} from '../world-gi-mask-textured-material.ts';
import type {WorldGiTriangleRange} from './world-gi-bvh-ranges.ts';

export interface WorldGiMaskRangeSource {
 readonly mode:'OPAQUE'|'MASK';readonly uv0?:Float64Array;readonly color0?:{readonly values:Float64Array;readonly components:3|4};
 readonly factorAlpha:number;readonly cutoff:number;readonly uncertaintyBand:number;
 readonly textureView:GPUTextureView;readonly sampler:GPUSampler;
}
export type WorldGiMaskGpuRange=WorldGiGpuRange & {readonly mask:Readonly<{uniform:GPUBuffer;textureView:GPUTextureView;sampler:GPUSampler}>};

export interface WorldGiMultiSourceLease {release():void}
export interface WorldGiMultiGpuSnapshot {
 readonly generation:number;readonly plan:WorldGiRangePlan;readonly entries:readonly WorldGiGpuRange[];
 readonly gpuBytes:number;readonly excludedBlendDraws:number;
 readonly layout:'opaque'|'mask-mip0';readonly maskEntries?:readonly WorldGiMaskGpuRange[];
}
/**
 * Internal all-or-nothing geometry owner. It does not publish GI or shade.
 * retainSource must pin an immutable source generation until lease release;
 * sceneReservedBytes must conservatively cover source and external live/retired
 * resources. Logical bytes do not bound JS heap, driver memory, or GC timing.
 */
export function createWorldGiMultiRangeOwner(device:GPUDevice,config:{
 readonly maxBytes:number;readonly sceneReservedBytes:number;readonly maxPackedBytes:number;
 readonly maxRanges:number;readonly maxGpuBuffers:number;readonly retainSource:()=>WorldGiMultiSourceLease;
 readonly workerFactory?:()=>WorldGiBvhWorkerLike;
 /** Caller certifies exact primitive/material/texture identity, UV0 with no transform,
  * immutable source lease and scene-owned borrowed resources through retirement.
  * Unsupported or absent data must throw. The shader uses mip 0 approximately. */
 readonly resolveMaskRange?:(range:WorldGiTriangleRange,generation:number)=>WorldGiMaskRangeSource;
}){
 const safe=(v:number)=>Number.isSafeInteger(v)&&v>=0;
 if(!device||!config||!safe(config.maxBytes)||!config.maxBytes||config.maxBytes>10*1024**3||!safe(config.sceneReservedBytes)||config.sceneReservedBytes>config.maxBytes||
    !safe(config.maxPackedBytes)||!config.maxPackedBytes||config.maxPackedBytes>128*1024*1024||
    !safe(config.maxRanges)||!config.maxRanges||config.maxRanges>4096||!safe(config.maxGpuBuffers)||!config.maxGpuBuffers||config.maxGpuBuffers>32768||
    typeof config.retainSource!=='function')throw Error('invalid multi-range owner limits');
 if(device.limits.maxStorageBuffersPerShaderStage<8||!device.limits.maxBufferSize||!device.limits.maxStorageBufferBindingSize)
  throw Error('multi-range device limits unsupported');
 const maxBufferBytes=Math.min(device.limits.maxBufferSize,device.limits.maxStorageBufferBindingSize,0x7fffffff);
 type Entry={snapshot:WorldGiMultiGpuSnapshot;lease:WorldGiMultiSourceLease};
 let active:Entry|undefined,allocated=0,allocatedBuffers=0,closing=false,lost=false,pending:Promise<WorldGiMultiGpuSnapshot>|undefined,controller:AbortController|undefined,disposal:Promise<void>|undefined;
 const lostWaiters=new Set<()=>void>(),retired=new Set<Promise<void>>();
 void device.lost.then(()=>{lost=true;invalidate();for(const wake of lostWaiters)wake();lostWaiters.clear();},()=>{
  lost=true;invalidate();for(const wake of lostWaiters)wake();lostWaiters.clear();});
 const raceLoss=<T>(operation:Promise<T>)=>new Promise<T>((resolve,reject)=>{
  let done=false;const finish=(fn:()=>void)=>{if(done)return;done=true;lostWaiters.delete(onLoss);fn();};
  const onLoss=()=>finish(()=>reject(Error('world GI multi-range device lost')));
  if(lost){void operation.catch(()=>undefined);onLoss();return;}lostWaiters.add(onLoss);
  void operation.then(v=>finish(()=>resolve(v)),e=>finish(()=>reject(e)));
 });
 async function fence(){
  if(lost)return;let work:Promise<void>;try{work=device.queue.onSubmittedWorkDone();}catch(error){work=Promise.reject(error);}
  await new Promise<void>(resolve=>{let done=false;const finish=()=>{if(done)return;done=true;lostWaiters.delete(finish);resolve();};
   if(lost){void work.catch(()=>undefined);finish();return;}lostWaiters.add(finish);void work.then(finish,()=>undefined);});
 }
 function destroy(entry:Entry){const ranges=entry.snapshot.maskEntries??entry.snapshot.entries;for(const r of ranges)for(const b of r.buffers)try{b.destroy();}catch{}
  for(const r of entry.snapshot.maskEntries??[])try{r.mask.uniform.destroy();}catch{}
  allocated-=entry.snapshot.gpuBytes;allocatedBuffers-=ranges.length*(entry.snapshot.layout==='mask-mip0'?8:7);entry.lease.release();}
 function retire(entry:Entry){const task=(async()=>{await fence();destroy(entry);})();retired.add(task);void task.then(()=>retired.delete(task),()=>retired.delete(task));}
 function invalidate(){controller?.abort();const previous=active;active=undefined;if(previous)retire(previous);}
 function prepare(source:WorldGiSceneSnapshotSource,limits:WorldGiBvhLimits,options:{
  readonly generation:number;readonly isCurrent:()=>boolean;readonly signal?:AbortSignal;
 }):Promise<WorldGiMultiGpuSnapshot>{
  if(pending)return Promise.reject(Error('world GI multi-range preparation busy'));
  let lease:WorldGiMultiSourceLease,plan:WorldGiRangePlan;
  const current=()=>!closing&&!lost&&!options.signal?.aborted&&options.isCurrent();
  try{
   if(closing||lost||!options||!safe(options.generation)||typeof options.isCurrent!=='function'||!current())throw Error('world GI multi-range scene unavailable');
   lease=config.retainSource();if(!lease||typeof lease.release!=='function')throw Error('invalid source lease');
   try{
    if(source.maskDraws!==0&&(!Number.isSafeInteger(source.maskDraws)||source.maskDraws<0||!config.resolveMaskRange))throw Error('unsupported MASK: alpha-aware material coverage required');
    plan=planWorldGiTriangleRanges(config.resolveMaskRange?{...source,maskDraws:0}:source,{limits,maxPackedBytes:config.maxPackedBytes,maxBufferBytes,maxRanges:config.maxRanges});
    if(!plan.plannedComplete||!plan.ranges.length)throw Error('incomplete world GI geometry coverage');
    if(allocatedBuffers+plan.ranges.length*(config.resolveMaskRange?8:7)>config.maxGpuBuffers)throw Error('world GI GPU buffer count cap exceeded');
    let gpuUpper=0,peak=0;
    for(const range of plan.ranges){
     const maskBytes=config.resolveMaskRange?range.maxVertices*32:0;
     if(!safe(maskBytes)||maskBytes>maxBufferBytes)throw Error('MASK vertex binding cap exceeded');
     gpuUpper+=range.packBytesUpperBound+maskBytes+(config.resolveMaskRange?32:0);
     peak=Math.max(peak,range.workerLogicalBytesUpperBound+range.packBytesUpperBound+range.remapBytesUpperBound+maskBytes);
    }
    const total=config.sceneReservedBytes+allocated+gpuUpper+peak;
    if(!safe(total)||total>config.maxBytes)throw Error('world GI multi-range overlap budget exceeded');
   }catch(error){lease.release();throw error;}
  }catch(error){return Promise.reject(error);}
  controller=new AbortController();const internal=controller,abort=()=>internal.abort();options.signal?.addEventListener('abort',abort,{once:true});
  const valid=()=>current()&&!internal.signal.aborted;
  const task=(async()=>{
   const created:GPUBuffer[]=[],entries:WorldGiGpuRange[]=[],maskEntries:WorldGiMaskGpuRange[]=[];let committed=false,maskRanges=0;
   try{
    for(const range of plan.ranges){
     if(!valid())throw Error('world GI multi-range scene changed');
     const prepared=await preparePackedWorldGiTriangleRange(range,limits,{isCurrent:valid,signal:internal.signal,
      maxPackedBytes:range.packBytesUpperBound,maxBufferBytes,maxWorkerPeakBytes:range.workerLogicalBytesUpperBound+range.packBytesUpperBound,
      reserve:()=>({release(){}}),...(config.workerFactory?{workerFactory:config.workerFactory}:{})});
     try{
      if(!valid())throw Error('world GI multi-range scene changed');
      const p=prepared.packed;let maskSource:WorldGiMaskRangeSource|undefined,maskUniform:ArrayBuffer|undefined,positions=p.positions;
      if(config.resolveMaskRange){
       maskSource=config.resolveMaskRange(range,options.generation);
       if(!maskSource||!maskSource.textureView||!maskSource.sampler)throw Error('MASK material or texture unavailable');
       maskUniform=packWorldGiMaskTextureParams({geometryId:range.geometry.geometryId,materialId:range.geometry.materialId,mode:maskSource.mode,
        factorAlpha:maskSource.factorAlpha,cutoff:maskSource.cutoff,uncertaintyBand:maskSource.uncertaintyBand});
       if(maskSource.mode==='MASK')maskRanges++;
       const packed=await packWorldGiMaskVertices({packedPositions:new Float32Array(p.positions),sourcePositions:range.geometry.positions,
        packedIndices:new Uint32Array(p.indices),sourceIndices:range.geometry.indices,firstTriangle:range.firstTriangle,
        vertexSourceIndices:prepared.vertexSourceIndices,usedVertexCount:prepared.usedVertexCount,uv0:maskSource.uv0,requireUv0:maskSource.mode==='MASK',color0:maskSource.color0,
        maxBytes:range.maxVertices*32,isCurrent:valid,signal:internal.signal});
       positions=packed.buffer as ArrayBuffer;
      }
      if(!valid())throw Error('world GI multi-range scene changed');
      const payloads=[p.nodes,p.triangleOrder,p.instanceOrder,p.geometries,positions,p.indices,p.instances],parts:GPUBuffer[]=[];let materialBuffer:GPUBuffer|undefined;
      let scopeCount=0,failure:unknown;
      try{
       device.pushErrorScope('validation');scopeCount++;device.pushErrorScope('out-of-memory');scopeCount++;
       for(const payload of payloads){
        const b=device.createBuffer({label:'Terra world GI range storage',size:payload.byteLength,usage:GPUBufferUsage.STORAGE,mappedAtCreation:true});
        created.push(b);parts.push(b);new Uint8Array(b.getMappedRange()).set(new Uint8Array(payload));b.unmap();
       }
       if(maskUniform){materialBuffer=device.createBuffer({label:'Terra world GI MASK parameters',size:32,usage:GPUBufferUsage.UNIFORM,mappedAtCreation:true});
        created.push(materialBuffer);new Uint8Array(materialBuffer.getMappedRange()).set(new Uint8Array(maskUniform));materialBuffer.unmap();}
      }catch(error){failure=error;}
      const scopes:Promise<GPUError|null>[]=[];while(scopeCount){scopeCount--;try{scopes.push(device.popErrorScope());}catch(error){failure??=error;}}
      const results=await raceLoss(Promise.allSettled(scopes));
      for(const result of results){if(result.status==='rejected')failure??=result.reason;else if(result.value)failure??=result.value;}
      if(failure||parts.length!==7)throw Error('world GI range GPU allocation failed',{cause:failure});
      if(!valid())throw Error('world GI multi-range scene changed');
      const entry=Object.freeze({rangeId:range.rangeId,firstTriangle:range.firstTriangle,triangleCount:range.triangleCount,
       geometryId:range.geometry.geometryId,primitiveId:range.geometry.primitiveId,tlasRoot:p.tlasRoot,buffers:Object.freeze(parts)});
      if(config.resolveMaskRange){if(!maskSource||!materialBuffer)throw Error('MASK range incomplete');
       const maskEntry=Object.freeze({...entry,mask:Object.freeze({uniform:materialBuffer,textureView:maskSource.textureView,sampler:maskSource.sampler})});
       entries.push(maskEntry);maskEntries.push(maskEntry);
      }else entries.push(entry);
     }finally{prepared.reservation.release();}
    }
    if(!valid())throw Error('world GI multi-range scene changed');
    if(source.maskDraws>0&&!maskRanges)throw Error('incomplete MASK material coverage');
    validateWorldGiMultiRangeManifest(plan,entries);
    const gpuBytes=entries.reduce((sum,e)=>sum+e.buffers.reduce((n,b)=>n+b.size,0),0)+maskEntries.length*32;
    if(!safe(gpuBytes))throw Error('world GI GPU size overflow');
    const snapshot:WorldGiMultiGpuSnapshot=Object.freeze({generation:options.generation,plan,entries:Object.freeze(config.resolveMaskRange?[]:entries),gpuBytes,excludedBlendDraws:plan.excludedBlendDraws,
     layout:config.resolveMaskRange?'mask-mip0':'opaque',...(config.resolveMaskRange?{maskEntries:Object.freeze(maskEntries)}:{})});
    allocated+=gpuBytes;allocatedBuffers+=entries.length*(config.resolveMaskRange?8:7);const previous=active;active={snapshot,lease};committed=true;if(previous)retire(previous);return snapshot;
   }finally{
    if(!committed){await fence();for(const b of created)try{b.destroy();}catch{}lease.release();}
   }
  })();
  pending=task;void task.then(()=>{if(pending===task)pending=undefined;if(controller===internal)controller=undefined;options.signal?.removeEventListener('abort',abort);},
   ()=>{if(pending===task)pending=undefined;if(controller===internal)controller=undefined;options.signal?.removeEventListener('abort',abort);});
  return task;
 }
 return {
  get current(){return active?.snapshot;},get allocatedBytes(){return allocated;},
  prepare,invalidate,
  dispose(){if(disposal)return disposal;closing=true;invalidate();disposal=(async()=>{try{await pending;}catch{}await Promise.allSettled([...retired]);})();return disposal;}
 };
}
