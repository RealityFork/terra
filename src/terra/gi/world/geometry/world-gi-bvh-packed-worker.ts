import {estimateWorldGiBvhWorker,WorldGiWorkerCancelled,type WorldGiBvhWorkerLike} from './world-gi-bvh-worker.ts';
import type {WorldGiBvhInput,WorldGiBvhLimits} from './world-gi-bvh-builder.ts';
import type {PackedWorldGiBvh} from './world-gi-bvh-pack.ts';

/**
 * Builds and validates/packs wholly inside an isolated worker. Input is an
 * exclusive private snapshot, never a live renderer buffer. Caller separately
 * reserves active/retired/GPU/source-lease resources and must retain those
 * until their fences. No GPU calls or scene publication occur here.
 */
export function buildPackedWorldGiBvhAsync(input:WorldGiBvhInput,limits:WorldGiBvhLimits,options:{
 readonly maxPackedBytes:number;readonly maxBufferBytes:number;readonly maxWorkerPeakBytes:number;
 readonly isCurrent:()=>boolean;readonly signal?:AbortSignal;readonly workerFactory?:()=>WorldGiBvhWorkerLike;
}):Promise<PackedWorldGiBvh>{
 try{
  if(!options||typeof options.isCurrent!=='function')throw Error('isCurrent is required');
  if(options.signal?.aborted||!options.isCurrent())throw new WorldGiWorkerCancelled();
  const safe=(n:number,max:number)=>Number.isSafeInteger(n)&&n>0&&n<=max;
  if(!safe(options.maxPackedBytes,128*1024*1024)||!safe(options.maxBufferBytes,0x7fffffff)||!safe(options.maxWorkerPeakBytes,1024**3))
   throw Error('invalid packed worker budgets');
  const estimate=estimateWorldGiBvhWorker(input,limits),peak=estimate.workerLogicalBytesUpperBound+options.maxPackedBytes;
  if(!Number.isSafeInteger(peak)||peak>options.maxWorkerPeakBytes)throw Error('packed worker peak budget exceeded');
  const transfer:ArrayBuffer[]=[];
  for(const g of input.geometries)transfer.push(g.positions.buffer as ArrayBuffer,g.indices.buffer as ArrayBuffer);
  for(const i of input.instances)transfer.push(i.model.buffer as ArrayBuffer,i.inverseModel.buffer as ArrayBuffer);
  const factory=options.workerFactory??(()=>new Worker(new URL('./world-gi-bvh-packed-worker-entry.ts',import.meta.url),{type:'module'}) as unknown as WorldGiBvhWorkerLike);
  return new Promise((resolve,reject)=>{
   let worker:WorldGiBvhWorkerLike;
   try{worker=factory();}catch(error){reject(error);return;}
   let settled=false;
   const finish=(error:unknown,result?:PackedWorldGiBvh)=>{
    if(settled)return;settled=true;options.signal?.removeEventListener('abort',abort);
    worker.onmessage=null;worker.onerror=null;worker.onmessageerror=null;worker.terminate();
    if(error)reject(error);else resolve(result!);
   };
   const abort=()=>finish(new WorldGiWorkerCancelled());
   worker.onerror=e=>finish(Error(e.message||'packed worker failed'));
   worker.onmessageerror=()=>finish(Error('packed worker message error'));
   worker.onmessage=e=>{try{
    if(!options.isCurrent()){abort();return;}
    const msg=e.data as {type?:unknown;result?:PackedWorldGiBvh;message?:unknown}|null;
    if(msg?.type==='error'){finish(Error(typeof msg.message==='string'?msg.message:'packed worker failed'));return;}
    const r=msg?.result;
    if(msg?.type!=='result'||!r||![r.nodes,r.triangleOrder,r.instanceOrder,r.geometries,r.positions,r.indices,r.instances].every(x=>x instanceof ArrayBuffer)||
       !Number.isSafeInteger(r.bytes)||r.bytes<1||r.bytes>options.maxPackedBytes||
       !Number.isSafeInteger(r.tlasRoot)||r.tlasRoot<0||r.tlasRoot*32+32>r.nodes.byteLength||
       [r.nodes,r.triangleOrder,r.instanceOrder,r.geometries,r.positions,r.indices,r.instances].some(x=>x.byteLength<1||x.byteLength>options.maxBufferBytes)||
       [r.nodes,r.triangleOrder,r.instanceOrder,r.geometries,r.positions,r.indices,r.instances].reduce((n,b)=>n+b.byteLength,0)!==r.bytes)
     throw Error('invalid packed worker result');
    finish(null,r);
   }catch(error){finish(error);}};
   options.signal?.addEventListener('abort',abort,{once:true});
   try{
    if(options.signal?.aborted||!options.isCurrent()){abort();return;}
    worker.postMessage({type:'build-pack',input,limits,maxPackedBytes:options.maxPackedBytes,maxBufferBytes:options.maxBufferBytes},transfer);
   }catch(error){finish(error);}
  });
 }catch(error){return Promise.reject(error);}
}
