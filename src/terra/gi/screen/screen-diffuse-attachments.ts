/** Internal owner for a future screen-diffuse pipeline. These resources alone do
 * not establish visibility or enable GI. The caller owns scene/BVH leases,
 * matching viewport and complete occluder coverage. Every scene, pose, camera,
 * light or viewport change requires a fresh opaque revision token. A token's
 * identity is immutable and checked before every encode; caller must stop
 * submitting work with a snapshot before invalidating or replacing it.
 * Renderer must keep the encoder private and pair begin(snapshot) with submitted
 * only after queue.submit, or cancel only when that encoder is discarded. This
 * owner cannot prevent an arbitrary caller from submitting a cancelled encoder.
 *
 * The 28 bytes/pixel reservation counts logical texture payloads, not driver
 * overhead. Error scopes are device-global: caller must serialize scope use
 * with other owners. Superseded resources remain reserved until the last
 * submitted work completes or device loss. */
export interface ScreenDiffuseAttachments {
 readonly width:number;readonly height:number;readonly revision:object;readonly logicalBytes:number;
 readonly depth:GPUTextureView;readonly normal:GPUTextureView;readonly source:GPUTextureView;readonly visible:GPUTextureView;
}
type Entry={readonly snapshot:ScreenDiffuseAttachments;readonly textures:readonly GPUTexture[]};
export function createScreenDiffuseAttachmentOwner(device:GPUDevice,options:{readonly maxBytes:number}){
 const safe=(n:number)=>Number.isSafeInteger(n)&&n>0;
 if(!device||!options||!safe(options.maxBytes)||!safe(device.limits.maxTextureDimension2D))
  throw new RangeError('invalid screen attachment budget or device');
 let active:Entry|undefined,allocated=0,epoch=0,closing=false,lost=false,transaction=false,pending:Promise<ScreenDiffuseAttachments>|undefined,disposal:Promise<void>|undefined;
 const retired=new Set<Promise<void>>();
 const lossWaiters=new Set<()=>void>();
 const markLost=()=>{lost=true;for(const notify of lossWaiters)notify();lossWaiters.clear();};
 void device.lost.then(markLost,markLost);
 const waitOrLoss=<T>(p:Promise<T>):Promise<T|undefined>=>new Promise((resolve,reject)=>{
  if(lost){void p.catch(()=>undefined);resolve(undefined);return;}
  const onLoss=()=>{lossWaiters.delete(onLoss);resolve(undefined);};lossWaiters.add(onLoss);
  void p.then(value=>{lossWaiters.delete(onLoss);resolve(value);},error=>{lossWaiters.delete(onLoss);reject(error);});
 });
 const free=(entry:Entry)=>{for(const t of entry.textures)try{t.destroy();}catch{}allocated-=entry.snapshot.logicalBytes;};
 const retire=(entry:Entry)=>{
  let fence:Promise<unknown>;try{fence=device.queue.onSubmittedWorkDone();}catch{fence=Promise.reject(Error('screen attachment fence failed'));}
  const task=waitOrLoss(fence.catch(()=>new Promise<never>(()=>{}))).then(()=>free(entry));
  retired.add(task);void task.then(()=>retired.delete(task),()=>retired.delete(task));
 };
 const valid=(isCurrent:()=>boolean)=>{if(closing)throw Error('screen attachment owner disposed');if(lost)throw Error('screen attachment device lost');if(!isCurrent())throw Error('screen attachment candidate stale');};
 const prepare=(width:number,height:number,revision:object,isCurrent:()=>boolean):Promise<ScreenDiffuseAttachments>=>{
  if(pending||transaction)return Promise.reject(Error('screen attachment preparation or frame pending'));
  if(!safe(width)||!safe(height)||width>device.limits.maxTextureDimension2D||height>device.limits.maxTextureDimension2D||
     !revision||typeof revision!=='object'||typeof isCurrent!=='function')return Promise.reject(new RangeError('invalid screen attachment request'));
  const bytes=width*height*28;
  if(!Number.isSafeInteger(bytes)||!Number.isSafeInteger(allocated+bytes)||allocated+bytes>options.maxBytes)
   return Promise.reject(new RangeError('screen attachment overlap exceeds logical budget'));
  try{valid(isCurrent);}catch(error){return Promise.reject(error);}
  allocated+=bytes;const candidateEpoch=epoch;
  const task=(async()=>{
   const textures:GPUTexture[]=[];let committed=false,scopeCount=0;
   // Pop all scopes synchronously before awaiting any result; otherwise a
   // different device user can interleave its own scopes while we are yielded.
   const drain=async()=>{
    const requests:Promise<GPUError|null>[]=[];let failure:unknown;
    while(scopeCount){scopeCount--;try{requests.push(device.popErrorScope());}catch(error){failure??=error;}}
    const results=await Promise.allSettled(requests.map(waitOrLoss));let gpuError:GPUError|null=null;
    for(const result of results){if(result.status==='rejected')failure??=result.reason;else if(result.value&&!gpuError)gpuError=result.value;}
    if(failure)throw failure;return gpuError;
   };
   try{
    device.pushErrorScope('validation');scopeCount++;device.pushErrorScope('out-of-memory');scopeCount++;
    const make=(format:GPUTextureFormat,usage:GPUTextureUsageFlags)=>{const t=device.createTexture({size:[width,height],format,usage});textures.push(t);return t.createView();};
    const depth=make('depth32float',GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING);
    const normal=make('rgba16float',GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING);
    const source=make('rgba16float',GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING);
    const visible=make('rgba16float',GPUTextureUsage.STORAGE_BINDING|GPUTextureUsage.TEXTURE_BINDING);
    const error=await drain();
    if(error)throw Error('screen attachment GPU error: '+error.message);
    valid(isCurrent);if(epoch!==candidateEpoch||transaction)throw Error('screen attachment candidate stale or frame pending');
    const snapshot=Object.freeze({width,height,revision,logicalBytes:bytes,depth,normal,source,visible});
    const previous=active;active={snapshot,textures};committed=true;if(previous)retire(previous);
    return snapshot;
   }finally{
    if(scopeCount)try{await drain();}catch{}
    if(!committed){for(const t of textures)try{t.destroy();}catch{}allocated-=bytes;}
   }
  })();
  pending=task;void task.then(()=>{if(pending===task)pending=undefined;},()=>{if(pending===task)pending=undefined;});return task;
 };
 const invalidate=()=>{if(transaction)throw Error('screen attachment frame pending');epoch++;const old=active;active=undefined;if(old)retire(old);};
 const get=(revision:object):ScreenDiffuseAttachments|null=>closing||lost||!active||active.snapshot.revision!==revision?null:active.snapshot;
 const begin=(snapshot:ScreenDiffuseAttachments)=>{
  if(transaction||!snapshot||get(snapshot.revision)!==snapshot)throw Error('screen attachment snapshot unavailable or frame pending');
  transaction=true;let settled=false;const finish=()=>{if(!settled){settled=true;transaction=false;}};
  // submitted only after queue.submit; cancel promises encoder will never submit.
  return {submitted:finish,cancel:finish};
 };
 const retag=(revision:object,isCurrent:()=>boolean)=>{
  if(!revision||typeof revision!=='object'||typeof isCurrent!=='function')throw Error('invalid screen attachment revision');
  if(transaction)throw Error('screen attachment frame pending');valid(isCurrent);
  if(!active)throw Error('screen attachment snapshot unavailable');
  if(active.snapshot.revision===revision)throw Error('fresh screen attachment revision required');
  epoch++;const snapshot=Object.freeze({...active.snapshot,revision});active={snapshot,textures:active.textures};return snapshot;
 };
 const dispose=()=>{if(disposal)return disposal;if(transaction)throw Error('screen attachment frame pending');closing=true;invalidate();disposal=(async()=>{if(pending)await pending.catch(()=>undefined);await Promise.allSettled([...retired]);})();return disposal;};
 return {prepare,get,begin,retag,invalidate,dispose,get logicalBytes(){return allocated;}};
}
