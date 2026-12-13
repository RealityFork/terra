import {createWorldGiMultiRangeOwner} from '../src/terra/gi/world/geometry/world-gi-bvh-multi-owner.ts';
import {WORLD_GI_MULTI_TRAVERSAL_WGSL,WORLD_GI_MULTI_STATE_BYTES,validateWorldGiMultiRangeManifest,type WorldGiGpuRange} from '../src/terra/gi/world/geometry/world-gi-bvh-multi-traversal.ts';
import {WORLD_GI_BVH_REASON_DIAGNOSTIC_WGSL} from '../src/terra/gi/world/geometry/world-gi-bvh-reason-diagnostics.ts';
import {createWorldGiPersistentRanges} from '../src/terra/gi/world/geometry/world-gi-bvh-multi-persistent.ts';

const output=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
button.onclick=()=>{button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';void(async()=>{
 let device:GPUDevice|undefined,owner:ReturnType<typeof createWorldGiMultiRangeOwner>|undefined,status='fail',message='',leases=0;
 const controller=new AbortController(),buffers:GPUBuffer[]=[],encoderOwned:Array<{disposeAfterFence():void}>=[],pending=new Set<Promise<unknown>>(),errors:string[]=[];
 const deadline=performance.now()+45000;
 async function wait<T>(promise:Promise<T>,label:string):Promise<T>{
  pending.add(promise);void promise.then(()=>pending.delete(promise),()=>pending.delete(promise));
  let timer=0;const ms=deadline-performance.now();if(ms<=0)throw Error(label+' deadline expired');
  try{return await Promise.race([promise,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(Error(label+' timed out')),ms);})]);}finally{clearTimeout(timer);}
 }
 try{
  const positions=new Float32Array([0,0,0,1,0,0,0,1,0,0,0,-1,1,0,-1,0,1,-1]),indices=new Uint32Array([0,1,2,3,4,5]);
  const source={geometries:[{geometryId:5,primitiveId:9,materialId:3,doubleSided:false,positions,indices}],
   instances:[{instanceId:11,geometryId:5,model:identity(),inverseModel:identity()}],excludedBlendDraws:0,maskDraws:0};
  const limits={maxBytes:100000,maxTriangles:1,maxInstances:8,maxNodeBufferBytes:100000,leafSize:1};
  const adapter=navigator.gpu?await wait(navigator.gpu.requestAdapter(),'adapter'):null;if(!adapter){status='skip';message='WebGPU unavailable';return;}
  const opening=adapter.requestDevice();try{device=await wait(opening,'device');}catch(error){void opening.then(late=>late.destroy(),()=>undefined);throw error;}
  const d=device;d.addEventListener('uncapturederror',event=>errors.push(event.error.message));
  void d.lost.then(info=>{if(info.reason!=='destroyed')errors.push(info.message);},error=>errors.push(String(error)));
  const buffer=(bytes:number,usage:GPUBufferUsageFlags,data?:ArrayBuffer)=>{
   const b=d.createBuffer({size:bytes,usage,mappedAtCreation:!!data});buffers.push(b);
   if(data){new Uint8Array(b.getMappedRange()).set(new Uint8Array(data));b.unmap();}return b;
  };
  owner=createWorldGiMultiRangeOwner(d,{maxBytes:1_000_000,sceneReservedBytes:1000,maxPackedBytes:100000,maxRanges:4,maxGpuBuffers:14,
   retainSource:()=>{leases++;return {release(){leases--;}};}});
  const scene=await wait(owner.prepare(source,limits,{generation:4,isCurrent:()=>true,signal:controller.signal}),'multi-range owner');
  const {plan,entries}=scene;
  if(!plan.plannedComplete||entries.length!==2||leases!==1||indices.byteLength===0)throw Error('owner coverage/source lease mismatch');
  validateWorldGiMultiRangeManifest(plan,entries);validateWorldGiMultiRangeManifest(plan,[entries[1]!,entries[0]!]);
  let rejected=false;try{validateWorldGiMultiRangeManifest(plan,[entries[0]!,entries[0]!]);}catch{rejected=true;}
  if(!rejected)throw Error('duplicate range manifest accepted');
  d.pushErrorScope('validation');
  const shaders=[WORLD_GI_MULTI_TRAVERSAL_WGSL,WORLD_GI_BVH_REASON_DIAGNOSTIC_WGSL].map(code=>d.createShaderModule({code}));
  for(const shader of shaders){const info=await wait(shader.getCompilationInfo(),'compile');const issues=info.messages.filter(m=>m.type==='error');if(issues.length)throw Error(issues.map(m=>m.message).join(' | '));}
  const bvhLayout=d.createBindGroupLayout({entries:Array.from({length:7},(_,binding)=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage' as const}}))});
  const stateLayout=d.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},{binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform'}}]});
  const layout=d.createPipelineLayout({bindGroupLayouts:[bvhLayout,stateLayout]});
  const pipelines=[];for(const shader of shaders){const init=await wait(d.createComputePipelineAsync({layout,compute:{module:shader,entryPoint:'terraMultiInit'}}),'init');
   const trace=await wait(d.createComputePipelineAsync({layout,compute:{module:shader,entryPoint:'terraMultiTrace'}}),'trace');pipelines.push({init,trace});}
  const encoder=d.createCommandEncoder(),readbacks:GPUBuffer[]=[];
  for(const pipeline of pipelines)for(const reverse of [false,true])for(const separatePasses of [true,false]){
   const initial=new ArrayBuffer(WORLD_GI_MULTI_STATE_BYTES*3),f=new Float32Array(initial);
   f.set([.2,.2,1,.001],20);f.set([0,0,-1,10],24);
   f.set([4,.2,1,.001],28+20);f.set([1e-9,0,-1,10],28+24);
   f.set([4,.2,1,.001],56+20);f.set([0,0,-1,10],56+24);
   const primary=buffer(initial.byteLength,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC,initial),shadow=buffer(initial.byteLength,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC,initial);
   const persistent=createWorldGiPersistentRanges(d,{plan,entries:reverse?[...entries].reverse():entries,initPipeline:pipeline.init,tracePipeline:pipeline.trace,
    bvhLayout,stateLayout,primary,shadow,rayCount:3,maxDispatches:3,maxParamsBytes:64,isCurrent:()=>true,...(separatePasses?{separatePasses:true as const}:{})});
   encoderOwned.push(persistent);
   for(const [phase,state] of [['primary',primary],['shadow',shadow]] as const){
    const read=buffer(initial.byteLength,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST);readbacks.push(read);
    persistent.encode(encoder,phase);encoder.copyBufferToBuffer(state,0,read,0,initial.byteLength);
   }
  }
  d.queue.submit([encoder.finish()]);const results:Uint32Array[]=[];
  for(const read of readbacks){await wait(read.mapAsync(GPUMapMode.READ),'readback');results.push(new Uint32Array(read.getMappedRange().slice(0)));read.unmap();}
  const error=await wait(d.popErrorScope(),'error scope');if(error)throw Error('WebGPU validation: '+error.message);
  for(let i=0;i<results.length;i+=4){
   for(const phase of [0,1]){const separate=results[i+phase]!,grouped=results[i+2+phase]!;
    if(separate.length!==grouped.length||separate.some((v,j)=>v!==grouped[j]))throw Error('separate/grouped state mismatch '+JSON.stringify({variant:i,phase,separate:Array.from(separate),grouped:Array.from(grouped)}));
    if(separate[2]!==1||separate[28+2]!==2||separate[56+2]!==0||[3,31,59].some(j=>separate[j]!==1))
     throw Error('expected hit/invalid/miss and complete '+JSON.stringify(Array.from(separate)));
   }
  }
  await wait(d.queue.onSubmittedWorkDone(),'fence');if(errors.length)throw Error(errors.join(' | '));
  status='pass';message=JSON.stringify({variants:results.length,scope:'two synthetic ranges, separate vs grouped full-state bit parity across both orderings, both phases and diagnostic shader; not performance'});
 }catch(error){message=String(error instanceof Error?error.stack??error.message:error);}
 finally{
  controller.abort();const retiring=owner?.dispose();
  const cleanup=(async()=>{await Promise.allSettled([...pending]);if(device){try{await device.queue.onSubmittedWorkDone();}catch{await device.lost.catch(()=>undefined);}for(const owned of encoderOwned)owned.disposeAfterFence();for(const b of buffers)b.destroy();await retiring;if(leases!==0)throw Error('source lease retained');device.destroy();}})();
  let timer=0;const settled=await Promise.race([cleanup.then(()=>true,()=>false),new Promise<boolean>(resolve=>{timer=window.setTimeout(()=>resolve(false),3000);})]);clearTimeout(timer);
  output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message+(settled?'':' (cleanup pending)');button.disabled=!settled;
 }
})();};
