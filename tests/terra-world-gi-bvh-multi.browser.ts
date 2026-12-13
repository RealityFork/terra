import {createWorldGiMultiRangeOwner} from '../src/terra/gi/world/geometry/world-gi-bvh-multi-owner.ts';
import {WORLD_GI_MULTI_TRAVERSAL_WGSL,WORLD_GI_MULTI_STATE_BYTES,validateWorldGiMultiRangeManifest,type WorldGiGpuRange} from '../src/terra/gi/world/geometry/world-gi-bvh-multi-traversal.ts';
import {encodeWorldGiMultiRangeBatch} from '../src/terra/gi/world/geometry/world-gi-bvh-multi-encoder.ts';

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
  const shader=d.createShaderModule({code:WORLD_GI_MULTI_TRAVERSAL_WGSL}),info=await wait(shader.getCompilationInfo(),'compile');
  const compileErrors=info.messages.filter(m=>m.type==='error');if(compileErrors.length)throw Error(compileErrors.map(m=>m.message).join(' | '));
  const bvhLayout=d.createBindGroupLayout({entries:Array.from({length:7},(_,binding)=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage' as const}}))});
  const stateLayout=d.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},{binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform'}}]});
  const layout=d.createPipelineLayout({bindGroupLayouts:[bvhLayout,stateLayout]});
  const init=await wait(d.createComputePipelineAsync({layout,compute:{module:shader,entryPoint:'terraMultiInit'}}),'init pipeline');
  const trace=await wait(d.createComputePipelineAsync({layout,compute:{module:shader,entryPoint:'terraMultiTrace'}}),'trace pipeline');
  const bvhGroups=entries.map(entry=>d.createBindGroup({layout:bvhLayout,entries:entry.buffers.map((b,binding)=>({binding,resource:{buffer:b}}))}));
  const encoder=d.createCommandEncoder(),readbacks:GPUBuffer[]=[];
  for(const order of [[0,1],[1,0],[0],[0,0]]){
   const initial=new ArrayBuffer(WORLD_GI_MULTI_STATE_BYTES*2),f=new Float32Array(initial);
   // Two rays in each dispatch batch: center hit and outside miss.
   f.set([.2,.2,1,.001],20);f.set([0,0,-1,10],24);
   f.set([4,4,1,.001],28+20);f.set([0,0,-1,10],28+24);
   const state=buffer(initial.byteLength,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC,initial);
   const read=buffer(initial.byteLength,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST);readbacks.push(read);
   if(order.length===2&&order[0]!==order[1]){
    encoderOwned.push(encodeWorldGiMultiRangeBatch(d,encoder,{plan,entries:order.map(i=>entries[i]!),initPipeline:init,tracePipeline:trace,
     bvhLayout,stateLayout,state,rayCount:2,maxDispatches:3,maxParamsBytes:64,isCurrent:()=>true}));
    encoder.copyBufferToBuffer(state,0,read,0,initial.byteLength);continue;
   }
   const params=(rangeIndex:number,ordinal:number)=>{
    const entry=entries[rangeIndex]!,data=new Uint32Array([entry.tlasRoot,ordinal,2,entry.firstTriangle,entry.triangleCount,entry.geometryId,entry.primitiveId,1]);
    return buffer(data.byteLength,GPUBufferUsage.UNIFORM,data.buffer);
   };
   const paramBuffers=order.map((n,i)=>params(n,order.length===2&&order[0]===order[1]?0:i));
   const groups=paramBuffers.map(p=>d.createBindGroup({layout:stateLayout,entries:[{binding:0,resource:{buffer:state}},{binding:1,resource:{buffer:p}}]}));
   let pass=encoder.beginComputePass();pass.setPipeline(init);pass.setBindGroup(0,bvhGroups[order[0]!]!);pass.setBindGroup(1,groups[0]!);pass.dispatchWorkgroups(1);pass.end();
   for(let i=0;i<order.length;i++){pass=encoder.beginComputePass();pass.setPipeline(trace);pass.setBindGroup(0,bvhGroups[order[i]!]!);pass.setBindGroup(1,groups[i]!);pass.dispatchWorkgroups(1);pass.end();}
   encoder.copyBufferToBuffer(state,0,read,0,initial.byteLength);
  }
  d.queue.submit([encoder.finish()]);const results:Array<{progress:number[];ids:number[];distance:number;missProgress:number[]}>=[];
  for(const read of readbacks){
   await wait(read.mapAsync(GPUMapMode.READ),'readback');const data=read.getMappedRange().slice(0),u=new Uint32Array(data),f=new Float32Array(data);
   results.push({progress:Array.from(u.slice(0,4)),ids:Array.from(u.slice(4,8)),distance:f[12]!,missProgress:Array.from(u.slice(28,32))});read.unmap();
  }
  const error=await wait(d.popErrorScope(),'error scope');if(error)throw Error('WebGPU validation: '+error.message);
  for(const i of [0,1]){const x=results[i]!;
   if(x.progress.join(',')!=='2,2,1,1'||x.ids.join(',')!=='11,5,9,0'||Math.abs(x.distance-1)>1e-4||x.missProgress.join(',')!=='2,2,0,1')throw Error('nearest batch mismatch '+JSON.stringify(results));}
  if(results[2]!.progress[3]!==0)throw Error('missing range claimed complete');
  if(results[3]!.progress[2]!==2||results[3]!.progress[3]!==1)throw Error('duplicate ordinal was not unavailable');
  await wait(d.queue.onSubmittedWorkDone(),'fence');if(errors.length)throw Error(errors.join(' | '));
  status='pass';message=JSON.stringify({results,ownerRanges:entries.length,generation:scene.generation,sourceLease:leases,scope:'real Worker build+pack → GPU owner → batched encoder; 2 synthetic ranges, not full-scene GI/performance'});
 }catch(error){message=String(error instanceof Error?error.stack??error.message:error);}
 finally{
  controller.abort();const retiring=owner?.dispose();
  const cleanup=(async()=>{await Promise.allSettled([...pending]);if(device){try{await device.queue.onSubmittedWorkDone();}catch{await device.lost.catch(()=>undefined);}for(const owned of encoderOwned)owned.disposeAfterFence();for(const b of buffers)b.destroy();await retiring;if(leases!==0)throw Error('source lease retained');device.destroy();}})();
  let timer=0;const settled=await Promise.race([cleanup.then(()=>true,()=>false),new Promise<boolean>(resolve=>{timer=window.setTimeout(()=>resolve(false),3000);})]);clearTimeout(timer);
  output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message+(settled?'':' (cleanup pending)');button.disabled=!settled;
 }
})();};
