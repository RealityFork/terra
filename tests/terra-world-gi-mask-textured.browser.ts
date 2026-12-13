import {createWorldGiMultiRangeOwner} from '../src/terra/gi/world/geometry/world-gi-bvh-multi-owner.ts';
import {WORLD_GI_MASK_TEXTURED_MULTI_TRAVERSAL_WGSL} from '../src/terra/gi/world/world-gi-mask-textured-traversal.ts';
import {packWorldGiMaskTextureParams} from '../src/terra/gi/world/world-gi-mask-textured-material.ts';
import {packWorldGiMaskVertices} from '../src/terra/gi/world/world-gi-mask-vertices.ts';
import {WORLD_GI_MULTI_STATE_BYTES,validateWorldGiMultiRangeManifest} from '../src/terra/gi/world/geometry/world-gi-bvh-multi-traversal.ts';
const output=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
button.onclick=()=>{button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';void(async()=>{
 let device:GPUDevice|undefined,owner:ReturnType<typeof createWorldGiMultiRangeOwner>|undefined,status='fail',message='',leases=0;
 const pending=new Set<Promise<unknown>>(),buffers:GPUBuffer[]=[],textures:GPUTexture[]=[],errors:string[]=[],abort=new AbortController(),deadline=performance.now()+45000;
 async function wait<T>(p:Promise<T>,label:string){pending.add(p);void p.then(()=>pending.delete(p),()=>pending.delete(p));let timer=0;
  try{return await Promise.race([p,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(Error(label+' timed out')),Math.max(0,deadline-performance.now()));})]);}finally{clearTimeout(timer);}}
 try{
  const adapter=navigator.gpu?await wait(navigator.gpu.requestAdapter(),'adapter'):null;if(!adapter){status='skip';message='WebGPU unavailable';return;}
  const opening=adapter.requestDevice();try{device=await wait(opening,'device');}catch(e){void opening.then(late=>late.destroy(),()=>undefined);throw e;}const d=device;
  d.addEventListener('uncapturederror',e=>errors.push(e.error.message));void d.lost.then(i=>{if(i.reason!=='destroyed')errors.push(i.message);},e=>errors.push(String(e)));
  const pos=new Float32Array([0,0,0,1,0,0,0,1,0]),indices=new Uint32Array([0,1,2,0,1,2]);
  // Two coincident triangles deliberately split into distinct ranges.
  const source={geometries:[{geometryId:5,primitiveId:9,materialId:3,doubleSided:true,positions:pos,indices}],
   instances:[{instanceId:11,geometryId:5,model:identity(),inverseModel:identity()}],excludedBlendDraws:0,maskDraws:0};
  owner=createWorldGiMultiRangeOwner(d,{maxBytes:1_000_000,sceneReservedBytes:1000,maxPackedBytes:100000,maxRanges:2,maxGpuBuffers:14,
   retainSource:()=>{leases++;return {release(){leases--;}};}});
  const scene=await wait(owner.prepare(source,{maxBytes:100000,maxTriangles:1,maxInstances:8,maxNodeBufferBytes:100000,leafSize:1},
   {generation:4,isCurrent:()=>true,signal:abort.signal}),'owner');
  if(scene.entries.length!==2||!scene.plan.plannedComplete)throw Error('two ranges required');validateWorldGiMultiRangeManifest(scene.plan,scene.entries);
  const make=(bytes:number,usage:GPUBufferUsageFlags,data?:ArrayBuffer)=>{const b=d.createBuffer({size:bytes,usage,mappedAtCreation:!!data});buffers.push(b);
   if(data){new Uint8Array(b.getMappedRange()).set(new Uint8Array(data));b.unmap();}return b;};
  d.pushErrorScope('validation');const module=d.createShaderModule({code:WORLD_GI_MASK_TEXTURED_MULTI_TRAVERSAL_WGSL}),info=await wait(module.getCompilationInfo(),'compile');
  if(info.messages.some(m=>m.type==='error'))throw Error(info.messages.map(m=>m.message).join(' | '));
  const bvhLayout=d.createBindGroupLayout({entries:[...Array.from({length:7},(_,binding)=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage' as const}})),
   {binding:7,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform' as const}},{binding:8,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'float' as const}},{binding:9,visibility:GPUShaderStage.COMPUTE,sampler:{type:'filtering' as const}}]});
  const stateLayout=d.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},{binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform'}}]});
  const layout=d.createPipelineLayout({bindGroupLayouts:[bvhLayout,stateLayout]});
  const init=await wait(d.createComputePipelineAsync({layout,compute:{module,entryPoint:'terraMultiInit'}}),'init');
  const trace=await wait(d.createComputePipelineAsync({layout,compute:{module,entryPoint:'terraMultiTrace'}}),'trace');
  const texture=d.createTexture({size:[3,1],format:'rgba8unorm',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});textures.push(texture);
  d.queue.writeTexture({texture},new Uint8Array([255,255,255,0,255,255,255,128,255,255,255,255]),{bytesPerRow:12},[3,1]);
  const sampler=d.createSampler({magFilter:'linear',minFilter:'linear',addressModeU:'repeat',addressModeV:'repeat'});
  const variants=[
   {name:'transparent-first',order:[0,1],values:[0,null]},
   {name:'transparent-last',order:[1,0],values:[0,null]},
   {name:'uncertain-first',order:[0,1],values:[1,null]},
   {name:'uncertain-last',order:[1,0],values:[1,null]},
   {name:'all-transparent',order:[0,1],values:[0,0]},
   {name:'identity-mismatch',order:[0,1],values:[0,null]},
   {name:'opaque-mask',order:[0,1],values:[2,0]},
  ] as const;
  const encoder=d.createCommandEncoder(),reads:GPUBuffer[]=[];
  for(const variant of variants){
   const initial=new ArrayBuffer(WORLD_GI_MULTI_STATE_BYTES),f=new Float32Array(initial);f.set([.2,.2,1,.001],20);f.set([0,0,-1,10],24);
   const state=make(initial.byteLength,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC,initial),read=make(initial.byteLength,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST);reads.push(read);
   const group0:GPUBindGroup[]=[],group1:GPUBindGroup[]=[];
   for(const [ordinal,rangeIndex] of variant.order.entries()){
    const entry=scene.entries[rangeIndex]!,value=variant.values[rangeIndex],u=(Number(value??0)+.5)/3;
    const uniform=packWorldGiMaskTextureParams({geometryId:variant.name==='identity-mismatch'&&rangeIndex===0?6:entry.geometryId,materialId:3,mode:value===null?'OPAQUE':'MASK',factorAlpha:1,cutoff:.5,uncertaintyBand:.01});
    const compact=new Uint32Array([0,1,2]),packed=await packWorldGiMaskVertices({packedPositions:new Float32Array([0,0,0,0,1,0,0,0,0,1,0,0]),sourcePositions:pos,vertexSourceIndices:compact,usedVertexCount:3,packedIndices:compact,sourceIndices:indices,firstTriangle:rangeIndex,uv0:new Float64Array([u,.5,u,.5,u,.5]),requireUv0:true,maxBytes:96,isCurrent:()=>true});
    const vertex=make(packed.byteLength,GPUBufferUsage.STORAGE,packed.buffer as ArrayBuffer);
    const m=make(32,GPUBufferUsage.UNIFORM,uniform),params=new Uint32Array([entry.tlasRoot,ordinal,2,entry.firstTriangle,entry.triangleCount,entry.geometryId,entry.primitiveId,1]);
    const p=make(32,GPUBufferUsage.UNIFORM,params.buffer);
    group0.push(d.createBindGroup({layout:bvhLayout,entries:[...entry.buffers.map((x,binding)=>({binding,resource:{buffer:binding===4?vertex:x}})),{binding:7,resource:{buffer:m}},{binding:8,resource:texture.createView()},{binding:9,resource:sampler}]}));
    group1.push(d.createBindGroup({layout:stateLayout,entries:[{binding:0,resource:{buffer:state}},{binding:1,resource:{buffer:p}}]}));
   }
   let pass=encoder.beginComputePass();pass.setPipeline(init);pass.setBindGroup(0,group0[0]!);pass.setBindGroup(1,group1[0]!);pass.dispatchWorkgroups(1);pass.end();
   for(let i=0;i<2;i++){pass=encoder.beginComputePass();pass.setPipeline(trace);pass.setBindGroup(0,group0[i]!);pass.setBindGroup(1,group1[i]!);pass.dispatchWorkgroups(1);pass.end();}
   encoder.copyBufferToBuffer(state,0,read,0,initial.byteLength);
  }
  d.queue.submit([encoder.finish()]);const results:Array<{status:number;complete:number;triangle:number;distance:number}>=[];
  for(const read of reads){await wait(read.mapAsync(GPUMapMode.READ),'readback');const data=read.getMappedRange().slice(0),u=new Uint32Array(data),f=new Float32Array(data);
   results.push({status:u[2]!,complete:u[3]!,triangle:u[7]!,distance:f[12]!});read.unmap();}
  const error=await wait(d.popErrorScope(),'validation');if(error)throw Error(error.message);
  for(const i of [0,1])if(results[i]!.status!==1||results[i]!.complete!==1||results[i]!.triangle!==1||Math.abs(results[i]!.distance-1)>1e-4)throw Error('transparent tie skipped opaque '+JSON.stringify(results));
  for(const i of [2,3,5])if(results[i]!.status!==2||results[i]!.complete!==1)throw Error('unavailable not preserved '+JSON.stringify(results));
  if(results[4]!.status!==0||results[4]!.complete!==1)throw Error('transparent ranges did not miss');
  if(results[6]!.status!==1||results[6]!.triangle!==0)throw Error('opaque texture MASK did not hit');
  await wait(d.queue.onSubmittedWorkDone(),'fence');if(errors.length)throw Error(errors.join(' | '));
  status='pass';message=JSON.stringify({results,scope:'synthetic mip0 texture alpha, remap and coincident range parity; no public scene'});
 }catch(error){message=String(error instanceof Error?error.stack??error.message:error);}
 finally{abort.abort();const retirement=owner?.dispose();const cleanup=(async()=>{await Promise.allSettled([...pending]);if(device){try{await device.queue.onSubmittedWorkDone();}catch{await device.lost.catch(()=>undefined);}
  for(const b of buffers)b.destroy();for(const t of textures)t.destroy();await retirement;if(leases!==0)throw Error('lease retained');device.destroy();}})();
  let timer=0;const done=await Promise.race([cleanup.then(()=>true,()=>false),new Promise<boolean>(resolve=>{timer=window.setTimeout(()=>resolve(false),3000);})]);clearTimeout(timer);
  output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message+(done?'':' (cleanup pending)');button.disabled=!done;}
})();};
