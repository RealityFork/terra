import {createWorldGiMultiRangeOwner} from '../src/terra/gi/world/geometry/world-gi-bvh-multi-owner.ts';
import {WORLD_GI_MASK_TEXTURED_MULTI_TRAVERSAL_WGSL} from '../src/terra/gi/world/world-gi-mask-textured-traversal.ts';
import {createWorldGiMaskSceneSource} from '../src/terra/gi/world/geometry/world-gi-bvh-scene-adapter.ts';
import {createWorldGiMaskMaterialResolver} from '../src/terra/gi/world/world-gi-mask-scene-materials.ts';
import {createWorldGiPersistentRanges} from '../src/terra/gi/world/geometry/world-gi-bvh-multi-persistent.ts';
import type {StaticPrimitive,StaticMaterial} from '../src/terra/gltf/gltf-static-mesh.ts';
import {WORLD_GI_MULTI_STATE_BYTES,validateWorldGiMultiRangeManifest} from '../src/terra/gi/world/geometry/world-gi-bvh-multi-traversal.ts';
const output=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
button.onclick=()=>{button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';void(async()=>{
 let device:GPUDevice|undefined,owner:ReturnType<typeof createWorldGiMultiRangeOwner>|undefined,status='fail',message='',leases=0;
 const pending=new Set<Promise<unknown>>(),buffers:GPUBuffer[]=[],textures:GPUTexture[]=[],persistent:Array<ReturnType<typeof createWorldGiPersistentRanges>>=[],errors:string[]=[],abort=new AbortController(),deadline=performance.now()+45000;
 async function wait<T>(p:Promise<T>,label:string){pending.add(p);void p.then(()=>pending.delete(p),()=>pending.delete(p));let timer=0;
  try{return await Promise.race([p,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(Error(label+' timed out')),Math.max(0,deadline-performance.now()));})]);}finally{clearTimeout(timer);}}
 try{
  const adapter=navigator.gpu?await wait(navigator.gpu.requestAdapter(),'adapter'):null;if(!adapter){status='skip';message='WebGPU unavailable';return;}
  const opening=adapter.requestDevice();try{device=await wait(opening,'device');}catch(e){void opening.then(late=>late.destroy(),()=>undefined);throw e;}const d=device;
  d.addEventListener('uncapturederror',e=>errors.push(e.error.message));void d.lost.then(i=>{if(i.reason!=='destroyed')errors.push(i.message);},e=>errors.push(String(e)));
  const primitive=(index:number):StaticPrimitive=>({meshIndex:0,primitiveIndex:index,mode:4,positions:new Float32Array([0,0,0,1,0,0,0,1,0]),normals:null,indices:new Uint32Array([0,1,2]),materialIndex:index,
   attributes:{TEXCOORD_0:{values:new Float64Array([.5,.5,.5,.5,.5,.5]),count:3,componentsPerElement:2,componentType:5126,normalized:false}}});
  const primitives=[primitive(0),primitive(1)];
  const {source,manifest}=createWorldGiMaskSceneSource(primitives.map((p,i)=>({primitive:p,instanceId:11+i,model:identity(),materialId:i,doubleSided:true,alphaMode:i===0?'MASK':'OPAQUE'})));
  const materials:StaticMaterial[]=primitives.map((_,i)=>({baseColorFactor:new Float32Array([1,1,1,1]),metallicFactor:0,roughnessFactor:1,emissiveFactor:new Float32Array(3),alphaMode:i===0?'MASK':'OPAQUE',alphaCutoff:.5,doubleSided:true,
   textureInfos:{baseColor:i===0?{index:0}:null,metallicRoughness:null,normal:null,occlusion:null,emissive:null}}));
  const texture=d.createTexture({size:[1,1],format:'rgba8unorm',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});textures.push(texture);
  d.queue.writeTexture({texture},new Uint8Array([255,255,255,0]),{bytesPerRow:4},[1,1]);
  const textureView=texture.createView(),sampler=d.createSampler({magFilter:'linear',minFilter:'linear'});
  const resolver=createWorldGiMaskMaterialResolver({source,manifest,materials,generation:4,uncertaintyBand:.01,textureForMaterial:()=>({textureView,sampler})});
  owner=createWorldGiMultiRangeOwner(d,{maxBytes:1_000_000,sceneReservedBytes:1000,maxPackedBytes:100000,maxRanges:2,maxGpuBuffers:16,
   resolveMaskRange:resolver,
   retainSource:()=>{leases++;return {release(){leases--;}};}});
  const scene=await wait(owner.prepare(source,{maxBytes:100000,maxTriangles:1,maxInstances:8,maxNodeBufferBytes:100000,leafSize:1},
   {generation:4,isCurrent:()=>true,signal:abort.signal}),'owner');
  const ranges=scene.maskEntries;if(scene.layout!=='mask-mip0'||scene.entries.length!==0||ranges?.length!==2||!scene.plan.plannedComplete)throw Error('two MASK ranges required');validateWorldGiMultiRangeManifest(scene.plan,ranges);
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
  const variants=[{name:'first',order:[0,1]},{name:'reverse',order:[1,0]}] as const;
  const encoder=d.createCommandEncoder(),reads:GPUBuffer[]=[];
  for(const variant of variants){
   const initial=new ArrayBuffer(WORLD_GI_MULTI_STATE_BYTES),f=new Float32Array(initial);f.set([.2,.2,1,.001],20);f.set([0,0,-1,10],24);
   const state=make(initial.byteLength,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC,initial),read=make(initial.byteLength,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST);reads.push(read);
   const passOwner=createWorldGiPersistentRanges(d,{plan:scene.plan,entries:variant.order.map(i=>ranges[i]!),layout:'mask-mip0',initPipeline:init,tracePipeline:trace,
    bvhLayout,stateLayout,primary:state,shadow:state,rayCount:1,maxDispatches:3,maxParamsBytes:64,isCurrent:()=>true});
   persistent.push(passOwner);passOwner.encode(encoder,variant.name==='first'?'primary':'shadow');
   encoder.copyBufferToBuffer(state,0,read,0,initial.byteLength);
  }
  d.queue.submit([encoder.finish()]);const results:Array<{status:number;complete:number;geometry:number;triangle:number;distance:number}>=[];
  for(const read of reads){await wait(read.mapAsync(GPUMapMode.READ),'readback');const data=read.getMappedRange().slice(0),u=new Uint32Array(data),f=new Float32Array(data);
   results.push({status:u[2]!,complete:u[3]!,geometry:u[5]!,triangle:u[7]!,distance:f[12]!});read.unmap();}
  const error=await wait(d.popErrorScope(),'validation');if(error)throw Error(error.message);
  for(const i of [0,1])if(results[i]!.status!==1||results[i]!.complete!==1||(results[i]!.geometry!==1||results[i]!.triangle!==0)||Math.abs(results[i]!.distance-1)>1e-4)throw Error('transparent tie skipped opaque '+JSON.stringify(results));
  await wait(d.queue.onSubmittedWorkDone(),'fence');if(errors.length)throw Error(errors.join(' | '));
  status='pass';message=JSON.stringify({results,scope:'scene material resolver, multi-owner and persistent grouped primary/shadow GPU mip0 traversal; coincident primitives; synthetic scene'});
 }catch(error){message=String(error instanceof Error?error.stack??error.message:error);}
 finally{abort.abort();const retirement=owner?.dispose();const cleanup=(async()=>{await Promise.allSettled([...pending]);if(device){try{await device.queue.onSubmittedWorkDone();}catch{await device.lost.catch(()=>undefined);}
  for(const p of persistent)p.disposeAfterFence();for(const b of buffers)b.destroy();for(const t of textures)t.destroy();await retirement;if(leases!==0)throw Error('lease retained');device.destroy();}})();
  let timer=0;const done=await Promise.race([cleanup.then(()=>true,()=>false),new Promise<boolean>(resolve=>{timer=window.setTimeout(()=>resolve(false),3000);})]);clearTimeout(timer);
  output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message+(done?'':' (cleanup pending)');button.disabled=!done;}
})();};
