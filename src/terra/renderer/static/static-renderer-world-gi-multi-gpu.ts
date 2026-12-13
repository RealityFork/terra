import { WORLD_GI_MULTI_BOUNCE_WGSL } from '../../gi/world/world-gi-multi-bounce.ts';
import { createStaticWorldGiTemporal } from './static-renderer-world-gi-temporal.ts';
import { WORLD_GI_MULTI_TEXTURED_BOUNCE_WGSL } from '../../gi/world/world-gi-multi-textured-bounce.ts';
import { WORLD_GI_COLOR_EMISSIVE_TRACE_WGSL } from '../../gi/world/world-gi-color-emissive-trace.ts';
import { WORLD_GI_COLOR_EMISSIVE_SHADE_WGSL } from '../../gi/world/world-gi-color-emissive-bounce.ts';
import { WORLD_GI_MULTI_MATERIAL_SHADE_WGSL, validateWorldGiMaterialBatches } from '../../gi/world/world-gi-multi-material-bounce.ts';
import { createWorldGiMetallicBindings, WORLD_GI_METALLIC_MULTI_MATERIAL_SHADE_WGSL, type WorldGiLinearMrBinding } from '../../gi/world/world-gi-metallic-material.ts';
import type { WorldGiSurfaceTextureBinding } from '../../gi/world/world-gi-surface-material-bindings.ts';
import { WORLD_GI_MULTI_TRAVERSAL_WGSL } from '../../gi/world/geometry/world-gi-bvh-multi-traversal.ts';
import { WORLD_GI_BVH_REASON_DIAGNOSTIC_WGSL } from '../../gi/world/geometry/world-gi-bvh-reason-diagnostics.ts';
import { summarizeWorldGiReasons } from '../../gi/world/world-gi-reason-summary.ts';
import { encodeWorldGiMultiRangeBatch } from '../../gi/world/geometry/world-gi-bvh-multi-encoder.ts';
import { createWorldGiPersistentRanges } from '../../gi/world/geometry/world-gi-bvh-multi-persistent.ts';
import { createWorldGiSurfaceBindings } from '../../gi/world/world-gi-surface-material-bindings.ts';
import type { WorldGiMultiGpuSnapshot } from '../../gi/world/geometry/world-gi-bvh-multi-owner.ts';
import type { GltfMaterialDescriptor } from '../../gltf/materials/gltf-materials.ts';
import type { TerraWorldGiGpuDiagnostics } from './static-renderer-world-gi-gpu.ts';

/** Two complete range traversals per frame, one staging slot, at most two
 * in-flight frames. This factor-only slice never treats incomplete as a miss. */
export async function createStaticWorldGiMultiGpu(device:GPUDevice,o:{
 snapshot:WorldGiMultiGpuSnapshot;material:GltfMaterialDescriptor;records:Float32Array;
 whiteView:GPUTextureView;whiteSampler:GPUSampler;rasterLayout:GPUBindGroupLayout;directBytes:number;
 textured?:{uv:Float32Array;indices:Uint32Array;geometry:Uint32Array;materials:readonly {id:number;material:GltfMaterialDescriptor;texture:WorldGiSurfaceTextureBinding|null;emissiveTexture?:WorldGiSurfaceTextureBinding|null;metallicTexture?:WorldGiLinearMrBinding|null}[];metallicApproximation?:true;colorEmission?:{colors:Float32Array}};
 temporal?:{readonly maxFrames:number};
 /** Cancellable non-temporal setup closes GPU error scopes before every await. */
 scopedSetup?:true;
 /** Reuse immutable per-range bindings across frames; caller reserves their lifetime. */
 persistentRanges?:true;
 /** Sample detailed traversal failures asynchronously; caller reserves staging. */
 reasonDiagnostics?:true;
 isCurrent:()=>boolean;waitForRetirement:()=>Promise<void>;raceDeviceLoss:<T>(p:Promise<T>)=>Promise<T>;
}) {
 const stride=o.textured?.colorEmission?36:o.textured?28:20,count=o.records.length/stride,ranges=o.snapshot.entries.length;
 if(!(o.records instanceof Float32Array)||!Number.isSafeInteger(count)||count<1||count>128||
    !Array.from(o.records).every(Number.isFinite)||ranges<1||ranges>(o.persistentRanges?1024:16)||!o.isCurrent()||
    device.limits.maxBindGroups<2||device.limits.maxStorageBuffersPerShaderStage<8)throw Error('Invalid multi-range world GI GPU setup');
 if(o.scopedSetup&&o.temporal)throw Error('Scoped preparation requires non-temporal world GI');
 if(o.textured?.colorEmission&&o.temporal)throw Error('Color/emission world GI does not support temporal accumulation');
 if(o.persistentRanges&&(!o.scopedSetup||o.temporal))throw Error('Persistent ranges require scoped non-temporal setup');
 if(o.textured)validateWorldGiMaterialBatches(o.textured.geometry,o.records,o.textured.materials.map(item=>item.id),stride as 28|36);
 // The caller owns the validated immutable source snapshot and its aggregate budget.
 if(o.textured?.colorEmission && (!o.textured.metallicApproximation || !(o.textured.colorEmission.colors instanceof Float32Array) ||
    o.textured.colorEmission.colors.length!==o.textured.uv.length*2 || o.textured.colorEmission.colors.byteLength>Math.min(device.limits.maxBufferSize,device.limits.maxStorageBufferBindingSize)))
  throw Error('Invalid world GI color snapshot');
 if(o.textured?.metallicApproximation && (!o.scopedSetup || device.limits.maxBindGroups<3))throw Error('Metallic approximation requires scoped setup and three bind groups');
 const owned:GPUBuffer[]=[],retirements=new Set<Promise<void>>();
 const metallicBindings:Array<Extract<ReturnType<typeof createWorldGiMetallicBindings>,{state:'ready'}>>=[];
 const extraBindings:Array<Extract<ReturnType<typeof createWorldGiSurfaceBindings>,{state:'ready'}>>=[];
 let binding:ReturnType<typeof createWorldGiSurfaceBindings>|undefined,submitted=false,disposed=false,busy=false,inflight=0;
 let persistent:ReturnType<typeof createWorldGiPersistentRanges>|undefined;
 let pending:Promise<void>|undefined,disposeTask:Promise<void>|undefined,frameId=0,dropped=0;
 let temporal:Awaited<ReturnType<typeof createStaticWorldGiTemporal>>|undefined,temporalFrame=0,priorLight:readonly number[]|undefined;
 let lastObservedFrameId:number|null=null,lastObservedInvalidSamples:number|null=null,fault:string|null=null;
 let diagnostics:TerraWorldGiGpuDiagnostics={coverage:'unknown',frameId:null,invalidSamples:null,droppedSamples:0,lastObservedFrameId,lastObservedInvalidSamples,reason:'No frame sampled'};
 const onGpuError=()=>{fault='Uncaptured WebGPU error during multi-range world GI';diagnostics={coverage:'incomplete',frameId,invalidSamples:null,droppedSamples:dropped,lastObservedFrameId,lastObservedInvalidSamples,reason:fault};};
 device.addEventListener('uncapturederror',onGpuError);
 const dispose=()=>disposeTask??=(async()=>{
  if(disposed)return;
  disposed=true;
  if(submitted)await o.waitForRetirement();
  await Promise.allSettled([...retirements]);if(pending)await pending.catch(()=>undefined);
  await temporal?.dispose();
  persistent?.disposeAfterFence();
  if(binding?.state==='ready')try{binding.destroy();}catch{}
  for(const extra of extraBindings)try{extra.destroy();}catch{}
  for(const metallic of metallicBindings)try{metallic.destroy();}catch{}
  for(const b of owned)try{b.destroy();}catch{}
  device.removeEventListener('uncapturederror',onGpuError);disposed=true;
 })();
 try{
  let shortScopeCount=0;
  const openShortScopes=()=>{try{device.pushErrorScope('validation');shortScopeCount++;device.pushErrorScope('out-of-memory');shortScopeCount++;}
   catch(error){while(shortScopeCount){shortScopeCount--;try{void device.popErrorScope().catch(()=>undefined);}catch{}}throw error;}};
  const drainShortScopes=async()=>{const popped:Promise<GPUError|null>[]=[];
   while(shortScopeCount){shortScopeCount--;try{popped.push(device.popErrorScope());}catch(error){popped.push(Promise.reject(error));}}
   const results=await o.raceDeviceLoss(Promise.allSettled(popped));for(const result of results){if(result.status==='rejected')throw result.reason;if(result.value)throw result.value;}};
  if(o.scopedSetup)openShortScopes();else{device.pushErrorScope('validation');device.pushErrorScope('out-of-memory');}
  let failure:unknown;
  let setup:{work:GPUBuffer;primary:GPUBuffer;shadow:GPUBuffer;params:GPUBuffer;output:GPUBuffer;staging:GPUBuffer;direct:GPUBuffer;
   rasterGroup:GPUBindGroup; bounceGroup:GPUBindGroup;materialGroup:GPUBindGroup;reasonStaging?:GPUBuffer;
   primaryPipeline:GPUComputePipeline;shadowPipeline:GPUComputePipeline;finishPipeline:GPUComputePipeline;
   initPipeline:GPUComputePipeline;tracePipeline:GPUComputePipeline;bvhLayout:GPUBindGroupLayout;stateLayout:GPUBindGroupLayout;
   shade?:{donor:GPUComputePipeline;receiver:GPUComputePipeline;geometryCount:number;batches:readonly {id:number;params:GPUBuffer;group:GPUBindGroup;materialGroup:GPUBindGroup;metallicGroup?:GPUBindGroup}[]}}|undefined;
  try{
   const first=o.textured?.materials[0];
   if(o.textured && (!first||!o.textured.uv.length||!o.textured.indices.length||!o.textured.geometry.length))
    throw Error('Invalid multi-range textured metadata');
   const surfaceTextures=(description:NonNullable<typeof o.textured>['materials'][number])=>{
    const result=new Map<number,WorldGiSurfaceTextureBinding>();
    const base=description.material.textures.baseColor,emissive=description.material.textures.emissive;
    if(base){if(!description.texture)throw Error('Missing material base texture');result.set(base.index,description.texture);}
    else if(description.texture)throw Error('Unexpected material base texture');
    if(emissive){if(!description.emissiveTexture)throw Error('Missing material emissive texture');
     const existing=result.get(emissive.index);if(existing&&(existing.view!==description.emissiveTexture.view||existing.sampler!==description.emissiveTexture.sampler))throw Error('Conflicting surface texture identity');
     result.set(emissive.index,description.emissiveTexture);
    }else if(description.emissiveTexture)throw Error('Unexpected material emissive texture');
    return result;
   };
   binding=createWorldGiSurfaceBindings(device,first?.material??o.material,{uv0:!!o.textured,uv1:false,emissiveStrength:1,baseMip:0,emissiveMip:0,
    textures:first?surfaceTextures(first):new Map(),whiteFallback:{view:o.whiteView,sampler:o.whiteSampler}});
   if(binding.state!=='ready')throw Error(binding.reason);
   const bounceLayout=device.createBindGroupLayout({entries:[
    {binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},
    {binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},
    {binding:2,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},
    {binding:3,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform',minBindingSize:64}},
   ]});
   const bvhLayout=device.createBindGroupLayout({entries:Array.from({length:7},(_,binding)=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage' as const}}))});
   const stateLayout=device.createBindGroupLayout({entries:[
    {binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},
    {binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform',minBindingSize:32}},
   ]});
   const bounceShader=device.createShaderModule({code:o.textured?.colorEmission?WORLD_GI_COLOR_EMISSIVE_TRACE_WGSL:o.textured?WORLD_GI_MULTI_TEXTURED_BOUNCE_WGSL:WORLD_GI_MULTI_BOUNCE_WGSL,label:'Terra multi-range bounce'});
   const traceShader=device.createShaderModule({code:o.reasonDiagnostics?WORLD_GI_BVH_REASON_DIAGNOSTIC_WGSL:WORLD_GI_MULTI_TRAVERSAL_WGSL,label:'Terra multi-range trace'});
   if(o.scopedSetup)await drainShortScopes();
   for(const shader of [bounceShader,traceShader]){const info=await o.raceDeviceLoss(shader.getCompilationInfo());const errors=info.messages.filter(x=>x.type==='error');if(errors.length)throw Error(errors.map(x=>x.message).join('; '));}
   if(o.scopedSetup)openShortScopes();
   const bouncePipelineLayout=device.createPipelineLayout({bindGroupLayouts:[binding.layout,bounceLayout]});
   const tracePipelineLayout=device.createPipelineLayout({bindGroupLayouts:[bvhLayout,stateLayout]});
   if(o.scopedSetup)await drainShortScopes();
   const pipeline=(module:GPUShaderModule,layout:GPUPipelineLayout,entryPoint:string)=>o.raceDeviceLoss(device.createComputePipelineAsync({layout,compute:{module,entryPoint}}));
   const [primaryPipeline,shadowPipeline,finishPipeline,initPipeline,tracePipeline]=await Promise.all([
    pipeline(bounceShader,bouncePipelineLayout,'terraMultiBouncePreparePrimary'),pipeline(bounceShader,bouncePipelineLayout,'terraMultiBouncePrepareShadow'),
    pipeline(bounceShader,bouncePipelineLayout,o.textured?'terraMultiTexturedBounceFinish':'terraMultiBounceFinish'),pipeline(traceShader,tracePipelineLayout,'terraMultiInit'),
    pipeline(traceShader,tracePipelineLayout,'terraMultiTrace')]);
   if(!o.isCurrent())throw Error('World GI scene changed');
   if(o.scopedSetup)openShortScopes();
   const make=(size:number,usage:GPUBufferUsageFlags,label:string)=>{const b=device.createBuffer({size,usage,label});owned.push(b);return b;};
   const work=make(o.records.byteLength,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC,'Terra multi GI records');
   const stateUsage=GPUBufferUsage.STORAGE|(o.reasonDiagnostics?GPUBufferUsage.COPY_SRC:0);
   const primary=make(count*112,stateUsage,'Terra multi GI primary states'),shadow=make(count*112,stateUsage,'Terra multi GI shadow states');
   const params=make(64,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST,'Terra multi GI params');
   const output=make(count*16,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC,'Terra multi GI output');
   const staging=make(count*16,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST,'Terra multi GI diagnostics');
   const reasonStaging=o.reasonDiagnostics?make(count*224,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST,'Terra multi GI reason diagnostics'):undefined;
   const direct=make(o.directBytes,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST,'Terra multi GI direct light');
   const copy=new Float32Array(o.records.length);copy.set(o.records);submitted=true;device.queue.writeBuffer(work,0,copy);
   const bounceGroup=device.createBindGroup({layout:bounceLayout,entries:[
    {binding:0,resource:{buffer:work}},{binding:1,resource:{buffer:primary}},{binding:2,resource:{buffer:shadow}},{binding:3,resource:{buffer:params}}]});
   let shade: NonNullable<typeof setup>['shade'];
   if(o.textured){
    const uv=make(o.textured.uv.byteLength,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST,'Terra multi GI original UV');
    const indices=make(o.textured.indices.byteLength,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST,'Terra multi GI original indices');
    const geometry=make(o.textured.geometry.byteLength,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST,'Terra multi GI original geometry');
    const uvCopy=new Float32Array(o.textured.uv.length);uvCopy.set(o.textured.uv);
    const indexCopy=new Uint32Array(o.textured.indices.length);indexCopy.set(o.textured.indices);
    const geometryCopy=new Uint32Array(o.textured.geometry.length);geometryCopy.set(o.textured.geometry);
    device.queue.writeBuffer(uv,0,uvCopy);device.queue.writeBuffer(indices,0,indexCopy);device.queue.writeBuffer(geometry,0,geometryCopy);
    let colors:GPUBuffer|undefined;
    if(o.textured.colorEmission){
     colors=make(o.textured.colorEmission.colors.byteLength,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST,'Terra multi GI original colors');
     const colorCopy=new Float32Array(o.textured.colorEmission.colors.length);colorCopy.set(o.textured.colorEmission.colors);
     device.queue.writeBuffer(colors,0,colorCopy);
    }
    const layout=device.createBindGroupLayout({entries:[
      {binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},
      {binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage'}},
      {binding:2,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage'}},
      {binding:3,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage'}},
      {binding:4,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform',minBindingSize:32}},
      ...(colors?[{binding:5,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage' as const}}]:[]),
    ]});
    if(o.textured.metallicApproximation){
     let metallicLayout:GPUBindGroupLayout|undefined;
     for(const description of o.textured.materials){
      const index=description.material.textures.metallicRoughness?.index;
      const textures=new Map<number,WorldGiLinearMrBinding>();
      if(index!==undefined&&description.metallicTexture)textures.set(index,description.metallicTexture);
      const mr=createWorldGiMetallicBindings(device,description.material,{uv0:true,mip:0,textures,
       whiteFallback:{view:o.whiteView,sampler:o.whiteSampler},...(metallicLayout?{layout:metallicLayout}:{})});
      if(mr.state!=='ready')throw Error(mr.reason);metallicBindings.push(mr);metallicLayout=mr.layout;
     }
    }
    const shader=device.createShaderModule({code:o.textured.colorEmission?WORLD_GI_COLOR_EMISSIVE_SHADE_WGSL:o.textured.metallicApproximation?WORLD_GI_METALLIC_MULTI_MATERIAL_SHADE_WGSL:WORLD_GI_MULTI_MATERIAL_SHADE_WGSL,label:'Terra multi GI material shade'});
    if(o.scopedSetup)await drainShortScopes();
    const info=await o.raceDeviceLoss(shader.getCompilationInfo());const errors=info.messages.filter(x=>x.type==='error');if(errors.length)throw Error(errors.map(x=>x.message).join('; '));
    if(o.scopedSetup)openShortScopes();
    const layoutPipeline=device.createPipelineLayout({bindGroupLayouts:[binding.layout,layout,...(o.textured.metallicApproximation?[metallicBindings[0]!.layout]:[])]});
    if(o.scopedSetup)await drainShortScopes();
    const donor=await pipeline(shader,layoutPipeline,'terraWorldDonorMaterial'),receiver=await pipeline(shader,layoutPipeline,'terraWorldReceiverMaterial');
    if(!o.isCurrent())throw Error('World GI scene changed');
    if(o.scopedSetup)openShortScopes();
    const batches=o.textured.materials.map((description,index)=>{
      let materialGroup=binding!.state==='ready'?binding!.group:undefined;
      if(index>0){
       const extra=createWorldGiSurfaceBindings(device,description.material,{uv0:true,uv1:false,emissiveStrength:1,baseMip:0,emissiveMip:0,
        textures:surfaceTextures(description),whiteFallback:{view:o.whiteView,sampler:o.whiteSampler},layout:binding!.state==='ready'?binding!.layout:undefined});
       if(extra.state!=='ready')throw Error(extra.reason);extraBindings.push(extra);materialGroup=extra.group;
      }
      if(!materialGroup)throw Error('Missing world GI material binding');
      const shadeParams=make(32,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST,'Terra multi GI shade params');
      const group=device.createBindGroup({layout,entries:[
       {binding:0,resource:{buffer:work}},{binding:1,resource:{buffer:uv}},{binding:2,resource:{buffer:geometry}},
       {binding:3,resource:{buffer:indices}},{binding:4,resource:{buffer:shadeParams}},...(colors?[{binding:5,resource:{buffer:colors}}]:[])]});
      return {id:description.id,params:shadeParams,group,materialGroup,...(o.textured!.metallicApproximation?{metallicGroup:metallicBindings[index]!.group}:{})};
    });
    shade={donor,receiver,batches,geometryCount:o.textured.geometry.length/8};
   }
   if(o.persistentRanges)persistent=createWorldGiPersistentRanges(device,{plan:o.snapshot.plan,entries:o.snapshot.entries,
    initPipeline,tracePipeline,bvhLayout,stateLayout,primary,shadow,rayCount:count,maxDispatches:1025,maxParamsBytes:1024*32,isCurrent:o.isCurrent});
   const rasterGroup=device.createBindGroup({layout:o.rasterLayout,entries:[{binding:0,resource:{buffer:output}},{binding:1,resource:{buffer:direct}}]});
   setup={work,primary,shadow,params,output,staging,direct,rasterGroup,bounceGroup,materialGroup:binding.group,...(reasonStaging?{reasonStaging}:{}),
    primaryPipeline,shadowPipeline,finishPipeline,initPipeline,tracePipeline,bvhLayout,stateLayout,...(shade?{shade}:{})};
  }catch(error){failure=error;}
  if(o.scopedSetup){try{await drainShortScopes();}catch(error){failure??=error;}}
  else{const scopes=await o.raceDeviceLoss(Promise.allSettled([device.popErrorScope(),device.popErrorScope()]));
   for(const s of scopes){if(s.status==='rejected')failure??=s.reason;else if(s.value)failure??=s.value;}}
  if(failure||!setup)throw failure??Error('World GI multi-range setup failed');
  if(!o.isCurrent())throw Error('World GI scene changed');
  const s=setup;
  if(o.temporal)temporal=await createStaticWorldGiTemporal(device,{records:s.work,output:s.output,count,stride:(stride / 4) as 5|7,maxFrames:o.temporal.maxFrames,isCurrent:o.isCurrent,raceDeviceLoss:o.raceDeviceLoss,waitForRetirement:o.waitForRetirement});
  if(!o.isCurrent())throw Error('World GI scene changed');
  return {
   get diagnostics():TerraWorldGiGpuDiagnostics{return Object.freeze({...diagnostics});},
   get rasterGroup(){return s.rasterGroup;},
   /** Borrowed buffers; consumers must retire before this owner. */
   get radianceBuffer(){return s.output;},
   get directLightBuffer(){return s.direct;},
   encode(encoder:GPUCommandEncoder,direction:readonly number[],irradiance:readonly number[],packet:Float32Array){
    if(disposed||fault||!o.isCurrent())throw Error(fault??'World GI multi-range owner unavailable');
    if(inflight>=2)throw Error('World GI multi-range in-flight frame capacity exhausted');
    const len=Math.hypot(...direction),values=[...direction,...irradiance];
    if(direction.length!==3||irradiance.length!==3||values.some(x=>!Number.isFinite(x)||!Number.isFinite(Math.fround(x)))||
      !(len>1e-8)||irradiance.some(x=>x<0)||packet.byteLength>o.directBytes)throw Error('Invalid multi-range world GI frame');
    const params=new ArrayBuffer(64);new Uint32Array(params,0,4).set([count,0,0,0]);const f=new Float32Array(params);
    f.set(direction.map(x=>x/len),4);f.set(irradiance,8);f.set([0.001,10000],12);
    const light=new Float32Array(packet.length);light.set(packet);submitted=true;
    device.queue.writeBuffer(s.params,0,params);device.queue.writeBuffer(s.direct,0,light);
    const signature=[...direction.map(x=>Math.fround(x/len)),...irradiance.map(Math.fround)];
    const reset=!priorLight||signature.some((value,index)=>!Object.is(value,priorLight![index]));
    const temporalIndex=reset?0:Math.min(temporalFrame,65535);
    temporal?.before(encoder,temporalIndex,reset);
    const phase=(pipeline:GPUComputePipeline)=>{const pass=encoder.beginComputePass();pass.setPipeline(pipeline);
      pass.setBindGroup(0,s.materialGroup);pass.setBindGroup(1,s.bounceGroup);pass.dispatchWorkgroups(Math.ceil(count/64));pass.end();};
    const opts=(state:GPUBuffer)=>({plan:o.snapshot.plan,entries:o.snapshot.entries,initPipeline:s.initPipeline,tracePipeline:s.tracePipeline,
      bvhLayout:s.bvhLayout,stateLayout:s.stateLayout,state,rayCount:count,maxDispatches:17,maxParamsBytes:16*32,isCurrent:o.isCurrent});
    const batches:Array<ReturnType<typeof encodeWorldGiMultiRangeBatch>>=[];
    const freeBatches=()=>{for(const batch of batches)try{batch.disposeAfterFence();}catch{/* device lost */}};
    const sample=!busy,id=++frameId;if(sample)busy=true;else dropped++;
    try{
      phase(s.primaryPipeline);if(persistent)persistent.encode(encoder,'primary');else batches.push(encodeWorldGiMultiRangeBatch(device,encoder,opts(s.primary)));
      phase(s.shadowPipeline);if(persistent)persistent.encode(encoder,'shadow');else batches.push(encodeWorldGiMultiRangeBatch(device,encoder,opts(s.shadow)));phase(s.finishPipeline);
      if(s.shade){
       for(const batch of s.shade.batches){const q=new ArrayBuffer(32);new Uint32Array(q,0,4).set([count,s.shade.geometryCount,batch.id,0]);
        new Float32Array(q).set(irradiance,4);device.queue.writeBuffer(batch.params,0,q);}
       const shadePass=(pipeline:GPUComputePipeline,batch:typeof s.shade.batches[number])=>{const pass=encoder.beginComputePass();pass.setPipeline(pipeline);
        pass.setBindGroup(0,batch.materialGroup);pass.setBindGroup(1,batch.group);if(batch.metallicGroup)pass.setBindGroup(2,batch.metallicGroup);pass.dispatchWorkgroups(Math.ceil(count/64));pass.end();};
       for(const batch of s.shade.batches)shadePass(s.shade.donor,batch);
       for(const batch of s.shade.batches)shadePass(s.shade.receiver,batch);
      }
      if(sample&&s.reasonStaging){encoder.copyBufferToBuffer(s.primary,0,s.reasonStaging,0,count*112);encoder.copyBufferToBuffer(s.shadow,0,s.reasonStaging,count*112,count*112);}
      if(temporal){temporal.after(encoder);if(sample)encoder.copyBufferToBuffer(s.output,0,s.staging,0,count*16);}
      else for(let i=0;i<count;i++){encoder.copyBufferToBuffer(s.work,i*stride*4+64,s.output,i*16,16);
       if(sample)encoder.copyBufferToBuffer(s.work,i*stride*4+64,s.staging,i*16,16);}
    }catch(error){freeBatches();if(sample)busy=false;
      diagnostics={coverage:'incomplete',frameId:id,invalidSamples:null,droppedSamples:dropped,lastObservedFrameId,lastObservedInvalidSamples,reason:'GPU command encoding failed'};throw error;}
    diagnostics={coverage:'unknown',frameId:id,invalidSamples:null,droppedSamples:dropped,lastObservedFrameId,lastObservedInvalidSamples,reason:sample?'GPU status pending':'Diagnostic sample dropped'};
    let done=false;
    return {
     submitted(){
      if(done)return;done=true;inflight++;
      if(temporal){priorLight=signature;temporalFrame=Math.min(temporalIndex+1,65535);}
      const retirement=o.waitForRetirement().then(()=>{try{freeBatches();}finally{inflight--;}});
      retirements.add(retirement);void retirement.then(()=>retirements.delete(retirement),()=>retirements.delete(retirement));
      if(!sample)return;
      const task=(async()=>{try{
       await o.raceDeviceLoss(s.staging.mapAsync(GPUMapMode.READ));let invalid=0;let statuses:Float32Array;
       try{const v=new Float32Array(s.staging.getMappedRange());statuses=new Float32Array(v);for(let i=0;i<count;i++)if(v[i*4+3]!==0&&v[i*4+3]!==1)invalid++;}finally{s.staging.unmap();}
       let reasons:ReturnType<typeof summarizeWorldGiReasons>|undefined;
       if(s.reasonStaging){await o.raceDeviceLoss(s.reasonStaging.mapAsync(GPUMapMode.READ));
        try{reasons=summarizeWorldGiReasons(id,statuses,s.reasonStaging.getMappedRange().slice(0),count);}finally{s.reasonStaging.unmap();}}
       if(o.isCurrent()&&!disposed&&!fault){lastObservedFrameId=id;lastObservedInvalidSamples=invalid;
        diagnostics={coverage:frameId===id?(invalid?'incomplete':'complete'):'unknown',frameId,invalidSamples:frameId===id?invalid:null,
         droppedSamples:dropped,lastObservedFrameId,lastObservedInvalidSamples,...(o.reasonDiagnostics?{reasonReport:frameId===id?reasons??null:null}:{}),reason:frameId===id?(invalid?'Ambiguous or incomplete world ray':null):'Latest frame has no diagnostic sample'};}
      }catch(error){if(o.isCurrent()&&!disposed&&frameId===id)diagnostics={coverage:'incomplete',frameId,invalidSamples:null,droppedSamples:dropped,lastObservedFrameId,lastObservedInvalidSamples,reason:error instanceof Error?error.message:String(error)};}
      finally{busy=false;}})();
      pending=task;void task.then(()=>{if(pending===task)pending=undefined;},()=>{if(pending===task)pending=undefined;});
     },
     cancel(){if(done)return;done=true;freeBatches();if(sample)busy=false;},
    };
   },
   dispose,
  };
 }catch(error){await dispose();throw error;}
}
