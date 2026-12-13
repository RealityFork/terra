import {createWorldGiMultiRangeOwner} from '../src/terra/gi/world/geometry/world-gi-bvh-multi-owner.ts';
import {WORLD_GI_MULTI_TRAVERSAL_WGSL,WORLD_GI_MULTI_STATE_BYTES} from '../src/terra/gi/world/geometry/world-gi-bvh-multi-traversal.ts';
import {encodeWorldGiMultiRangeBatch} from '../src/terra/gi/world/geometry/world-gi-bvh-multi-encoder.ts';
import {WORLD_GI_COLOR_EMISSIVE_TRACE_WGSL} from '../src/terra/gi/world/world-gi-color-emissive-trace.ts';
import {WORLD_GI_COLOR_EMISSIVE_SHADE_WGSL} from '../src/terra/gi/world/world-gi-color-emissive-bounce.ts';
import {createWorldGiMetallicBindings} from '../src/terra/gi/world/world-gi-metallic-material.ts';
import {worldGiTexturedFixture} from './terra-world-gi-textured-fixture.ts';
import {parseGLB} from '../src/terra/gltf/glb.ts';
import {resolveGltfMaterialDescriptors} from '../src/terra/gltf/materials/gltf-materials.ts';
import {createWorldGiSurfaceBindings} from '../src/terra/gi/world/world-gi-surface-material-bindings.ts';

const output=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
button.onclick=()=>{button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';void(async()=>{
 let device:GPUDevice|undefined,owner:ReturnType<typeof createWorldGiMultiRangeOwner>|undefined,status='fail',message='',leases=0;
 const abort=new AbortController(),buffers:GPUBuffer[]=[],textures:GPUTexture[]=[],resources:Array<{destroy():void}>=[],encodings:Array<{disposeAfterFence():void}>=[],pending=new Set<Promise<unknown>>(),errors:string[]=[];
 const deadline=performance.now()+45000;
 async function wait<T>(promise:Promise<T>,label:string):Promise<T>{pending.add(promise);void promise.then(()=>pending.delete(promise),()=>pending.delete(promise));let timer=0;const ms=deadline-performance.now();if(ms<=0)throw Error(label+' deadline');
  try{return await Promise.race([promise,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(Error(label+' timeout')),ms);})]);}finally{clearTimeout(timer);}}
 try{
  const adapter=navigator.gpu?await wait(navigator.gpu.requestAdapter(),'adapter'):null;if(!adapter){status='skip';message='WebGPU unavailable';return;}
  const opening=adapter.requestDevice();try{device=await wait(opening,'device');}catch(e){void opening.then(d=>d.destroy(),()=>undefined);throw e;}const d=device;
  d.addEventListener('uncapturederror',e=>errors.push(e.error.message));void d.lost.then(x=>{if(x.reason!=='destroyed')errors.push(x.message);},e=>errors.push(String(e)));
  const buffer=(size:number,usage:GPUBufferUsageFlags,data?:ArrayBuffer)=>{const b=d.createBuffer({size,usage,mappedAtCreation:!!data});buffers.push(b);if(data){new Uint8Array(b.getMappedRange()).set(new Uint8Array(data));b.unmap();}return b;};
  const source={geometries:[
   {geometryId:0,primitiveId:0,materialId:1,doubleSided:false,positions:new Float32Array([5,0,0,6,0,0,5,1,0,-1,-1,0,1,-1,0,0,1,0]),indices:new Uint32Array([0,1,2,3,4,5])},
   {geometryId:1,primitiveId:1,materialId:0,doubleSided:true,positions:new Float32Array([.5,-.5,.25,.5,.5,.25,.5,0,.75]),indices:new Uint32Array([0,1,2])}],
   instances:[{instanceId:0,geometryId:0,model:identity(),inverseModel:identity()},{instanceId:1,geometryId:1,model:identity(),inverseModel:identity()}],excludedBlendDraws:0,maskDraws:0};
  owner=createWorldGiMultiRangeOwner(d,{maxBytes:1_000_000,sceneReservedBytes:1000,maxPackedBytes:100000,maxRanges:4,maxGpuBuffers:21,retainSource:()=>{leases++;return {release(){leases--;}};}});
  const scene=await wait(owner.prepare(source,{maxBytes:100000,maxTriangles:1,maxInstances:8,maxNodeBufferBytes:100000,leafSize:1},{generation:4,isCurrent:()=>true,signal:abort.signal}),'owner');
  if(!scene.plan.plannedComplete||scene.entries.length!==3||leases!==1)throw Error('coverage mismatch');
  const white=d.createTexture({size:[1,1],format:'rgba8unorm',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});textures.push(white);
  d.queue.writeTexture({texture:white},new Uint8Array([255,255,255,255]),{bytesPerRow:4},[1,1]);
  const texture=d.createTexture({size:[4,1],format:'rgba8unorm-srgb',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});textures.push(texture);
  d.queue.writeTexture({texture},new Uint8Array([128,64,32,255,64,128,64,255,192,64,128,255,32,32,32,255]),{bytesPerRow:16},[4,1]);
  const sampler=d.createSampler({magFilter:'nearest',minFilter:'nearest',addressModeU:'repeat'});
  const document=structuredClone(parseGLB(worldGiTexturedFixture(undefined,{donorMaterial:true})).json) as any;document.materials[1].emissiveFactor=[.5,.25,.125];
  const materials=resolveGltfMaterialDescriptors(document,1,{textureTransformHandling:'external'}).materials;
  const opts={uv0:true,uv1:false,emissiveStrength:1,baseMip:0,emissiveMip:0,textures:new Map([[0,{view:texture.createView(),sampler,colorSpace:'srgb' as const}]]),whiteFallback:{view:white.createView(),sampler}};
  const bridge=createWorldGiSurfaceBindings(d,materials[0]!,opts);
  if(bridge.state!=='ready')throw Error(bridge.reason);resources.push(bridge);
  const donor=createWorldGiSurfaceBindings(d,materials[1]!,{...opts,layout:bridge.layout});
  if(donor.state!=='ready')throw Error(donor.reason);resources.push(donor);
  const metallic=createWorldGiMetallicBindings(d,materials[0]!,{uv0:true,mip:0,textures:new Map(),whiteFallback:{view:white.createView(),sampler}});if(metallic.state!=='ready')throw Error(metallic.reason);resources.push(metallic);const metalGroup=metallic.group;
  const uv=new Float32Array([.125,.5,.125,.5,.125,.5,.375,.5,.375,.5,.375,.5,.125,.5,.125,.5,.125,.5]);
  const geo=new Uint32Array([0,0,0,2,6,1,0,0,1,6,6,1,3,0,0,0]),indices=new Uint32Array([0,1,2,3,4,5,0,1,2]);
  const uvBuffer=buffer(uv.byteLength,GPUBufferUsage.STORAGE,uv.buffer),geoBuffer=buffer(geo.byteLength,GPUBufferUsage.STORAGE,geo.buffer),indexBuffer=buffer(indices.byteLength,GPUBufferUsage.STORAGE,indices.buffer);
  const colors=new Float32Array([...Array(3).fill([1,1,1,1]).flat(),...Array(3).fill([.5,1,.25,1]).flat(),...Array(3).fill([1,1,1,1]).flat()]),colorBuffer=buffer(colors.byteLength,GPUBufferUsage.STORAGE,colors.buffer);
  d.pushErrorScope('validation');
  const module=d.createShaderModule({code:WORLD_GI_COLOR_EMISSIVE_TRACE_WGSL}),traceModule=d.createShaderModule({code:WORLD_GI_MULTI_TRAVERSAL_WGSL}),shadeModule=d.createShaderModule({code:WORLD_GI_COLOR_EMISSIVE_SHADE_WGSL});
  for(const m of [module,traceModule,shadeModule]){const info=await wait(m.getCompilationInfo(),'compile');const issues=info.messages.filter(x=>x.type==='error');if(issues.length)throw Error(issues.map(x=>x.message).join(' | '));}
  const bvhLayout=d.createBindGroupLayout({entries:Array.from({length:7},(_,binding)=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage' as const}}))});
  const stateLayout=d.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},{binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform'}}]});
  const workLayout=d.createBindGroupLayout({entries:[...[0,1,2].map(binding=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage' as const}})),{binding:3,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform' as const}}]});
  const shadeLayout=d.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}}, ...[1,2,3,5].map(binding=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage' as const}})),{binding:4,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform'}}]});
  const traceLayout=d.createPipelineLayout({bindGroupLayouts:[bvhLayout,stateLayout]}),bounceLayout=d.createPipelineLayout({bindGroupLayouts:[bridge.layout,workLayout]}),shadePipelineLayout=d.createPipelineLayout({bindGroupLayouts:[bridge.layout,shadeLayout,metallic.layout]});
  const pipeline=async(layout:GPUPipelineLayout,shader:GPUShaderModule,entryPoint:string)=>await wait(d.createComputePipelineAsync({layout,compute:{module:shader,entryPoint}}),entryPoint);
  const init=await pipeline(traceLayout,traceModule,'terraMultiInit'),trace=await pipeline(traceLayout,traceModule,'terraMultiTrace');
  const prepare=await pipeline(bounceLayout,module,'terraMultiBouncePreparePrimary'),shadow=await pipeline(bounceLayout,module,'terraMultiBouncePrepareShadow'),finish=await pipeline(bounceLayout,module,'terraMultiTexturedBounceFinish');
  const donorPipeline=await pipeline(shadePipelineLayout,shadeModule,'terraWorldDonorMaterial'),receiverPipeline=await pipeline(shadePipelineLayout,shadeModule,'terraWorldReceiverMaterial');
  const encoder=d.createCommandEncoder(),reads:GPUBuffer[]=[];
  const cases=[{name:'on',light:[0,0,1],power:4,reverse:false,skip:false},{name:'reverse',light:[0,0,1],power:4,reverse:true,skip:false},{name:'off',light:[0,0,1],power:0,reverse:false,skip:false},{name:'blocked',light:[Math.SQRT1_2,0,Math.SQRT1_2],power:4,reverse:false,skip:false},{name:'missing',light:[0,0,1],power:4,reverse:false,skip:true},{name:'zeroCos',light:[1,0,0],power:4,reverse:false,skip:false}];
  for(const c of cases){
   const data=new Float32Array(36);data.set([0,0,1,0,0,0,-1,0,.125,.5,0,0,0,0,-1,0]);data.set([.5,1,.25,1],28);
   const record=buffer(144,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC,data.buffer);
   const old=new Uint32Array(WORLD_GI_MULTI_STATE_BYTES/4);old.set([2,2,0,1]);
   const primary=buffer(old.byteLength,GPUBufferUsage.STORAGE,old.buffer),shadowState=buffer(old.byteLength,GPUBufferUsage.STORAGE,old.buffer);
   const params=new ArrayBuffer(64),u=new Uint32Array(params),f=new Float32Array(params);u[0]=1;f.set(c.light,4);f.set([c.power,c.power,c.power],8);f[12]=.001;f[13]=10;
   const uniform=buffer(64,GPUBufferUsage.UNIFORM,params),read=buffer(144,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ);reads.push(read);
   const group=d.createBindGroup({layout:workLayout,entries:[{binding:0,resource:{buffer:record}},{binding:1,resource:{buffer:primary}},{binding:2,resource:{buffer:shadowState}},{binding:3,resource:{buffer:uniform}}]});
   const dispatch=(p:GPUComputePipeline)=>{const pass=encoder.beginComputePass();pass.setPipeline(p);pass.setBindGroup(0,bridge.group);pass.setBindGroup(1,group);pass.dispatchWorkgroups(1);pass.end();};
   const traverse=(state:GPUBuffer)=>encodings.push(encodeWorldGiMultiRangeBatch(d,encoder,{plan:scene.plan,entries:c.reverse?[...scene.entries].reverse():scene.entries,initPipeline:init,tracePipeline:trace,bvhLayout,stateLayout,state,rayCount:1,maxDispatches:4,maxParamsBytes:96,isCurrent:()=>true}));
   dispatch(prepare);traverse(primary);dispatch(shadow);if(!c.skip)traverse(shadowState);dispatch(finish);
   const groups=[0,1].map(materialId=>{const p=new ArrayBuffer(32),u=new Uint32Array(p),f=new Float32Array(p);u[0]=1;u[1]=2;u[2]=materialId;f.set([c.power,c.power,c.power],4);
    const params=buffer(32,GPUBufferUsage.UNIFORM,p);return d.createBindGroup({layout:shadeLayout,entries:[
     {binding:0,resource:{buffer:record}},{binding:1,resource:{buffer:uvBuffer}},{binding:2,resource:{buffer:geoBuffer}},{binding:3,resource:{buffer:indexBuffer}},{binding:4,resource:{buffer:params}},{binding:5,resource:{buffer:colorBuffer}}]});});
   const shade=(pipeline:GPUComputePipeline,id:number)=>{const pass=encoder.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(0,id===0||('wrong' in c&&c.wrong)?bridge.group:donor.group);pass.setBindGroup(1,groups[id]!);pass.setBindGroup(2,metalGroup);pass.dispatchWorkgroups(1);pass.end();};
   for(const id of [0,1])shade(donorPipeline,id);for(const id of [0,1])shade(receiverPipeline,id);
   encoder.copyBufferToBuffer(record,0,read,0,144);
  }
  d.queue.submit([encoder.finish()]);const values:number[][]=[],hitIds:number[][]=[];
  for(const read of reads){await wait(read.mapAsync(GPUMapMode.READ),'readback');const data=read.getMappedRange().slice(0);values.push(Array.from(new Float32Array(data).slice(16,20)));hitIds.push(Array.from(new Uint32Array(data).slice(20,24)));read.unmap();}
  const validation=await wait(d.popErrorScope(),'validation');if(validation)throw Error(validation.message);
  const srgb=(n:number)=>{const x=n/255;return x<=.04045?x/12.92:((x+.055)/1.055)**2.4;};
  const receiver=[srgb(64)*.8*.5,srgb(128)*.7,srgb(64)*.6*.25],emission=[.5,.25,.125],donorColor=[.5,1,.25],donorBase=[srgb(64)*.2,srgb(128)*.9,srgb(64)*.3];
  const expected=receiver.map((x,i)=>x*(emission[i]!+donorBase[i]!*donorColor[i]!*4/Math.PI)),emissionOnly=receiver.map((x,i)=>x*emission[i]!);
  const close=(v:number[],expected:number[])=>v[3]===1&&expected.every((x,j)=>Math.abs(x-v[j]!)<.001);
  if(!close(values[0]!,expected)||!close(values[1]!,expected)||[2,3,5].some(i=>!close(values[i]!,emissionOnly))||values[4]![3]!==2||values[4]!.slice(0,3).some(x=>x!==0))
   throw Error('trace/material controls failed '+JSON.stringify({values,expected,emissionOnly}));
  if(hitIds[0]![0]!==0||hitIds[0]![1]!==1)throw Error('original donor triangle ID not preserved '+JSON.stringify(hitIds));
  await wait(d.queue.onSubmittedWorkDone(),'fence');if(errors.length)throw Error(errors.join(' | '));
  status='pass';message=JSON.stringify({values,hitIds,expected,emissionOnly,scope:'synthetic actual three-range trace and material shade, nonzero original triangle ID, one ray, no full-scene GI or performance claim'});
 }catch(e){message=String(e instanceof Error?e.stack??e.message:e);}
 finally{abort.abort();const retirement=owner?.dispose();const cleanup=(async()=>{await Promise.allSettled([...pending]);if(device){try{await device.queue.onSubmittedWorkDone();}catch{await device.lost.catch(()=>undefined);}for(const e of encodings)e.disposeAfterFence();for(const r of resources)r.destroy();for(const b of buffers)b.destroy();for(const t of textures)t.destroy();await retirement;if(leases!==0)throw Error('lease retained');device.destroy();}})();let timer=0;
  const settled=await Promise.race([cleanup.then(()=>true,()=>false),new Promise<boolean>(resolve=>{timer=window.setTimeout(()=>resolve(false),3000);})]);clearTimeout(timer);output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message+(settled?'':' (cleanup pending)');button.disabled=!settled;}
})();};
