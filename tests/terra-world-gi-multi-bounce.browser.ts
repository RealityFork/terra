import {createWorldGiMultiRangeOwner} from '../src/terra/gi/world/geometry/world-gi-bvh-multi-owner.ts';
import {WORLD_GI_MULTI_TRAVERSAL_WGSL,WORLD_GI_MULTI_STATE_BYTES} from '../src/terra/gi/world/geometry/world-gi-bvh-multi-traversal.ts';
import {encodeWorldGiMultiRangeBatch} from '../src/terra/gi/world/geometry/world-gi-bvh-multi-encoder.ts';
import {WORLD_GI_MULTI_BOUNCE_WGSL} from '../src/terra/gi/world/world-gi-multi-bounce.ts';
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
   {geometryId:0,primitiveId:0,materialId:0,doubleSided:false,positions:new Float32Array([-1,-1,0,1,-1,0,0,1,0]),indices:new Uint32Array([0,1,2])},
   {geometryId:1,primitiveId:1,materialId:0,doubleSided:true,positions:new Float32Array([.5,-.5,.25,.5,.5,.25,.5,0,.75]),indices:new Uint32Array([0,1,2])}],
   instances:[{instanceId:0,geometryId:0,model:identity(),inverseModel:identity()},{instanceId:1,geometryId:1,model:identity(),inverseModel:identity()}],excludedBlendDraws:0,maskDraws:0};
  owner=createWorldGiMultiRangeOwner(d,{maxBytes:1_000_000,sceneReservedBytes:1000,maxPackedBytes:100000,maxRanges:4,maxGpuBuffers:14,retainSource:()=>{leases++;return {release(){leases--;}};}});
  const scene=await wait(owner.prepare(source,{maxBytes:100000,maxTriangles:1,maxInstances:8,maxNodeBufferBytes:100000,leafSize:1},{generation:4,isCurrent:()=>true,signal:abort.signal}),'owner');
  if(!scene.plan.plannedComplete||scene.entries.length!==2||leases!==1)throw Error('coverage mismatch');
  const white=d.createTexture({size:[1,1],format:'rgba8unorm',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});textures.push(white);
  d.queue.writeTexture({texture:white},new Uint8Array([255,255,255,255]),{bytesPerRow:4},[1,1]);
  const material=resolveGltfMaterialDescriptors({materials:[{pbrMetallicRoughness:{baseColorFactor:[.8,.4,.2,1],metallicFactor:0}}]},0).materials[0]!;
  const bridge=createWorldGiSurfaceBindings(d,material,{uv0:false,uv1:false,emissiveStrength:1,baseMip:0,emissiveMip:0,textures:new Map(),whiteFallback:{view:white.createView(),sampler:d.createSampler()}});
  if(bridge.state!=='ready')throw Error(bridge.reason);resources.push(bridge);
  d.pushErrorScope('validation');
  const module=d.createShaderModule({code:WORLD_GI_MULTI_BOUNCE_WGSL}),traceModule=d.createShaderModule({code:WORLD_GI_MULTI_TRAVERSAL_WGSL});
  for(const m of [module,traceModule]){const info=await wait(m.getCompilationInfo(),'compile');const issues=info.messages.filter(x=>x.type==='error');if(issues.length)throw Error(issues.map(x=>x.message).join(' | '));}
  const bvhLayout=d.createBindGroupLayout({entries:Array.from({length:7},(_,binding)=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage' as const}}))});
  const stateLayout=d.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},{binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform'}}]});
  const workLayout=d.createBindGroupLayout({entries:[...[0,1,2].map(binding=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage' as const}})),{binding:3,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform' as const}}]});
  const traceLayout=d.createPipelineLayout({bindGroupLayouts:[bvhLayout,stateLayout]}),bounceLayout=d.createPipelineLayout({bindGroupLayouts:[bridge.layout,workLayout]});
  const pipeline=async(layout:GPUPipelineLayout,shader:GPUShaderModule,entryPoint:string)=>await wait(d.createComputePipelineAsync({layout,compute:{module:shader,entryPoint}}),entryPoint);
  const init=await pipeline(traceLayout,traceModule,'terraMultiInit'),trace=await pipeline(traceLayout,traceModule,'terraMultiTrace');
  const prepare=await pipeline(bounceLayout,module,'terraMultiBouncePreparePrimary'),shadow=await pipeline(bounceLayout,module,'terraMultiBouncePrepareShadow'),finish=await pipeline(bounceLayout,module,'terraMultiBounceFinish');
  const encoder=d.createCommandEncoder(),reads:GPUBuffer[]=[];
  const cases=[{name:'on',light:[0,0,1],power:4,reverse:false,skip:false},{name:'reverse',light:[0,0,1],power:4,reverse:true,skip:false},{name:'off',light:[0,0,1],power:0,reverse:false,skip:false},{name:'blocked',light:[Math.SQRT1_2,0,Math.SQRT1_2],power:4,reverse:false,skip:false},{name:'missing',light:[0,0,1],power:4,reverse:false,skip:true}];
  for(const c of cases){
   const data=new Float32Array([0,0,1,0,0,0,-1,0,.5,.5,.5,0,0,0,-1,0,0,0,0,0]);
   const record=buffer(80,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC,data.buffer);
   const old=new Uint32Array(WORLD_GI_MULTI_STATE_BYTES/4);old.set([2,2,0,1]);
   const primary=buffer(old.byteLength,GPUBufferUsage.STORAGE,old.buffer),shadowState=buffer(old.byteLength,GPUBufferUsage.STORAGE,old.buffer);
   const params=new ArrayBuffer(64),u=new Uint32Array(params),f=new Float32Array(params);u[0]=1;f.set(c.light,4);f.set([c.power,c.power,c.power],8);f[12]=.001;f[13]=10;
   const uniform=buffer(64,GPUBufferUsage.UNIFORM,params),read=buffer(80,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ);reads.push(read);
   const group=d.createBindGroup({layout:workLayout,entries:[{binding:0,resource:{buffer:record}},{binding:1,resource:{buffer:primary}},{binding:2,resource:{buffer:shadowState}},{binding:3,resource:{buffer:uniform}}]});
   const dispatch=(p:GPUComputePipeline)=>{const pass=encoder.beginComputePass();pass.setPipeline(p);pass.setBindGroup(0,bridge.group);pass.setBindGroup(1,group);pass.dispatchWorkgroups(1);pass.end();};
   const traverse=(state:GPUBuffer)=>encodings.push(encodeWorldGiMultiRangeBatch(d,encoder,{plan:scene.plan,entries:c.reverse?[...scene.entries].reverse():scene.entries,initPipeline:init,tracePipeline:trace,bvhLayout,stateLayout,state,rayCount:1,maxDispatches:3,maxParamsBytes:64,isCurrent:()=>true}));
   dispatch(prepare);traverse(primary);dispatch(shadow);if(!c.skip)traverse(shadowState);dispatch(finish);encoder.copyBufferToBuffer(record,0,read,0,80);
  }
  d.queue.submit([encoder.finish()]);const values:number[][]=[];
  for(const read of reads){await wait(read.mapAsync(GPUMapMode.READ),'readback');values.push(Array.from(new Float32Array(read.getMappedRange().slice(0)).slice(16,20)));read.unmap();}
  const validation=await wait(d.popErrorScope(),'validation');if(validation)throw Error(validation.message);
  const expected=[.8*4*.5/Math.PI,.4*4*.5/Math.PI,.2*4*.5/Math.PI];
  for(const i of [0,1])if(values[i]![3]!==1||expected.some((x,j)=>Math.abs(x-values[i]![j]!)>1e-4))throw Error('visible '+JSON.stringify(values));
  if(values[2]![3]!==1||values[2]!.slice(0,3).some(x=>Math.abs(x)>1e-6)||values[3]![3]!==0||values[4]![3]!==2)throw Error('status mismatch '+JSON.stringify(values));
  await wait(d.queue.onSubmittedWorkDone(),'fence');if(errors.length)throw Error(errors.join(' | '));
  status='pass';message=JSON.stringify({values,expected,scope:'synthetic two-range factor-only bounce, no textures, full-scene GI or performance claim'});
 }catch(e){message=String(e instanceof Error?e.stack??e.message:e);}
 finally{abort.abort();const retirement=owner?.dispose();const cleanup=(async()=>{await Promise.allSettled([...pending]);if(device){try{await device.queue.onSubmittedWorkDone();}catch{await device.lost.catch(()=>undefined);}for(const e of encodings)e.disposeAfterFence();for(const r of resources)r.destroy();for(const b of buffers)b.destroy();for(const t of textures)t.destroy();await retirement;if(leases!==0)throw Error('lease retained');device.destroy();}})();let timer=0;
  const settled=await Promise.race([cleanup.then(()=>true,()=>false),new Promise<boolean>(resolve=>{timer=window.setTimeout(()=>resolve(false),3000);})]);clearTimeout(timer);output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message+(settled?'':' (cleanup pending)');button.disabled=!settled;}
})();};
