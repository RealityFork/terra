import {screenScopedSetup} from '../../renderer/static/static-renderer-screen-scopes.ts';
import {snapshotScreenDiffuseFrame,type ScreenDiffuseFrame} from '../screen/screen-diffuse-frame.ts';
import {SURFEL_GI_CACHE_WGSL} from './surfel-gi-cache-shader.ts';

/** Experimental, static-scene cache for genuine world-ray samples. This is not
 * the complete Webgiya surfel pipeline: ray generation still uses the existing
 * screen grid, and resolve does not perform segment-visibility tests. */
export async function createSurfelGiCache(device:GPUDevice,o:{
 readonly width:number;readonly height:number;readonly recordCount:number;readonly records:GPUBuffer;
 readonly depth:GPUTextureView;readonly normal:GPUTextureView;readonly albedo:GPUTextureView;readonly fallback:GPUTextureView;
 readonly capacity:number;readonly cellSize:number;readonly maxSamples:number;readonly maxAge:number;readonly maxBytes:number;
 readonly isCurrent:()=>boolean;readonly raceDeviceLoss:<T>(p:Promise<T>)=>Promise<T>;readonly waitForRetirement:()=>Promise<void>;
}){
 const safe=(v:number,min:number,max:number)=>Number.isSafeInteger(v)&&v>=min&&v<=max;
 if(!device||!o||!safe(o.width,1,8192)||!safe(o.height,1,8192)||!safe(o.recordCount,1,65535)||
    !safe(o.capacity,64,1048576)||(o.capacity&(o.capacity-1))!==0||
    !Number.isFinite(o.cellSize)||o.cellSize<.01||o.cellSize>10||
    !safe(o.maxSamples,1,65535)||!safe(o.maxAge,1,65535)||!safe(o.maxBytes,1,0x7fffffff)||
    !o.records||o.records.size<o.recordCount*144||(o.records.usage&GPUBufferUsage.STORAGE)===0||
    !o.depth||!o.normal||!o.albedo||!o.fallback||typeof o.isCurrent!=='function'||typeof o.raceDeviceLoss!=='function'||typeof o.waitForRetirement!=='function'||!o.isCurrent())
  throw Error('surfel GI cache: invalid resources or limits');
 const sampleBytes=o.capacity*48,cacheBytes=o.capacity*64,textureBytes=o.width*o.height*8,bytes=sampleBytes+cacheBytes+textureBytes+160;
 if(!Number.isSafeInteger(bytes)||bytes>o.maxBytes||o.width>device.limits.maxTextureDimension2D||o.height>device.limits.maxTextureDimension2D||
    sampleBytes>device.limits.maxStorageBufferBindingSize||cacheBytes>device.limits.maxStorageBufferBindingSize||
    sampleBytes>device.limits.maxBufferSize||cacheBytes>device.limits.maxBufferSize||
    Math.ceil(o.recordCount/64)>device.limits.maxComputeWorkgroupsPerDimension||
    Math.ceil(o.capacity/64)>device.limits.maxComputeWorkgroupsPerDimension||
    Math.ceil(o.width/8)>device.limits.maxComputeWorkgroupsPerDimension||Math.ceil(o.height/8)>device.limits.maxComputeWorkgroupsPerDimension)
  throw Error('surfel GI cache: device or memory limit exceeded');
 let closing=false,pending=false,wrote=false,sequence=0,disposal:Promise<void>|undefined;
 const buffers:GPUBuffer[]=[];let texture:GPUTexture|undefined;
 const dispose=()=>{
  if(pending)throw Error('surfel GI cache frame pending');
  closing=true;return disposal??=(async()=>{if(wrote)await o.waitForRetirement();for(const b of buffers)b.destroy();texture?.destroy();})();
 };
 try{
  const setup=await screenScopedSetup(device,()=>{
   const samples=device.createBuffer({label:'Terra surfel frame samples',size:sampleBytes,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});buffers.push(samples);
   const cache=device.createBuffer({label:'Terra surfel radiance cache',size:cacheBytes,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC});buffers.push(cache);
   const uniform=device.createBuffer({label:'Terra surfel cache params',size:160,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});buffers.push(uniform);
   texture=device.createTexture({label:'Terra surfel GI output',size:[o.width,o.height],format:'rgba16float',usage:GPUTextureUsage.STORAGE_BINDING|GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_SRC});
   const output=texture.createView();
   const common=device.createBindGroupLayout({entries:[
    {binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage'}},
    {binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},
    {binding:2,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},
    {binding:3,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform',minBindingSize:160}},
   ]});
   const textures=device.createBindGroupLayout({entries:[
    {binding:0,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'depth'}},
    ...[1,2,3].map(binding=>({binding,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'unfilterable-float' as const}})),
    {binding:4,visibility:GPUShaderStage.COMPUTE,storageTexture:{access:'write-only',format:'rgba16float'}},
   ]});
   const group=device.createBindGroup({layout:common,entries:[
    {binding:0,resource:{buffer:o.records}},{binding:1,resource:{buffer:samples}},
    {binding:2,resource:{buffer:cache}},{binding:3,resource:{buffer:uniform}},
   ]});
   const textureGroup=device.createBindGroup({layout:textures,entries:[
    {binding:0,resource:o.depth},{binding:1,resource:o.normal},{binding:2,resource:o.albedo},
    {binding:3,resource:o.fallback},{binding:4,resource:output},
   ]});
   const module=device.createShaderModule({label:'Terra experimental surfel cache',code:SURFEL_GI_CACHE_WGSL});
   const updateLayout=device.createPipelineLayout({bindGroupLayouts:[common]});
   const resolveLayout=device.createPipelineLayout({bindGroupLayouts:[common,textures]});
   return {samples,cache,uniform,output,group,textureGroup,module,updateLayout,resolveLayout};
  },o.raceDeviceLoss);
  const info=await o.raceDeviceLoss(setup.module.getCompilationInfo()),errors=info.messages.filter(m=>m.type==='error');
  if(errors.length)throw Error('surfel GI shader: '+errors.map(m=>m.message).join('; '));
  const create=(entryPoint:string)=>o.raceDeviceLoss(device.createComputePipelineAsync({layout:entryPoint==='cacheResolve'?setup.resolveLayout:setup.updateLayout,compute:{module:setup.module,entryPoint}}));
  const [accumulate,integrate,resolve]=await Promise.all([create('cacheAccumulate'),create('cacheIntegrate'),create('cacheResolve')]);
  if(!o.isCurrent())throw Error('surfel GI cache became stale');
  return {bytes,output:setup.output,debugCache:setup.cache,debugTexture:texture!,get frameIndex(){return sequence;},
   encode(encoder:GPUCommandEncoder,frame:ScreenDiffuseFrame,reset:boolean){
    if(closing||pending||!o.isCurrent()||typeof reset!=='boolean')throw Error('surfel GI cache frame unavailable');
    const camera=snapshotScreenDiffuseFrame(frame);
    if(camera.width!==o.width||camera.height!==o.height)throw Error('surfel GI viewport changed');
    const frameIndex=sequence===0xffffffff?1:sequence+1,clear=reset||sequence===0||sequence===0xffffffff;
    const data=new ArrayBuffer(160),floats=new Float32Array(data),ints=new Uint32Array(data);
    floats.set(camera.inverseProjection,0);floats.set(camera.inverseView,16);
    ints.set([o.recordCount,o.capacity,frameIndex,0],32);floats.set([o.cellSize,o.maxSamples,o.maxAge,0],36);
    pending=true;
    try{
     device.queue.writeBuffer(setup.uniform,0,data);
     encoder.clearBuffer(setup.samples);if(clear)encoder.clearBuffer(setup.cache);
     const a=encoder.beginComputePass({label:'Terra surfel sample accumulation'});
     a.setPipeline(accumulate);a.setBindGroup(0,setup.group);a.dispatchWorkgroups(Math.ceil(o.recordCount/64));a.end();
     const b=encoder.beginComputePass({label:'Terra surfel cache integrate'});
     b.setPipeline(integrate);b.setBindGroup(0,setup.group);b.dispatchWorkgroups(Math.ceil(o.capacity/64));b.end();
     const c=encoder.beginComputePass({label:'Terra surfel GI resolve'});
     c.setPipeline(resolve);c.setBindGroup(0,setup.group);c.setBindGroup(1,setup.textureGroup);
     c.dispatchWorkgroups(Math.ceil(o.width/8),Math.ceil(o.height/8));c.end();
     wrote=true;let settled=false;
     return {submitted(){if(!settled){settled=true;pending=false;sequence=frameIndex;}},
      cancel(){if(!settled){settled=true;pending=false;}}};
    }catch(error){pending=false;throw error;}
   },dispose,
  };
 }catch(error){await dispose();throw error;}
}
