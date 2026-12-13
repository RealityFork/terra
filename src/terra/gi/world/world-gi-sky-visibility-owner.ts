import {WORLD_GI_COLOR_EMISSIVE_TRACE_WGSL} from './world-gi-color-emissive-trace.ts';
import {WORLD_GI_SKY_DONOR_BOUNCE_WGSL} from './world-gi-sky-donor-bounce.ts';
import {createWorldGiMaskPersistentTraversal} from './world-gi-mask-persistent-traversal.ts';
import {screenScopedSetup} from '../../renderer/static/static-renderer-screen-scopes.ts';
import type {WorldGiMultiGpuSnapshot} from './geometry/world-gi-bvh-multi-owner.ts';
import type {createWorldGiScreenDonor} from './world-gi-screen-donor.ts';

/** Primary world-ray sky visibility. A complete miss samples the specified
 * upper/lower hemispheres. A hit is either dark or, when a donor is provided,
 * evaluated as a shadow-tested diffuse surface bounce. Unknown rays stay status 2.
 * Input records must use WORLD_GI_SCREEN_GRID_WGSL's all-surfaces mode and
 * cosine-weighted directions. The caller owns the immutable BVH/source lease,
 * receiver buffer and all budget/lifecycle accounting until the final fence.
 */
export const WORLD_GI_SKY_RESOLVE_WGSL=/* wgsl */ `
struct Record {position:vec4f,normal:vec4f,receiverUv:vec4f,direction:vec4f,output:vec4f,
 hitIds:vec4u,baryCos:vec4f,receiverColor:vec4f,sourceDirect:vec4f}
struct State {progress:vec4u,ids:vec4u,material:vec4u,distanceBary:vec4f,normal:vec4f,origin:vec4f,direction:vec4f}
struct Params {upper:vec4f,lower:vec4f,info:vec4u}
@group(0) @binding(0) var<storage,read_write> records:array<Record>;
@group(0) @binding(1) var<storage,read> primary:array<State>;
@group(0) @binding(2) var<uniform> params:Params;
@compute @workgroup_size(64) fn terraResolveWorldSky(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if(i>=params.info.x||i>=arrayLength(&records)||i>=arrayLength(&primary)){return;}
 let r=records[i];let s=primary[i];
 if(r.output.w!=3.0){return;}
 if(s.progress.w!=1u||s.progress.z>1u){records[i].output=vec4f(0,0,0,2);return;}
 if(s.progress.z==1u){if(params.info.y==0u){records[i].output=vec4f(0,0,0,1);}return;}
 if(any(!(r.receiverColor>=vec4f(0)))||any(!(r.receiverColor<=vec4f(1)))||r.receiverColor.w!=1.0||
    any(!(abs(r.direction.xyz)<vec3f(1e20)))||abs(length(r.direction.xyz)-1.0)>0.0001){
  records[i].output=vec4f(0,0,0,2);return;
 }
 let incoming=select(params.lower.rgb,params.upper.rgb,r.direction.y>=0.0);
 // Store incoming radiance independently of the sparse sample's material.
 // Full-resolution reconstruction applies each receiver's own diffuse albedo.
 if(any(!(abs(incoming)<vec3f(1e20)))||any(incoming<vec3f(0))){records[i].output=vec4f(0,0,0,2);return;}
 records[i].output=vec4f(incoming,1);
}
`;

export async function createWorldGiSkyVisibility(device:GPUDevice,o:{
 readonly snapshot:WorldGiMultiGpuSnapshot;readonly records:GPUBuffer;readonly count:number;
 readonly maxBytes:number;readonly maxDispatches:number;readonly closestHitPruning?:boolean;readonly skyDonorBounce?:boolean;readonly isCurrent:()=>boolean;
 readonly donor?:Awaited<ReturnType<typeof createWorldGiScreenDonor>>;
 readonly raceDeviceLoss:<T>(p:Promise<T>)=>Promise<T>;readonly waitForRetirement:()=>Promise<void>;
}){
 const ranges=o.snapshot.maskEntries?.length??0;
 const safe=(x:number)=>Number.isSafeInteger(x)&&x>=0;
 const bytes=o.count*224+64+48+ranges*32;
 if(!device||!o||(o.skyDonorBounce!==undefined&&typeof o.skyDonorBounce!=='boolean')||(o.skyDonorBounce&&!o.donor)||o.snapshot.layout!=='mask-mip0'||!ranges||!o.snapshot.plan.plannedComplete||
    !safe(o.count)||o.count<1||o.count>65536||!safe(o.maxBytes)||bytes>o.maxBytes||
    !safe(o.maxDispatches)||(o.donor ? (o.skyDonorBounce?3:2)*ranges+(o.skyDonorBounce?8:6)+o.donor.materialCount : ranges+3)>o.maxDispatches||!o.isCurrent()||
    !o.records||o.records.size<o.count*144||(o.records.usage&GPUBufferUsage.STORAGE)===0||
    o.count*112>Math.min(device.limits.maxBufferSize,device.limits.maxStorageBufferBindingSize))
  throw Error('world sky visibility unavailable or over budget');
 const buffers:GPUBuffer[]=[];let traversal:Awaited<ReturnType<typeof createWorldGiMaskPersistentTraversal>>|undefined;
 let closing=false,pending=false,submitted=false,disposal:Promise<void>|undefined;
 const dispose=()=>{
  if(pending)throw Error('world sky frame pending');
  closing=true;return disposal??=(async()=>{if(submitted)await o.waitForRetirement();traversal?.disposeAfterFence();for(const b of buffers)b.destroy();})();
 };
 try{
  const setup=await screenScopedSetup(device,()=>{
   const make=(size:number,usage:GPUBufferUsageFlags,label:string)=>{const b=device.createBuffer({size,usage,label});buffers.push(b);return b;};
   const primary=make(o.count*112,GPUBufferUsage.STORAGE,'Terra sky primary states');
   const shadow=make(o.count*112,GPUBufferUsage.STORAGE,'Terra sky dummy states');
   const params=make(64,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST,'Terra sky trace parameters');
   const skyParams=make(48,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST,'Terra sky radiance');
   const empty=device.createBindGroupLayout({entries:[]});
   const traceLayout=device.createBindGroupLayout({entries:[
    ...[0,1,2].map(binding=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage' as const}})),
    {binding:3,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform' as const,minBindingSize:64}}]});
   const resolveLayout=device.createBindGroupLayout({entries:[
    {binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},
    {binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage'}},
    {binding:2,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform',minBindingSize:48}}]});
   const traceGroup=device.createBindGroup({layout:traceLayout,entries:[
    {binding:0,resource:{buffer:o.records}},{binding:1,resource:{buffer:primary}},
    {binding:2,resource:{buffer:shadow}},{binding:3,resource:{buffer:params}}]});
   const resolveGroup=device.createBindGroup({layout:resolveLayout,entries:[
    {binding:0,resource:{buffer:o.records}},{binding:1,resource:{buffer:primary}},{binding:2,resource:{buffer:skyParams}}]});
   const donorSkyLayout=device.createBindGroupLayout({entries:[
    {binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},
    {binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage'}},
    {binding:2,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},
    {binding:3,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform',minBindingSize:48}},
   ]});
   const donorSkyGroup=device.createBindGroup({layout:donorSkyLayout,entries:[
    {binding:0,resource:{buffer:o.records}},{binding:1,resource:{buffer:primary}},
    {binding:2,resource:{buffer:shadow}},{binding:3,resource:{buffer:skyParams}},
   ]});
   const donorSkyModule=device.createShaderModule({label:'Terra sky donor bounce',code:WORLD_GI_SKY_DONOR_BOUNCE_WGSL});
   const traceModule=device.createShaderModule({label:'Terra sky primary setup',code:WORLD_GI_COLOR_EMISSIVE_TRACE_WGSL});
   const resolveModule=device.createShaderModule({label:'Terra sky visibility resolve',code:WORLD_GI_SKY_RESOLVE_WGSL});
   return {primary,shadow,params,skyParams,traceGroup,resolveGroup,traceModule,resolveModule,donorSkyGroup,donorSkyModule,
    donorSkyPipelineLayout:device.createPipelineLayout({bindGroupLayouts:[donorSkyLayout]}),
    tracePipelineLayout:device.createPipelineLayout({bindGroupLayouts:[empty,traceLayout]}),
    resolvePipelineLayout:device.createPipelineLayout({bindGroupLayouts:[resolveLayout]})};
  },o.raceDeviceLoss);
  for(const module of [setup.traceModule,setup.resolveModule,...(o.skyDonorBounce?[setup.donorSkyModule]:[])]){
   const info=await o.raceDeviceLoss(module.getCompilationInfo()),errors=info.messages.filter(m=>m.type==='error');
   if(errors.length)throw Error(errors.map(m=>m.message).join('; '));
  }
  const [prepare,resolve,prepareShadow,finish]=await o.raceDeviceLoss(Promise.all([
   device.createComputePipelineAsync({layout:setup.tracePipelineLayout,compute:{module:setup.traceModule,entryPoint:'terraMultiBouncePreparePrimary'}}),
   device.createComputePipelineAsync({layout:setup.resolvePipelineLayout,compute:{module:setup.resolveModule,entryPoint:'terraResolveWorldSky'}}),
   ...(o.donor?[
    device.createComputePipelineAsync({layout:setup.tracePipelineLayout,compute:{module:setup.traceModule,entryPoint:'terraMultiBouncePrepareShadow'}}),
    device.createComputePipelineAsync({layout:setup.tracePipelineLayout,compute:{module:setup.traceModule,entryPoint:'terraMultiTexturedBounceFinish'}}),
   ]:[])]));
  const [prepareDonorSky,resolveDonorSky]=o.skyDonorBounce?await o.raceDeviceLoss(Promise.all([
   device.createComputePipelineAsync({layout:setup.donorSkyPipelineLayout,compute:{module:setup.donorSkyModule,entryPoint:'prepare'}}),
   device.createComputePipelineAsync({layout:setup.donorSkyPipelineLayout,compute:{module:setup.donorSkyModule,entryPoint:'resolve'}}),
  ])):[undefined,undefined];
  traversal=await createWorldGiMaskPersistentTraversal(device,{snapshot:o.snapshot,primary:setup.primary,shadow:setup.shadow,
   rayCount:o.count,maxDispatches:o.maxDispatches,maxParamsBytes:ranges*32,closestHitPruning:o.closestHitPruning,isCurrent:o.isCurrent,racePreparation:o.raceDeviceLoss});
  if(!o.isCurrent())throw Error('world sky visibility became stale');
  return {
   bytes,records:o.records,primaryStates:setup.primary,
   encode(encoder:GPUCommandEncoder,light:{readonly upper:readonly [number,number,number];readonly lower:readonly [number,number,number];
    readonly sun?:{readonly direction:readonly [number,number,number];readonly radiance:readonly [number,number,number]}},sampleIndex=0){
    const sun=light?.sun;
    if(!Number.isSafeInteger(sampleIndex)||sampleIndex<0||sampleIndex>0xffffffff||closing||pending||!o.isCurrent()||!light||light.upper.length!==3||light.lower.length!==3||!!sun!==!!o.donor||
       (sun&&(sun.direction.length!==3||sun.radiance.length!==3||!sun.direction.every(Number.isFinite)))||
       [...light.upper,...light.lower,...(sun?.radiance??[])].some(x=>!Number.isFinite(x)||x<0||x>65504))throw Error('world sky frame unavailable');
    const len=sun?Math.hypot(...sun.direction):1;
    if(!Number.isFinite(len)||len<=1e-8)throw Error('world sky light direction unavailable');
    const trace=new ArrayBuffer(64),ints=new Uint32Array(trace),floats=new Float32Array(trace);
    ints[0]=o.count;floats.set(sun?sun.direction.map(x=>x/len):[0,1,0],4);if(sun)floats.set(sun.radiance,8);floats.set([.001,10000],12);
    const sky=new ArrayBuffer(48),skyF=new Float32Array(sky),skyI=new Uint32Array(sky);
    skyF.set(light.upper,0);skyF.set(light.lower,4);skyI[8]=o.count;skyI[9]=o.donor?1:0;skyI[10]=sampleIndex;
    pending=true;
    let donorToken:ReturnType<NonNullable<typeof o.donor>['encode']>|undefined;
    try{
     device.queue.writeBuffer(setup.params,0,trace);device.queue.writeBuffer(setup.skyParams,0,sky);
     const first=encoder.beginComputePass({label:'Terra sky primary setup'});first.setPipeline(prepare);
     first.setBindGroup(1,setup.traceGroup);first.dispatchWorkgroups(Math.ceil(o.count/64));first.end();
     traversal!.encode(encoder,'primary');
     const last=encoder.beginComputePass({label:'Terra sky visibility resolve'});last.setPipeline(resolve);
     last.setBindGroup(0,setup.resolveGroup);last.dispatchWorkgroups(Math.ceil(o.count/64));last.end();
     if(o.donor&&sun&&prepareShadow&&finish){
      const pass=encoder.beginComputePass({label:'Terra world donor shadow setup'});pass.setPipeline(prepareShadow);
      pass.setBindGroup(1,setup.traceGroup);pass.dispatchWorkgroups(Math.ceil(o.count/64));pass.end();
      traversal!.encode(encoder,'shadow');
      const end=encoder.beginComputePass({label:'Terra world donor hit resolve'});end.setPipeline(finish);
      end.setBindGroup(1,setup.traceGroup);end.dispatchWorkgroups(Math.ceil(o.count/64));end.end();
      donorToken=o.donor.encode(encoder,sun.radiance);
      if(prepareDonorSky&&resolveDonorSky&&[...light.upper,...light.lower].some(x=>x>0)){
       const skyPrepare=encoder.beginComputePass({label:'Terra donor sky ray setup'});skyPrepare.setPipeline(prepareDonorSky);
       skyPrepare.setBindGroup(0,setup.donorSkyGroup);skyPrepare.dispatchWorkgroups(Math.ceil(o.count/64));skyPrepare.end();
       traversal!.encode(encoder,'shadow');
       const skyResolve=encoder.beginComputePass({label:'Terra donor sky bounce'});skyResolve.setPipeline(resolveDonorSky);
       skyResolve.setBindGroup(0,setup.donorSkyGroup);skyResolve.dispatchWorkgroups(Math.ceil(o.count/64));skyResolve.end();
      }
     }
     let settled=false;return {submitted(){if(!settled){settled=true;pending=false;submitted=true;donorToken?.submitted();}},
      cancel(){if(!settled){settled=true;pending=false;donorToken?.cancel();}}};
    }catch(error){try{donorToken?.cancel();}catch{}pending=false;throw error;}
   },dispose,
  };
 }catch(error){await dispose();throw error;}
}
