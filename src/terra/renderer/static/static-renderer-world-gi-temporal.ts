/** Temporal averaging of already-computed world bounce, never a radiance source.
 * All samples reset if any ray status is invalid or incomplete. */
export const WORLD_GI_TEMPORAL_WGSL = /* wgsl */ `
struct TerraTemporalParams { info:vec4<u32>, limits:vec4<u32> }
@group(0) @binding(0) var<storage,read_write> temporalRecords:array<vec4<f32>>;
@group(0) @binding(1) var<storage,read_write> temporalHistory:array<vec4<f32>>;
@group(0) @binding(2) var<storage,read_write> temporalOutput:array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> temporalInvalid:atomic<u32>;
@group(0) @binding(4) var<uniform> temporalParams:TerraTemporalParams;

@compute @workgroup_size(64) fn terraTemporalDirections(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;let count=temporalParams.info.x;let stride=temporalParams.info.y;
 if(i>=count||stride<5u||i*stride+4u>=arrayLength(&temporalRecords)){return;}
 let n=normalize(temporalRecords[i*stride+1u].xyz);
 let axis=select(vec3<f32>(1.0,0.0,0.0),vec3<f32>(0.0,0.0,1.0),abs(n.z)<0.9);
 let tangent=normalize(cross(axis,n));let bitangent=cross(n,tangent);
 let frame=f32(temporalParams.info.z);
 let u=fract((f32(i)+0.5)/f32(count)+frame*0.61803398875);
 let angle=f32(i)*2.39996322973+frame*2.39996322973;
 let r=sqrt(u);let direction=tangent*(r*cos(angle))+bitangent*(r*sin(angle))+n*sqrt(1.0-u);
 temporalRecords[i*stride+3u]=vec4<f32>(normalize(direction),0.0);
}
@compute @workgroup_size(64) fn terraTemporalValidate(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;let count=temporalParams.info.x;let stride=temporalParams.info.y;
 if(i>=count){return;}
 if(stride<5u||i*stride+4u>=arrayLength(&temporalRecords)||i>=arrayLength(&temporalHistory)||i>=arrayLength(&temporalOutput)){
  atomicOr(&temporalInvalid,1u);return;
 }
 let value=temporalRecords[i*stride+4u];let history=temporalHistory[i];let maximum=f32(temporalParams.limits.x);
 if((value.w!=0.0&&value.w!=1.0)||any(!(abs(value.rgb)<vec3<f32>(1e20)))||any(value.rgb<vec3<f32>(0.0))||
    (temporalParams.info.w==0u&&(!(history.w>=0.0&&history.w<=maximum)||any(!(abs(history.rgb)<vec3<f32>(1e20)))))){
  atomicOr(&temporalInvalid,1u);
 }
}
@compute @workgroup_size(64) fn terraTemporalAccumulate(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;let count=temporalParams.info.x;let stride=temporalParams.info.y;
 if(i>=count||i>=arrayLength(&temporalHistory)||i>=arrayLength(&temporalOutput)){return;}
 if(atomicLoad(&temporalInvalid)!=0u||stride<5u||i*stride+4u>=arrayLength(&temporalRecords)){
  temporalHistory[i]=vec4<f32>(0.0);temporalOutput[i]=vec4<f32>(0.0,0.0,0.0,2.0);return;
 }
 let sample=temporalRecords[i*stride+4u].rgb;
 var history=temporalHistory[i];if(temporalParams.info.w!=0u){history=vec4<f32>(0.0);}
 let maximum=f32(temporalParams.limits.x);
 if(!(history.w>=0.0&&history.w<=maximum)||any(!(abs(history.rgb)<vec3<f32>(1e20)))){
  temporalHistory[i]=vec4<f32>(0.0);temporalOutput[i]=vec4<f32>(0.0,0.0,0.0,2.0);return;
 }
 if(history.w<maximum){let n=history.w+1.0;history=vec4<f32>(history.rgb+(sample-history.rgb)/n,n);}
 temporalHistory[i]=history;temporalOutput[i]=vec4<f32>(history.rgb,1.0);
}
`;

export async function createStaticWorldGiTemporal(device:GPUDevice,o:{
 records:GPUBuffer;output:GPUBuffer;count:number;stride:5|7;maxFrames:number;
 isCurrent:()=>boolean;raceDeviceLoss:<T>(p:Promise<T>)=>Promise<T>;waitForRetirement:()=>Promise<void>;
}) {
 if(!Number.isSafeInteger(o.count)||o.count<1||o.count>128||(o.stride!==5&&o.stride!==7)||
    !Number.isSafeInteger(o.maxFrames)||o.maxFrames<1||o.maxFrames>64||!o.isCurrent())throw Error('Invalid temporal world GI configuration');
 const buffers:GPUBuffer[]=[];let submitted=false,disposed=false,disposeTask:Promise<void>|undefined;
 const dispose=()=>disposeTask??=(async()=>{if(disposed)return;if(submitted)await o.waitForRetirement();
  for(const b of buffers)try{b.destroy();}catch{}disposed=true;})();
 try{
  device.pushErrorScope('validation');device.pushErrorScope('out-of-memory');
  let failure:unknown,ready:{directions:GPUComputePipeline;validate:GPUComputePipeline;accumulate:GPUComputePipeline;group:GPUBindGroup;params:GPUBuffer;flag:GPUBuffer}|undefined;
  try{
   const layout=device.createBindGroupLayout({entries:[
    ...[0,1,2,3].map(binding=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage' as const}})),
    {binding:4,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform',minBindingSize:32}},
   ]});
   const shader=device.createShaderModule({code:WORLD_GI_TEMPORAL_WGSL,label:'Terra world GI temporal'});
   const info=await o.raceDeviceLoss(shader.getCompilationInfo());const errors=info.messages.filter(x=>x.type==='error');
   if(errors.length)throw Error(errors.map(x=>x.message).join('; '));
   const pipeLayout=device.createPipelineLayout({bindGroupLayouts:[layout]});
   const pipe=(entryPoint:string)=>o.raceDeviceLoss(device.createComputePipelineAsync({layout:pipeLayout,compute:{module:shader,entryPoint}}));
   const [directions,validate,accumulate]=await Promise.all([pipe('terraTemporalDirections'),pipe('terraTemporalValidate'),pipe('terraTemporalAccumulate')]);
   if(!o.isCurrent())throw Error('World GI scene changed');
   const make=(size:number,usage:GPUBufferUsageFlags,label:string)=>{const b=device.createBuffer({size,usage,label});buffers.push(b);return b;};
   const history=make(o.count*16,GPUBufferUsage.STORAGE,'Terra world GI temporal history');
   const flag=make(4,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST,'Terra world GI temporal status');
   const params=make(32,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST,'Terra world GI temporal params');
   const group=device.createBindGroup({layout,entries:[
    {binding:0,resource:{buffer:o.records}},{binding:1,resource:{buffer:history}},{binding:2,resource:{buffer:o.output}},
    {binding:3,resource:{buffer:flag}},{binding:4,resource:{buffer:params}},
   ]});
   ready={directions,validate,accumulate,group,params,flag};
  }catch(error){failure=error;}
  const scopes=await o.raceDeviceLoss(Promise.allSettled([device.popErrorScope(),device.popErrorScope()]));
  for(const s of scopes){if(s.status==='rejected')failure??=s.reason;else if(s.value)failure??=s.value;}
  if(failure||!ready)throw failure??Error('Temporal world GI setup failed');
  if(!o.isCurrent())throw Error('World GI scene changed');
  const s=ready;
  const phase=(encoder:GPUCommandEncoder,pipeline:GPUComputePipeline)=>{const pass=encoder.beginComputePass();pass.setPipeline(pipeline);
   pass.setBindGroup(0,s.group);pass.dispatchWorkgroups(Math.ceil(o.count/64));pass.end();};
  return {
   before(encoder:GPUCommandEncoder,frame:number,reset:boolean){
    if(disposed||!o.isCurrent()||!Number.isSafeInteger(frame)||frame<0||frame>65535)throw Error('Temporal world GI frame unavailable');
    const params=new Uint32Array([o.count,o.stride,frame,reset?1:0,o.maxFrames,0,0,0]);
    submitted=true;device.queue.writeBuffer(s.params,0,params);
    phase(encoder,s.directions);
   },
   after(encoder:GPUCommandEncoder){
    if(disposed||!o.isCurrent())throw Error('Temporal world GI scene changed');
    encoder.clearBuffer(s.flag);
    phase(encoder,s.validate);phase(encoder,s.accumulate);
   },
   dispose,
  };
 }catch(error){await dispose();throw error;}
}
