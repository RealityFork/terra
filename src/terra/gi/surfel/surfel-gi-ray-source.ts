import {screenScopedSetup} from '../../renderer/static/static-renderer-screen-scopes.ts';

/** Adds bounded cosine-weighted rays from previously sampled, static-world
 * surfels to the visible-screen world-ray records. It does not spawn hidden
 * geometry and does not yet implement the full Webgiya surfel lifecycle. */
export const SURFEL_EXTRA_RAYS_WGSL=/* wgsl */ `
struct Cached {position:vec4f,normalCount:vec4f,irradiance:vec4f,identity:vec4u}
struct Record {
 position:vec4f,normal:vec4f,receiverUv:vec4f,direction:vec4f,output:vec4f,
 hitIds:vec4u,baryCos:vec4f,receiverColor:vec4f,sourceDirect:vec4f,
}
struct Params {info:vec4u}
struct Counter {value:atomic<u32>}
@group(0) @binding(0) var<storage,read> cache:array<Cached>;
@group(0) @binding(1) var<storage,read_write> records:array<Record>;
@group(0) @binding(2) var<storage,read_write> counter:Counter;
@group(0) @binding(3) var<uniform> params:Params;
fn hash(v:u32)->u32{
 var x=v;x=(x^(x>>16u))*0x7feb352du;x=(x^(x>>15u))*0x846ca68bu;return x^(x>>16u);
}
fn random(v:u32)->f32{return f32(hash(v)>>8u)*(1.0/16777216.0);}
@compute @workgroup_size(64) fn prepare(@builtin(global_invocation_id) id:vec3u){
 let capacity=params.info.x;if(id.x>=capacity){return;}
 // Rotating the traversal start avoids a fixed preference when the ray budget is full.
 let index=(id.x+params.info.w*7919u)&(capacity-1u);
 let s=cache[index];
 if(s.identity.x==0u||s.position.w!=1.0||s.irradiance.w!=1.0||s.normalCount.w<1.0||
    any(!(abs(s.position.xyz)<vec3f(1e20)))||any(!(abs(s.normalCount.xyz)<vec3f(1e20)))||
    dot(s.normalCount.xyz,s.normalCount.xyz)<.9){return;}
 let outputIndex=atomicAdd(&counter.value,1u);
 if(outputIndex>=params.info.z){return;}
 let n=normalize(s.normalCount.xyz);let seed=hash(index^hash(params.info.w));
 let u=random(seed);let v=random(seed^0x9e3779b9u);
 let radius=sqrt(u);let phi=6.28318530718*v;
 let axis=select(vec3f(0,0,1),vec3f(0,1,0),abs(n.z)>.999);
 let tangent=normalize(cross(axis,n));let bitangent=cross(n,tangent);
 let direction=normalize(tangent*(radius*cos(phi))+bitangent*(radius*sin(phi))+n*sqrt(1.0-u));
 var r:Record;
 r.position=vec4f(s.position.xyz,1);r.normal=vec4f(n,0);r.receiverUv=vec4f(0);
 r.direction=vec4f(direction,0);r.output=vec4f(0,0,0,2);
 r.receiverColor=vec4f(1);records[params.info.y+outputIndex]=r;
}
`;

export async function createSurfelExtraRaySource(device:GPUDevice,o:{
 readonly gridRecords:GPUBuffer;readonly gridCount:number;readonly extraCount:number;readonly capacity:number;readonly maxBytes:number;
 readonly isCurrent:()=>boolean;readonly raceDeviceLoss:<T>(p:Promise<T>)=>Promise<T>;readonly waitForRetirement:()=>Promise<void>;
}){
 const safe=(v:number,min:number,max:number)=>Number.isSafeInteger(v)&&v>=min&&v<=max;
 if(!device||!o||!o.gridRecords||!safe(o.gridCount,1,65535)||!safe(o.extraCount,1,65535)||
    !safe(o.capacity,64,1048576)||(o.capacity&(o.capacity-1))!==0||o.gridCount+o.extraCount>65535||
    !safe(o.maxBytes,1,0x7fffffff)||o.gridRecords.size<o.gridCount*144||(o.gridRecords.usage&GPUBufferUsage.COPY_SRC)===0||
    typeof o.isCurrent!=='function'||typeof o.raceDeviceLoss!=='function'||typeof o.waitForRetirement!=='function'||!o.isCurrent())throw Error('surfel extra rays: invalid arguments');
 const count=o.gridCount+o.extraCount,recordBytes=count*144,bytes=recordBytes+32;
 if(bytes>o.maxBytes||recordBytes>device.limits.maxStorageBufferBindingSize||recordBytes>device.limits.maxBufferSize||
    Math.ceil(o.capacity/64)>device.limits.maxComputeWorkgroupsPerDimension)
  throw Error('surfel extra rays: device or memory limit exceeded');
 let closing=false,pending=false,wrote=false,sequence=0,disposal:Promise<void>|undefined;
 const buffers:GPUBuffer[]=[];
 const dispose=()=>{if(pending)throw Error('surfel extra rays frame pending');
  closing=true;return disposal??=(async()=>{if(wrote)await o.waitForRetirement();for(const b of buffers)b.destroy();})();};
 try{
  const setup=await screenScopedSetup(device,()=>{
   const records=device.createBuffer({label:'Terra combined surfel rays',size:recordBytes,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC});buffers.push(records);
   const counter=device.createBuffer({label:'Terra surfel ray counter',size:16,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});buffers.push(counter);
   const uniform=device.createBuffer({label:'Terra surfel ray parameters',size:16,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});buffers.push(uniform);
   const layout=device.createBindGroupLayout({entries:[
    {binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage'}},
    {binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},
    {binding:2,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},
    {binding:3,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform',minBindingSize:16}},
   ]});
   const module=device.createShaderModule({label:'Terra additional surfel rays',code:SURFEL_EXTRA_RAYS_WGSL});
   return {records,counter,uniform,layout,module,pipelineLayout:device.createPipelineLayout({bindGroupLayouts:[layout]})};
  },o.raceDeviceLoss);
  const info=await o.raceDeviceLoss(setup.module.getCompilationInfo()),errors=info.messages.filter(m=>m.type==='error');
  if(errors.length)throw Error('surfel extra rays shader: '+errors.map(m=>m.message).join('; '));
  const pipeline=await o.raceDeviceLoss(device.createComputePipelineAsync({layout:setup.pipelineLayout,compute:{module:setup.module,entryPoint:'prepare'}}));
  if(!o.isCurrent())throw Error('surfel extra rays became stale');
  return {bytes,records:setup.records,count,
   encode(encoder:GPUCommandEncoder,cache:GPUBuffer){
    if(closing||pending||!o.isCurrent()||!cache||cache.size<o.capacity*64||(cache.usage&GPUBufferUsage.STORAGE)===0)throw Error('surfel extra rays frame unavailable');
    const next=sequence===0xffffffff?1:sequence+1;
    const group=device.createBindGroup({layout:setup.layout,entries:[
     {binding:0,resource:{buffer:cache}},{binding:1,resource:{buffer:setup.records}},
     {binding:2,resource:{buffer:setup.counter}},{binding:3,resource:{buffer:setup.uniform}},
    ]});
    pending=true;
    try{
     device.queue.writeBuffer(setup.uniform,0,new Uint32Array([o.capacity,o.gridCount,o.extraCount,next]));
     encoder.copyBufferToBuffer(o.gridRecords,0,setup.records,0,o.gridCount*144);
     encoder.clearBuffer(setup.records,o.gridCount*144,o.extraCount*144);encoder.clearBuffer(setup.counter);
     const pass=encoder.beginComputePass({label:'Terra prepare cached surfel rays'});
     pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(Math.ceil(o.capacity/64));pass.end();
     wrote=true;let settled=false;
     return {submitted(){if(!settled){settled=true;pending=false;sequence=next;}},
      cancel(){if(!settled){settled=true;pending=false;}}};
    }catch(error){pending=false;throw error;}
   },dispose,
  };
 }catch(error){await dispose();throw error;}
}
