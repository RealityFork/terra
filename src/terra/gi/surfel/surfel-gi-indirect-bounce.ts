import {screenScopedSetup} from '../../renderer/static/static-renderer-screen-scopes.ts';

/** Optional cached indirect at an actual BVH hit. This estimates further diffuse
 * bounces using last frame's irradiance at previously seen surfaces. It cannot
 * establish visibility between neighbouring cache entries and may leak. */
export const SURFEL_INDIRECT_BOUNCE_WGSL=/* wgsl */ `
struct Cached {position:vec4f,normalCount:vec4f,irradiance:vec4f,identity:vec4u}
struct Record {
 position:vec4f,normal:vec4f,receiverUv:vec4f,direction:vec4f,output:vec4f,
 hitIds:vec4u,baryCos:vec4f,receiverColor:vec4f,sourceDirect:vec4f,
}
struct State {progress:vec4u,ids:vec4u,material:vec4u,distanceBary:vec4f,normal:vec4f,origin:vec4f,direction:vec4f}
struct Params {info:vec4u,settings:vec4f}
@group(0) @binding(0) var<storage,read_write> records:array<Record>;
@group(0) @binding(1) var<storage,read> primary:array<State>;
@group(0) @binding(2) var<storage,read> cache:array<Cached>;
@group(0) @binding(3) var<uniform> params:Params;
fn finite3(v:vec3f)->bool{return all(abs(v)<vec3f(1e20));}
fn face(n:vec3f)->u32{
 let a=abs(n);
 if(a.x>=a.y&&a.x>=a.z){return select(1u,0u,n.x>=0.0);}
 if(a.y>=a.z){return select(3u,2u,n.y>=0.0);}
 return select(5u,4u,n.z>=0.0);
}
fn keyFor(cell:vec3i,orientation:u32)->u32{
 if(any(cell<vec3i(-256))||any(cell>vec3i(255))||orientation>5u){return 0u;}
 let p=vec3u(cell+vec3i(256));
 return 1u+(p.x|(p.y<<9u)|(p.z<<18u)|(orientation<<27u));
}
fn hashKey(k:u32)->u32{
 var x=k;x=(x^(x>>16u))*0x7feb352du;x=(x^(x>>15u))*0x846ca68bu;return x^(x>>16u);
}
@compute @workgroup_size(64) fn bounce(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if(i>=params.info.x||i>=arrayLength(&records)||i>=arrayLength(&primary)){return;}
 let r=records[i];let hit=primary[i];
 // Only a completed material-shaded BVH hit can receive a cached bounce.
 if(r.output.w!=1.0||r.hitIds.z!=1u||r.hitIds.w!=2u||r.receiverUv.w!=1.0||
    hit.progress.w!=1u||hit.progress.z!=1u||!finite3(hit.normal.xyz)||
    !finite3(hit.origin.xyz)||!finite3(hit.direction.xyz)||!finite3(r.receiverUv.rgb)||
    any(r.receiverUv.rgb<vec3f(0))||any(r.receiverUv.rgb>vec3f(1))||
    !(hit.distanceBary.x>0.0&&hit.distanceBary.x<10000.0)||dot(hit.normal.xyz,hit.normal.xyz)<.9){return;}
 let n=normalize(hit.normal.xyz);
 let world=hit.origin.xyz+hit.direction.xyz*hit.distanceBary.x;
 if(!finite3(world)){return;}
 let center=vec3i(floor(world/params.settings.x));let orientation=face(n);
 var total=vec3f(0);var weight=0.0;
 for(var dz=-1;dz<=1;dz++){for(var dy=-1;dy<=1;dy++){for(var dx=-1;dx<=1;dx++){
  let k=keyFor(center+vec3i(dx,dy,dz),orientation);if(k==0u){continue;}
  let entry=cache[hashKey(k)&(params.info.y-1u)];
  if(entry.identity.x!=k||params.info.z-entry.identity.y>params.info.w||entry.position.w!=1.0||entry.irradiance.w!=1.0){continue;}
  let delta=world-entry.position.xyz;let distance=length(delta);let alignment=dot(n,entry.normalCount.xyz);
  if(distance>params.settings.x*2.25||alignment<.9||abs(dot(delta,n))>params.settings.x*.12){continue;}
  let t=clamp(1.0-distance/(params.settings.x*2.25),0.0,1.0);
  let w=pow(max(alignment,0.0),8.0)*t*t*(3.0-2.0*t);
  total+=entry.irradiance.xyz*w;weight+=w;
 }}}
 if(weight>1e-6){
  let contribution=r.receiverUv.rgb*(total/weight);
  if(finite3(contribution)&&all(contribution>=vec3f(0))){
   records[i].output=vec4f(min(r.output.rgb+contribution,vec3f(65504)),1);
  }
 }
}
`;

export async function createSurfelIndirectBounce(device:GPUDevice,o:{
 readonly records:GPUBuffer;readonly primary:GPUBuffer;readonly cache:GPUBuffer;readonly count:number;
 readonly capacity:number;readonly cellSize:number;readonly maxAge:number;readonly maxBytes:number;
 readonly isCurrent:()=>boolean;readonly raceDeviceLoss:<T>(p:Promise<T>)=>Promise<T>;readonly waitForRetirement:()=>Promise<void>;
}){
 const safe=(v:number,min:number,max:number)=>Number.isSafeInteger(v)&&v>=min&&v<=max;
 if(!device||!o||!o.records||!o.primary||!o.cache||!safe(o.count,1,65535)||!safe(o.capacity,64,1048576)||
    (o.capacity&(o.capacity-1))!==0||!Number.isFinite(o.cellSize)||o.cellSize<.01||o.cellSize>10||
    !safe(o.maxAge,1,65535)||!safe(o.maxBytes,32,0x7fffffff)||typeof o.isCurrent!=='function'||!o.isCurrent()||
    typeof o.raceDeviceLoss!=='function'||typeof o.waitForRetirement!=='function'||
    o.records.size<o.count*144||o.primary.size<o.count*112||o.cache.size<o.capacity*64||
    [o.records,o.primary,o.cache].some(b=>(b.usage&GPUBufferUsage.STORAGE)===0)||
    Math.ceil(o.count/64)>device.limits.maxComputeWorkgroupsPerDimension)throw Error('surfel indirect bounce unavailable');
 let closing=false,pending=false,wrote=false,disposal:Promise<void>|undefined,uniform:GPUBuffer|undefined;
 const dispose=()=>{if(pending)throw Error('surfel bounce frame pending');closing=true;
  return disposal??=(async()=>{if(wrote)await o.waitForRetirement();uniform?.destroy();})();};
 try{
  const setup=await screenScopedSetup(device,()=>{
   uniform=device.createBuffer({label:'Terra surfel bounce params',size:32,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
   const layout=device.createBindGroupLayout({entries:[
    {binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},
    {binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage'}},
    {binding:2,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage'}},
    {binding:3,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform',minBindingSize:32}},
   ]});
   const group=device.createBindGroup({layout,entries:[
    {binding:0,resource:{buffer:o.records}},{binding:1,resource:{buffer:o.primary}},
    {binding:2,resource:{buffer:o.cache}},{binding:3,resource:{buffer:uniform}},
   ]});
   const module=device.createShaderModule({label:'Terra surfel cached indirect bounce',code:SURFEL_INDIRECT_BOUNCE_WGSL});
   return {uniform,group,module,pipelineLayout:device.createPipelineLayout({bindGroupLayouts:[layout]})};
  },o.raceDeviceLoss);
  const info=await o.raceDeviceLoss(setup.module.getCompilationInfo()),errors=info.messages.filter(m=>m.type==='error');
  if(errors.length)throw Error('surfel bounce shader: '+errors.map(m=>m.message).join('; '));
  const pipeline=await o.raceDeviceLoss(device.createComputePipelineAsync({layout:setup.pipelineLayout,compute:{module:setup.module,entryPoint:'bounce'}}));
  if(!o.isCurrent())throw Error('surfel indirect bounce became stale');
  return {bytes:32,
   encode(encoder:GPUCommandEncoder,frame:number){
    if(closing||pending||!o.isCurrent()||!safe(frame,1,0xffffffff))throw Error('surfel bounce frame unavailable');
    const data=new ArrayBuffer(32);new Uint32Array(data).set([o.count,o.capacity,frame,o.maxAge]);new Float32Array(data)[4]=o.cellSize;
    pending=true;
    try{
     device.queue.writeBuffer(setup.uniform,0,data);
     const pass=encoder.beginComputePass({label:'Terra cached indirect bounce'});pass.setPipeline(pipeline);pass.setBindGroup(0,setup.group);
     pass.dispatchWorkgroups(Math.ceil(o.count/64));pass.end();wrote=true;let settled=false;
     return {submitted(){if(!settled){settled=true;pending=false;}},cancel(){if(!settled){settled=true;pending=false;}}};
    }catch(error){pending=false;throw error;}
   },dispose,
  };
 }catch(error){await dispose();throw error;}
}
