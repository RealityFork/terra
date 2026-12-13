import {screenScopedSetup} from '../../renderer/static/static-renderer-screen-scopes.ts';

const WGSL=/* wgsl */ `
struct Params { count:u32, _a:u32, _b:u32, _c:u32 }
@group(0) @binding(0) var previous:texture_2d<f32>;
@group(0) @binding(1) var current:texture_2d<f32>;
@group(0) @binding(2) var output:texture_storage_2d<rgba16float,write>;
@group(0) @binding(3) var<uniform> params:Params;
@compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id) id:vec3u){
 let size=textureDimensions(output);if(any(id.xy>=size)){return;}
 let pixel=vec2i(id.xy);let now=textureLoad(current,pixel,0);
 // Current RGB was divided by all rays, including unavailable rays; alpha
 // is the fraction with known screen hits. Never amplify only successful hits.
 if(params.count==0u){textureStore(output,pixel,now);return;}
 let old=textureLoad(previous,pixel,0);
 textureStore(output,pixel,old+(now-old)/f32(params.count+1u));
}`;

/** Bounded same-camera running mean. Caller must reset count to zero whenever
 * any camera/light/scene/trace setting changes; no motion reprojection.
 * Both ping-pong textures are renderer-owned and must retire after GPU fence.
 * Unknown rays are represented by zero contribution and fractional coverage;
 * this is a screen-space approximation, not a complete visibility estimate. */
export async function createScreenDiffuseTemporalOwner(device:GPUDevice,o:{
 readonly width:number;readonly height:number;readonly input:GPUTextureView;readonly maxBytes:number;
 readonly isCurrent:()=>boolean;readonly raceDeviceLoss:<T>(p:Promise<T>)=>Promise<T>;
 readonly waitForRetirement:()=>Promise<void>;
}){
 const bytes=o.width*o.height*16+16;
 if(!Number.isSafeInteger(o.width)||!Number.isSafeInteger(o.height)||o.width<1||o.height<1||
    o.width>device.limits.maxTextureDimension2D||o.height>device.limits.maxTextureDimension2D||
    !Number.isSafeInteger(bytes)||!Number.isSafeInteger(o.maxBytes)||bytes>o.maxBytes||!o.input||!o.isCurrent())
  throw Error('screen temporal budget or viewport unavailable');
 let params:GPUBuffer|undefined;const textures:GPUTexture[]=[];let closing=false,wrote=false,pending=false,disposed:Promise<void>|undefined;
 const dispose=()=>{
  if(pending)throw Error('screen temporal frame pending');
  closing=true;return disposed??=(async()=>{if(wrote)await o.waitForRetirement();params?.destroy();for(const t of textures)t.destroy();})();
 };
 try{
  const s=await screenScopedSetup(device,()=>{
   const views=[0,1].map(()=>{const t=device.createTexture({size:[o.width,o.height],format:'rgba16float',
    usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.STORAGE_BINDING});textures.push(t);return t.createView();});
   params=device.createBuffer({size:16,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
   const layout=device.createBindGroupLayout({entries:[
    {binding:0,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'unfilterable-float'}},
    {binding:1,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'unfilterable-float'}},
    {binding:2,visibility:GPUShaderStage.COMPUTE,storageTexture:{access:'write-only',format:'rgba16float'}},
    {binding:3,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform',minBindingSize:16}},
   ]});
   const groups=[0,1].map(i=>device.createBindGroup({layout,entries:[{binding:0,resource:views[1-i]!},{binding:1,resource:o.input},
    {binding:2,resource:views[i]!},{binding:3,resource:{buffer:params!}}]}));
   const module=device.createShaderModule({label:'Terra screen temporal accumulation',code:WGSL});
   return {views,groups,module,pipelineLayout:device.createPipelineLayout({bindGroupLayouts:[layout]})};
  },o.raceDeviceLoss);
  const info=await o.raceDeviceLoss(s.module.getCompilationInfo()),errors=info.messages.filter(m=>m.type==='error');
  if(errors.length)throw Error(errors.map(m=>m.message).join('; '));
  const pipeline=await o.raceDeviceLoss(device.createComputePipelineAsync({layout:s.pipelineLayout,compute:{module:s.module,entryPoint:'main'}}));
  if(!o.isCurrent())throw Error('screen temporal preparation stale');
  let last=-1;
  return {
   bytes,
   get currentView(){return last<0?undefined:s.views[last];},
   encode(encoder:GPUCommandEncoder,count:number){
    if(closing||pending||!o.isCurrent()||!Number.isSafeInteger(count)||count<0||count>63||
       (count>0&&last<0))throw Error('screen temporal frame unavailable');
    const next=count===0?0:1-last;pending=true;
    try{
     device.queue.writeBuffer(params!,0,new Uint32Array([count,0,0,0]));wrote=true;
     const pass=encoder.beginComputePass({label:'Terra screen temporal accumulation'});
     pass.setPipeline(pipeline);pass.setBindGroup(0,s.groups[next]!);
     pass.dispatchWorkgroups(Math.ceil(o.width/8),Math.ceil(o.height/8));pass.end();
     let settled=false;
     return {view:s.views[next]!,submitted(){if(settled)throw Error('screen temporal frame settled');settled=true;pending=false;last=next;},
      cancel(){if(settled)throw Error('screen temporal frame settled');settled=true;pending=false;}};
    }catch(error){pending=false;throw error;}
   },dispose,
  };
 }catch(error){await dispose();throw error;}
}
