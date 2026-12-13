import {screenScopedSetup} from '../../renderer/static/static-renderer-screen-scopes.ts';
import {snapshotScreenDiffuseFrame,type ScreenDiffuseFrame} from './screen-diffuse-frame.ts';

/**
 * Camera-only reprojection for static geometry. Based in part on
 * nemolize/web-gi denoise-temporal.wgsl (MIT, see THIRD_PARTY_NOTICES.md).
 * The donor uses linear-depth camera rays; Terra's G-buffer uses WebGPU NDC
 * depth and view-space normals, so projection and resources are adapted.
 *
 * There are no object motion vectors or material IDs. Callers must reset on
 * light, scene, material or geometry changes, and must not use this mode for
 * moving geometry without an equivalent invalidation strategy.
 */
export const SCREEN_DIFFUSE_REPROJECTED_TEMPORAL_WGSL=/* wgsl */ `
struct Params {
 inverseProjection:mat4x4f, inverseView:mat4x4f,
 previousViewProjection:mat4x4f, previousInverseProjection:mat4x4f, previousInverseView:mat4x4f,
 info:vec4u,
}
@group(0) @binding(0) var currentGi:texture_2d<f32>;
@group(0) @binding(1) var currentDepth:texture_depth_2d;
@group(0) @binding(2) var currentNormal:texture_2d<f32>;
@group(0) @binding(3) var previousGi:texture_2d<f32>;
@group(0) @binding(4) var previousDepth:texture_2d<f32>;
@group(0) @binding(5) var previousNormalHistory:texture_2d<f32>;
@group(0) @binding(6) var outGi:texture_storage_2d<rgba16float,write>;
@group(0) @binding(7) var outDepth:texture_storage_2d<r32float,write>;
@group(0) @binding(8) var outNormalHistory:texture_storage_2d<rgba16float,write>;
@group(0) @binding(9) var<uniform> params:Params;
fn worldPosition(pixel:vec2i,depth:f32,size:vec2u,invProj:mat4x4f,invView:mat4x4f)->vec4f {
 let ndc=(vec2f(pixel)+vec2f(.5))/vec2f(size)*vec2f(2.0,-2.0)+vec2f(-1.0,1.0);
 let view=invProj*vec4f(ndc,depth,1.0);
 if(!(abs(view.w)>1e-8&&abs(view.w)<1e20)){return vec4f(0.0);}
 let world=invView*vec4f(view.xyz/view.w,1.0);
 if(any(!(abs(world.xyz)<vec3f(1e20)))){return vec4f(0.0);}
 return vec4f(world.xyz,1.0);
}
@compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id) id:vec3u){
 let size=textureDimensions(outGi);if(any(id.xy>=size)){return;}
 let pixel=vec2i(id.xy);let z=textureLoad(currentDepth,pixel,0);
 let normalView=textureLoad(currentNormal,pixel,0);
 let reuseOnly=params.info.z!=0u;
 let sample=select(textureLoad(currentGi,pixel,0),vec4f(0.0),reuseOnly);
 let world=worldPosition(pixel,z,size,params.inverseProjection,params.inverseView);
 if(!(z>=0.0&&z<1.0)||!(normalView.w>=.5&&normalView.w<1e20)||any(!(abs(normalView.xyz)<vec3f(1e20)))||dot(normalView.xyz,normalView.xyz)<1e-12||
    world.w!=1.0||any(!(abs(sample)<vec4f(1e20)))||any(sample<vec4f(0.0))||sample.w>1.0){
  textureStore(outGi,pixel,vec4f(0.0));textureStore(outDepth,pixel,vec4f(1.0));
  textureStore(outNormalHistory,pixel,vec4f(0.0));return;
 }
 let normal=normalize((params.inverseView*vec4f(normalView.xyz,0.0)).xyz);
 var previous=vec4f(0.0);var historyLength=0.0;
 if(params.info.x!=0u){
  let clip=params.previousViewProjection*world;
  if(clip.w>1e-8&&clip.w<1e20){
   let ndc=clip.xyz/clip.w;
   let uv=ndc.xy*vec2f(.5,-.5)+vec2f(.5);
   if(all(uv>=vec2f(0.0))&&all(uv<vec2f(1.0))&&ndc.z>=0.0&&ndc.z<1.0){
    let prevPixel=vec2i(uv*vec2f(size));
    let prevDepth=textureLoad(previousDepth,prevPixel,0).x;
    let prevNormal=textureLoad(previousNormalHistory,prevPixel,0);
    let prevWorld=worldPosition(prevPixel,prevDepth,size,params.previousInverseProjection,params.previousInverseView);
    let delta=prevWorld.xyz-world.xyz;
    let cameraDistance=length(world.xyz-params.inverseView[3].xyz);
    // Reprojection and depth/normal/plane rejection adapted from web-gi.
    // Bound distance scaling so faraway parallel layers cannot share history
    // merely because their distance to the camera is large.
    let planeLimit=clamp(cameraDistance*.003,.015,.05);
    let samePlane=max(abs(dot(delta,normal)),abs(dot(delta,prevNormal.xyz)))<planeLimit;
    let nearby=length(delta)<max(.04,cameraDistance*.03);
    if(prevDepth>=0.0&&prevDepth<1.0&&prevWorld.w==1.0&&samePlane&&nearby&&
       prevNormal.w>=1.0&&dot(normal,prevNormal.xyz)>.9){
     let old=textureLoad(previousGi,prevPixel,0);
     if(all(abs(old)<vec4f(1e20))&&all(old>=vec4f(0.0))&&old.w<=1.0){
      previous=old;historyLength=min(prevNormal.w,f32(params.info.y));
     }
    }
   }
  }
 }
 let nextFrames=min(historyLength+1.0,f32(params.info.y));
 let frames=select(nextFrames,historyLength,reuseOnly);
 let blended=select(mix(previous,sample,1.0/nextFrames),previous,reuseOnly);
 textureStore(outGi,pixel,blended);
 textureStore(outDepth,pixel,vec4f(z,0.0,0.0,0.0));
 textureStore(outNormalHistory,pixel,vec4f(normal,frames));
}
`;

export async function createScreenDiffuseReprojectedTemporalOwner(device:GPUDevice,o:{
 readonly width:number;readonly height:number;readonly input:GPUTextureView;
 readonly depth:GPUTextureView;readonly normal:GPUTextureView;readonly maxBytes:number;
 readonly isCurrent:()=>boolean;readonly raceDeviceLoss:<T>(p:Promise<T>)=>Promise<T>;
 readonly waitForRetirement:()=>Promise<void>;
}){
 const bytes=o.width*o.height*40+336;
 if(!device||!Number.isSafeInteger(o.width)||!Number.isSafeInteger(o.height)||o.width<1||o.height<1||
    o.width>device.limits.maxTextureDimension2D||o.height>device.limits.maxTextureDimension2D||
    !Number.isSafeInteger(bytes)||!Number.isSafeInteger(o.maxBytes)||bytes>o.maxBytes||
    device.limits.maxStorageTexturesPerShaderStage<3||!o.input||!o.depth||!o.normal||!o.isCurrent())
  throw Error('reprojected temporal budget or viewport unavailable');
 const textures:GPUTexture[]=[];let params:GPUBuffer|undefined,closing=false,pending=false,wrote=false;
 let disposal:Promise<void>|undefined;
 const dispose=()=>{
  if(pending)throw Error('reprojected temporal frame pending');
  closing=true;return disposal??=(async()=>{if(wrote)await o.waitForRetirement();params?.destroy();for(const t of textures)t.destroy();})();
 };
 try{
  const setup=await screenScopedSetup(device,()=>{
   const make=(label:string,format:GPUTextureFormat)=>[0,1].map(i=>{
    const t=device.createTexture({label:label+' '+i,size:[o.width,o.height],format,
     usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.STORAGE_BINDING});textures.push(t);return t.createView();
   });
   const gi=make('Terra temporal GI','rgba16float'),depth=make('Terra temporal depth','r32float'),
    normalHistory=make('Terra temporal world normal and history','rgba16float');
   params=device.createBuffer({size:336,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
   const layout=device.createBindGroupLayout({entries:[
    {binding:0,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'unfilterable-float'}},
    {binding:1,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'depth'}},
    ...[2,3,4,5].map(binding=>({binding,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'unfilterable-float' as const}})),
    {binding:6,visibility:GPUShaderStage.COMPUTE,storageTexture:{access:'write-only',format:'rgba16float'}},
    {binding:7,visibility:GPUShaderStage.COMPUTE,storageTexture:{access:'write-only',format:'r32float'}},
    {binding:8,visibility:GPUShaderStage.COMPUTE,storageTexture:{access:'write-only',format:'rgba16float'}},
    {binding:9,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform',minBindingSize:336}},
   ]});
   const groups=[0,1].map(i=>device.createBindGroup({layout,entries:[
    {binding:0,resource:o.input},{binding:1,resource:o.depth},{binding:2,resource:o.normal},
    {binding:3,resource:gi[1-i]!},{binding:4,resource:depth[1-i]!},{binding:5,resource:normalHistory[1-i]!},
    {binding:6,resource:gi[i]!},{binding:7,resource:depth[i]!},{binding:8,resource:normalHistory[i]!},
    {binding:9,resource:{buffer:params!}},
   ]}));
   const module=device.createShaderModule({label:'Terra reprojected temporal GI',code:SCREEN_DIFFUSE_REPROJECTED_TEMPORAL_WGSL});
   return {gi,groups,module,layout:device.createPipelineLayout({bindGroupLayouts:[layout]})};
  },o.raceDeviceLoss);
  const info=await o.raceDeviceLoss(setup.module.getCompilationInfo()),errors=info.messages.filter(m=>m.type==='error');
  if(errors.length)throw Error(errors.map(m=>m.message).join('; '));
  const pipeline=await o.raceDeviceLoss(device.createComputePipelineAsync({layout:setup.layout,compute:{module:setup.module,entryPoint:'main'}}));
  if(!o.isCurrent())throw Error('reprojected temporal preparation stale');
  let last=-1,previous:ReturnType<typeof snapshotScreenDiffuseFrame>|undefined;
  return {
   bytes,
   get currentView(){return last<0?undefined:setup.gi[last];},
   encode(encoder:GPUCommandEncoder,frame:ScreenDiffuseFrame,reset:boolean,maxFrames:number,reuseOnly=false){
    if(closing||pending||!o.isCurrent()||typeof reset!=='boolean'||typeof reuseOnly!=='boolean'||!Number.isSafeInteger(maxFrames)||maxFrames<1||maxFrames>64)
     throw Error('reprojected temporal frame unavailable');
    const f=snapshotScreenDiffuseFrame(frame);
    if(f.width!==o.width||f.height!==o.height)throw Error('reprojected temporal viewport changed');
    const prev=previous??f,next=last<0?0:1-last,data=new ArrayBuffer(336),floats=new Float32Array(data),ints=new Uint32Array(data);
    floats.set(f.inverseProjection,0);floats.set(f.inverseView,16);floats.set(prev.viewProjection,32);
    floats.set(prev.inverseProjection,48);floats.set(prev.inverseView,64);ints.set([!reset&&last>=0?1:0,maxFrames,reuseOnly?1:0,0],80);
    pending=true;
    try{
     device.queue.writeBuffer(params!,0,data);wrote=true;
     const pass=encoder.beginComputePass({label:'Terra reprojected temporal GI'});pass.setPipeline(pipeline);
     pass.setBindGroup(0,setup.groups[next]!);pass.dispatchWorkgroups(Math.ceil(o.width/8),Math.ceil(o.height/8));pass.end();
     let settled=false;
     return {view:setup.gi[next]!,submitted(){if(settled)throw Error('reprojected temporal frame settled');settled=true;pending=false;last=next;previous=f;},
      cancel(){if(settled)throw Error('reprojected temporal frame settled');settled=true;pending=false;}};
    }catch(error){pending=false;throw error;}
   },dispose,
  };
 }catch(error){await dispose();throw error;}
}
