import {SCREEN_DIFFUSE_FULLSCREEN_BOUNCE_WGSL} from '../../gi/screen/screen-diffuse-fullscreen-bounce.ts';
import {snapshotScreenDiffuseFrame,type ScreenDiffuseFrame} from '../../gi/screen/screen-diffuse-frame.ts';
import {screenScopedSetup} from './static-renderer-screen-scopes.ts';

/** Caller owns same-frame textures and encoder, and retires them after fence/loss. */
export async function createStaticScreenDiffuseFullscreenBounce(device:GPUDevice,o:{
 readonly isCurrent:()=>boolean;readonly raceDeviceLoss:<T>(p:Promise<T>)=>Promise<T>;
 readonly waitForRetirement:()=>Promise<void>;
}){
 let uniform:GPUBuffer|undefined,wrote=false,closing=false,pending=false,disposal:Promise<void>|undefined;
 const dispose=()=>{closing=true;return disposal??=(async()=>{if(wrote)await o.waitForRetirement();uniform?.destroy();})();};
 try {
  const setup=await screenScopedSetup(device,()=>{
   const shader=device.createShaderModule({label:'screen diffuse fullscreen bounce',code:SCREEN_DIFFUSE_FULLSCREEN_BOUNCE_WGSL});
   const layout=device.createBindGroupLayout({entries:[
    {binding:0,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'depth'}},
    ...[1,2,3].map(binding=>({binding,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'unfilterable-float' as const}})),
    {binding:4,visibility:GPUShaderStage.COMPUTE,storageTexture:{access:'write-only',format:'rgba16float'}},
    {binding:5,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform',minBindingSize:160}},
   ]});
   const pipelineLayout=device.createPipelineLayout({bindGroupLayouts:[layout]});
   return {shader,layout,pipelineLayout};
  },o.raceDeviceLoss);
  const info=await o.raceDeviceLoss(setup.shader.getCompilationInfo());
  const errors=info.messages.filter(m=>m.type==='error');if(errors.length)throw Error(errors.map(m=>m.message).join('; '));
  const pipeline=await o.raceDeviceLoss(device.createComputePipelineAsync({layout:setup.pipelineLayout,compute:{module:setup.shader,entryPoint:'terraScreenDiffuseBounce'}}));
  await screenScopedSetup(device,()=>{uniform=device.createBuffer({size:160,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});},o.raceDeviceLoss);
  if(!o.isCurrent()||!uniform)throw Error('screen bounce stale');
  const params=uniform;
  return {
   encode(encoder:GPUCommandEncoder,frame:ScreenDiffuseFrame,textures:{
    readonly depth:GPUTextureView;readonly normal:GPUTextureView;readonly source:GPUTextureView;
    readonly albedo:GPUTextureView;readonly output:GPUTextureView;
   },trace:{readonly stepLength:number;readonly thickness:number;readonly maxSteps:number;readonly sampleIndex:number;readonly sampleCount?:1|2|4}){
    if(closing||pending||!o.isCurrent())throw Error('screen bounce unavailable or pending');
    const f=snapshotScreenDiffuseFrame(frame),sampleCount=trace.sampleCount??1;
    if((sampleCount!==1&&sampleCount!==2&&sampleCount!==4)||!Number.isFinite(trace.stepLength)||trace.stepLength<=0||trace.stepLength>=1e20||
       !Number.isFinite(trace.thickness)||trace.thickness<=0||trace.thickness>=1e20||
       !Number.isSafeInteger(trace.maxSteps)||trace.maxSteps<1||trace.maxSteps>64||
       !Number.isSafeInteger(trace.sampleIndex)||trace.sampleIndex<0||trace.sampleIndex>0xffffffff||
       Math.ceil(f.width/8)>device.limits.maxComputeWorkgroupsPerDimension||
       Math.ceil(f.height/8)>device.limits.maxComputeWorkgroupsPerDimension)throw Error('screen bounce parameters unsupported');
    const bytes=new ArrayBuffer(160),floats=new Float32Array(bytes),ints=new Uint32Array(bytes);
    floats.set(f.projection,0);floats.set(f.inverseProjection,16);
    floats[32]=trace.stepLength;floats[33]=trace.thickness;ints[34]=trace.maxSteps;ints[36]=trace.sampleIndex;ints[37]=sampleCount;
    if(!Array.from(floats.slice(0,34)).every(Number.isFinite)||floats[32]!<=0||floats[33]!<=0)throw Error('screen bounce f32 parameters unsupported');
    pending=true;
    try {
     const group=device.createBindGroup({layout:setup.layout,entries:[
      {binding:0,resource:textures.depth},{binding:1,resource:textures.normal},{binding:2,resource:textures.source},
      {binding:3,resource:textures.albedo},{binding:4,resource:textures.output},{binding:5,resource:{buffer:params}},
     ]});
     wrote=true;device.queue.writeBuffer(params,0,bytes);
     const pass=encoder.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(0,group);
     pass.dispatchWorkgroups(Math.ceil(f.width/8),Math.ceil(f.height/8));pass.end();
     let settled=false;const finish=()=>{if(!settled){settled=true;pending=false;}};return {submitted:finish,cancel:finish};
    }catch(error){pending=false;throw error;}
   },dispose,
  };
 }catch(error){await dispose();throw error;}
}
