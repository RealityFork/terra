import {screenScopedSetup} from '../../renderer/static/static-renderer-screen-scopes.ts';
import {snapshotScreenDiffuseFrame,type ScreenDiffuseFrame} from '../screen/screen-diffuse-frame.ts';
import {validateWorldGiScreenGrid,WORLD_GI_SCREEN_GRID_WGSL} from './world-gi-screen-grid.ts';

/**
 * GPU-only grid record producer for the complete alpha-aware world pipeline.
 * Scene/BVH/materials and their budgets are deliberately owned by caller.
 * Encode after the current screen bounce, using its unfiltered output and exact
 * first sampleIndex, then run complete MASK-aware primary
 * and shadow traversal and material passes against records before presentation.
 * No partial/incomplete result may be advertised as world visibility.
 */
export async function createWorldGiScreenGrid(device:GPUDevice,o:{
 readonly width:number;readonly height:number;readonly rangeCount:number;readonly materialCount:number;
 /** All surfaces is for an independent sky visibility estimator, not screen fallback. */
 readonly sampling?:'screen-misses'|'all-surfaces';
 readonly jitter?:boolean;
 readonly maxBytes:number;readonly maxWork:number;readonly maxDispatches:number;
 readonly isCurrent:()=>boolean;readonly raceDeviceLoss:<T>(p:Promise<T>)=>Promise<T>;readonly waitForRetirement:()=>Promise<void>;
}){
 const admission=validateWorldGiScreenGrid(o);
 if(!device||(o.sampling!==undefined&&o.sampling!=='screen-misses'&&o.sampling!=='all-surfaces')||!o.isCurrent()||typeof o.raceDeviceLoss!=='function'||typeof o.waitForRetirement!=='function'||
    Math.ceil(o.width/8)>device.limits.maxComputeWorkgroupsPerDimension||
    Math.ceil(o.height/8)>device.limits.maxComputeWorkgroupsPerDimension||
    admission.count*144>Math.min(device.limits.maxBufferSize,device.limits.maxStorageBufferBindingSize))
  throw Error('world GI screen grid unavailable');
 const buffers:GPUBuffer[]=[];let wrote=false,closing=false,pending=false,disposal:Promise<void>|undefined;
 const dispose=()=>{
  if(pending)throw Error('world GI grid frame pending');
  closing=true;return disposal??=(async()=>{if(wrote)await o.waitForRetirement();for(const b of buffers)b.destroy();})();
 };
 try{
  const setup=await screenScopedSetup(device,()=>{
   const records=device.createBuffer({label:'Terra world grid records',size:admission.count*144,
    usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});buffers.push(records);
   const params=device.createBuffer({label:'Terra world grid camera',size:144,
    usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});buffers.push(params);
   const layout=device.createBindGroupLayout({entries:[
    {binding:0,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'depth'}},
    ...[1,2,3].map(binding=>({binding,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'unfilterable-float' as const}})),
    {binding:4,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage' as const}},
    {binding:5,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform' as const,minBindingSize:144}},
   ]});
   const module=device.createShaderModule({label:'Terra screen world grid',code:WORLD_GI_SCREEN_GRID_WGSL});
   return {records,params,layout,module,pipelineLayout:device.createPipelineLayout({bindGroupLayouts:[layout]})};
  },o.raceDeviceLoss);
  const info=await o.raceDeviceLoss(setup.module.getCompilationInfo()),errors=info.messages.filter(m=>m.type==='error');
  if(errors.length)throw Error(errors.map(m=>m.message).join('; '));
  const pipeline=await o.raceDeviceLoss(device.createComputePipelineAsync({layout:setup.pipelineLayout,
   compute:{module:setup.module,entryPoint:'terraWorldGridPrepare'}}));
  if(!o.isCurrent())throw Error('world GI grid became stale');
  return {
   admission,records:setup.records,
   encode(encoder:GPUCommandEncoder,frame:ScreenDiffuseFrame,textures:{
    readonly depth:GPUTextureView;readonly normal:GPUTextureView;readonly albedo:GPUTextureView;readonly screen:GPUTextureView;
   },sampleIndex:number){
    if(closing||pending||!o.isCurrent()||!Number.isSafeInteger(sampleIndex)||sampleIndex<0||sampleIndex>0xffffffff)
     throw Error('world GI grid frame unavailable');
    const f=snapshotScreenDiffuseFrame(frame);
    if(o.width>f.width||o.height>f.height||!textures.depth||!textures.normal||!textures.albedo||!textures.screen)
     throw Error('world GI grid attachments unavailable');
    const data=new ArrayBuffer(144),floats=new Float32Array(data),ints=new Uint32Array(data);
    floats.set(f.inverseProjection,0);floats.set(f.inverseView,16);ints.set([o.width,o.height,sampleIndex,(o.sampling==='all-surfaces'?1:0)|(o.jitter?2:0)],32);
    pending=true;
    try{
     const group=device.createBindGroup({layout:setup.layout,entries:[
      {binding:0,resource:textures.depth},{binding:1,resource:textures.normal},{binding:2,resource:textures.albedo},
      {binding:3,resource:textures.screen},{binding:4,resource:{buffer:setup.records,size:admission.count*144}},
      {binding:5,resource:{buffer:setup.params}},
     ]});
     wrote=true;device.queue.writeBuffer(setup.params,0,data);
     const pass=encoder.beginComputePass({label:'Terra world GI grid prepare'});
     pass.setPipeline(pipeline);pass.setBindGroup(0,group);
     pass.dispatchWorkgroups(Math.ceil(o.width/8),Math.ceil(o.height/8));pass.end();
     let settled=false;return {submitted(){if(!settled){settled=true;pending=false;}},
      cancel(){if(!settled){settled=true;pending=false;}}};
    }catch(error){pending=false;throw error;}
   },dispose,
  };
 }catch(error){await dispose();throw error;}
}
