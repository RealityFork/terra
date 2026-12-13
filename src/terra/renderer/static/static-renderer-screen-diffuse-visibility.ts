import {SCREEN_DIFFUSE_VISIBILITY_WGSL,validateScreenDiffuseVisibilityAdmission,type ScreenDiffuseVisibilityAdmission} from '../../gi/screen/screen-diffuse-visibility.ts';
import {snapshotScreenDiffuseFrame,type ScreenDiffuseFrame} from '../../gi/screen/screen-diffuse-frame.ts';
import type {ScreenDiffuseAttachments} from '../../gi/screen/screen-diffuse-attachments.ts';
import type {WorldGiGpuBvh} from '../../gi/world/geometry/world-gi-bvh-gpu-owner.ts';
import {screenScopedSetup} from './static-renderer-screen-scopes.ts';

/**
 * Internal single-BVH producer for visibility-filtered source attachments.
 * The caller leases the exact BVH/attachments, proves full opaque coverage and
 * matrix/scene bounds provenance, serializes scopes, and retires after fence.
 * W=0 is unknown and must cause world fallback. No public hybrid API yet.
 */
export async function createStaticScreenDiffuseVisibility(device:GPUDevice,o:{
 readonly bvh:WorldGiGpuBvh; readonly isCurrent:()=>boolean;
 readonly raceDeviceLoss:<T>(p:Promise<T>)=>Promise<T>;
 readonly waitForRetirement:()=>Promise<void>;
}) {
 if(!o.isCurrent())throw Error('screen visibility scene stale');
 const buffers:GPUBuffer[]=[];let wrote=false,closing=false,pending=false,disposeTask:Promise<void>|undefined;
 const dispose=()=>{closing=true;return disposeTask??=(async()=>{if(wrote)await o.waitForRetirement();for(const b of buffers)b.destroy();})();};
 try {
  const {bvhLayout,passLayout,shader,pipelineLayout}=await screenScopedSetup(device,()=>{
  const bvhLayout=device.createBindGroupLayout({entries:Array.from({length:7},(_,binding)=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage' as const}}))});
  const passLayout=device.createBindGroupLayout({entries:[
   {binding:0,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'depth'}},
   {binding:1,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'unfilterable-float'}},
   {binding:2,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'unfilterable-float'}},
   {binding:3,visibility:GPUShaderStage.COMPUTE,storageTexture:{access:'write-only',format:'rgba16float'}},
   {binding:4,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform',minBindingSize:176}},
  ]});
  const shader=device.createShaderModule({code:SCREEN_DIFFUSE_VISIBILITY_WGSL});
  const pipelineLayout=device.createPipelineLayout({bindGroupLayouts:[bvhLayout,passLayout]});
  return {bvhLayout,passLayout,shader,pipelineLayout};
  },o.raceDeviceLoss);
  const info=await o.raceDeviceLoss(shader.getCompilationInfo());
  const errors=info.messages.filter(x=>x.type==='error');if(errors.length)throw Error(errors.map(x=>x.message).join('; '));
  const pipeline=await o.raceDeviceLoss(device.createComputePipelineAsync({layout:pipelineLayout,
   compute:{module:shader,entryPoint:'terraScreenVisibility'}}));
  if(!o.isCurrent())throw Error('screen visibility scene stale');
  const {params,bvhGroup}=await screenScopedSetup(device,()=>{
   const params=device.createBuffer({size:176,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});buffers.push(params);
   const bvhBuffers=[o.bvh.nodes,o.bvh.triangleOrder,o.bvh.instanceOrder,o.bvh.geometries,o.bvh.positions,o.bvh.indices,o.bvh.instances];
   const bvhGroup=device.createBindGroup({layout:bvhLayout,entries:bvhBuffers.map((buffer,binding)=>({binding,resource:{buffer}}))});
   return {params,bvhGroup};
  },o.raceDeviceLoss);
  if(!o.isCurrent())throw Error('screen visibility scene stale');
  return {
   encode(encoder:GPUCommandEncoder,attachments:ScreenDiffuseAttachments,frame:ScreenDiffuseFrame,
    admission:ScreenDiffuseVisibilityAdmission,direction:readonly [number,number,number]) {
    if(closing||pending||!o.isCurrent()||attachments.revision!==admission.sceneRevision)throw Error('screen visibility unavailable');
    validateScreenDiffuseVisibilityAdmission(admission);
    const camera=snapshotScreenDiffuseFrame(frame);
    if(camera.width!==attachments.width||camera.height!==attachments.height||camera.width!==admission.width||camera.height!==admission.height)
     throw Error('screen visibility viewport mismatch');
    const len=Math.hypot(...direction);
    if(!Number.isFinite(len)||len<1e-8||direction.some(v=>!Number.isFinite(v)))throw Error('screen visibility invalid light');
    const data=new ArrayBuffer(176),f=new Float32Array(data),u=new Uint32Array(data);
    // inverse(VP) = inverse(view) * inverse(projection), column-major.
    for(let col=0;col<4;col++)for(let row=0;row<4;row++){
     let value=0;for(let k=0;k<4;k++)value+=camera.inverseView[k*4+row]!*camera.inverseProjection[col*4+k]!;
     if(!Number.isFinite(Math.fround(value)))throw Error('screen visibility inverse overflow');
     f[col*4+row]=value;
    }
    f.set(camera.inverseView,16);f.set([direction[0]/len,direction[1]/len,direction[2]/len,0],32);
    f.set([admission.epsilon,admission.maxDistance,0,0],36);u[40]=o.bvh.tlasRoot;
    const group=device.createBindGroup({layout:passLayout,entries:[
     {binding:0,resource:attachments.depth},{binding:1,resource:attachments.normal},{binding:2,resource:attachments.source},
     {binding:3,resource:attachments.visible},{binding:4,resource:{buffer:params}},
    ]});
    pending=true;
    try {
     wrote=true;device.queue.writeBuffer(params,0,data);
     const pass=encoder.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(0,bvhGroup);pass.setBindGroup(1,group);
     pass.dispatchWorkgroups(Math.ceil(camera.width/8),Math.ceil(camera.height/8));pass.end();
     let settled=false;const finish=()=>{if(!settled){settled=true;pending=false;}};
     return {submitted:finish,cancel:finish};
    } catch(error){pending=false;throw error;}
   },
   dispose,
  };
 } catch(error){await dispose();throw error;}
}
