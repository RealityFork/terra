import {SCREEN_DIFFUSE_LAMBERT_SOURCE_WGSL} from '../../gi/screen/screen-diffuse-lambert-source.ts';
import {snapshotScreenDiffuseFrame,type ScreenDiffuseFrame} from '../../gi/screen/screen-diffuse-frame.ts';
import type {ScreenDiffuseAttachments} from '../../gi/screen/screen-diffuse-attachments.ts';
import {screenScopedSetup} from './static-renderer-screen-scopes.ts';

/** Borrowed production draw buffers/bind groups; the caller retains them through retirement. */
export interface ScreenDiffuseSourceDraw {
 readonly vertex:GPUBuffer; readonly index:GPUBuffer; readonly indexCount:number;
 readonly material:GPUBindGroup; readonly model:GPUBindGroup; readonly mirrored:boolean;
}
/**
 * Scene-owned prepass seam. Caller validates all materials, flat normals,
 * indexed stream provenance, occluder coverage and a single generation.
 * Caller serializes error scopes and prevents new encodes before retirement.
 * Logical budget must include the two owned 144/32-byte uniforms and pipeline.
 */
export async function createStaticScreenDiffuseSource(device:GPUDevice,o:{
 readonly materialLayout:GPUBindGroupLayout; readonly modelLayout:GPUBindGroupLayout;
 readonly isCurrent:()=>boolean; readonly raceDeviceLoss:<T>(p:Promise<T>)=>Promise<T>;
 readonly waitForRetirement:()=>Promise<void>;
}) {
 if(!o.isCurrent())throw Error('screen source scene stale');
 const buffers:GPUBuffer[]=[];let wrote=false,disposed=false,closing=false,pending=false,disposeTask:Promise<void>|undefined;
 const dispose=()=>{closing=true;return disposeTask??=(async()=>{if(wrote)await o.waitForRetirement();for(const b of buffers)b.destroy();disposed=true;})();};
 try {
  const {cameraLayout,lightLayout,shader,layout}=await screenScopedSetup(device,()=>{
   const cameraLayout=device.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.VERTEX|GPUShaderStage.FRAGMENT,buffer:{type:'uniform',minBindingSize:144}}]});
   const lightLayout=device.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.FRAGMENT,buffer:{type:'uniform',minBindingSize:32}}]});
   const shader=device.createShaderModule({code:SCREEN_DIFFUSE_LAMBERT_SOURCE_WGSL});
   const layout=device.createPipelineLayout({bindGroupLayouts:[cameraLayout,o.materialLayout,o.modelLayout,lightLayout]});
   return {cameraLayout,lightLayout,shader,layout};
  },o.raceDeviceLoss);
  const info=await o.raceDeviceLoss(shader.getCompilationInfo());
  const errors=info.messages.filter(x=>x.type==='error');if(errors.length)throw Error(errors.map(x=>x.message).join('; '));
  const descriptor=(frontFace:GPUFrontFace):GPURenderPipelineDescriptor=>({layout,
   vertex:{module:shader,entryPoint:'terraScreenSourceVertex',buffers:[{arrayStride:64,attributes:[
    {shaderLocation:0,offset:0,format:'float32x3'},{shaderLocation:1,offset:12,format:'float32x3'}]}]},
   fragment:{module:shader,entryPoint:'terraScreenSourceFragment',targets:[{format:'rgba16float'},{format:'rgba16float'}]},
   primitive:{topology:'triangle-list',cullMode:'back',frontFace},
   depthStencil:{format:'depth32float',depthWriteEnabled:true,depthCompare:'less'},
  });
  const normal=await o.raceDeviceLoss(device.createRenderPipelineAsync(descriptor('ccw')));
  const mirrored=await o.raceDeviceLoss(device.createRenderPipelineAsync(descriptor('cw')));
  if(!o.isCurrent())throw Error('screen source scene stale');
  const {camera,light,cameraGroup,lightGroup}=await screenScopedSetup(device,()=>{
   const camera=device.createBuffer({size:144,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});buffers.push(camera);
   const light=device.createBuffer({size:32,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});buffers.push(light);
   const cameraGroup=device.createBindGroup({layout:cameraLayout,entries:[{binding:0,resource:{buffer:camera}}]});
   const lightGroup=device.createBindGroup({layout:lightLayout,entries:[{binding:0,resource:{buffer:light}}]});
   return {camera,light,cameraGroup,lightGroup};
  },o.raceDeviceLoss);
  if(!o.isCurrent())throw Error('screen source scene stale');
  return {
   encode(encoder:GPUCommandEncoder,attachments:ScreenDiffuseAttachments,revision:object,frame:ScreenDiffuseFrame,
    direction:readonly [number,number,number],irradiance:readonly [number,number,number],draws:readonly ScreenDiffuseSourceDraw[]) {
    if(disposed||closing||pending||!o.isCurrent()||attachments.revision!==revision)throw Error('screen source unavailable or pending submission');
    const cameraFrame=snapshotScreenDiffuseFrame(frame);
    if(cameraFrame.width!==attachments.width||cameraFrame.height!==attachments.height)throw Error('screen source viewport mismatch');
    const len=Math.hypot(...direction);
    if(!Number.isFinite(len)||len<1e-8||direction.some(x=>!Number.isFinite(x))||
       irradiance.some(x=>!Number.isFinite(x)||x<0||x>65504)||!draws.length||
       draws.some(x=>!Number.isSafeInteger(x.indexCount)||x.indexCount<=0||x.indexCount%3))
      throw Error('screen source frame unsupported');
    const cameraData=new Float32Array(36);cameraData.set(cameraFrame.viewProjection);cameraData.set(cameraFrame.view,16);
    cameraData.set([cameraFrame.inverseView[12]!,cameraFrame.inverseView[13]!,cameraFrame.inverseView[14]!,1],32);
    const lightData=new Float32Array([direction[0]/len,direction[1]/len,direction[2]/len,0,...irradiance,0]);
    pending=true;
    try {
    wrote=true;device.queue.writeBuffer(camera,0,cameraData);device.queue.writeBuffer(light,0,lightData);
    const pass=encoder.beginRenderPass({colorAttachments:[attachments.normal,attachments.source].map(view=>({view,clearValue:{r:0,g:0,b:0,a:0},loadOp:'clear' as const,storeOp:'store' as const})),
      depthStencilAttachment:{view:attachments.depth,depthClearValue:1,depthLoadOp:'clear',depthStoreOp:'store'}});
    pass.setBindGroup(0,cameraGroup);pass.setBindGroup(3,lightGroup);
    for(const draw of draws){pass.setPipeline(draw.mirrored?mirrored:normal);pass.setBindGroup(1,draw.material);pass.setBindGroup(2,draw.model);
     pass.setVertexBuffer(0,draw.vertex);pass.setIndexBuffer(draw.index,'uint32');pass.drawIndexed(draw.indexCount);}
    pass.end();
    let settled=false;
    const finish=()=>{if(!settled){settled=true;pending=false;}};
    return {submitted:finish,cancel:finish};
    } catch(error){pending=false;throw error;}
   },
   dispose,
  };
 } catch(error){await dispose();throw error;}
}
