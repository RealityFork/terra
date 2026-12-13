import {SCREEN_DIFFUSE_TEXTURED_SOURCE_WGSL} from '../../gi/screen/screen-diffuse-textured-source.ts';
import {snapshotScreenDiffuseFrame,type ScreenDiffuseFrame} from '../../gi/screen/screen-diffuse-frame.ts';
import {screenScopedSetup} from './static-renderer-screen-scopes.ts';

/** Borrowed attachment views and draw resources remain owned by the renderer.
 * Caller must validate revisions, material subset/UVs and complete alpha-tested
 * shadow caster coverage; encoder remains private until submitted/cancelled. */
export interface TexturedScreenSourceAttachments {
 readonly width:number;readonly height:number;readonly revision:object;
 readonly normal:GPUTextureView;readonly source:GPUTextureView;readonly albedo:GPUTextureView;readonly depth:GPUTextureView;
}
export interface TexturedScreenSourceDraw {
 readonly vertex:GPUBuffer;readonly index:GPUBuffer;readonly indexCount:number;readonly material:GPUBindGroup;
 readonly model:GPUBindGroup;readonly mirrored:boolean;readonly doubleSided:boolean;
}
export async function createStaticTexturedScreenDiffuseSource(device:GPUDevice,o:{
 readonly materialLayout:GPUBindGroupLayout;readonly modelLayout:GPUBindGroupLayout;
 readonly isCurrent:()=>boolean;readonly raceDeviceLoss:<T>(p:Promise<T>)=>Promise<T>;readonly waitForRetirement:()=>Promise<void>;
}){
 if(!o.isCurrent()||device.limits.maxColorAttachments<3||device.limits.maxColorAttachmentBytesPerSample<24)throw Error('textured screen source unavailable');
 const buffers:GPUBuffer[]=[];let wrote=false,closing=false,disposed=false,pending=false,disposal:Promise<void>|undefined;
 const dispose=()=>{closing=true;return disposal??=(async()=>{if(wrote)await o.waitForRetirement();for(const b of buffers)b.destroy();disposed=true;})();};
 try{
  const setup=await screenScopedSetup(device,()=>{
   const frameLayout=device.createBindGroupLayout({entries:[
    {binding:0,visibility:GPUShaderStage.VERTEX|GPUShaderStage.FRAGMENT,buffer:{type:'uniform',minBindingSize:144}},
    {binding:1,visibility:GPUShaderStage.FRAGMENT,buffer:{type:'uniform',minBindingSize:112}},
    {binding:2,visibility:GPUShaderStage.FRAGMENT,texture:{sampleType:'depth'}},
    {binding:3,visibility:GPUShaderStage.FRAGMENT,sampler:{type:'comparison'}},
   ]});
   const shader=device.createShaderModule({label:'Terra textured screen source',code:SCREEN_DIFFUSE_TEXTURED_SOURCE_WGSL});
   const layout=device.createPipelineLayout({bindGroupLayouts:[frameLayout,o.materialLayout,o.modelLayout]});return {frameLayout,shader,layout};
  },o.raceDeviceLoss);
  const info=await o.raceDeviceLoss(setup.shader.getCompilationInfo()),errors=info.messages.filter(x=>x.type==='error');
  if(errors.length)throw Error(errors.map(x=>x.message).join('; '));
  const pipelines:GPURenderPipeline[]=[];
  for(const doubleSided of [false,true])for(const mirrored of [false,true]){
   const descriptor:GPURenderPipelineDescriptor={layout:setup.layout,vertex:{module:setup.shader,entryPoint:'terraTexturedScreenSourceVertex',buffers:[{
    arrayStride:64,attributes:[{shaderLocation:0,offset:0,format:'float32x3'},{shaderLocation:1,offset:12,format:'float32x3'},
     {shaderLocation:2,offset:24,format:'float32x2'},{shaderLocation:3,offset:32,format:'float32x4'},{shaderLocation:4,offset:48,format:'float32x4'}]}]},
    fragment:{module:setup.shader,entryPoint:'terraTexturedScreenSourceFragment',targets:[{format:'rgba16float'},{format:'rgba16float'},{format:'rgba16float'}]},
    primitive:{topology:'triangle-list',frontFace:mirrored?'cw':'ccw',cullMode:doubleSided?'none':'back'},
    depthStencil:{format:'depth32float',depthWriteEnabled:true,depthCompare:'less'}};
   pipelines.push(await o.raceDeviceLoss(device.createRenderPipelineAsync(descriptor)));
  }
  if(!o.isCurrent())throw Error('textured screen source stale');
  const {camera,light}=await screenScopedSetup(device,()=>{
   const camera=device.createBuffer({size:144,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});buffers.push(camera);
   const light=device.createBuffer({size:112,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});buffers.push(light);return {camera,light};
  },o.raceDeviceLoss);
  if(!o.isCurrent())throw Error('textured screen source stale');
  return {
   encode(encoder:GPUCommandEncoder,attachments:TexturedScreenSourceAttachments,revision:object,frame:ScreenDiffuseFrame,shadow:{
    readonly depth:GPUTextureView;readonly sampler:GPUSampler;readonly lightViewProjection:ArrayLike<number>;readonly bias:number;
    readonly direction:readonly [number,number,number];readonly irradiance:readonly [number,number,number];
   },draws:readonly TexturedScreenSourceDraw[]){
    if(disposed||closing||pending||!o.isCurrent()||attachments.revision!==revision)throw Error('textured screen source unavailable or pending');
    const f=snapshotScreenDiffuseFrame(frame),len=Math.hypot(...shadow.direction);
    if(f.width!==attachments.width||f.height!==attachments.height||!shadow.depth||!shadow.sampler||
       shadow.lightViewProjection.length!==16||!Array.from(shadow.lightViewProjection).every(Number.isFinite)||
       !Number.isFinite(shadow.bias)||shadow.bias<0||shadow.bias>1||!Number.isFinite(len)||len<1e-8||
       !shadow.direction.every(Number.isFinite)||!shadow.irradiance.every(x=>Number.isFinite(x)&&x>=0&&x<=65504)||
       !draws.length||draws.some(x=>!Number.isSafeInteger(x.indexCount)||x.indexCount<=0||x.indexCount%3))
      throw Error('textured screen source frame unsupported');
    const cameraData=new Float32Array(36);cameraData.set(f.viewProjection);cameraData.set(f.view,16);
    cameraData.set([f.inverseView[12]!,f.inverseView[13]!,f.inverseView[14]!,1],32);
    const lightData=new Float32Array(28);lightData.set(shadow.lightViewProjection);lightData.set([shadow.direction[0]/len,shadow.direction[1]/len,shadow.direction[2]/len,0],16);
    lightData.set([...shadow.irradiance,0],20);lightData.set([shadow.bias,0,0,0],24);
    if(!Array.from(lightData).every(Number.isFinite))throw Error('textured screen source values exceed f32');
    pending=true;
    try{
     const group=device.createBindGroup({layout:setup.frameLayout,entries:[{binding:0,resource:{buffer:camera}},{binding:1,resource:{buffer:light}},
      {binding:2,resource:shadow.depth},{binding:3,resource:shadow.sampler}]});
     wrote=true;device.queue.writeBuffer(camera,0,cameraData);device.queue.writeBuffer(light,0,lightData);
     const pass=encoder.beginRenderPass({colorAttachments:[attachments.normal,attachments.source,attachments.albedo].map(view=>({view,clearValue:{r:0,g:0,b:0,a:0},loadOp:'clear' as const,storeOp:'store' as const})),
      depthStencilAttachment:{view:attachments.depth,depthClearValue:1,depthLoadOp:'clear',depthStoreOp:'store'}});
     pass.setBindGroup(0,group);
     for(const draw of draws){pass.setPipeline(pipelines[(draw.doubleSided?2:0)+(draw.mirrored?1:0)]!);pass.setBindGroup(1,draw.material);pass.setBindGroup(2,draw.model);
      pass.setVertexBuffer(0,draw.vertex);pass.setIndexBuffer(draw.index,'uint32');pass.drawIndexed(draw.indexCount);}
     pass.end();let settled=false;const finish=()=>{if(!settled){settled=true;pending=false;}};return {submitted:finish,cancel:finish};
    }catch(error){pending=false;throw error;}
   },dispose,
  };
 }catch(error){await dispose();throw error;}
}
