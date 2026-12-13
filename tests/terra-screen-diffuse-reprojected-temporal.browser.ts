import {createScreenDiffuseReprojectedTemporalOwner} from '../src/terra/gi/screen/screen-diffuse-reprojected-temporal-owner.ts';
import type {ScreenDiffuseFrame} from '../src/terra/gi/screen/screen-diffuse-frame.ts';

const output=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
button.onclick=()=>{button.disabled=true;output.textContent='RUNNING';void(async()=>{
 let device:GPUDevice|undefined,owner:Awaited<ReturnType<typeof createScreenDiffuseReprojectedTemporalOwner>>|undefined;
 const textures:GPUTexture[]=[],buffers:GPUBuffer[]=[];
 try{
  const adapter=await navigator.gpu?.requestAdapter();if(!adapter)throw Error('WebGPU unavailable');
  device=await adapter.requestDevice();const d=device;d.pushErrorScope('validation');
  const create=(format:GPUTextureFormat,usage:GPUTextureUsageFlags)=>{const t=d.createTexture({size:[2,1],format,usage});textures.push(t);return t;};
  const input=create('rgba16float',GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST);
  const normal=create('rgba16float',GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST);
  const depth=create('depth32float',GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.RENDER_ATTACHMENT);
  owner=await createScreenDiffuseReprojectedTemporalOwner(d,{width:2,height:1,input:input.createView(),depth:depth.createView(),normal:normal.createView(),
   maxBytes:10000,isCurrent:()=>true,raceDeviceLoss:p=>p,waitForRetirement:()=>d.queue.onSubmittedWorkDone()});
  const shader=d.createShaderModule({code:`
@group(0) @binding(0) var input:texture_2d<f32>;
@group(0) @binding(1) var<storage,read_write> output:array<vec4f>;
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id:vec3u){
 if(id.x<2u){output[id.x]=textureLoad(input,vec2i(id.xy),0);}
}`});
  const pipeline=await d.createComputePipelineAsync({layout:'auto',compute:{module:shader,entryPoint:'main'}});
  const result=d.createBuffer({size:32,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC}),read=d.createBuffer({size:32,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});buffers.push(result,read);
  const identity=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
  function camera(translate:number,far=false):ScreenDiffuseFrame{
   const view=identity.slice(),inverseView=identity.slice();view[12]=-translate;inverseView[12]=translate;
   const projection=identity.slice(),inverseProjection=identity.slice(),viewProjection=view.slice();
   if(far){projection[10]=.005;inverseProjection[10]=200;viewProjection[10]=.005;}
   return {width:2,height:1,view,inverseView,projection,inverseProjection,viewProjection};
  }
  const plus=0x3c00,minus=0xbc00,zero=0;
  async function frame(options:{translation:number;reset:boolean;values:number[];normalRight?:number;depth?:number;far?:boolean;reuseOnly?:boolean}){
   const values=options.values.flatMap(v=>[v,zero,zero,plus]);d.queue.writeTexture({texture:input},new Uint16Array(values),{bytesPerRow:16},[2,1]);
   d.queue.writeTexture({texture:normal},new Uint16Array([zero,zero,plus,plus,zero,zero,options.normalRight??plus,plus]),{bytesPerRow:16},[2,1]);
   const encoder=d.createCommandEncoder();const pass=encoder.beginRenderPass({colorAttachments:[],depthStencilAttachment:{
    view:depth.createView(),depthClearValue:options.depth??.5,depthLoadOp:'clear',depthStoreOp:'store'}});pass.end();
   const token=owner!.encode(encoder,camera(options.translation,options.far),options.reset,8,options.reuseOnly??false);
   const group=d.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:token.view},{binding:1,resource:{buffer:result}}]});
   const readPass=encoder.beginComputePass();readPass.setPipeline(pipeline);readPass.setBindGroup(0,group);readPass.dispatchWorkgroups(2);readPass.end();
   encoder.copyBufferToBuffer(result,0,read,0,32);d.queue.submit([encoder.finish()]);token.submitted();
   await read.mapAsync(GPUMapMode.READ);const v=Array.from(new Float32Array(read.getMappedRange().slice(0)));read.unmap();return v;
  }
  const near=(a:number,b:number)=>Math.abs(a-b)<.002;
  await frame({translation:0,reset:true,values:[zero,plus]});
  const moved=await frame({translation:1,reset:false,values:[zero,zero]});
  await frame({translation:0,reset:true,values:[zero,plus]});
  const reuse=await frame({translation:1,reset:false,values:[zero,zero],reuseOnly:true});
  const afterReuse=await frame({translation:1,reset:false,values:[zero,zero]});
  const noHistory=await frame({translation:1,reset:true,values:[plus,plus],reuseOnly:true});
  if(!near(reuse[0]!,1)||!near(afterReuse[0]!,0.5)||!near(noHistory[0]!,0))
   throw Error('reuse-only history mismatch '+JSON.stringify({reuse,afterReuse,noHistory}));
  const lightReset=await frame({translation:1,reset:true,values:[0x3400,zero]});
  await frame({translation:0,reset:true,values:[zero,plus],normalRight:minus});
  const normalReject=await frame({translation:1,reset:false,values:[zero,zero]});
  await frame({translation:0,reset:true,values:[zero,plus]});
  const depthReject=await frame({translation:1,reset:false,values:[zero,zero],depth:.2});
  await frame({translation:0,reset:true,values:[zero,plus],far:true});
  const farLayerReject=await frame({translation:1,reset:false,values:[zero,zero],depth:.5004,far:true});
  if(!near(farLayerReject[0]!,0))throw Error('far parallel layer reused history '+JSON.stringify({farLayerReject}));
  if(!near(moved[0]!,0.5)||!near(moved[4]!,0)||!near(lightReset[0]!,0.25)||
     !near(normalReject[0]!,0)||!near(depthReject[0]!,0))
   throw Error('history reuse/rejection mismatch '+JSON.stringify({moved,lightReset,normalReject,depthReject}));
  const error=await d.popErrorScope();if(error)throw Error(error.message);
  output.textContent='PASS: camera reprojection, disocclusion, normal rejection and explicit light reset: '+JSON.stringify({moved,reuse,afterReuse,noHistory,lightReset,normalReject,depthReject,farLayerReject});
 }catch(error){output.textContent='FAIL: '+String(error instanceof Error?error.stack??error.message:error);}
 finally{await owner?.dispose().catch(()=>undefined);for(const t of textures)t.destroy();for(const b of buffers)b.destroy();device?.destroy();button.disabled=false;}
})();};
