import {createScreenDiffuseSpatialOwner} from '../src/terra/gi/screen/screen-diffuse-spatial-owner.ts';
const result=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
button.onclick=()=>{button.disabled=true;result.textContent='RUNNING';void(async()=>{
 let device:GPUDevice|undefined,owner:Awaited<ReturnType<typeof createScreenDiffuseSpatialOwner>>|undefined;
 const textures:GPUTexture[]=[],buffers:GPUBuffer[]=[];
 try{
  const adapter=await navigator.gpu?.requestAdapter();if(!adapter)throw Error('WebGPU unavailable');device=await adapter.requestDevice();const d=device;d.pushErrorScope('validation');
  const tex=(format:GPUTextureFormat,usage:GPUTextureUsageFlags)=>{const t=d.createTexture({size:[17,1],format,usage});textures.push(t);return t;};
  const input=tex('rgba32float',GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST),normal=tex('rgba32float',GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST),depth=tex('depth32float',GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.RENDER_ATTACHMENT);
  const values=new Float32Array(17*4),normals=new Float32Array(17*4);values.set([1,0,0,1],0);values.set([0,0,1,1],16*4);
  for(let i=0;i<17;i++)normals.set([0,0,i===16?-1:1,1],i*4);
  d.queue.writeTexture({texture:input},values,{bytesPerRow:17*16},[17,1]);d.queue.writeTexture({texture:normal},normals,{bytesPerRow:17*16},[17,1]);
  owner=await createScreenDiffuseSpatialOwner(d,{width:17,height:1,input:input.createView(),depth:depth.createView(),normal:normal.createView(),step:8,maxBytes:10000,isCurrent:()=>true,raceDeviceLoss:p=>p,waitForRetirement:()=>d.queue.onSubmittedWorkDone()});
  const shader=d.createShaderModule({code:`@group(0) @binding(0) var input:texture_2d<f32>; @group(0) @binding(1) var<storage,read_write> out:array<vec4f>; @compute @workgroup_size(1) fn main(){out[0]=textureLoad(input,vec2i(8,0),0);}`});
  const pipeline=await d.createComputePipelineAsync({layout:'auto',compute:{module:shader,entryPoint:'main'}});
  const output=d.createBuffer({size:16,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC}),read=d.createBuffer({size:16,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});buffers.push(output,read);
  const group=d.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:owner.output},{binding:1,resource:{buffer:output}}]});
  const encoder=d.createCommandEncoder();encoder.beginRenderPass({colorAttachments:[],depthStencilAttachment:{view:depth.createView(),depthClearValue:.5,depthLoadOp:'clear',depthStoreOp:'store'}}).end();
  const token=owner.encode(encoder);const pass=encoder.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(1);pass.end();
  encoder.copyBufferToBuffer(output,0,read,0,16);d.queue.submit([encoder.finish()]);token.submitted();
  await read.mapAsync(GPUMapMode.READ);const sample=Array.from(new Float32Array(read.getMappedRange().slice(0)));read.unmap();
  if(Math.abs(sample[0]!-1/3)>.003||sample[2]!==0||Math.abs(sample[3]!-1/3)>.003)throw Error('stride sample or opposing normal mismatch '+JSON.stringify(sample));
  const error=await d.popErrorScope();if(error)throw Error(error.message);
  result.textContent='PASS: 8-pixel stride reads same-surface sample and rejects opposing normal: '+JSON.stringify(sample);
 }catch(error){result.textContent='FAIL: '+String(error instanceof Error?error.stack??error.message:error);}
 finally{await owner?.dispose().catch(()=>undefined);for(const b of buffers)b.destroy();for(const t of textures)t.destroy();device?.destroy();button.disabled=false;}
})();};
