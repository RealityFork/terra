import {SCREEN_DIFFUSE_SPATIAL_WGSL} from '../src/terra/gi/screen/screen-diffuse-spatial-owner.ts';
const result=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
button.onclick=()=>{button.disabled=true;result.textContent='RUNNING';void(async()=>{
 let device:GPUDevice|undefined;const textures:GPUTexture[]=[],buffers:GPUBuffer[]=[];
 try{
  const adapter=await navigator.gpu?.requestAdapter();if(!adapter)throw Error('WebGPU unavailable');
  device=await adapter.requestDevice();const d=device;d.pushErrorScope('validation');
  const texture=(format:GPUTextureFormat,usage:GPUTextureUsageFlags)=>{const t=d.createTexture({size:[3,1],format,usage});textures.push(t);return t;};
  const input=texture('rgba32float',GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST);
  const normal=texture('rgba32float',GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST);
  const depth=texture('depth32float',GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.RENDER_ATTACHMENT);
  const out=texture('rgba16float',GPUTextureUsage.STORAGE_BINDING|GPUTextureUsage.COPY_SRC);
  d.queue.writeTexture({texture:input},new Float32Array([1,0,0,1,0,0,0,0,0,0,1,1]),{bytesPerRow:48},[3,1]);
  d.queue.writeTexture({texture:normal},new Float32Array([0,0,1,1,0,0,1,1,0,0,-1,1]),{bytesPerRow:48},[3,1]);
  const module=d.createShaderModule({code:SCREEN_DIFFUSE_SPATIAL_WGSL}),info=await module.getCompilationInfo();
  const issues=info.messages.filter(x=>x.type==='error');if(issues.length)throw Error(issues.map(x=>x.message).join('; '));
  const pipeline=await d.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'main'}});
  const group=d.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[
   {binding:0,resource:input.createView()},{binding:1,resource:depth.createView()},
   {binding:2,resource:normal.createView()},{binding:3,resource:out.createView()}]});
  const read=d.createBuffer({size:256,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});buffers.push(read);
  const encoder=d.createCommandEncoder();
  const render=encoder.beginRenderPass({colorAttachments:[],depthStencilAttachment:{view:depth.createView(),depthClearValue:.5,depthLoadOp:'clear',depthStoreOp:'store'}});render.end();
  const compute=encoder.beginComputePass();compute.setPipeline(pipeline);compute.setBindGroup(0,group);compute.dispatchWorkgroups(1);compute.end();
  encoder.copyTextureToBuffer({texture:out},{buffer:read,bytesPerRow:256},[3,1]);d.queue.submit([encoder.finish()]);
  await read.mapAsync(GPUMapMode.READ);const data=new Uint16Array(read.getMappedRange().slice(0));read.unmap();
  const half=(v:number)=>{const sign=(v&32768)?-1:1,e=(v>>10)&31,m=v&1023;return e===0?sign*Math.pow(2,-14)*m/1024:e===31?Infinity:sign*Math.pow(2,e-15)*(1+m/1024);};
  const samples=[0,1,2].map(i=>Array.from(data.slice(i*4,i*4+4),half));
  if(Math.abs(samples[1]![0]!-1/3)>.002||samples[1]![2]!==0||Math.abs(samples[1]![3]!-1/3)>.002||
     samples[2]![0]!==0||Math.abs(samples[2]![2]!-1)>.002)throw Error('filter value or edge mismatch '+JSON.stringify(samples));
  const validation=await d.popErrorScope();if(validation)throw Error(validation.message);await d.queue.onSubmittedWorkDone();
  result.textContent='PASS: bounded filtering, unknown-ray weighting, opposing-normal edge: '+JSON.stringify(samples);
 }catch(error){result.textContent='FAIL: '+String(error instanceof Error?error.stack??error.message:error);}
 finally{for(const b of buffers)b.destroy();for(const t of textures)t.destroy();device?.destroy();button.disabled=false;}
})();};
