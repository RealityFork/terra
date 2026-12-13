import {screenDiffuseCompositeShader} from '../src/terra/gi/screen/screen-diffuse-composite-owner.ts';
const result=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
button.onclick=()=>{button.disabled=true;result.textContent='RUNNING';void(async()=>{
 let device:GPUDevice|undefined;const textures:GPUTexture[]=[],buffers:GPUBuffer[]=[];
 try{
  const adapter=await navigator.gpu?.requestAdapter();if(!adapter)throw Error('WebGPU unavailable');device=await adapter.requestDevice();const d=device;d.pushErrorScope('validation');
  const input=d.createTexture({size:[3,1],format:'rgba32float',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});
  const output=d.createTexture({size:[3,1],format:'rgba16float',usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC});textures.push(input,output);
  d.queue.writeTexture({texture:input},new Float32Array([.1,.05,.025,.25, 0,0,0,1, 0,0,0,0]),{bytesPerRow:48},[3,1]);
  const read=d.createBuffer({size:256,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});buffers.push(read);
  async function sample(normalize:boolean){
   const shader=d.createShaderModule({code:screenDiffuseCompositeShader(normalize)}),info=await shader.getCompilationInfo();
   const errors=info.messages.filter(m=>m.type==='error');if(errors.length)throw Error(errors.map(e=>e.message).join('; '));
   const pipe=await d.createRenderPipelineAsync({layout:'auto',vertex:{module:shader,entryPoint:'vs'},fragment:{module:shader,entryPoint:'fs',targets:[{format:'rgba16float'}]},primitive:{topology:'triangle-list'}});
   const group=d.createBindGroup({layout:pipe.getBindGroupLayout(0),entries:[{binding:0,resource:input.createView()}]});
   const encoder=d.createCommandEncoder(),pass=encoder.beginRenderPass({colorAttachments:[{view:output.createView(),loadOp:'clear',storeOp:'store',clearValue:[0,0,0,0]}]});
   pass.setPipeline(pipe);pass.setBindGroup(0,group);pass.draw(3);pass.end();encoder.copyTextureToBuffer({texture:output},{buffer:read,bytesPerRow:256},[3,1]);d.queue.submit([encoder.finish()]);
   await read.mapAsync(GPUMapMode.READ);const values=new Uint16Array(read.getMappedRange().slice(0));read.unmap();
   const half=(v:number)=>{const sign=v&32768?-1:1,e=(v>>10)&31,m=v&1023;return e===0?sign*Math.pow(2,-14)*m/1024:e===31?Infinity:sign*Math.pow(2,e-15)*(1+m/1024);};
   return Array.from(values.slice(0,12),half);
  }
  const raw=await sample(false),resolved=await sample(true),near=(a:number,b:number)=>Math.abs(a-b)<.002;
  if(!near(raw[0]!, .1)||!near(resolved[0]!, .4)||!near(resolved[1]!, .2)||!near(resolved[2]!, .1)||resolved.slice(4).some(x=>x!==0))
   throw Error('coverage, blocked black, or unknown mismatch '+JSON.stringify({raw,resolved}));
  const err=await d.popErrorScope();if(err)throw Error(err.message);
  result.textContent='PASS: weighted coverage resolved; confirmed black and unknown remain black '+JSON.stringify({raw,resolved});
 }catch(error){result.textContent='FAIL: '+String(error instanceof Error?error.stack??error.message:error);}
 finally{if(device)await device.queue.onSubmittedWorkDone().catch(()=>undefined);for(const b of buffers)b.destroy();for(const t of textures)t.destroy();device?.destroy();button.disabled=false;}
})();};
