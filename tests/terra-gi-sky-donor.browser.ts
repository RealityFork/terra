import {WORLD_GI_SKY_DONOR_BOUNCE_WGSL} from '../src/terra/gi/world/world-gi-sky-donor-bounce.ts';
const button=document.querySelector<HTMLButtonElement>('#run')!,out=document.querySelector<HTMLElement>('#result')!;
button.onclick=()=>{button.disabled=true;out.textContent='RUNNING';void(async()=>{
 let device:GPUDevice|undefined;const owned:GPUBuffer[]=[];
 try{
  const adapter=await navigator.gpu?.requestAdapter();if(!adapter)throw Error('WebGPU unavailable');
  device=await adapter.requestDevice();const d=device;d.pushErrorScope('validation');
  const records=new ArrayBuffer(2*144),f=new Float32Array(records),u=new Uint32Array(records);
  for(let i=0;i<2;i++){const o=i*36;f.set([1,.5,.25,1],o+8);f.set([0,0,0,1],o+16);u.set([0,0,1,2],o+20);}
  const hits=new ArrayBuffer(2*112),hf=new Float32Array(hits),hu=new Uint32Array(hits);
  for(let i=0;i<2;i++){const o=i*28;hu.set([0,0,1,1],o);hf[o+12]=1;hf.set([0,1,0,0],o+16);hf.set([0,-1,0,10000],o+24);}
  const shadows=new ArrayBuffer(2*112),sf=new Float32Array(shadows),su=new Uint32Array(shadows);
  for(let i=0;i<2;i++){const o=i*28;su.set([0,0,i,1],o);sf.set([0,1,0,10000],o+24);}
  const data=new ArrayBuffer(48),df=new Float32Array(data),du=new Uint32Array(data);df.set([2,2,2],0);df.set([2,2,2],4);du.set([2,1,0,0],8);
  function buffer(bytes:ArrayBuffer,usage:GPUBufferUsageFlags){const b=d.createBuffer({size:bytes.byteLength,usage,mappedAtCreation:true});
   new Uint8Array(b.getMappedRange()).set(new Uint8Array(bytes));b.unmap();owned.push(b);return b;}
  const rb=buffer(records,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC),pb=buffer(hits,GPUBufferUsage.STORAGE),
   sb=buffer(shadows,GPUBufferUsage.STORAGE),ub=buffer(data,GPUBufferUsage.UNIFORM);
  const read=d.createBuffer({size:records.byteLength,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});owned.push(read);
  const module=d.createShaderModule({code:WORLD_GI_SKY_DONOR_BOUNCE_WGSL}),info=await module.getCompilationInfo();
  const errors=info.messages.filter(x=>x.type==='error');if(errors.length)throw Error(errors.map(x=>x.message).join('; '));
  const pipeline=await d.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'resolve'}});
  const group=d.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[
   {binding:0,resource:{buffer:rb}},{binding:1,resource:{buffer:pb}},{binding:2,resource:{buffer:sb}},{binding:3,resource:{buffer:ub}}]});
  const encoder=d.createCommandEncoder(),pass=encoder.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(1);pass.end();
  encoder.copyBufferToBuffer(rb,0,read,0,records.byteLength);d.queue.submit([encoder.finish()]);await read.mapAsync(GPUMapMode.READ);
  const got=new Float32Array(read.getMappedRange().slice(0));read.unmap();
  for(let k=0;k<3;k++)if(Math.abs(got[16+k]!-[2,1,.5][k]!)>1e-6)throw Error('visible donor incorrect');
  for(let k=0;k<3;k++)if(got[36+16+k]!==0)throw Error('blocked donor leaked sky light');
  const error=await d.popErrorScope();if(error)throw Error(error.message);
  out.textContent='PASS: visible colored donor contributes; blocked donor remains dark';
 }catch(e){out.textContent='FAIL: '+String(e instanceof Error?e.stack??e.message:e);}
 finally{for(const b of owned)b.destroy();device?.destroy();button.disabled=false;}
})();};
