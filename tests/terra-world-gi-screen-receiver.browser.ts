import {WORLD_GI_SCREEN_RECEIVER_WGSL} from '../src/terra/gi/world/world-gi-screen-receiver.ts';

const result=document.querySelector<HTMLPreElement>('#result')!;
const run=document.querySelector<HTMLButtonElement>('#run')!;
run.onclick=()=>{run.disabled=true;result.textContent='RUNNING';void(async()=>{
 let device:GPUDevice|undefined;
 const buffers:GPUBuffer[]=[];
 try{
  const adapter=await navigator.gpu?.requestAdapter();if(!adapter)throw Error('WebGPU adapter unavailable');
  device=await adapter.requestDevice();const d=device;d.pushErrorScope('validation');
  const shader=d.createShaderModule({code:WORLD_GI_SCREEN_RECEIVER_WGSL});
  const info=await shader.getCompilationInfo();const errors=info.messages.filter(m=>m.type==='error');
  if(errors.length)throw Error(errors.map(m=>m.message).join('; '));
  const pipeline=await d.createComputePipelineAsync({layout:'auto',compute:{module:shader,entryPoint:'terraWorldScreenReceiver'}});
  const count=5,data=new ArrayBuffer(count*144),floats=new Float32Array(data),ints=new Uint32Array(data);
  const set=(i:number,donor:number[],receiver:number[],hit:number,phase:number)=>{
   const n=i*36;floats.set([0,0,0,2],n+16);ints.set([0,0,hit,phase],n+20);
   floats.set([...donor,1],n+24);floats.set(receiver,n+28);
  };
  set(0,[2,1,.5],[.2,.4,.6,1],1,1);
  set(1,[9,9,9],[1,1,1,1],1,0);
  set(2,[1,1,1],[1.1,1,1,1],1,1);
  set(3,[8,8,8],[1,1,1,1],0,1);
  set(4,[0,0,0],[1,1,1,1],1,1);
  const make=(size:number,usage:GPUBufferUsageFlags,initial?:ArrayBuffer)=>{
   const b=d.createBuffer({size,usage,mappedAtCreation:!!initial});buffers.push(b);
   if(initial){new Uint8Array(b.getMappedRange()).set(new Uint8Array(initial));b.unmap();}return b;
  };
  const records=make(data.byteLength,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC,data);
  const paramsData=new ArrayBuffer(32);new Uint32Array(paramsData)[0]=count;
  const params=make(32,GPUBufferUsage.UNIFORM,paramsData);
  const read=make(data.byteLength,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ);
  const group=d.createBindGroup({layout:pipeline.getBindGroupLayout(1),entries:[
   {binding:0,resource:{buffer:records}},{binding:4,resource:{buffer:params}}]});
  const encoder=d.createCommandEncoder();const pass=encoder.beginComputePass();
  pass.setPipeline(pipeline);pass.setBindGroup(1,group);pass.dispatchWorkgroups(1);pass.end();
  encoder.copyBufferToBuffer(records,0,read,0,data.byteLength);d.queue.submit([encoder.finish()]);
  await read.mapAsync(GPUMapMode.READ);const values=new Float32Array(read.getMappedRange().slice(0));
  const ids=new Uint32Array(values.buffer);read.unmap();
  const near=(a:number,b:number)=>Math.abs(a-b)<1e-5;
  if(!near(values[16]!,0.4)||!near(values[17]!,0.4)||!near(values[18]!,0.3)||values[19]!==1||ids[23]!==2)
   throw Error('receiver multiplication mismatch '+Array.from(values.slice(16,24)));
  if(values[36+19]!==2||ids[36+23]!==0)throw Error('pending donor accepted');
  if(values[72+19]!==2||ids[72+23]!==3)throw Error('invalid receiver accepted');
  if(values[108+19]!==2)throw Error('missing hit accepted');
  if(values[144+19]!==1||values[144+16]!==0)throw Error('dark donor rejected');
  const validation=await d.popErrorScope();if(validation)throw Error(validation.message);
  await d.queue.onSubmittedWorkDone();
  result.textContent='PASS: receiver reflectance, unknown donor, invalid input, absent hit and dark donor';
 }catch(error){result.textContent='FAIL: '+String(error instanceof Error?error.stack??error.message:error);}
 finally{for(const b of buffers)b.destroy();device?.destroy();run.disabled=false;}
})();};
