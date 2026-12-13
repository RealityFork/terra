import {WORLD_GI_MASK_ALPHA_INTERVAL_WGSL} from '../src/terra/gi/world/world-gi-mask-alpha.ts';
const output=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
button.onclick=()=>{button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';void(async()=>{
 let device:GPUDevice|undefined,status='fail',message='';const buffers:GPUBuffer[]=[],pending=new Set<Promise<unknown>>(),errors:string[]=[];const deadline=performance.now()+30000;
 async function wait<T>(promise:Promise<T>,label:string){pending.add(promise);void promise.then(()=>pending.delete(promise),()=>pending.delete(promise));let timer=0;
  try{return await Promise.race([promise,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(Error(label+' timed out')),Math.max(0,deadline-performance.now()));})]);}finally{clearTimeout(timer);}}
 try{
  const adapter=navigator.gpu?await wait(navigator.gpu.requestAdapter(),'adapter'):null;if(!adapter){status='skip';message='WebGPU unavailable';return;}
  const opening=adapter.requestDevice();try{device=await wait(opening,'device');}catch(e){void opening.then(late=>late.destroy(),()=>undefined);throw e;}const d=device;
  d.addEventListener('uncapturederror',event=>errors.push(event.error.message));void d.lost.then(info=>{if(info.reason!=='destroyed')errors.push(info.message);},e=>errors.push(String(e)));
  const input=new Float32Array([0,.25,.5,0,.5,1,.5,0,.25,.75,.5,0,0,0,0,0,0,.75,1,0]);
  const mk=(size:number,usage:GPUBufferUsageFlags,initial?:Float32Array)=>{const b=d.createBuffer({size,usage,mappedAtCreation:!!initial});buffers.push(b);if(initial){new Float32Array(b.getMappedRange()).set(initial);b.unmap();}return b;};
  const src=mk(input.byteLength,GPUBufferUsage.STORAGE,input),out=mk(20,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC),read=mk(20,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ);
  const shader=WORLD_GI_MASK_ALPHA_INTERVAL_WGSL+`
@group(0) @binding(0) var<storage,read> input:array<vec4f>;
@group(0) @binding(1) var<storage,read_write> output:array<u32>;
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id:vec3u){
 let v=input[id.x];output[id.x]=terraWorldGiMaskClassify(v.xy,v.z);
}`;
  d.pushErrorScope('validation');const module=d.createShaderModule({code:shader}),info=await wait(module.getCompilationInfo(),'compile');
  if(info.messages.some(m=>m.type==='error'))throw Error(info.messages.map(m=>m.message).join(' | '));
  const pipeline=await wait(d.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'main'}}),'pipeline');
  const group=d.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:src}},{binding:1,resource:{buffer:out}}]});
  const encoder=d.createCommandEncoder(),pass=encoder.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(5);pass.end();encoder.copyBufferToBuffer(out,0,read,0,20);d.queue.submit([encoder.finish()]);
  await wait(read.mapAsync(GPUMapMode.READ),'readback');const result=Array.from(new Uint32Array(read.getMappedRange().slice(0)));read.unmap();
  const error=await wait(d.popErrorScope(),'validation');if(error)throw Error(error.message);
  if(result.join(',')!=='0,1,2,1,0')throw Error('classification mismatch '+result);await wait(d.queue.onSubmittedWorkDone(),'fence');if(errors.length)throw Error(errors.join(' | '));
  status='pass';message=JSON.stringify({result,scope:'certified MASK interval classifier only; no texture sampling, BVH or public rendering'});
 }catch(error){message=String(error instanceof Error?error.stack??error.message:error);}
 finally{const cleanup=(async()=>{await Promise.allSettled([...pending]);if(device){try{await device.queue.onSubmittedWorkDone();}catch{await device.lost.catch(()=>undefined);}for(const b of buffers)b.destroy();device.destroy();}})();
  let timer=0;const done=await Promise.race([cleanup.then(()=>true,()=>false),new Promise<boolean>(resolve=>{timer=window.setTimeout(()=>resolve(false),3000);})]);clearTimeout(timer);
  output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message+(done?'':' (cleanup pending)');button.disabled=!done;}
})();};
