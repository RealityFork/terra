import {createScreenDiffuseTemporalOwner} from '../src/terra/gi/screen/screen-diffuse-temporal-owner.ts';
const output=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
button.onclick=()=>{button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';void(async()=>{
 let device:GPUDevice|undefined,owner:Awaited<ReturnType<typeof createScreenDiffuseTemporalOwner>>|undefined,status='fail',message='';
 const buffers:GPUBuffer[]=[],textures:GPUTexture[]=[],pending=new Set<Promise<unknown>>(),errors:string[]=[];
 const deadline=performance.now()+30000;
 async function wait<T>(promise:Promise<T>,label:string):Promise<T>{
  pending.add(promise);void promise.then(()=>pending.delete(promise),()=>pending.delete(promise));
  let timer=0;try{return await Promise.race([promise,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(Error(label+' timed out')),Math.max(0,deadline-performance.now()));})]);}
  finally{clearTimeout(timer);}
 }
 try{
  const adapter=navigator.gpu?await wait(navigator.gpu.requestAdapter(),'adapter'):null;
  if(!adapter){status='skip';message='WebGPU unavailable';return;}
  const opening=adapter.requestDevice();try{device=await wait(opening,'device');}catch(e){void opening.then(d=>d.destroy(),()=>undefined);throw e;}
  const d=device;d.addEventListener('uncapturederror',e=>errors.push(e.error.message));
  const lost=d.lost.then(()=>{throw Error('device lost');});const race=<T>(p:Promise<T>)=>Promise.race([p,lost]);
  const input=d.createTexture({size:[1,1],format:'rgba16float',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});textures.push(input);
  owner=await wait(createScreenDiffuseTemporalOwner(d,{width:1,height:1,input:input.createView(),maxBytes:32,
   isCurrent:()=>true,raceDeviceLoss:race,waitForRetirement:async()=>{try{await d.queue.onSubmittedWorkDone();}catch{await d.lost;}}}),'temporal owner');
  const module=d.createShaderModule({code:`
@group(0) @binding(0) var image:texture_2d<f32>;
@group(0) @binding(1) var<storage,read_write> values:array<vec4f>;
@compute @workgroup_size(1) fn main(){values[0]=textureLoad(image,vec2i(0),0);}
`});
  const info=await wait(module.getCompilationInfo(),'shader');if(info.messages.some(m=>m.type==='error'))throw Error('readback shader invalid');
  const pipeline=await wait(d.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'main'}}),'pipeline');
  async function sample(count:number,half:readonly number[]){
   d.queue.writeTexture({texture:input},new Uint16Array(half),{bytesPerRow:8},{width:1,height:1});
   const encoder=d.createCommandEncoder(),token=owner!.encode(encoder,count);
   const result=d.createBuffer({size:16,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
   const read=d.createBuffer({size:16,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});buffers.push(result,read);
   const group=d.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:token.view},{binding:1,resource:{buffer:result}}]});
   const pass=encoder.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(1);pass.end();
   encoder.copyBufferToBuffer(result,0,read,0,16);d.queue.submit([encoder.finish()]);token.submitted();
   await wait(read.mapAsync(GPUMapMode.READ),'readback');const value=Array.from(new Float32Array(read.getMappedRange().slice(0)));read.unmap();return value;
  }
  const first=await sample(0,[0x3c00,0,0,0x3c00]);
  const mean=await sample(1,[0,0,0,0]);
  const third=await sample(2,[0x3800,0,0,0x3c00]);
  const reset=await sample(0,[0x3400,0,0,0x3c00]);
  const near=(a:number,b:number)=>Math.abs(a-b)<.002;
  if(!near(first[0]!,1)||!near(first[3]!,1)||!near(mean[0]!,.5)||!near(mean[3]!,.5)||
     !near(third[0]!,.5)||!near(third[3]!,2/3)||!near(reset[0]!,.25)||!near(reset[3]!,1))
   throw Error('temporal mean or reset mismatch '+JSON.stringify({first,mean,third,reset}));
  await wait(d.queue.onSubmittedWorkDone(),'fence');if(errors.length)throw Error(errors.join(' | '));
  status='pass';message=JSON.stringify({first,mean,third,reset,scope:'GPU running mean of RGB and fractional hit coverage; reset starts fresh; synthetic 1 pixel'});
 }catch(e){message=String(e instanceof Error?e.stack??e.message:e);}
 finally{
  const cleanup=(async()=>{await Promise.allSettled([...pending]);await owner?.dispose();if(device){try{await device.queue.onSubmittedWorkDone();}catch{await device.lost;}
   for(const b of buffers)b.destroy();for(const t of textures)t.destroy();device.destroy();}})();
  let timer=0;const done=await Promise.race([cleanup.then(()=>true,()=>false),new Promise<boolean>(resolve=>{timer=window.setTimeout(()=>resolve(false),3000);})]);clearTimeout(timer);
  output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message+(done?'':' (cleanup pending)');button.disabled=!done;
 }
})();};
