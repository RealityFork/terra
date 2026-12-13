import {WORLD_SKY_COMPOSITE_WGSL,createWorldSkyComposite} from '../src/terra/gi/world/world-gi-sky-composite.ts';
const result=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
button.onclick=()=>{button.disabled=true;result.textContent='RUNNING';void(async()=>{
 let device:GPUDevice|undefined;const textures:GPUTexture[]=[],buffers:GPUBuffer[]=[];
 try{
  const adapter=await navigator.gpu?.requestAdapter();if(!adapter)throw Error('WebGPU unavailable');device=await adapter.requestDevice();const d=device;d.pushErrorScope('validation');
  const tex=(format:GPUTextureFormat,usage:GPUTextureUsageFlags)=>{const t=d.createTexture({size:[1,1],format,usage});textures.push(t);return t;};
  const depth=tex('depth32float',GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING);
  const normal=tex('rgba32float',GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST);
  const screen=tex('rgba32float',GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST);
  const albedo=tex('rgba32float',GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST);
  const output=tex('rgba16float',GPUTextureUsage.STORAGE_BINDING|GPUTextureUsage.COPY_SRC);
  for(const [texture,data] of [[normal,[0,0,1,1]],[screen,[.1,.1,.1,.5]],[albedo,[.2,.4,.6,1]]] as const)
   d.queue.writeTexture({texture},new Float32Array(data),{bytesPerRow:16},[1,1]);
  const values=new Float32Array(36);values.set([0,0,.5,1],0);values.set([0,0,1,0],4);values.set([2,1,.5,1],16);
  const records=d.createBuffer({size:144,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});buffers.push(records);d.queue.writeBuffer(records,0,values);
  const params=new ArrayBuffer(144),f=new Float32Array(params),u=new Uint32Array(params),id=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1];f.set(id);f.set(id,16);u.set([1,1,0,0],32);
  const uniform=d.createBuffer({size:144,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});buffers.push(uniform);d.queue.writeBuffer(uniform,0,params);
  const read=d.createBuffer({size:256,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});buffers.push(read);
  const shader=d.createShaderModule({code:WORLD_SKY_COMPOSITE_WGSL}),info=await shader.getCompilationInfo();const errors=info.messages.filter(m=>m.type==='error');if(errors.length)throw Error(errors.map(m=>m.message).join('; '));
  const pipe=await d.createComputePipelineAsync({layout:'auto',compute:{module:shader,entryPoint:'main'}});
  const group=d.createBindGroup({layout:pipe.getBindGroupLayout(0),entries:[{binding:0,resource:depth.createView()},{binding:1,resource:normal.createView()},
   {binding:2,resource:screen.createView()},{binding:3,resource:{buffer:records}},{binding:4,resource:{buffer:uniform}},{binding:5,resource:output.createView()},{binding:6,resource:albedo.createView()}]});
  const init=d.createCommandEncoder();init.beginRenderPass({colorAttachments:[],depthStencilAttachment:{view:depth.createView(),depthClearValue:.5,depthLoadOp:'clear',depthStoreOp:'store'}}).end();d.queue.submit([init.finish()]);
  async function sample(){const e=d.createCommandEncoder(),p=e.beginComputePass();p.setPipeline(pipe);p.setBindGroup(0,group);p.dispatchWorkgroups(1);p.end();e.copyTextureToBuffer({texture:output},{buffer:read,bytesPerRow:256},[1,1]);d.queue.submit([e.finish()]);
   await read.mapAsync(GPUMapMode.READ);const a=new Uint16Array(read.getMappedRange().slice(0));read.unmap();
   const half=(v:number)=>{const sign=(v&32768)?-1:1,e=(v>>10)&31,m=v&1023;return e===0?sign*Math.pow(2,-14)*m/1024:e===31?Infinity:sign*Math.pow(2,e-15)*(1+m/1024);};
   return Array.from(a.slice(0,4),half);}
  const valid=await sample();values[19]=2;d.queue.writeBuffer(records,0,values);const unknown=await sample();
  if(Math.abs(valid[0]!-.5)>.002||Math.abs(valid[1]!-.5)>.002||Math.abs(valid[2]!-.4)>.002||valid[3]!==1||
     Math.abs(unknown[0]!-.1)>.002||Math.abs(unknown[3]!-.5)>.002)throw Error('receiver color or unknown sample mismatch '+JSON.stringify({valid,unknown}));
  // A screen hit is already receiver-modulated and must not gain the world
  // estimator; a miss may use the sparse world result once.
  u[35]=1;d.queue.writeBuffer(uniform,0,params);values[19]=1;d.queue.writeBuffer(records,0,values);
  d.queue.writeTexture({texture:screen},new Float32Array([.1,.1,.1,1]),{bytesPerRow:16},[1,1]);
  const hybridHit=await sample();
  d.queue.writeTexture({texture:screen},new Float32Array([0,0,0,0]),{bytesPerRow:16},[1,1]);
  const hybridMiss=await sample();values[19]=2;d.queue.writeBuffer(records,0,values);const hybridUnknown=await sample();
  // A nearby parallel surface is not the receiver; a coplanar neighbour is.
  values[19]=1;values[2]=.58;d.queue.writeBuffer(records,0,values);const behindWall=await sample();
  u[35]=3;d.queue.writeBuffer(uniform,0,params);const behindWallAdaptive=await sample();
  values[2]=.5;values[0]=.05;d.queue.writeBuffer(records,0,values);const coplanar=await sample();
  if(behindWall.some(v=>v!==0)||behindWallAdaptive.some(v=>v!==0)||Math.abs(coplanar[0]!-.4)>.002)
   throw Error('surface separation mismatch '+JSON.stringify({behindWall,behindWallAdaptive,coplanar}));
  if(Math.abs(hybridHit[0]!-.1)>.002||hybridHit[3]!==1||
     Math.abs(hybridMiss[0]!-.4)>.002||Math.abs(hybridMiss[1]!-.4)>.002||Math.abs(hybridMiss[2]!-.3)>.002||
     hybridUnknown.some(v=>v!==0))throw Error('hybrid hit/miss/unknown mismatch '+JSON.stringify({hybridHit,hybridMiss,hybridUnknown}));
  let retired=false;
  const owner=await createWorldSkyComposite(d,{width:1,height:1,gridWidth:1,gridHeight:1,depth:depth.createView(),normal:normal.createView(),
   screen:screen.createView(),albedo:albedo.createView(),records,maxBytes:10000,isCurrent:()=>true,raceDeviceLoss:p=>p,
   waitForRetirement:async()=>{await d.queue.onSubmittedWorkDone();retired=true;}});
  const matrix=new Float32Array(id),cancelled=d.createCommandEncoder();
  owner.encode(cancelled,{width:1,height:1,view:matrix,inverseView:matrix,projection:matrix,inverseProjection:matrix,viewProjection:matrix}).cancel();
  await owner.dispose();if(!retired)throw Error('cancelled frame did not retire queued parameter write');
  const error=await d.popErrorScope();if(error)throw Error(error.message);result.textContent='PASS: receiver albedo, unknown samples, hybrid hit/miss: '+JSON.stringify({valid,unknown,hybridHit,hybridMiss,hybridUnknown,behindWall,coplanar});
 }catch(error){result.textContent='FAIL: '+String(error instanceof Error?error.stack??error.message:error);}
 finally{if(device)await device.queue.onSubmittedWorkDone().catch(()=>undefined);for(const b of buffers)b.destroy();for(const t of textures)t.destroy();device?.destroy();button.disabled=false;}
})();};
