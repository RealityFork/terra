import {createWorldGiScreenGrid} from '../src/terra/gi/world/world-gi-screen-grid-owner.ts';
const result=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
button.onclick=()=>{button.disabled=true;result.textContent='RUNNING';void(async()=>{
 let device:GPUDevice|undefined,owner:Awaited<ReturnType<typeof createWorldGiScreenGrid>>|undefined,jittered:Awaited<ReturnType<typeof createWorldGiScreenGrid>>|undefined;
 const textures:GPUTexture[]=[],buffers:GPUBuffer[]=[];
 try{
  const adapter=await navigator.gpu?.requestAdapter();if(!adapter)throw Error('WebGPU unavailable');
  device=await adapter.requestDevice();const d=device;d.pushErrorScope('validation');
  const tex=(format:GPUTextureFormat,usage:GPUTextureUsageFlags)=>{const t=d.createTexture({size:[2,2],format,usage});textures.push(t);return t;};
  const depth=tex('depth32float',GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING);
  const normal=tex('rgba32float',GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST);
  const albedo=tex('rgba32float',GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST);
  const screen=tex('rgba32float',GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST);
  const data=(v:number[])=>new Float32Array([...v,...v,...v,...v]);
  d.queue.writeTexture({texture:normal},data([0,0,1,1]),{bytesPerRow:32},[2,2]);
  d.queue.writeTexture({texture:albedo},data([.2,.4,.6,1]),{bytesPerRow:32},[2,2]);
  d.queue.writeTexture({texture:screen},data([0,0,0,0]),{bytesPerRow:32},[2,2]);
  const init=d.createCommandEncoder();init.beginRenderPass({colorAttachments:[],depthStencilAttachment:{view:depth.createView(),depthClearValue:.5,depthLoadOp:'clear',depthStoreOp:'store'}}).end();d.queue.submit([init.finish()]);
  const identity=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1];
  const inv=[0,0,-1,0,0,1,0,0,1,0,0,0,0,0,0,1],view=[0,0,1,0,0,1,0,0,-1,0,0,0,0,0,0,1];
  owner=await createWorldGiScreenGrid(d,{width:1,height:1,rangeCount:1,materialCount:1,maxBytes:10000,maxWork:1_000_000,maxDispatches:20,
   isCurrent:()=>true,raceDeviceLoss:p=>p,waitForRetirement:()=>d.queue.onSubmittedWorkDone()});
  const read=d.createBuffer({size:288,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});buffers.push(read);
  const frame={width:2,height:2,view,inverseView:inv,projection:identity,inverseProjection:identity,viewProjection:view};
  const attachments={depth:depth.createView(),normal:normal.createView(),albedo:albedo.createView(),screen:screen.createView()};
  const encoder=d.createCommandEncoder();const token=owner.encode(encoder,frame,attachments,17);encoder.copyBufferToBuffer(owner.records,0,read,0,144);
  d.queue.submit([encoder.finish()]);token.submitted();await read.mapAsync(GPUMapMode.READ);
  const output=new Float32Array(read.getMappedRange().slice(0));read.unmap();
  const hash=(x:number)=>{x=(x^(x>>>16))>>>0;x=Math.imul(x,0x7feb352d)>>>0;x=(x^(x>>>15))>>>0;x=Math.imul(x,0x846ca68b)>>>0;return (x^(x>>>16))>>>0;};
  const seed=(3+hash(17))>>>0,u=(hash(seed)>>>8)/16777216,v=(hash((seed^0x9e3779b9)>>>0)>>>8)/16777216;
  const expected=[Math.sqrt(1-u),Math.sqrt(u)*Math.sin(2*Math.PI*v),-Math.sqrt(u)*Math.cos(2*Math.PI*v)];
  if(expected.some((x,i)=>Math.abs(output[12+i]!-x)>1e-5)||output[19]!==2||Math.abs(output[28]!-.2)>1e-5)
   throw Error('incorrect world direction or record: '+JSON.stringify({expected,got:Array.from(output.slice(12,16))}));
  d.queue.writeTexture({texture:screen},data([0,0,0,.5]),{bytesPerRow:32},[2,2]);
  const next=d.createCommandEncoder();const skip=owner.encode(next,frame,attachments,17);next.copyBufferToBuffer(owner.records,0,read,144,144);d.queue.submit([next.finish()]);skip.submitted();
  await read.mapAsync(GPUMapMode.READ);const skipped=new Float32Array(read.getMappedRange().slice(144,288));read.unmap();
  if(skipped[19]!==2||skipped[3]!==0)throw Error('partial screen hit should be unavailable');
  jittered=await createWorldGiScreenGrid(d,{width:1,height:1,rangeCount:1,materialCount:1,sampling:'all-surfaces',jitter:true,
   maxBytes:10000,maxWork:1_000_000,maxDispatches:20,isCurrent:()=>true,raceDeviceLoss:p=>p,waitForRetirement:()=>d.queue.onSubmittedWorkDone()});
  const positions=new Set<string>();
  for(const seed of [0,2,8,10]){
   const e=d.createCommandEncoder(),t=jittered.encode(e,frame,attachments,seed);e.copyBufferToBuffer(jittered.records,0,read,0,144);
   d.queue.submit([e.finish()]);t.submitted();await read.mapAsync(GPUMapMode.READ);
   const r=new Float32Array(read.getMappedRange().slice(0));read.unmap();
   if(r[3]!==1)throw Error('all-surfaces jitter rejected valid sample');positions.add(Array.from(r.slice(0,3)).join(','));
  }
  if(positions.size!==4)throw Error('grid jitter did not visit four distinct pixels '+JSON.stringify([...positions]));
  const validation=await d.popErrorScope();if(validation)throw Error(validation.message);
  result.textContent='PASS: matching ray, partial hit rejection, and grid jitter covering four pixels';
 }catch(error){result.textContent='FAIL: '+String(error instanceof Error?error.stack??error.message:error);}
 finally{await owner?.dispose();await jittered?.dispose();for(const b of buffers)b.destroy();for(const t of textures)t.destroy();device?.destroy();button.disabled=false;}
})();};
