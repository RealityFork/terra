import {createSurfelGiCache} from '../../../src/terra/gi/surfel/surfel-gi-cache.ts';
import {createSurfelExtraRaySource} from '../../../src/terra/gi/surfel/surfel-gi-ray-source.ts';
import {createSurfelIndirectBounce} from '../../../src/terra/gi/surfel/surfel-gi-indirect-bounce.ts';
const result=document.querySelector<HTMLElement>('#result')!;
const check=(condition:unknown,message:string)=>{if(!condition)throw Error(message);};
const close=(a:number,b:number)=>Math.abs(a-b)<.01;
async function main(){
 const adapter=await navigator.gpu?.requestAdapter();if(!adapter)throw Error('WebGPU unavailable');
 const device=await adapter.requestDevice();
 const errors:string[]=[];device.addEventListener('uncapturederror',e=>errors.push(e.error.message));
 const records=device.createBuffer({size:288,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC});
 const depth=device.createTexture({size:[1,1],format:'depth32float',usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING});
 const makeFloat=()=>device.createTexture({size:[1,1],format:'rgba32float',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});
 const normal=makeFloat(),albedo=makeFloat(),fallback=makeFloat();
 const setPixel=(texture:GPUTexture,values:number[])=>device.queue.writeTexture({texture},new Float32Array(values),{bytesPerRow:16},{width:1,height:1});
 setPixel(normal,[0,0,1,1]);setPixel(albedo,[.5,.5,.5,1]);setPixel(fallback,[0,0,0,0]);
 const clear=device.createCommandEncoder(),clearPass=clear.beginRenderPass({colorAttachments:[],depthStencilAttachment:{view:depth.createView(),depthLoadOp:'clear',depthClearValue:.5,depthStoreOp:'store'}});
 clearPass.end();device.queue.submit([clear.finish()]);
 const identity=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
 const frame={width:1,height:1,view:identity,inverseView:identity,projection:identity,inverseProjection:identity,viewProjection:identity};
 const owner=await createSurfelGiCache(device,{width:1,height:1,records,recordCount:2,depth:depth.createView(),normal:normal.createView(),albedo:albedo.createView(),fallback:fallback.createView(),
  capacity:64,cellSize:1,maxSamples:128,maxAge:600,maxBytes:1024*1024,isCurrent:()=>true,raceDeviceLoss:async p=>p,waitForRetirement:async()=>device.queue.onSubmittedWorkDone()});
 const read=device.createBuffer({size:64*64,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
 const readTexture=device.createBuffer({size:256,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
 const f16=(bits:number)=>{const sign=(bits&0x8000)?-1:1,exp=(bits>>10)&31,frac=bits&1023;return exp===0?sign*Math.pow(2,-14)*frac/1024:exp===31?sign*Infinity:sign*Math.pow(2,exp-15)*(1+frac/1024);};
 async function step(rgb:number[],valid:boolean,reset:boolean,other?:{firstX:number;secondX:number}){
  const record=new Float32Array(72);record.set([other?.firstX??0,0,.5,1],0);record.set([0,0,1,0],4);record.set([...rgb,valid?1:2],16);
  if(other){record.set([other.secondX,0,.5,1],36);record.set([0,0,1,0],40);record.set([0,0,1,1],52);}
  device.queue.writeBuffer(records,0,record);
  const encoder=device.createCommandEncoder(),token=owner.encode(encoder,frame,reset);
  encoder.copyBufferToBuffer(owner.debugCache,0,read,0,64*64);
  encoder.copyTextureToBuffer({texture:owner.debugTexture},{buffer:readTexture,bytesPerRow:256},{width:1,height:1});
  device.queue.submit([encoder.finish()]);token.submitted();
  await read.mapAsync(GPUMapMode.READ);
  const bytes=read.getMappedRange().slice(0),f=new Float32Array(bytes),u=new Uint32Array(bytes);read.unmap();
  const indices=Array.from({length:64},(_,i)=>i).filter(i=>u[i*16+12]!==0);
  await readTexture.mapAsync(GPUMapMode.READ);const pix=new Uint16Array(readTexture.getMappedRange().slice(0));readTexture.unmap();
  return {entries:indices.map(i=>({count:f[i*16+7]!,rgb:[f[i*16+8]!,f[i*16+9]!,f[i*16+10]!]})),pixel:[f16(pix[0]!),f16(pix[1]!),f16(pix[2]!)]};
 }
 const first=await step([1,.5,.25],true,true);
 check(first.entries.length===1&&close(first.entries[0]!.rgb[0]!,1)&&close(first.entries[0]!.rgb[1]!, .5)&&first.entries[0]!.count===1&&close(first.pixel[0]!, .5)&&close(first.pixel[1]!, .25),'First valid ray was not stored');
 const extra=await createSurfelExtraRaySource(device,{gridRecords:records,gridCount:2,extraCount:2,capacity:64,maxBytes:1024*1024,
  isCurrent:()=>true,raceDeviceLoss:async p=>p,waitForRetirement:async()=>device.queue.onSubmittedWorkDone()});
 const rayRead=device.createBuffer({size:4*144,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
 const rayEncoder=device.createCommandEncoder(),rayToken=extra.encode(rayEncoder,owner.debugCache);
 rayEncoder.copyBufferToBuffer(extra.records,0,rayRead,0,4*144);device.queue.submit([rayEncoder.finish()]);rayToken.submitted();
 await rayRead.mapAsync(GPUMapMode.READ);const rayData=new Float32Array(rayRead.getMappedRange().slice(0));rayRead.unmap();
 const rayOffset=2*36,rayLength=Math.hypot(rayData[rayOffset+12]!,rayData[rayOffset+13]!,rayData[rayOffset+14]!);
 check(close(rayData[3]!,1)&&close(rayData[rayOffset+3]!,1)&&close(rayData[rayOffset+2]!, .5)&&
  close(rayLength,1)&&rayData[rayOffset+14]!>0&&rayData[rayOffset+19]===2&&rayData[rayOffset+31]===1,
  'Cached surfel did not generate a valid independent world ray');
 await extra.dispose();rayRead.destroy();
 const primary=device.createBuffer({size:2*112,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
 const hitBuffer=new ArrayBuffer(2*144),hitFloats=new Float32Array(hitBuffer),hitInts=new Uint32Array(hitBuffer);
 hitFloats.set([.5,.5,.5,1],8);hitFloats.set([.1,.1,.1,1],16);hitInts.set([0,0,1,2],20);
 hitFloats.set([.2,.3,.4,1],36+16);device.queue.writeBuffer(records,0,hitBuffer);
 const primaryData=new ArrayBuffer(2*112),primaryFloats=new Float32Array(primaryData),primaryInts=new Uint32Array(primaryData);
 primaryInts.set([0,0,1,1],0);primaryFloats.set([1,0,0,0],12);primaryFloats.set([0,0,1,0],16);
 primaryFloats.set([0,0,-.5,0],20);primaryFloats.set([0,0,1,0],24);device.queue.writeBuffer(primary,0,primaryData);
 const bounce=await createSurfelIndirectBounce(device,{records,primary,cache:owner.debugCache,count:2,capacity:64,cellSize:1,maxAge:600,maxBytes:1024*1024,
  isCurrent:()=>true,raceDeviceLoss:async p=>p,waitForRetirement:async()=>device.queue.onSubmittedWorkDone()});
 const hitRead=device.createBuffer({size:2*144,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
 const bounceEncoder=device.createCommandEncoder(),bounceToken=bounce.encode(bounceEncoder,owner.frameIndex);
 bounceEncoder.copyBufferToBuffer(records,0,hitRead,0,2*144);device.queue.submit([bounceEncoder.finish()]);bounceToken.submitted();
 await hitRead.mapAsync(GPUMapMode.READ);const bounced=new Float32Array(hitRead.getMappedRange().slice(0));hitRead.unmap();
 check(close(bounced[16]!, .6)&&close(bounced[17]!, .35)&&close(bounced[18]!, .225),'Cached indirect was not reflected at BVH hit');
 check(close(bounced[36+16]!, .2)&&close(bounced[36+17]!, .3),'Miss incorrectly received indirect bounce');
 // A red diffuse surface must transfer red energy only.
 hitFloats.set([1,0,0,1],8);device.queue.writeBuffer(records,0,hitBuffer);
 const colored=device.createCommandEncoder(),colorToken=bounce.encode(colored,owner.frameIndex);
 colored.copyBufferToBuffer(records,0,hitRead,0,2*144);device.queue.submit([colored.finish()]);colorToken.submitted();
 await hitRead.mapAsync(GPUMapMode.READ);const colorBounce=new Float32Array(hitRead.getMappedRange().slice(0));hitRead.unmap();
 check(close(colorBounce[16]!,1.1)&&close(colorBounce[17]!, .1)&&close(colorBounce[18]!, .1),'Diffuse bounce ignored surface color');
 // A surface displaced beyond the plane gate must not borrow this surfel.
 hitFloats.set([.5,.5,.5,1],8);device.queue.writeBuffer(records,0,hitBuffer);primaryFloats.set([0,0,-.2,0],20);device.queue.writeBuffer(primary,0,primaryData);
 const separate=device.createCommandEncoder(),separateToken=bounce.encode(separate,owner.frameIndex);
 separate.copyBufferToBuffer(records,0,hitRead,0,2*144);device.queue.submit([separate.finish()]);separateToken.submitted();
 await hitRead.mapAsync(GPUMapMode.READ);const isolated=new Float32Array(hitRead.getMappedRange().slice(0));hitRead.unmap();
 check(close(isolated[16]!, .1)&&close(isolated[17]!, .1),'Distant parallel surface borrowed cached indirect light');
 await bounce.dispose();hitRead.destroy();primary.destroy();
 const second=await step([0,0,0],true,false);
 check(second.entries.length===1&&close(second.entries[0]!.rgb[0]!, .5)&&close(second.entries[0]!.rgb[1]!, .25)&&second.entries[0]!.count===2&&close(second.pixel[0]!, .25),'Temporal sample average failed');
 const reset=await step([0,0,0],true,true);
 check(reset.entries.length===1&&close(reset.entries[0]!.rgb[0]!,0)&&reset.entries[0]!.count===1&&close(reset.pixel[0]!,0),'Lighting reset retained stale radiance');
 const invalid=await step([1,1,1],false,true);
 check(invalid.entries.length===0&&close(invalid.pixel[0]!,0),'Unknown ray incorrectly entered cache');
 const indexFor=(x:number)=>{let key=(1+((x+256)|(256<<9)|(256<<18)|(4<<27)))>>>0;
  key=Math.imul((key^(key>>>16))>>>0,0x7feb352d)>>>0;key=Math.imul((key^(key>>>15))>>>0,0x846ca68b)>>>0;
  return (key^(key>>>16))&63;};
 const seen=new Map<number,number>();let pair:[number,number]|undefined;
 for(let x=0;x<128&&!pair;x++){const slot=indexFor(x),previous=seen.get(slot);if(previous!==undefined)pair=[previous,x];else seen.set(slot,x);}
 check(pair,'Failed to construct a hash collision');
 const collision=await step([1,0,0],true,true,{firstX:pair![0]+.25,secondX:pair![1]+.25});
 check(collision.entries.length===1&&collision.entries[0]!.count===1&&
  ((close(collision.entries[0]!.rgb[0]!,1)&&close(collision.entries[0]!.rgb[2]!,0))||
   (close(collision.entries[0]!.rgb[0]!,0)&&close(collision.entries[0]!.rgb[2]!,1))),
  'Hash collision blended different surfaces');
 check(errors.length===0,'WebGPU validation errors: '+errors.join('; '));
 const abandoned=device.createCommandEncoder(),pendingToken=owner.encode(abandoned,frame,false);
 let blockedEncode=false,blockedDispose=false;
 try{owner.encode(device.createCommandEncoder(),frame,false);}catch{blockedEncode=true;}
 try{owner.dispose();}catch{blockedDispose=true;}
 check(blockedEncode&&blockedDispose,'Pending-frame lifecycle was not protected');pendingToken.cancel();
 await owner.dispose();for(const t of [depth,normal,albedo,fallback])t.destroy();records.destroy();read.destroy();readTexture.destroy();device.destroy();
 return {passed:true,checks:['store first valid ray','generate extra world ray from cache','reflect cached indirect at hit','transfer surface color','reject displaced parallel surface','accumulate real radiance','reset for changed lighting','reject unknown rays','do not blend hash collisions','pending frame lifecycle','WebGPU validation'],first,second,reset};
}
main().then(value=>{result.textContent=JSON.stringify(value,null,2);Object.assign(window,{__surfelGpuTest:value});})
 .catch(error=>{result.textContent='FAILED: '+String(error?.stack??error);Object.assign(window,{__surfelGpuTest:{passed:false,error:String(error?.stack??error)}});});
