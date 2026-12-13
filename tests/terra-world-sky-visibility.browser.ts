import {createWorldGiMultiRangeOwner} from '../src/terra/gi/world/geometry/world-gi-bvh-multi-owner.ts';
import {createWorldGiMaskSceneSource} from '../src/terra/gi/world/geometry/world-gi-bvh-scene-adapter.ts';
import {createWorldGiSkyVisibility} from '../src/terra/gi/world/world-gi-sky-visibility-owner.ts';
import type {StaticPrimitive} from '../src/terra/gltf/gltf-static-mesh.ts';
const result=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
button.onclick=()=>{button.disabled=true;result.textContent='RUNNING';void(async()=>{
 let d:GPUDevice|undefined,owner:ReturnType<typeof createWorldGiMultiRangeOwner>|undefined,sky:Awaited<ReturnType<typeof createWorldGiSkyVisibility>>|undefined;
 const buffers:GPUBuffer[]=[],textures:GPUTexture[]=[];let leases=0;
 try{
  const adapter=await navigator.gpu?.requestAdapter();if(!adapter)throw Error('WebGPU unavailable');
  d=await adapter.requestDevice();const device=d;device.pushErrorScope('validation');
  const primitive:StaticPrimitive={meshIndex:0,primitiveIndex:0,mode:4,positions:new Float32Array([-1,1,-1,1,1,-1,0,1,1]),
   normals:null,indices:new Uint32Array([0,1,2]),materialIndex:0,attributes:{}};
  const identity=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
  const {source}=createWorldGiMaskSceneSource([{primitive,instanceId:0,model:identity,materialId:0,doubleSided:true,alphaMode:'OPAQUE'}]);
  const white=device.createTexture({size:[1,1],format:'rgba8unorm',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});textures.push(white);
  device.queue.writeTexture({texture:white},new Uint8Array([255,255,255,255]),{bytesPerRow:4},[1,1]);
  const view=white.createView(),sampler=device.createSampler({minFilter:'linear',magFilter:'linear'});
  owner=createWorldGiMultiRangeOwner(device,{maxBytes:1_000_000,sceneReservedBytes:1000,maxPackedBytes:100000,maxRanges:2,maxGpuBuffers:16,
   resolveMaskRange:()=>({mode:'OPAQUE',factorAlpha:1,cutoff:.5,uncertaintyBand:.01,textureView:view,sampler}),
   retainSource:()=>{leases++;return {release(){leases--;}};}});
  const snapshot=await owner.prepare(source,{maxBytes:100000,maxTriangles:1,maxInstances:8,maxNodeBufferBytes:100000,leafSize:1},{generation:1,isCurrent:()=>true});
  const count=4,values=new Float32Array(count*36);
  const set=(i:number,p:number[],n:number[],ray:number[])=>{let k=i*36;values.set([...p,1],k);values.set([...n,0],k+4);values.set([...ray,0],k+12);values.set([0,0,0,2],k+16);values.set([.2,.4,.6,1],k+28);};
  set(0,[0,0,0],[0,1,0],[0,1,0]);set(1,[3,0,0],[0,1,0],[0,1,0]);set(2,[3,0,0],[0,-1,0],[0,-1,0]);set(3,[0,0,0],[0,0,0],[0,0,0]);
  const records=device.createBuffer({size:values.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC,mappedAtCreation:true});buffers.push(records);
  new Float32Array(records.getMappedRange()).set(values);records.unmap();
  sky=await createWorldGiSkyVisibility(device,{snapshot,records,count,maxBytes:10000,maxDispatches:10,isCurrent:()=>true,
   raceDeviceLoss:p=>p,waitForRetirement:()=>device.queue.onSubmittedWorkDone()});
  const read=device.createBuffer({size:values.byteLength,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});buffers.push(read);
  const encoder=device.createCommandEncoder();const token=sky.encode(encoder,{upper:[2,1,.5],lower:[.1,.2,.3]});
  encoder.copyBufferToBuffer(records,0,read,0,values.byteLength);device.queue.submit([encoder.finish()]);token.submitted();
  await read.mapAsync(GPUMapMode.READ);const v=new Float32Array(read.getMappedRange().slice(0));read.unmap();
  const outputs=Array.from({length:4},(_,i)=>Array.from(v.slice(i*36+16,i*36+20))),near=(a:number,b:number)=>Math.abs(a-b)<1e-5;
  if(outputs[0]![3]!==1||outputs[0]![0]!==0)throw Error('blocked sky wrong '+JSON.stringify(outputs));
  if(!near(outputs[1]![0]!, 2)||!near(outputs[1]![1]!, 1)||!near(outputs[1]![2]!, .5)||outputs[1]![3]!==1)throw Error('open sky wrong '+JSON.stringify(outputs));
  if(!near(outputs[2]![0]!, .1)||!near(outputs[2]![1]!, .2)||!near(outputs[2]![2]!, .3)||outputs[2]![3]!==1)throw Error('lower sky wrong '+JSON.stringify(outputs));
  if(outputs[3]![3]!==2)throw Error('invalid ray accepted '+JSON.stringify(outputs));
  const error=await device.popErrorScope();if(error)throw Error(error.message);
  result.textContent='PASS: real BVH blocker, open sky, lower hemisphere, invalid ray: '+JSON.stringify(outputs);
 }catch(error){result.textContent='FAIL: '+String(error instanceof Error?error.stack??error.message:error);}
 finally{await sky?.dispose().catch(()=>undefined);await owner?.dispose().catch(()=>undefined);for(const b of buffers)b.destroy();for(const t of textures)t.destroy();d?.destroy();button.disabled=false;
  if(leases!==0)result.textContent+=' (source lease retained)';}
})();};
