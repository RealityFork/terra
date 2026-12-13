import {createWorldGiMultiRangeOwner} from '../src/terra/gi/world/geometry/world-gi-bvh-multi-owner.ts';
import {createWorldGiMaskSceneSource} from '../src/terra/gi/world/geometry/world-gi-bvh-scene-adapter.ts';
import {createWorldGiSkyVisibility} from '../src/terra/gi/world/world-gi-sky-visibility-owner.ts';
import {createWorldGiScreenDonor} from '../src/terra/gi/world/world-gi-screen-donor.ts';
import {worldGiTexturedFixture} from './terra-world-gi-textured-fixture.ts';
import {parseGLB} from '../src/terra/gltf/glb.ts';
import {resolveGltfMaterialDescriptors} from '../src/terra/gltf/materials/gltf-materials.ts';
import type {StaticPrimitive} from '../src/terra/gltf/gltf-static-mesh.ts';

const result=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
button.onclick=()=>{button.disabled=true;result.textContent='RUNNING';void(async()=>{
 let device:GPUDevice|undefined,bvh:ReturnType<typeof createWorldGiMultiRangeOwner>|undefined;
 let sky:Awaited<ReturnType<typeof createWorldGiSkyVisibility>>|undefined,skyPruned:Awaited<ReturnType<typeof createWorldGiSkyVisibility>>|undefined,donor:Awaited<ReturnType<typeof createWorldGiScreenDonor>>|undefined;
 const buffers:GPUBuffer[]=[],textures:GPUTexture[]=[];
 try{
  const adapter=await navigator.gpu?.requestAdapter();if(!adapter)throw Error('WebGPU unavailable');
  device=await adapter.requestDevice();const d=device;d.pushErrorScope('validation');
  const doc=structuredClone(parseGLB(worldGiTexturedFixture(undefined,{donorMaterial:true})).json) as any;
  doc.materials[1].emissiveFactor=[.5,.25,.125];
  const material=resolveGltfMaterialDescriptors(doc,1,{textureTransformHandling:'external'}).materials[1]!;
  const primitive:StaticPrimitive={meshIndex:0,primitiveIndex:0,mode:4,positions:new Float32Array([-1,1,-1,1,1,-1,0,1,1]),
   normals:null,indices:new Uint32Array([0,1,2]),materialIndex:1,attributes:{}};
  const identity=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
  const blocker:StaticPrimitive={...primitive,primitiveIndex:1,positions:new Float32Array([-.8,-1,-.5,0,-1,-.5,-.4,-1,.5])};
  const {source}=createWorldGiMaskSceneSource([{primitive,instanceId:0,model:identity,materialId:1,doubleSided:true,alphaMode:'OPAQUE'},
   {primitive:blocker,instanceId:1,model:identity,materialId:1,doubleSided:true,alphaMode:'OPAQUE'}]);
  const white=d.createTexture({size:[1,1],format:'rgba8unorm-srgb',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});textures.push(white);
  const linear=d.createTexture({size:[1,1],format:'rgba8unorm',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});textures.push(linear);
  for(const texture of textures)d.queue.writeTexture({texture},new Uint8Array([255,255,255,255]),{bytesPerRow:4},[1,1]);
  const view=white.createView(),sampler=d.createSampler({minFilter:'nearest',magFilter:'nearest'});
  bvh=createWorldGiMultiRangeOwner(d,{maxBytes:1000000,sceneReservedBytes:1000,maxPackedBytes:100000,maxRanges:2,maxGpuBuffers:16,
   resolveMaskRange:()=>({mode:'OPAQUE',factorAlpha:1,cutoff:.5,uncertaintyBand:.01,textureView:view,sampler}),retainSource:()=>({release(){}})});
  const snapshot=await bvh.prepare(source,{maxBytes:100000,maxTriangles:2,maxInstances:8,maxNodeBufferBytes:100000,leafSize:1},{generation:1,isCurrent:()=>true});
  const count=4,values=new Float32Array(count*36);
  const set=(i:number,p:number[],n:number[],ray:number[])=>{const k=i*36;values.set([...p,1],k);values.set([...n,0],k+4);
   values.set([...ray,0],k+12);values.set([0,0,0,2],k+16);values.set([1,1,1,1],k+28);};
  set(0,[.3,0,0],[0,1,0],[0,1,0]);set(1,[-.3,0,0],[0,1,0],[0,1,0]);
  set(2,[3,0,0],[0,1,0],[0,1,0]);set(3,[0,0,0],[0,0,0],[0,0,0]);
  const records=d.createBuffer({size:values.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST,mappedAtCreation:true});buffers.push(records);
  new Float32Array(records.getMappedRange()).set(values);records.unmap();
  donor=await createWorldGiScreenDonor(d,{records,count,uv:new Float32Array([.5,.5,.5,.5,.5,.5,.5,.5,.5,.5,.5,.5]),indices:new Uint32Array([0,1,2,0,1,2]),
   geometry:new Uint32Array([0,0,0,1,3,1,0,0,1,3,3,1,3,1,0,0]),colors:new Float32Array(24).fill(1),
   materials:[{id:1,material,texture:{view,sampler,colorSpace:'srgb'},metallicTexture:null}],
   whiteView:linear.createView(),whiteSampler:sampler,maxBytes:100000,isCurrent:()=>true,raceDeviceLoss:p=>p,waitForRetirement:()=>d.queue.onSubmittedWorkDone()});
  sky=await createWorldGiSkyVisibility(d,{snapshot,records,count,donor,maxBytes:10000,maxDispatches:12,isCurrent:()=>true,
   raceDeviceLoss:p=>p,waitForRetirement:()=>d.queue.onSubmittedWorkDone()});
  const read=d.createBuffer({size:values.byteLength,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});buffers.push(read);
  const encoder=d.createCommandEncoder(),token=sky.encode(encoder,{upper:[2,1,.5],lower:[.1,.2,.3],sun:{direction:[0,-1,0],radiance:[4,4,4]}});
  encoder.copyBufferToBuffer(records,0,read,0,values.byteLength);d.queue.submit([encoder.finish()]);token.submitted();
  await read.mapAsync(GPUMapMode.READ);const v=new Float32Array(read.getMappedRange().slice(0));read.unmap();
  const out=Array.from({length:count},(_,i)=>Array.from(v.slice(i*36+16,i*36+20))),near=(a:number,b:number)=>Math.abs(a-b)<.001;
  const expected=[.2*4/Math.PI+.5,.9*4/Math.PI+.25,.3*4/Math.PI+.125];
  if(!expected.every((x,i)=>near(out[0]![i]!,x))||out[0]![3]!==1||
    ![.5,.25,.125,1].every((x,i)=>near(out[1]![i]!,x))||
    ![2,1,.5,1].every((x,i)=>near(out[2]![i]!,x))||out[3]![3]!==2)throw Error('integrated world trace mismatch: '+JSON.stringify({out,expected}));
  skyPruned=await createWorldGiSkyVisibility(d,{snapshot,records,count,donor,maxBytes:10000,maxDispatches:12,closestHitPruning:true,isCurrent:()=>true,
   raceDeviceLoss:p=>p,waitForRetirement:()=>d.queue.onSubmittedWorkDone()});
  d.queue.writeBuffer(records,0,values);
  const optimized=d.createCommandEncoder(),optimizedToken=skyPruned.encode(optimized,{upper:[2,1,.5],lower:[.1,.2,.3],sun:{direction:[0,-1,0],radiance:[4,4,4]}});
  optimized.copyBufferToBuffer(records,0,read,0,values.byteLength);d.queue.submit([optimized.finish()]);optimizedToken.submitted();
  await read.mapAsync(GPUMapMode.READ);const optimizedValues=new Float32Array(read.getMappedRange().slice(0));read.unmap();
  const optimizedOut=Array.from({length:count},(_,i)=>Array.from(optimizedValues.slice(i*36+16,i*36+20)));
  if(!out.every((row,i)=>row.every((x,j)=>near(x,optimizedOut[i]![j]!))))
   throw Error('closest-hit pruning changed visibility/radiance: '+JSON.stringify({out,optimizedOut}));
  const error=await d.popErrorScope();if(error)throw Error(error.message);
  result.textContent='PASS: BVH hit, material reflection, blocked sunlight, sky miss, invalid ray and closest-hit pruning parity: '+JSON.stringify(out);
 }catch(error){result.textContent='FAIL: '+String(error instanceof Error?error.stack??error.message:error);}
 finally{await skyPruned?.dispose().catch(()=>undefined);await sky?.dispose().catch(()=>undefined);await donor?.dispose().catch(()=>undefined);await bvh?.dispose().catch(()=>undefined);
  for(const b of buffers)b.destroy();for(const t of textures)t.destroy();device?.destroy();button.disabled=false;}
})();};
