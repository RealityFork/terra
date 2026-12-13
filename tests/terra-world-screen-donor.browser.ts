import {createWorldGiScreenDonor} from '../src/terra/gi/world/world-gi-screen-donor.ts';
import {worldGiTexturedFixture} from './terra-world-gi-textured-fixture.ts';
import {parseGLB} from '../src/terra/gltf/glb.ts';
import {resolveGltfMaterialDescriptors} from '../src/terra/gltf/materials/gltf-materials.ts';
const result=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
button.onclick=()=>{button.disabled=true;result.textContent='RUNNING';void(async()=>{
 let d:GPUDevice|undefined,donor:Awaited<ReturnType<typeof createWorldGiScreenDonor>>|undefined;
 const buffers:GPUBuffer[]=[],textures:GPUTexture[]=[];
 try{
  const adapter=await navigator.gpu?.requestAdapter();if(!adapter)throw Error('WebGPU unavailable');
  d=await adapter.requestDevice();const device=d;device.pushErrorScope('validation');
  const doc=structuredClone(parseGLB(worldGiTexturedFixture(undefined,{donorMaterial:true})).json) as any;
  doc.materials[1].emissiveFactor=[.5,.25,.125];
  const material=resolveGltfMaterialDescriptors(doc,1,{textureTransformHandling:'external'}).materials[1]!;
  const white=device.createTexture({size:[1,1],format:'rgba8unorm-srgb',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});textures.push(white);
  const mr=device.createTexture({size:[1,1],format:'rgba8unorm',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});textures.push(mr);
  for(const t of [white,mr])device.queue.writeTexture({texture:t},new Uint8Array([255,255,255,255]),{bytesPerRow:4},[1,1]);
  const sampler=device.createSampler({minFilter:'nearest',magFilter:'nearest'}),view=white.createView();
  const count=3,data=new ArrayBuffer(count*144),f=new Float32Array(data),u=new Uint32Array(data);
  for(let i=0;i<count;i++){const n=i*36;f.set([0,0,0,2],n+16);u.set([i===2?9:0,0,1,0],n+20);
   f.set([.2,.3,.5,1],n+24);f.set([1,1,1,1],n+28);f.set([1,i===1?0:1,0,0],n+32);}
  const records=device.createBuffer({size:data.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC,mappedAtCreation:true});buffers.push(records);
  new Uint8Array(records.getMappedRange()).set(new Uint8Array(data));records.unmap();
  donor=await createWorldGiScreenDonor(device,{records,count,uv:new Float32Array([.5,.5,.5,.5,.5,.5]),indices:new Uint32Array([0,1,2]),
   geometry:new Uint32Array([0,0,0,1,3,1,0,0]),colors:new Float32Array([1,1,1,1,1,1,1,1,1,1,1,1]),
   materials:[{id:1,material,texture:{view,sampler,colorSpace:'srgb'},metallicTexture:null}],
   whiteView:mr.createView(),whiteSampler:sampler,maxBytes:100000,isCurrent:()=>true,raceDeviceLoss:p=>p,waitForRetirement:()=>device.queue.onSubmittedWorkDone()});
  const read=device.createBuffer({size:data.byteLength,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});buffers.push(read);
  const encoder=device.createCommandEncoder(),token=donor.encode(encoder,[4,4,4]);encoder.copyBufferToBuffer(records,0,read,0,data.byteLength);
  device.queue.submit([encoder.finish()]);token.submitted();await read.mapAsync(GPUMapMode.READ);const v=new Float32Array(read.getMappedRange().slice(0));read.unmap();
  const out=Array.from({length:count},(_,i)=>Array.from(v.slice(i*36+16,i*36+20)));
  const expected=[.2*4/Math.PI+.5,.9*4/Math.PI+.25,.3*4/Math.PI+.125],near=(a:number,b:number)=>Math.abs(a-b)<.001;
  if(!expected.every((x,i)=>near(out[0]![i]!,x))||out[0]![3]!==1||
     ![.5,.25,.125].every((x,i)=>near(out[1]![i]!,x))||out[1]![3]!==1||out[2]![3]!==2)
   throw Error('donor shading mismatch '+JSON.stringify({out,expected}));
  const error=await device.popErrorScope();if(error)throw Error(error.message);
  result.textContent='PASS: textured donor, emission, blocked direct, invalid donor: '+JSON.stringify(out);
 }catch(error){result.textContent='FAIL: '+String(error instanceof Error?error.stack??error.message:error);}
 finally{await donor?.dispose().catch(()=>undefined);for(const b of buffers)b.destroy();for(const t of textures)t.destroy();d?.destroy();button.disabled=false;}
})();};
