import sh from '../src/terra/gi/sh.wgsl?raw';
import sample from '../src/terra/gi/sample.wgsl?raw';
import {packAndEncodeAtlas,uploadGiAtlas} from '../src/terra/gi/atlas-upload.ts';
import {evaluateIrradiance} from '../src/terra/gi/sh.ts';
import {unwrapWithXatlas} from '../src/terra/gi/unwrap-xatlas.ts';
import {hashSceneAndBakeParameters,saveGIToIndexedDB,loadGIFromIndexedDB} from '../src/terra/gi/cache.ts';
const button=document.querySelector<HTMLButtonElement>('#run')!,result=document.querySelector<HTMLElement>('#result')!;
button.onclick=()=>{button.disabled=true;result.textContent='RUNNING';void(async()=>{
 let device:GPUDevice|undefined;
 try{
  const domains=await unwrapWithXatlas({positions:new Float32Array([0,0,0,1,0,0,1,1,0,0,1,0]),
   indices:new Uint32Array([0,1,2,0,2,3]),doubleSided:[true,true]});
  if(domains.length!==2||domains[0]!.triangles.length!==2||domains[1]!.side!==-1)throw Error('xatlas provenance/side mismatch');
  const adapter=await navigator.gpu?.requestAdapter();if(!adapter)throw Error('WebGPU unavailable');device=await adapter.requestDevice();const d=device;
  d.pushErrorScope('validation');
  const values=new Float32Array(27);values.set([4,2,1]);values.set([-.5,.4,.1],6);values.set([.3,-.2,.1],18);
  const patch={domainId:0,minUV:[0,0] as const,maxUV:[1,1] as const,baseLevel:0,firstMip:0,mipCount:1};
  const packed=packAndEncodeAtlas([patch],[{patchIndex:0,mip:0,pixels:Array.from({length:25},()=>values)}],{size:8,maxBytes:4096});
  if(packed.coefficientScale!==1/4096)throw Error('Unexpected atlas scale');
  const key=await hashSceneAndBakeParameters([{name:'test',bytes:new Uint8Array([3,1,4])}],{testRun:Date.now()});
  await saveGIToIndexedDB({key,coefficientScale:packed.coefficientScale,atlasWidth:8,atlasHeight:8,bankCount:packed.bankCount,
   patchInfo:packed.patchInfo,mipInfo:packed.mipInfo,renderGeometry:new Uint8Array([1,2,3]),atlasFp16:packed.data});
  const restored=await loadGIFromIndexedDB(key);
  if(!restored||restored.atlasFp16.length!==packed.data.length||restored.coefficientScale!==packed.coefficientScale)throw Error('IndexedDB GI cache mismatch');
  // Remove only the unique test entry, preserving all real baked scenes.
  await new Promise<void>((resolve,reject)=>{const open=indexedDB.open('terra-baked-gi',1);open.onerror=()=>reject(open.error);open.onsuccess=()=>{
   const db=open.result,tx=db.transaction('gi','readwrite');tx.objectStore('gi').delete(key);
   tx.oncomplete=()=>{db.close();resolve();};tx.onerror=()=>{db.close();reject(tx.error);};};});
  const code=sh+'\n'+sample+`
@group(0) @binding(0) var giAtlas:texture_2d_array<f32>;
@group(0) @binding(1) var giSampler:sampler;
@vertex fn vs(@builtin(vertex_index) i:u32)->@builtin(position) vec4f {
 let p=array<vec2f,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3));return vec4f(p[i],0,1);
}
@fragment fn fs(@builtin(position) p:vec4f)->@location(0) vec4f {
 let patchInfo=GiPatchInfo(0u,1u,0u,0u);let mip=GiMipInfo(0u,2u,2u,1u,1u,0u,0u,0u);
 let uv=p.xy;let lod=giLod(uv,patchInfo);
 return vec4f(giDiffuseFromAtlas(giAtlas,giSampler,uv,vec3f(0,0,1),vec3f(1),0.000244140625,mip,mip,lod,0u,0u),1.0);
}`;
  const module=d.createShaderModule({code}),info=await module.getCompilationInfo();
  if(info.messages.some(m=>m.type==='error'))throw Error(info.messages.map(m=>m.message).join('; '));
  const pipeline=await d.createRenderPipelineAsync({layout:'auto',vertex:{module,entryPoint:'vs'},fragment:{module,entryPoint:'fs',targets:[{format:'rgba8unorm'}]}});
  const texture=uploadGiAtlas(d,packed);
  const group=d.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:texture.createView({dimension:'2d-array'})},
   {binding:1,resource:d.createSampler({minFilter:'linear',magFilter:'linear',maxAnisotropy:1})}]});
  const output=d.createTexture({size:[1,1],format:'rgba8unorm',usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC});
  const read=d.createBuffer({size:256,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ}),encoder=d.createCommandEncoder();
  const pass=encoder.beginRenderPass({colorAttachments:[{view:output.createView(),loadOp:'clear',storeOp:'store',clearValue:[0,0,0,0]}]});
  pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.draw(3);pass.end();
  encoder.copyTextureToBuffer({texture:output},{buffer:read,bytesPerRow:256},[1,1]);d.queue.submit([encoder.finish()]);
  await read.mapAsync(GPUMapMode.READ);const pixel=Array.from(new Uint8Array(read.getMappedRange()).slice(0,4));read.unmap();
  const expected=evaluateIrradiance(values,[0,0,1]).map(x=>Math.round(Math.min(1,x/Math.PI)*255));
  if(expected.some((x,i)=>Math.abs(x-pixel[i]!)>2))throw Error('GPU SH mismatch: '+JSON.stringify({pixel,expected}));
  const error=await d.popErrorScope();if(error)throw error;
  texture.destroy();output.destroy();read.destroy();
  result.textContent='PASS: xatlas WASM, IndexedDB cache and GPU SH atlas sample: '+JSON.stringify({pixel,expected});
 }catch(error){result.textContent='FAIL: '+String(error instanceof Error?error.stack??error.message:error);}
 finally{device?.destroy();button.disabled=false;}
})();};
