import {resolveGltfMaterialDescriptors} from '../src/terra/gltf/materials/gltf-materials.ts';
import {prepareWorldGiSurfaceMaterial,WORLD_GI_SURFACE_MATERIAL_WGSL} from '../src/terra/gi/world/world-gi-surface-material.ts';
import {createWorldGiSurfaceBindings} from '../src/terra/gi/world/world-gi-surface-material-bindings.ts';
const result=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
button.onclick=()=>{button.disabled=true;result.dataset.state='running';result.textContent='RUNNING';void(async()=>{
 let d:GPUDevice|undefined;const buffers:GPUBuffer[]=[],textures:GPUTexture[]=[],errors:string[]=[],owners:Array<{destroy():void}>=[];let status='fail',message='';
 try{
  const doc={extensionsUsed:['KHR_texture_transform'],textures:[{},{}],materials:[{
   pbrMetallicRoughness:{baseColorFactor:[.5,.5,.5,1],baseColorTexture:{index:0,extensions:{KHR_texture_transform:{offset:[.5,0]}}}},
   emissiveFactor:[1,.5,.25],emissiveTexture:{index:1,texCoord:1}}]};
  const material=resolveGltfMaterialDescriptors(doc,2,{textureTransformHandling:'external'}).materials[0]!;
  const options={uv0:true,uv1:true,emissiveStrength:2,baseMip:0,emissiveMip:0};
  const plan=prepareWorldGiSurfaceMaterial(material,options);
  if(plan.state!=='ready'||prepareWorldGiSurfaceMaterial(material,{...options,uv1:false}).state!=='unavailable')throw Error('material gate');
  const adapter=await navigator.gpu?.requestAdapter();if(!adapter){status='skip';message='WebGPU unavailable';return;}
  d=await adapter.requestDevice();const device=d;device.addEventListener('uncapturederror',e=>errors.push(e.error.message));
  void device.lost.then(x=>{if(x.reason!=='destroyed')errors.push(x.message);},e=>errors.push(String(e)));
  const tex=(data:number[],format:GPUTextureFormat='rgba8unorm-srgb')=>{const t=device.createTexture({size:[2,1],format,usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});
   textures.push(t);device.queue.writeTexture({texture:t},new Uint8Array(data),{bytesPerRow:8},[2,1]);return t;};
  const base=tex([255,0,0,255,128,64,32,255]),emission=tex([0,0,0,255,64,128,255,255]);
  const sampler=device.createSampler({magFilter:'nearest',minFilter:'nearest',mipmapFilter:'nearest',addressModeU:'clamp-to-edge'});
  const white=tex([255,255,255,255,255,255,255,255],'rgba8unorm');
  const binding=(t:GPUTexture)=>({view:t.createView(),sampler,colorSpace:'srgb' as const});
  const bridgeOptions={...options,textures:new Map([[0,binding(base)],[1,binding(emission)]]),whiteFallback:binding(white)};
  const bridge=createWorldGiSurfaceBindings(device,material,bridgeOptions);
  if(bridge.state!=='ready')throw Error('bridge unavailable');owners.push(bridge);
  const fallback=createWorldGiSurfaceBindings(device,{...material,textures:{...material.textures,emissive:null}},{...bridgeOptions,layout:bridge.layout});
  if(fallback.state!=='ready')throw Error('fallback bridge unavailable');owners.push(fallback);
  const code=WORLD_GI_SURFACE_MATERIAL_WGSL+`
@group(1) @binding(0) var<storage,read_write> outValues:array<vec4<f32>>;
@compute @workgroup_size(1) fn main(){
 let surface=terraSampleSurface(vec2<f32>(.25,.5),vec2<f32>(.75,.5),vec4<f32>(1.0));
 outValues[0]=surface.base;outValues[1]=vec4<f32>(surface.emissive,1.0);
}`;
  device.pushErrorScope('validation');const shader=device.createShaderModule({code});
  const info=await shader.getCompilationInfo();const issues=info.messages.filter(x=>x.type==='error');if(issues.length)throw Error(issues.map(x=>x.message).join(' | '));
  const outputLayout=device.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}}]});
  const pipelineLayout=device.createPipelineLayout({bindGroupLayouts:[bridge.layout,outputLayout]});
  const pipeline=await device.createComputePipelineAsync({layout:pipelineLayout,compute:{module:shader,entryPoint:'main'}});
  const out=device.createBuffer({size:512,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC}),read=device.createBuffer({size:512,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});buffers.push(out,read);
  const output=(offset:number)=>device.createBindGroup({layout:outputLayout,entries:[{binding:0,resource:{buffer:out,offset,size:32}}]});
  const encoder=device.createCommandEncoder(),pass=encoder.beginComputePass();pass.setPipeline(pipeline);pass.setBindGroup(0,bridge.group);pass.setBindGroup(1,output(0));pass.dispatchWorkgroups(1);pass.setBindGroup(0,fallback.group);pass.setBindGroup(1,output(256));pass.dispatchWorkgroups(1);pass.end();
  encoder.copyBufferToBuffer(out,0,read,0,512);device.queue.submit([encoder.finish()]);await read.mapAsync(GPUMapMode.READ);
  const values=Array.from(new Float32Array(read.getMappedRange().slice(0)));read.unmap();
  const srgb=(n:number)=>{const x=n/255;return x<=.04045?x/12.92:((x+.055)/1.055)**2.4;};
  const expected=[srgb(128)*.5,srgb(64)*.5,srgb(32)*.5,1,srgb(64)*2,srgb(128),.5,1];
  if(expected.some((v,i)=>!Number.isFinite(values[i])||Math.abs(values[i]!-v)>.004))throw Error('GPU mismatch '+JSON.stringify({values,expected}));
  const fallbackExpected=[...expected.slice(0,4),2,1,.5,1];
  if(fallbackExpected.some((v,i)=>!Number.isFinite(values[64+i])||Math.abs(values[64+i]!-v)>.004))throw Error('white fallback mismatch '+JSON.stringify({actual:values.slice(64,72),fallbackExpected}));
  const error=await device.popErrorScope();if(error)throw Error(error.message);
  await device.queue.onSubmittedWorkDone();if(errors.length)throw Error(errors.join(' | '));
  status='pass';message=JSON.stringify({values,expected,uvTransform:'offset .5 selects second base texel',emissiveUv:'TEXCOORD_1',missingUv:'unavailable',scope:'one synthetic OPAQUE material; sample only, no lighting, BVH, cache or GI'});
 }catch(error){message=String(error instanceof Error?error.stack??error.message:error);}
 finally{if(d){try{await d.queue.onSubmittedWorkDone();}catch{await d.lost.catch(()=>undefined);}for(const owner of owners)owner.destroy();for(const b of buffers)b.destroy();for(const t of textures)t.destroy();d.destroy();}
  result.dataset.state=status;result.textContent=status.toUpperCase()+': '+message;button.disabled=false;}
})();};
