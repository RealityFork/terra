import {WORLD_GI_COLOR_EMISSIVE_SHADE_WGSL} from '../src/terra/gi/world/world-gi-color-emissive-bounce.ts';
import {createWorldGiSurfaceBindings} from '../src/terra/gi/world/world-gi-surface-material-bindings.ts';
import {createWorldGiMetallicBindings} from '../src/terra/gi/world/world-gi-metallic-material.ts';
import {resolveGltfMaterialDescriptors} from '../src/terra/gltf/materials/gltf-materials.ts';
const output=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
button.onclick=()=>{button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';void(async()=>{
 let device:GPUDevice|undefined,status='fail',message='';const buffers:GPUBuffer[]=[],textures:GPUTexture[]=[],owners:Array<{destroy():void}>=[],pending=new Set<Promise<unknown>>(),errors:string[]=[];const deadline=performance.now()+30000;
 async function wait<T>(p:Promise<T>,label:string):Promise<T>{pending.add(p);void p.then(()=>pending.delete(p),()=>pending.delete(p));let timer=0;const ms=deadline-performance.now();if(ms<=0)throw Error(label+' deadline expired');
  try{return await Promise.race([p,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(Error(label+' timed out')),ms);})]);}finally{clearTimeout(timer);}}
 try{
  const adapter=navigator.gpu?await wait(navigator.gpu.requestAdapter(),'adapter'):null;if(!adapter){status='skip';message='WebGPU unavailable';return;}
  const opening=adapter.requestDevice();try{device=await wait(opening,'device');}catch(e){void opening.then(late=>late.destroy(),()=>undefined);throw e;}const d=device;
  d.addEventListener('uncapturederror',e=>errors.push(e.error.message));void d.lost.then(x=>{if(x.reason!=='destroyed')errors.push(x.message);},e=>errors.push(String(e)));
  const buffer=(data:ArrayBuffer,usage:GPUBufferUsageFlags)=>{const b=d.createBuffer({size:data.byteLength,usage,mappedAtCreation:true});new Uint8Array(b.getMappedRange()).set(new Uint8Array(data));b.unmap();buffers.push(b);return b;};
  const white=d.createTexture({size:[1,1],format:'rgba8unorm',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});textures.push(white);
  d.queue.writeTexture({texture:white},new Uint8Array([255,255,255,255]),{bytesPerRow:4},[1,1]);
  const emission=d.createTexture({size:[1,1],format:'rgba8unorm-srgb',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});textures.push(emission);
  d.queue.writeTexture({texture:emission},new Uint8Array([128,64,32,255]),{bytesPerRow:4},[1,1]);
  const sampler=d.createSampler({magFilter:'nearest',minFilter:'nearest'}),fallback={view:white.createView(),sampler};
  const document={textures:[{}],materials:[
   {pbrMetallicRoughness:{baseColorFactor:[.8,.6,.4,1],metallicFactor:0},emissiveFactor:[.5,.25,.125],emissiveTexture:{index:0}},
   {pbrMetallicRoughness:{baseColorFactor:[.5,.5,.5,1],metallicFactor:0}}
  ]};
  const materials=resolveGltfMaterialDescriptors(document,1).materials,opts={uv0:true,uv1:false,emissiveStrength:1,baseMip:0,emissiveMip:0,
   textures:new Map([[0,{view:emission.createView(),sampler,colorSpace:'srgb' as const}]]),whiteFallback:fallback};
  const donor=createWorldGiSurfaceBindings(d,materials[0]!,opts);if(donor.state!=='ready')throw Error(donor.reason);owners.push(donor);
  const receiver=createWorldGiSurfaceBindings(d,materials[1]!,{...opts,layout:donor.layout});if(receiver.state!=='ready')throw Error(receiver.reason);owners.push(receiver);
  const metal=createWorldGiMetallicBindings(d,materials[0]!,{uv0:true,mip:0,textures:new Map(),whiteFallback:fallback});if(metal.state!=='ready')throw Error(metal.reason);owners.push(metal);const metallicGroup=metal.group;
  const uvs=buffer(new Float32Array([.5,.5,.5,.5,.5,.5]).buffer,GPUBufferUsage.STORAGE);
  const geometry=buffer(new Uint32Array([7,0,0,1,3,0,0,0]).buffer,GPUBufferUsage.STORAGE);
  const indices=buffer(new Uint32Array([2,0,1]).buffer,GPUBufferUsage.STORAGE);
  const colors=buffer(new Float32Array([1,0,0,1,0,1,0,1,0,0,1,1]).buffer,GPUBufferUsage.STORAGE);
  d.pushErrorScope('validation');const module=d.createShaderModule({code:WORLD_GI_COLOR_EMISSIVE_SHADE_WGSL}),info=await wait(module.getCompilationInfo(),'shader');
  const issues=info.messages.filter(x=>x.type==='error');if(issues.length)throw Error(issues.map(x=>x.message).join(' | '));
  const layout=d.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},
   ...[1,2,3,5].map(binding=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage' as const}})),{binding:4,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform'}}]});
  const pipelineLayout=d.createPipelineLayout({bindGroupLayouts:[donor.layout,layout,metal.layout]});
  const donorPipeline=await wait(d.createComputePipelineAsync({layout:pipelineLayout,compute:{module,entryPoint:'terraWorldDonorMaterial'}}),'donor pipeline');
  const receiverPipeline=await wait(d.createComputePipelineAsync({layout:pipelineLayout,compute:{module,entryPoint:'terraWorldReceiverMaterial'}}),'receiver pipeline');
  const cases=[{name:'lit',cos:.5,visibility:1,power:4},{name:'blocked',cos:.5,visibility:0,power:4},{name:'off',cos:0,visibility:0,power:0},{name:'unknown',cos:.5,visibility:2,power:4},{name:'missingColor',cos:.5,visibility:1,power:4,missing:true}];
  const reads:GPUBuffer[]=[],encoder=d.createCommandEncoder();
  for(const c of cases){
   const raw=new ArrayBuffer(144),f=new Float32Array(raw),u=new Uint32Array(raw);f.set([.5,.5,1,0],8);f.set([0,0,0,2],16);u.set([7,0,1,0],20);
   f.set([.2,.3,.5,0],24);f.set([.5,1,.25,1],28);f.set([c.cos,c.visibility,0,0],32);
   const work=buffer(raw,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC),read=d.createBuffer({size:144,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});buffers.push(read);reads.push(read);
   const groups=[0,1].map(id=>{const rawParams=new ArrayBuffer(32);new Uint32Array(rawParams).set([1,1,id,0]);new Float32Array(rawParams).set([c.power,c.power,c.power],4);
    const params=buffer(rawParams,GPUBufferUsage.UNIFORM);return d.createBindGroup({layout,entries:[{binding:0,resource:{buffer:work}},{binding:1,resource:{buffer:uvs}},{binding:2,resource:{buffer:geometry}},{binding:3,resource:{buffer:indices}},{binding:4,resource:{buffer:params}},{binding:5,resource:{buffer:colors,offset:0,size:c.missing?16:48}}]});});
   function shade(p:GPUComputePipeline,id:number,material:GPUBindGroup){const pass=encoder.beginComputePass();pass.setPipeline(p);pass.setBindGroup(0,material);pass.setBindGroup(1,groups[id]!);pass.setBindGroup(2,metallicGroup);pass.dispatchWorkgroups(1);pass.end();}
   shade(donorPipeline,0,donor.group);shade(donorPipeline,1,receiver.group);shade(receiverPipeline,0,donor.group);shade(receiverPipeline,1,receiver.group);
   encoder.copyBufferToBuffer(work,0,read,0,144);
  }
  d.queue.submit([encoder.finish()]);const values:number[][]=[];for(const read of reads){await wait(read.mapAsync(GPUMapMode.READ),'readback');values.push(Array.from(new Float32Array(read.getMappedRange().slice(0)).slice(16,20)));read.unmap();}
  const gpuError=await wait(d.popErrorScope(),'error scope');if(gpuError)throw Error(gpuError.message);
  const srgb=(n:number)=>{const x=n/255;return x<=.04045?x/12.92:((x+.055)/1.055)**2.4;};
  const emit=[srgb(128)*.5,srgb(64)*.25,srgb(32)*.125],receiverColor=[.25,.5,.125],donorColor=[.3,.5,.2],factor=[.8,.6,.4];
  const expected=emit.map((e,i)=>receiverColor[i]!*(e+factor[i]!*donorColor[i]!*4*.5/Math.PI)),emissionOnly=emit.map((e,i)=>receiverColor[i]!*e);
  const close=(a:number[],b:number[])=>b.every((x,i)=>Math.abs(a[i]!-x)<.0005);
  if(values[0]![3]!==1||!close(values[0]!,expected)||[1,2].some(i=>values[i]![3]!==1||!close(values[i]!,emissionOnly))||
   [3,4].some(i=>values[i]![3]!==2||values[i]!.slice(0,3).some(x=>x!==0)))throw Error('color/emission controls failed '+JSON.stringify({values,expected,emissionOnly}));
  await wait(d.queue.onSubmittedWorkDone(),'fence');if(errors.length)throw Error(errors.join(' | '));
  status='pass';message=JSON.stringify({values,expected,emissionOnly,scope:'synthetic prevalidated hit, original-index linear COLOR_0, textured HDR emission, white base fallback, finite visibility; not public GI'});
 }catch(e){message=String(e instanceof Error?e.stack??e.message:e);}
 finally{const cleanup=(async()=>{await Promise.allSettled([...pending]);if(device){try{await device.queue.onSubmittedWorkDone();}catch{await device.lost.catch(()=>undefined);}for(const o of owners)o.destroy();for(const b of buffers)b.destroy();for(const t of textures)t.destroy();device.destroy();}})();
  let timer=0;const settled=await Promise.race([cleanup.then(()=>true,()=>false),new Promise<boolean>(resolve=>{timer=window.setTimeout(()=>resolve(false),3000);})]);clearTimeout(timer);
  output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message+(settled?'':' (cleanup pending)');button.disabled=!settled;}
})();};
