import {parseStaticSceneGLB} from '../src/terra/gltf/gltf-static-scene.ts';
import {parseGLB} from '../src/terra/gltf/glb.ts';
import {resolveGltfMaterialDescriptors} from '../src/terra/gltf/materials/gltf-materials.ts';
import {buildWorldGiBvh} from '../src/terra/gi/world/geometry/world-gi-bvh-builder.ts';
import {packWorldGiBvh} from '../src/terra/gi/world/geometry/world-gi-bvh-pack.ts';
import {snapshotWorldGiUv0} from '../src/terra/gi/world/world-gi-uv-snapshot.ts';
import {prepareWorldGiBounceSamples} from '../src/terra/renderer/static/static-renderer-world-gi-samples.ts';
import {createWorldGiSurfaceBindings} from '../src/terra/gi/world/world-gi-surface-material-bindings.ts';
import {WORLD_GI_TEXTURED_BOUNCE_TRACE_WGSL} from '../src/terra/gi/world/world-gi-textured-bounce.ts';
import {validateWorldGiMaterialBatches} from '../src/terra/gi/world/world-gi-multi-material-bounce.ts';
import {WORLD_GI_METALLIC_MULTI_MATERIAL_SHADE_WGSL,createWorldGiMetallicBindings} from '../src/terra/gi/world/world-gi-metallic-material.ts';
import {worldGiTexturedFixture} from './terra-world-gi-textured-fixture.ts';
const output=document.querySelector<HTMLPreElement>('#result')!,button=document.querySelector<HTMLButtonElement>('#run')!;
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
button.onclick=()=>{button.disabled=true;output.dataset.state='running';output.textContent='RUNNING';void(async()=>{
 let device:GPUDevice|undefined,status='fail',message='';const buffers:GPUBuffer[]=[],textures:GPUTexture[]=[],owners:Array<{destroy():void}>=[],errors:string[]=[],pending=new Set<Promise<unknown>>();const deadline=performance.now()+30000;
 async function wait<T>(p:Promise<T>,label:string):Promise<T>{pending.add(p);void p.then(()=>pending.delete(p),()=>pending.delete(p));let timer=0;const ms=deadline-performance.now();if(ms<=0)throw Error(label+' deadline expired');
 try{return await Promise.race([p,new Promise<never>((_,reject)=>{timer=window.setTimeout(()=>reject(Error(label+' timed out')),ms);})]);}finally{clearTimeout(timer);}}
 try{
  const bytes=worldGiTexturedFixture(undefined,{donorMaterial:true}),parsed=parseGLB(bytes),scene=parseStaticSceneGLB(bytes,undefined,{textureHandling:'external',textureTransformHandling:'external'});
  const materials=resolveGltfMaterialDescriptors(parsed.json,1,{textureTransformHandling:'external'}).materials;
  const geos=scene.primitives.map((p,i)=>({geometryId:i,primitiveId:p.primitiveIndex,materialId:p.materialIndex!,doubleSided:false,positions:p.positions,indices:p.indices}));
  const snapshot=buildWorldGiBvh({geometries:geos,instances:geos.map((g,i)=>({instanceId:i,geometryId:g.geometryId,model:identity(),inverseModel:identity()})),excludedBlendDraws:0,maskDraws:0},
   {maxBytes:100000,maxTriangles:10,maxInstances:10,maxNodeBufferBytes:100000,leafSize:1});
  const uv=snapshotWorldGiUv0(snapshot,scene.primitives.map((primitive,geometryId)=>({geometryId,primitive})),{sceneGeneration:3,maxBytes:100000});if(uv.state!=='ready')throw Error(uv.reason);
  const sample=prepareWorldGiBounceSamples([{position:[0,0,.05],normal:[0,0,1]},{position:[0,-.583,.95],normal:[0,0,-1]}],[1,1,1]);
  const baseRecord=new Float32Array(28);baseRecord.set(sample.subarray(0,8),0);baseRecord.set([.125,.5,0,0],8);baseRecord.set(sample.subarray(12,16),12);
  validateWorldGiMaterialBatches(uv.geometry,baseRecord,[0,1]);
  let rejected=0;for(const ids of [[0],[0,0],[0,1,2]]){try{validateWorldGiMaterialBatches(uv.geometry,baseRecord,ids);}catch{rejected++;}}
  if(rejected!==3)throw Error('incomplete/duplicate/extra manifest accepted');
  const adapter=navigator.gpu?await wait(navigator.gpu.requestAdapter(),'adapter'):null;if(!adapter){status='skip';message='WebGPU unavailable';return;}
  const opening=adapter.requestDevice();try{device=await wait(opening,'device');}catch(e){void opening.then(late=>late.destroy(),()=>undefined);throw e;}const d=device;
  d.addEventListener('uncapturederror',e=>errors.push(e.error.message));void d.lost.then(x=>{if(x.reason!=='destroyed')errors.push(x.message);},e=>errors.push(String(e)));
  const packed=packWorldGiBvh(snapshot,{maxBytes:100000,maxBufferBytes:d.limits.maxStorageBufferBindingSize});
  const buffer=(data:ArrayBuffer,usage:GPUBufferUsageFlags)=>{const b=d.createBuffer({size:data.byteLength,usage,mappedAtCreation:true});new Uint8Array(b.getMappedRange()).set(new Uint8Array(data));b.unmap();buffers.push(b);return b;};
  const bvhBuffers=[packed.nodes,packed.triangleOrder,packed.instanceOrder,packed.geometries,packed.positions,packed.indices,packed.instances].map(x=>buffer(x,GPUBufferUsage.STORAGE));
  const uvBuffer=buffer(new Float32Array(uv.uv).buffer,GPUBufferUsage.STORAGE),geometryBuffer=buffer(new Uint32Array(uv.geometry).buffer,GPUBufferUsage.STORAGE);
  const texture=d.createTexture({size:[4,1],format:'rgba8unorm-srgb',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});textures.push(texture);
  d.queue.writeTexture({texture},new Uint8Array([128,64,32,255,64,128,64,255,192,64,128,255,32,32,32,255]),{bytesPerRow:16},[4,1]);
  const white=d.createTexture({size:[1,1],format:'rgba8unorm',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});textures.push(white);d.queue.writeTexture({texture:white},new Uint8Array([255,255,255,255]),{bytesPerRow:4},[1,1]);
  const sampler=d.createSampler({magFilter:'nearest',minFilter:'nearest',addressModeU:'repeat'}),binding={view:texture.createView(),sampler,colorSpace:'srgb' as const};
  const opts={uv0:true,uv1:false,emissiveStrength:1,baseMip:0,emissiveMip:0,textures:new Map([[0,binding]]),whiteFallback:{view:white.createView(),sampler}};
  const receiver=createWorldGiSurfaceBindings(d,materials[0]!,opts);if(receiver.state!=='ready')throw Error(receiver.reason);owners.push(receiver);
  const donor=createWorldGiSurfaceBindings(d,materials[1]!,{...opts,layout:receiver.layout});if(donor.state!=='ready')throw Error(donor.reason);owners.push(donor);
  const mrTexture=d.createTexture({size:[4,1],format:'rgba8unorm',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});textures.push(mrTexture);
  d.queue.writeTexture({texture:mrTexture},new Uint8Array([20,30,0,255,40,50,255,255,60,70,128,255,80,90,64,255]),{bytesPerRow:16},[4,1]);
  function descriptor(base:typeof materials[number],factor:number,offset:number,withMap=true){
   const decoded=resolveGltfMaterialDescriptors({extensionsUsed:['KHR_texture_transform'],textures:[{},{}],materials:[{
    pbrMetallicRoughness:{metallicFactor:factor,...(withMap?{metallicRoughnessTexture:{index:1,extensions:{KHR_texture_transform:{offset:[offset,0]}}}}:{})}
   }]},2,{textureTransformHandling:'external'}).materials[0]!;
   return {...base,parameters:{...base.parameters,pbrMetallicRoughness:{...base.parameters.pbrMetallicRoughness,metallicFactor:factor}},
    textures:{...base.textures,metallicRoughness:decoded.textures.metallicRoughness}};
  }
  const mrBinding={view:mrTexture.createView(),sampler,colorSpace:'linear' as const};
  const mrOptions={uv0:true,mip:0,textures:new Map([[1,mrBinding]]),whiteFallback:{view:white.createView(),sampler}};
  const zero=createWorldGiMetallicBindings(d,descriptor(materials[0]!,0,0),mrOptions);if(zero.state!=='ready')throw Error(zero.reason);owners.push(zero);
  const makeMr=(material:typeof materials[number],factor:number,offset:number,withMap=true)=>{const b=createWorldGiMetallicBindings(d,descriptor(material,factor,offset,withMap),{...mrOptions,layout:zero.layout});if(b.state!=='ready')throw Error(b.reason);owners.push(b);return b.group;};
  const metalDonor=makeMr(materials[1]!,1,0),metalReceiver=makeMr(materials[0]!,1,.25);
  const halfDonor=makeMr(materials[1]!,1,.25),halfReceiver=makeMr(materials[0]!,1,.5),metalFallback=makeMr(materials[1]!,1,0,false);
  d.pushErrorScope('validation');
  async function module(code:string){const m=d.createShaderModule({code}),info=await wait(m.getCompilationInfo(),'shader');const issues=info.messages.filter(x=>x.type==='error');if(issues.length)throw Error(issues.map(x=>x.message).join(' | '));return m;}
  const traceModule=await module(WORLD_GI_TEXTURED_BOUNCE_TRACE_WGSL),shadeModule=await module(WORLD_GI_METALLIC_MULTI_MATERIAL_SHADE_WGSL);
  const bvhLayout=d.createBindGroupLayout({entries:bvhBuffers.map((_,binding)=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage' as const}}))});
  const traceLayout=d.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},{binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform'}}]});
  const shadeLayout=d.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},
   ...[1,2,3].map(binding=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage' as const}})),{binding:4,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform'}}]});
  const trace=await wait(d.createComputePipelineAsync({layout:d.createPipelineLayout({bindGroupLayouts:[bvhLayout,traceLayout]}),compute:{module:traceModule,entryPoint:'terraTexturedBounceTrace'}}),'trace pipeline');
  const shadePipelineLayout=d.createPipelineLayout({bindGroupLayouts:[receiver.layout,shadeLayout,zero.layout]});
  const donorPipeline=await wait(d.createComputePipelineAsync({layout:shadePipelineLayout,compute:{module:shadeModule,entryPoint:'terraWorldDonorMaterial'}}),'donor pipeline');
  const receiverPipeline=await wait(d.createComputePipelineAsync({layout:shadePipelineLayout,compute:{module:shadeModule,entryPoint:'terraWorldReceiverMaterial'}}),'receiver pipeline');
  const bvh=d.createBindGroup({layout:bvhLayout,entries:bvhBuffers.map((b,binding)=>({binding,resource:{buffer:b}}))});
  const cases=[
   {name:'dielectric',power:4,receiverMr:zero.group,donorMr:zero.group},
   {name:'donorMetal',power:4,receiverMr:zero.group,donorMr:metalDonor},
   {name:'receiverMetal',power:4,receiverMr:metalReceiver,donorMr:zero.group},
   {name:'donorHalf',power:4,receiverMr:zero.group,donorMr:halfDonor},
   {name:'receiverHalf',power:4,receiverMr:halfReceiver,donorMr:zero.group},
   {name:'bothHalf',power:4,receiverMr:halfReceiver,donorMr:halfDonor},
   {name:'whiteFallbackMetal',power:4,receiverMr:zero.group,donorMr:metalFallback},
   {name:'off',power:0,receiverMr:zero.group,donorMr:zero.group},
  ];
  const reads:GPUBuffer[]=[],encoder=d.createCommandEncoder();
  for(const c of cases){
   const work=buffer(new Float32Array(baseRecord).buffer,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC),tp=new ArrayBuffer(64),tf=new Float32Array(tp),tu=new Uint32Array(tp);
   tu[0]=packed.tlasRoot;tu[1]=1;tf.set([0,-Math.SQRT1_2,-Math.SQRT1_2],4);tf.set([c.power,c.power,c.power],8);tf.set([.001,10],12);
   const traceParams=buffer(tp,GPUBufferUsage.UNIFORM),read=d.createBuffer({size:112,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});buffers.push(read);reads.push(read);
   const tg=d.createBindGroup({layout:traceLayout,entries:[{binding:0,resource:{buffer:work}},{binding:1,resource:{buffer:traceParams}}]});
   const groups=[0,1].map(materialId=>{const sp=new ArrayBuffer(32),sf=new Float32Array(sp),su=new Uint32Array(sp);su[0]=1;su[1]=2;su[2]=materialId;sf.set([c.power,c.power,c.power],4);
    const params=buffer(sp,GPUBufferUsage.UNIFORM);return d.createBindGroup({layout:shadeLayout,entries:[{binding:0,resource:{buffer:work}},{binding:1,resource:{buffer:uvBuffer}},
     {binding:2,resource:{buffer:geometryBuffer}},{binding:3,resource:{buffer:bvhBuffers[5]!}},{binding:4,resource:{buffer:params}}]});});
   const a=encoder.beginComputePass();a.setPipeline(trace);a.setBindGroup(0,bvh);a.setBindGroup(1,tg);a.dispatchWorkgroups(1);a.end();
   function shade(pipeline:GPUComputePipeline,id:number,materialGroup:GPUBindGroup,mr:GPUBindGroup){const p=encoder.beginComputePass();p.setPipeline(pipeline);p.setBindGroup(0,materialGroup);p.setBindGroup(1,groups[id]!);p.setBindGroup(2,mr);p.dispatchWorkgroups(1);p.end();}
   shade(donorPipeline,0,receiver.group,c.receiverMr);shade(donorPipeline,1,donor.group,c.donorMr);
   shade(receiverPipeline,0,receiver.group,c.receiverMr);shade(receiverPipeline,1,donor.group,c.donorMr);
   encoder.copyBufferToBuffer(work,0,read,0,112);
  }
  d.queue.submit([encoder.finish()]);const values:number[][]=[];
  for(const read of reads){await wait(read.mapAsync(GPUMapMode.READ),'readback');values.push(Array.from(new Float32Array(read.getMappedRange().slice(0)).slice(16,20)));read.unmap();}
  const gpuError=await wait(d.popErrorScope(),'error scope');if(gpuError)throw Error(gpuError.message);
  const srgb=(n:number)=>{const x=n/255;return x<=.04045?x/12.92:((x+.055)/1.055)**2.4;};
  const expected=[srgb(64)**2*.8*.2*4*Math.SQRT1_2/Math.PI,srgb(128)**2*.7*.9*4*Math.SQRT1_2/Math.PI,srgb(64)**2*.6*.3*4*Math.SQRT1_2/Math.PI];
  if(values[0]![3]!==1||expected.some((v,i)=>Math.abs(v-values[0]![i]!)>.0005))throw Error('dielectric baseline mismatch '+JSON.stringify({values,expected}));
  for(const i of [1,2,6,7])if(values[i]![3]!==1||values[i]!.slice(0,3).some(x=>Math.abs(x)>1e-6))throw Error('metallic/off control failed '+JSON.stringify({i,values}));
  const half=1-128/255;
  for(const [i,scale] of [[3,half],[4,half],[5,half*half]] as const)
   if(values[i]![3]!==1||expected.some((v,j)=>Math.abs(v*scale-values[i]![j]!)>.0005))throw Error('linear MR attenuation mismatch '+JSON.stringify({i,values,expected,scale}));
  await wait(d.queue.onSubmittedWorkDone(),'fence');if(errors.length)throw Error(errors.join(' | '));
  status='pass';message=JSON.stringify({dielectric:values[0],donorMetal:values[1],receiverMetal:values[2],donorHalf:values[3],receiverHalf:values[4],bothHalf:values[5],fallback:values[6],off:values[7],expected,scope:'synthetic two-material single ray; scene-owned UNORM blue samples with UV transforms, Lambertian diffuse only, not public GI or performance'});
 }catch(e){message=String(e instanceof Error?e.stack??e.message:e);}
 finally{const cleanup=(async()=>{await Promise.allSettled([...pending]);if(device){try{await device.queue.onSubmittedWorkDone();}catch{await device.lost.catch(()=>undefined);}for(const o of owners)o.destroy();for(const b of buffers)b.destroy();for(const t of textures)t.destroy();device.destroy();}})();
  let timer=0;const settled=await Promise.race([cleanup.then(()=>true,()=>false),new Promise<boolean>(resolve=>{timer=window.setTimeout(()=>resolve(false),3000);})]);clearTimeout(timer);
  output.dataset.state=status;output.textContent=status.toUpperCase()+': '+message+(settled?'':' (cleanup pending)');button.disabled=!settled;}
})();};
