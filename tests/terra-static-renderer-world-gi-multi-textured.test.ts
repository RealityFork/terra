import test from 'node:test';
import assert from 'node:assert/strict';
import { createStaticWorldGiMultiGpu } from '../src/terra/renderer/static/static-renderer-world-gi-multi-gpu.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { worldGiTexturedFixture } from './terra-world-gi-textured-fixture.ts';
Object.assign(globalThis,{GPUBufferUsage:{STORAGE:128,COPY_DST:8,COPY_SRC:4,UNIFORM:64,MAP_READ:1},GPUShaderStage:{COMPUTE:4},GPUMapMode:{READ:1}});
test('combined owner performs both full range traces before donor and receiver material batches',async()=>{
 const steps:string[]=[],buffers:any[]=[];let depth=0,scopeStrict=true,holdShade=false,shadeStarted!:()=>void;
 const entered=new Promise<void>(resolve=>{shadeStarted=resolve;});
 const device:any={limits:{maxBindGroups:4,maxStorageBuffersPerShaderStage:8,maxBufferSize:1e7,maxStorageBufferBindingSize:1e7,maxComputeWorkgroupsPerDimension:65535},
  addEventListener(){},removeEventListener(){},pushErrorScope(){depth++;},popErrorScope(){depth--;return Promise.resolve(null);},
  createBuffer(d:any){const data=new ArrayBuffer(d.size),b:any={size:d.size,usage:d.usage,data,destroyed:false,getMappedRange:()=>data,unmap(){},destroy(){b.destroyed=true;}};buffers.push(b);return b;},
  createBindGroupLayout:()=>({}),createBindGroup:(d:any)=>({entries:d.entries}),createPipelineLayout:()=>({}),
  createShaderModule:(d:any)=>({getCompilationInfo:async()=>{if(scopeStrict)assert.equal(depth,0);if(holdShade&&d.label==='Terra multi GI material shade'){shadeStarted();return new Promise(()=>{});}return {messages:[]};}}),createComputePipelineAsync:async(d:any)=>{if(scopeStrict)assert.equal(depth,0);return {entry:d.compute.entryPoint};},
  queue:{writeBuffer(){}},
  createCommandEncoder:()=>({beginComputePass(){return {setPipeline(p:any){steps.push(p.entry);},setBindGroup(){},dispatchWorkgroups(){},end(){}};},
   copyBufferToBuffer(){steps.push('copy');},finish:()=>({})}),
 };
 const geom=[0,1].map(i=>({geometryId:i,primitiveId:i,indices:new Uint32Array([0,1,2])})),instances=[{}];
 const ranges=geom.map((g,i)=>({rangeId:i,firstTriangle:0,triangleCount:1,geometry:g,instances}));
 const gpuBuffer=()=>({size:1024,usage:128});
 const entries=ranges.map(r=>({rangeId:r.rangeId,firstTriangle:0,triangleCount:1,geometryId:r.geometry.geometryId,
  primitiveId:r.geometry.primitiveId,tlasRoot:0,buffers:Array.from({length:7},gpuBuffer)}));
 const snapshot:any={generation:1,plan:{ranges,uncovered:[],plannedComplete:true},entries,gpuBytes:0,excludedBlendDraws:0};
 const doc=parseGLB(worldGiTexturedFixture(undefined,{donorMaterial:true})).json;
 const materials=resolveGltfMaterialDescriptors(doc,Array.isArray(doc.textures)?doc.textures.length:0,{textureTransformHandling:'external'}).materials;
 const texture=(id:number)=>({view:{id} as unknown as GPUTextureView,sampler:{} as GPUSampler,colorSpace:'srgb' as const});
 const batches=materials.map((material,id)=>({id,material,texture:texture(id)})),records=new Float32Array(56);
 records[10]=0;records[38]=1;
 const owner=await createStaticWorldGiMultiGpu(device,{snapshot,material:materials[0]!,records,whiteView:{} as GPUTextureView,whiteSampler:{} as GPUSampler,
  rasterLayout:{} as GPUBindGroupLayout,directBytes:400,scopedSetup:true,
  textured:{uv:new Float32Array(12),indices:new Uint32Array([0,1,2,0,1,2]),
   geometry:new Uint32Array([0,0,0,1,3,0,0,0,1,3,3,1,3,1,0,0]),materials:batches},
  isCurrent:()=>true,waitForRetirement:async()=>{},raceDeviceLoss:<T>(p:Promise<T>)=>p});
 const enc=device.createCommandEncoder(),frame=owner.encode(enc,[0,1,0],[1,1,1],new Float32Array(100));
 assert.deepEqual(steps.slice(0,13),['terraMultiBouncePreparePrimary','terraMultiInit','terraMultiTrace','terraMultiTrace',
  'terraMultiBouncePrepareShadow','terraMultiInit','terraMultiTrace','terraMultiTrace','terraMultiTexturedBounceFinish',
  'terraWorldDonorMaterial','terraWorldDonorMaterial','terraWorldReceiverMaterial','terraWorldReceiverMaterial']);
 frame.cancel();await owner.dispose();assert.ok(buffers.every(b=>b.destroyed));assert.equal(depth,0);scopeStrict=false;
 const temporal=await createStaticWorldGiMultiGpu(device,{snapshot,material:materials[0]!,records,whiteView:{} as GPUTextureView,whiteSampler:{} as GPUSampler,
  rasterLayout:{} as GPUBindGroupLayout,directBytes:400,temporal:{maxFrames:4},
  textured:{uv:new Float32Array(12),indices:new Uint32Array([0,1,2,0,1,2]),
   geometry:new Uint32Array([0,0,0,1,3,0,0,0,1,3,3,1,3,1,0,0]),materials:batches},
  isCurrent:()=>true,waitForRetirement:async()=>{},raceDeviceLoss:<T>(p:Promise<T>)=>p});
 await temporal.dispose();assert.ok(buffers.every(b=>b.destroyed));
 holdShade=true;scopeStrict=true;const firstNew=buffers.length,abort=new AbortController();let release!:()=>void;
 const fence=new Promise<void>(resolve=>{release=resolve;});
 const race=<T>(p:Promise<T>):Promise<T>=>new Promise((resolve,reject)=>{
  const onAbort=()=>reject(Error('cancelled'));if(abort.signal.aborted){void p.catch(()=>{});onAbort();return;}
  abort.signal.addEventListener('abort',onAbort,{once:true});
  void p.then(v=>{abort.signal.removeEventListener('abort',onAbort);resolve(v);},e=>{abort.signal.removeEventListener('abort',onAbort);reject(e);});
 });
 const pending=createStaticWorldGiMultiGpu(device,{snapshot,material:materials[0]!,records,whiteView:{} as GPUTextureView,whiteSampler:{} as GPUSampler,
  rasterLayout:{} as GPUBindGroupLayout,directBytes:400,scopedSetup:true,
  textured:{uv:new Float32Array(12),indices:new Uint32Array([0,1,2,0,1,2]),
   geometry:new Uint32Array([0,0,0,1,3,0,0,0,1,3,3,1,3,1,0,0]),materials:batches},
  isCurrent:()=>!abort.signal.aborted,waitForRetirement:()=>fence,raceDeviceLoss:race});
 await entered;abort.abort();await new Promise(r=>setTimeout(r,0));assert.equal(depth,0);
 assert.ok(buffers.slice(firstNew).some(b=>!b.destroyed),'queue-written resources retained until fence');
 release();await assert.rejects(pending,/cancelled/);assert.ok(buffers.slice(firstNew).every(b=>b.destroyed));
});
