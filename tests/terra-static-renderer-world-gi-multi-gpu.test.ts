import test from 'node:test';
import assert from 'node:assert/strict';
import { createStaticWorldGiMultiGpu } from '../src/terra/renderer/static/static-renderer-world-gi-multi-gpu.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
Object.assign(globalThis,{GPUBufferUsage:{STORAGE:128,COPY_DST:8,COPY_SRC:4,UNIFORM:64,MAP_READ:1},GPUShaderStage:{COMPUTE:4},GPUMapMode:{READ:1}});
test('multi-range bounce encodes both full traversals before output and bounds pending frames',async()=>{
 let release!:()=>void;const fence=new Promise<void>(r=>{release=r;});let rejectMap!:(e:Error)=>void;const mapped=new Promise<void>((_,r)=>{rejectMap=r;});const steps:string[]=[],buffers:any[]=[];let scopeDepth=0;
 const device:any={limits:{maxBindGroups:4,maxStorageBuffersPerShaderStage:8,maxBufferSize:1e7,maxStorageBufferBindingSize:1e7,maxComputeWorkgroupsPerDimension:65535},
  addEventListener(){},removeEventListener(){},pushErrorScope(){scopeDepth++;},popErrorScope(){scopeDepth--;return Promise.resolve(null);},
  createBuffer(d:any){const data=new ArrayBuffer(d.size),b:any={size:d.size,usage:d.usage,data,destroyed:false,getMappedRange:()=>data,unmap(){},mapAsync:()=>mapped,destroy(){b.destroyed=true;}};buffers.push(b);return b;},
  createBindGroupLayout:()=>({}),createBindGroup:()=>({}),createPipelineLayout:()=>({}),
  createShaderModule:()=>({getCompilationInfo:async()=>{assert.equal(scopeDepth,0);return {messages:[]};}}),createComputePipelineAsync:async(d:any)=>{assert.equal(scopeDepth,0);return {entry:d.compute.entryPoint};},
  queue:{writeBuffer(){},submit(){}},
  createCommandEncoder:()=>({beginComputePass(){let entry:string;return {setPipeline(p:any){entry=p.entry;},setBindGroup(){},dispatchWorkgroups(){steps.push(entry);},end(){}};},
   copyBufferToBuffer(){steps.push('copy');},finish:()=>({})}),
 };
 const geometry:any={geometryId:0,primitiveId:0,indices:new Uint32Array([0,1,2,0,2,1])},instances=[{}];
 const ranges=[0,1].map(i=>({rangeId:i,firstTriangle:i,triangleCount:1,geometry,instances}));
 const gpuBuffer=()=>({size:1024,usage:128});
 const entries=ranges.map(r=>({rangeId:r.rangeId,firstTriangle:r.firstTriangle,triangleCount:1,geometryId:0,primitiveId:0,tlasRoot:0,buffers:Array.from({length:7},gpuBuffer)}));
 const snapshot:any={generation:1,plan:{ranges,uncovered:[],plannedComplete:true},entries,gpuBytes:0,excludedBlendDraws:0};
 const material=resolveGltfMaterialDescriptors({materials:[{pbrMetallicRoughness:{metallicFactor:0}}]},0).materials[0]!;
 const owner=await createStaticWorldGiMultiGpu(device,{snapshot,material,records:new Float32Array(20),whiteView:{} as GPUTextureView,whiteSampler:{} as GPUSampler,
  rasterLayout:{} as GPUBindGroupLayout,directBytes:400,scopedSetup:true,isCurrent:()=>true,waitForRetirement:()=>fence,raceDeviceLoss:<T>(p:Promise<T>)=>p});
 assert.equal(scopeDepth,0);assert.ok(buffers.includes(owner.radianceBuffer));assert.ok(buffers.includes(owner.directLightBuffer));
 const frame=()=>{const enc=device.createCommandEncoder(),tx=owner.encode(enc,[0,1,0],[1,1,1],new Float32Array(100));device.queue.submit([enc.finish()]);tx.submitted();};
 frame();
 assert.deepEqual(steps.slice(0,9),['terraMultiBouncePreparePrimary','terraMultiInit','terraMultiTrace','terraMultiTrace',
  'terraMultiBouncePrepareShadow','terraMultiInit','terraMultiTrace','terraMultiTrace','terraMultiBounceFinish']);
 assert.equal(owner.diagnostics.coverage,'unknown');frame();
 assert.throws(()=>frame(),/capacity/);
 rejectMap(new Error('old readback failed'));await new Promise(r=>setTimeout(r,0));
 assert.equal(owner.diagnostics.frameId,2);assert.equal(owner.diagnostics.coverage,'unknown');
 const dispose=owner.dispose();assert.ok(buffers.some(b=>!b.destroyed));
 assert.throws(()=>owner.encode(device.createCommandEncoder(),[0,1,0],[1,1,1],new Float32Array(100)),/unavailable/);
 release();await dispose;
 assert.ok(buffers.every(b=>b.destroyed));
 const persistent=await createStaticWorldGiMultiGpu(device,{snapshot,material,records:new Float32Array(20),whiteView:{} as GPUTextureView,whiteSampler:{} as GPUSampler,
  rasterLayout:{} as GPUBindGroupLayout,directBytes:400,scopedSetup:true,persistentRanges:true,isCurrent:()=>true,waitForRetirement:()=>fence,raceDeviceLoss:<T>(p:Promise<T>)=>p});
 const countAfterSetup=buffers.length;steps.length=0;
 const enc=device.createCommandEncoder(),tx=persistent.encode(enc,[0,1,0],[1,1,1],new Float32Array(100));
 assert.equal(buffers.length,countAfterSetup,'frame must reuse range parameter buffers');
 assert.deepEqual(steps.slice(0,9),['terraMultiBouncePreparePrimary','terraMultiInit','terraMultiTrace','terraMultiTrace','terraMultiBouncePrepareShadow','terraMultiInit','terraMultiTrace','terraMultiTrace','terraMultiBounceFinish']);
 device.queue.submit([enc.finish()]);tx.submitted();await persistent.dispose();assert.ok(buffers.every(b=>b.destroyed));
 const manyGeometry:any={geometryId:0,primitiveId:0,indices:new Uint32Array(17*3)};
 const manyRanges=Array.from({length:17},(_,i)=>({rangeId:i,firstTriangle:i,triangleCount:1,geometry:manyGeometry,instances}));
 const manyEntries=manyRanges.map(r=>({rangeId:r.rangeId,firstTriangle:r.firstTriangle,triangleCount:1,geometryId:0,primitiveId:0,tlasRoot:0,buffers:Array.from({length:7},gpuBuffer)}));
 const manySnapshot:any={generation:1,plan:{ranges:manyRanges,uncovered:[],plannedComplete:true},entries:manyEntries,gpuBytes:0,excludedBlendDraws:0};
 const opts={snapshot:manySnapshot,material,records:new Float32Array(20),whiteView:{} as GPUTextureView,whiteSampler:{} as GPUSampler,
  rasterLayout:{} as GPUBindGroupLayout,directBytes:400,scopedSetup:true as const,isCurrent:()=>true,waitForRetirement:()=>fence,raceDeviceLoss:<T>(p:Promise<T>)=>p};
 await assert.rejects(createStaticWorldGiMultiGpu(device,opts),/Invalid multi-range/);
 const many=await createStaticWorldGiMultiGpu(device,{...opts,persistentRanges:true});const setupBuffers=buffers.length;steps.length=0;
 const manyEncoder=device.createCommandEncoder(),manyTx=many.encode(manyEncoder,[0,1,0],[1,1,1],new Float32Array(100));
 assert.equal(buffers.length,setupBuffers);assert.equal(steps.filter(s=>s==='terraMultiTrace').length,34);
 device.queue.submit([manyEncoder.finish()]);manyTx.submitted();await many.dispose();
 await assert.rejects(createStaticWorldGiMultiGpu(device,{...opts,persistentRanges:true,snapshot:{...manySnapshot,entries:Array(1025).fill({})}}),/Invalid multi-range/);
});
test('scoped multi-range setup closes scopes before cancellable shader compilation',async()=>{
 let depth=0,removed=false,started!:()=>void;
 const entered=new Promise<void>(r=>{started=r;});const controller=new AbortController();
 const device:any={limits:{maxBindGroups:4,maxStorageBuffersPerShaderStage:8},
  addEventListener(){},removeEventListener(){removed=true;},pushErrorScope(){depth++;},
  popErrorScope(){depth--;return Promise.resolve(null);},
  createBuffer(d:any){const data=new ArrayBuffer(d.size);return {size:d.size,getMappedRange:()=>data,unmap(){},destroy(){}};},queue:{writeBuffer(){}},
  createBindGroupLayout:()=>({}),createBindGroup:()=>({}),createPipelineLayout:()=>({}),
  createShaderModule:()=>({getCompilationInfo(){assert.equal(depth,0);started();return new Promise(()=>{});}})};
 const material=resolveGltfMaterialDescriptors({materials:[{pbrMetallicRoughness:{metallicFactor:0}}]},0).materials[0]!;
 const race=<T>(p:Promise<T>):Promise<T>=>new Promise((resolve,reject)=>{
  const abort=()=>reject(new Error('cancelled'));controller.signal.addEventListener('abort',abort,{once:true});
  void p.then(v=>{controller.signal.removeEventListener('abort',abort);resolve(v);},e=>{controller.signal.removeEventListener('abort',abort);reject(e);});
 });
 const operation=createStaticWorldGiMultiGpu(device,{snapshot:{entries:[{}]} as any,material,records:new Float32Array(20),
  whiteView:{} as GPUTextureView,whiteSampler:{} as GPUSampler,rasterLayout:{} as GPUBindGroupLayout,directBytes:400,
  scopedSetup:true,isCurrent:()=>!controller.signal.aborted,waitForRetirement:async()=>{},raceDeviceLoss:race});
 await entered;controller.abort();await assert.rejects(operation,/cancelled/);assert.equal(depth,0);assert.equal(removed,true);
});
