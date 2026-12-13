import test from 'node:test';
import assert from 'node:assert/strict';
import { createStaticWorldGiGpu } from '../src/terra/renderer/static/static-renderer-world-gi-gpu.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
Object.assign(globalThis, { GPUBufferUsage:{STORAGE:128,COPY_DST:8,COPY_SRC:4,UNIFORM:64,MAP_READ:1}, GPUShaderStage:{COMPUTE:4}, GPUMapMode:{READ:1} });
test('GPU bounce submits without waiting and reports dropped and invalid sampled frames',async()=>{
 let releaseMap!:()=>void;const mapDone=new Promise<void>(r=>{releaseMap=r;});let activeMap=mapDone;
 const buffers:any[]=[];let callbacks:any[]=[];let retired=0,mockStatus=2,scopeDepth=0,hybridSetup=false;
 const device:any={limits:{maxBindGroups:4,maxStorageBuffersPerShaderStage:8},addEventListener(){},removeEventListener(){},
  createBuffer(d:any){const data=new ArrayBuffer(d.size),b:any={label:d.label,data,destroyed:false,getMappedRange:()=>data,unmap(){},
   mapAsync:()=>activeMap,destroy(){b.destroyed=true;}};buffers.push(b);return b;},
  createBindGroupLayout:()=>({}),createBindGroup:()=>({}),createPipelineLayout:()=>({}),
  createShaderModule:()=>({getCompilationInfo:async()=>{if(hybridSetup)assert.equal(scopeDepth,0);return {messages:[]};}}),
  createComputePipelineAsync:async()=>{if(hybridSetup)assert.equal(scopeDepth,0);return {};},
  pushErrorScope(){scopeDepth++;},popErrorScope(){scopeDepth--;assert.ok(scopeDepth>=0);return Promise.resolve(null);},queue:{writeBuffer(b:any,offset:number,v:any){const a=v instanceof ArrayBuffer?new Uint8Array(v):new Uint8Array(v.buffer,v.byteOffset,v.byteLength);new Uint8Array(b.data,offset,a.length).set(a);},
   submit(){for(const fn of callbacks)fn();callbacks=[];}},
  createCommandEncoder:()=>({beginComputePass:()=>({setPipeline(){},setBindGroup(){},dispatchWorkgroups(){},end(){}}),
   copyBufferToBuffer(src:any,so:number,dst:any,d_o:number,size:number){callbacks.push(()=>{new Float32Array(src.data).set([0,0,0,mockStatus],16);new Uint8Array(dst.data,d_o,size).set(new Uint8Array(src.data,so,size));});},finish:()=>({})}),
 };
 const bvh:any={tlasRoot:0,nodes:{},triangleOrder:{},instanceOrder:{},geometries:{},positions:{},indices:{},instances:{}};
 const material=resolveGltfMaterialDescriptors({materials:[{pbrMetallicRoughness:{metallicFactor:0}}]},0).materials[0]!;
 const owner=await createStaticWorldGiGpu(device,{bvh,material,records:new Float32Array(20),whiteView:{} as GPUTextureView,
  whiteSampler:{} as GPUSampler,rasterLayout:{} as GPUBindGroupLayout,directBytes:400,isCurrent:()=>true,
  waitForRetirement:async()=>{retired++;},raceDeviceLoss:<T>(p:Promise<T>)=>p});
 const e1=device.createCommandEncoder(),a=owner.encode(e1,[0,1,0],[1,1,1],new Float32Array(100));
 device.queue.submit([e1.finish()]);a.submitted();
 assert.equal(owner.diagnostics.coverage,'unknown');
 const e2=device.createCommandEncoder(),b=owner.encode(e2,[0,1,0],[1,1,1],new Float32Array(100));
 device.queue.submit([e2.finish()]);b.submitted();
 assert.equal(owner.diagnostics.droppedSamples,1);assert.equal(owner.diagnostics.coverage,'unknown');
 releaseMap();await new Promise(resolve=>setTimeout(resolve,0));
 assert.equal(owner.diagnostics.lastObservedFrameId,1);assert.equal(owner.diagnostics.lastObservedInvalidSamples,1);
 assert.equal(owner.diagnostics.frameId,2);assert.equal(owner.diagnostics.coverage,'unknown');
 const bad=device.createCommandEncoder();bad.copyBufferToBuffer=()=>{throw Error('copy failed');};
 assert.throws(()=>owner.encode(bad,[0,1,0],[1,1,1],new Float32Array(100)),/copy failed/);
 assert.equal(owner.diagnostics.coverage,'incomplete');
 const e3=device.createCommandEncoder(),c=owner.encode(e3,[0,1,0],[1,1,1],new Float32Array(100));
 device.queue.submit([e3.finish()]);c.submitted();
 assert.equal(owner.diagnostics.droppedSamples,1,'failed encoder released staging slot');
 await owner.dispose();assert.equal(retired,1);assert.ok(buffers.every(x=>x.destroyed));
 const temporal=await createStaticWorldGiGpu(device,{bvh,material,records:new Float32Array(20),whiteView:{} as GPUTextureView,
  whiteSampler:{} as GPUSampler,rasterLayout:{} as GPUBindGroupLayout,directBytes:400,temporal:{maxFrames:4},isCurrent:()=>true,
  waitForRetirement:async()=>{},raceDeviceLoss:<T>(p:Promise<T>)=>p});
 await temporal.dispose();assert.ok(buffers.every(x=>x.destroyed));
 let releaseHybrid!:()=>void;const hybridRetirement=new Promise<void>(r=>{releaseHybrid=r;});
 hybridSetup=true;
 const hybrid=await createStaticWorldGiGpu(device,{bvh,material,records:new Float32Array(20),whiteView:{} as GPUTextureView,
  whiteSampler:{} as GPUSampler,rasterLayout:{} as GPUBindGroupLayout,directBytes:400,screenFirst:true,isCurrent:()=>true,
  waitForRetirement:()=>hybridRetirement,raceDeviceLoss:<T>(p:Promise<T>)=>p});
 const id=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
 const revision={},frame={width:1,height:1,view:id(),inverseView:id(),projection:id(),inverseProjection:id(),viewProjection:id()};
 const screen:any={revision,frame,stepLength:.25,thickness:.1,maxSteps:8,attachments:{revision,width:1,height:1,depth:{},normal:{},visible:{}}};
 const encoder=device.createCommandEncoder();assert.throws(()=>hybrid.encode(encoder,[0,1,0],[1,1,1],new Float32Array(100)),/inputs/);
 const h=hybrid.encode(encoder,[0,1,0],[1,1,1],new Float32Array(100),screen);
 assert.throws(()=>hybrid.encode(encoder,[0,1,0],[1,1,1],new Float32Array(100),screen),/unavailable/);
 h.cancel();assert.throws(()=>hybrid.encode(encoder,[0,1,0],[1,1,1],new Float32Array(100),{...screen,revision:{}}),/frame/);
 mockStatus=3;const e4=device.createCommandEncoder(),h2=hybrid.encode(e4,[0,1,0],[1,1,1],new Float32Array(100),screen);
 assert.equal(hybrid.diagnostics.branchCounts,null);device.queue.submit([e4.finish()]);h2.submitted();
 await new Promise(resolve=>setTimeout(resolve,0));assert.deepEqual(hybrid.diagnostics.branchCounts,{screen:1,world:0});
 assert.equal(hybrid.diagnostics.coverage,'complete');
 let rejectMap!:(error:Error)=>void;activeMap=new Promise<void>((_,reject)=>{rejectMap=reject;});
 const e5=device.createCommandEncoder(),h3=hybrid.encode(e5,[0,1,0],[1,1,1],new Float32Array(100),screen);device.queue.submit([e5.finish()]);h3.submitted();
 const e6=device.createCommandEncoder(),h4=hybrid.encode(e6,[0,1,0],[1,1,1],new Float32Array(100),screen);device.queue.submit([e6.finish()]);h4.submitted();
 rejectMap(Error('old readback failed'));await new Promise(resolve=>setTimeout(resolve,0));
 assert.equal(hybrid.diagnostics.coverage,'unknown');assert.equal(hybrid.diagnostics.branchCounts,null);
 const hybridClose=hybrid.dispose();assert.throws(()=>hybrid.encode(encoder,[0,1,0],[1,1,1],new Float32Array(100),screen),/unavailable/);
 releaseHybrid();await hybridClose;assert.ok(buffers.every(x=>x.destroyed));
});
