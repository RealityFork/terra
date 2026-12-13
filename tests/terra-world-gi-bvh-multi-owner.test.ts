import test from 'node:test';
import assert from 'node:assert/strict';
import {buildWorldGiBvhInWorker} from '../src/terra/gi/world/geometry/world-gi-bvh-builder.ts';
import {packWorldGiBvh} from '../src/terra/gi/world/geometry/world-gi-bvh-pack.ts';
import {createWorldGiMultiRangeOwner} from '../src/terra/gi/world/geometry/world-gi-bvh-multi-owner.ts';
import type {WorldGiBvhWorkerLike} from '../src/terra/gi/world/geometry/world-gi-bvh-worker.ts';
const id=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
const source=()=>({geometries:[{geometryId:5,primitiveId:9,materialId:3,doubleSided:false,
 positions:new Float32Array([0,0,0,1,0,0,0,1,0,0,0,-1,1,0,-1,0,1,-1]),indices:new Uint32Array([0,1,2,3,4,5])}],
 instances:[{instanceId:11,geometryId:5,model:id(),inverseModel:id()}],excludedBlendDraws:1,maskDraws:0});
const limits={maxBytes:100000,maxTriangles:1,maxInstances:8,maxNodeBufferBytes:100000,leafSize:1};
function fake(){
 const allocated:Array<{size:number;usage:number;destroyed:boolean;data:ArrayBuffer}>=[];
 let fence:Promise<void>=Promise.resolve(),releaseLease=0,lose!:()=>void;
 const lost=new Promise<void>(resolve=>{lose=resolve;});
 const device={limits:{maxStorageBuffersPerShaderStage:8,maxBufferSize:100000,maxStorageBufferBindingSize:100000},
  lost,queue:{onSubmittedWorkDone:()=>fence},pushErrorScope(){},popErrorScope:async()=>null,
  createBuffer(desc:{size:number;usage:number}){const b={size:desc.size,usage:desc.usage,destroyed:false,data:new ArrayBuffer(desc.size),
   getMappedRange(){return this.data;},unmap(){},destroy(){this.destroyed=true;}};allocated.push(b);return b;}} as unknown as GPUDevice;
 const workerFactory=():WorldGiBvhWorkerLike=>{const w:WorldGiBvhWorkerLike={onmessage:null,onerror:null,onmessageerror:null,terminate(){},
  postMessage(message){queueMicrotask(()=>{const r=message as {input:Parameters<typeof buildWorldGiBvhInWorker>[0];limits:typeof limits;maxPackedBytes:number;maxBufferBytes:number};
   try{const s=buildWorldGiBvhInWorker(r.input,r.limits),result=packWorldGiBvh(s,{maxBytes:r.maxPackedBytes,maxBufferBytes:r.maxBufferBytes});
    w.onmessage?.({data:{type:'result',result}});}catch(error){w.onmessage?.({data:{type:'error',message:String(error)}});}});}};return w;};
 return {device,allocated,workerFactory,retainSource:()=>({release(){releaseLease++;}}),get released(){return releaseLease;},setFence(p:Promise<void>){fence=p;},lose};
}
test('logical aggregate supports 8, 9 and 10 GiB without enlarging per-buffer caps',async()=>{
 const f=fake(),config={maxBytes:10*1024**3,sceneReservedBytes:3*1024**3,maxPackedBytes:100000,maxRanges:8,maxGpuBuffers:14,retainSource:f.retainSource};
 for(const n of [8,9,10]){const owner=createWorldGiMultiRangeOwner(f.device,{...config,maxBytes:n*1024**3});assert.equal(f.allocated.length,0);await owner.dispose();}
 assert.throws(()=>createWorldGiMultiRangeOwner(f.device,{...config,maxBytes:10*1024**3+1}),/limits/);
 assert.throws(()=>createWorldGiMultiRangeOwner(f.device,{...config,maxPackedBytes:128*1024**2+1}),/limits/);
});
test('owner stages full two-range snapshot and retires source/GPU only after fence',async()=>{
 const old=globalThis.GPUBufferUsage;(globalThis as typeof globalThis&{GPUBufferUsage:unknown}).GPUBufferUsage={STORAGE:0x80};
 try{
  const f=fake(),src=source(),owner=createWorldGiMultiRangeOwner(f.device,{maxBytes:200000,sceneReservedBytes:1000,maxPackedBytes:100000,maxRanges:8,maxGpuBuffers:14,retainSource:f.retainSource,workerFactory:f.workerFactory});
  const result=await owner.prepare(src,limits,{generation:3,isCurrent:()=>true});
  assert.equal(result.entries.length,2);assert.equal(result.excludedBlendDraws,1);assert.equal(owner.current,result);
  assert.deepEqual([...src.geometries[0]!.indices],[0,1,2,3,4,5]);assert.equal(f.allocated.length,14);
  await assert.rejects(owner.prepare(source(),limits,{generation:4,isCurrent:()=>true}),/buffer count/);
  assert.equal(f.released,1);
  let complete!:()=>void;f.setFence(new Promise<void>(resolve=>{complete=resolve;}));owner.invalidate();
  assert.equal(owner.current,undefined);assert.equal(f.released,1);assert.ok(f.allocated.every(b=>!b.destroyed));
  complete();await owner.dispose();assert.equal(f.released,2);assert.ok(f.allocated.every(b=>b.destroyed));
 }finally{globalThis.GPUBufferUsage=old;}
});
test('device loss invalidates ready coverage and releases resources',async()=>{
 const old=globalThis.GPUBufferUsage;(globalThis as typeof globalThis&{GPUBufferUsage:unknown}).GPUBufferUsage={STORAGE:0x80};
 try{
  const f=fake(),owner=createWorldGiMultiRangeOwner(f.device,{maxBytes:200000,sceneReservedBytes:1000,maxPackedBytes:100000,maxRanges:8,maxGpuBuffers:14,retainSource:f.retainSource,workerFactory:f.workerFactory});
  await owner.prepare(source(),limits,{generation:1,isCurrent:()=>true});f.lose();await new Promise(resolve=>setImmediate(resolve));
  assert.equal(owner.current,undefined);assert.equal(f.released,1);assert.ok(f.allocated.every(b=>b.destroyed));await owner.dispose();
 }finally{globalThis.GPUBufferUsage=old;}
});
test('MASK owner packs remapped UV and keeps resources under source lease through retirement',async()=>{
 const old=globalThis.GPUBufferUsage;(globalThis as typeof globalThis&{GPUBufferUsage:unknown}).GPUBufferUsage={STORAGE:0x80,UNIFORM:0x40};
 try{
  const f=fake(),src=source();src.maskDraws=1;
  const config={maxBytes:200000,sceneReservedBytes:1000,maxPackedBytes:100000,maxRanges:8,maxGpuBuffers:16,retainSource:f.retainSource,workerFactory:f.workerFactory};
  const noMask=createWorldGiMultiRangeOwner(f.device,config);
  await assert.rejects(noMask.prepare(src,limits,{generation:4,isCurrent:()=>true}),/unsupported MASK/);await noMask.dispose();
  const textureView={} as GPUTextureView,sampler={} as GPUSampler;
  const owner=createWorldGiMultiRangeOwner(f.device,{...config,resolveMaskRange:(range,generation)=>{
   assert.equal(generation,4);assert.equal(range.geometry,src.geometries[0]);
   return {mode:'MASK' as const,uv0:new Float64Array([0,0,1,0,0,1,.2,.3,.4,.5,.6,.7]),
    factorAlpha:1,cutoff:.5,uncertaintyBand:.01,textureView,sampler};
  }});
  const snapshot=await owner.prepare(src,limits,{generation:4,isCurrent:()=>true});
  assert.equal(snapshot.layout,'mask-mip0');assert.equal(snapshot.entries.length,0);assert.equal(snapshot.maskEntries?.length,2);
  const second=snapshot.maskEntries![1]!;assert.equal(second.mask.textureView,textureView);
  const values=new Float32Array((second.buffers[4] as unknown as {data:ArrayBuffer}).data);
  assert.deepEqual(Array.from(values.slice(0,8)),[0,0,-1,0,Math.fround(.2),Math.fround(.3),1,0]);
  assert.equal(f.allocated.length,16);let release!:()=>void;f.setFence(new Promise<void>(r=>{release=r;}));
  owner.invalidate();assert.ok(f.allocated.every(b=>!b.destroyed));release();await owner.dispose();
  assert.ok(f.allocated.every(b=>b.destroyed));assert.equal(f.released,2);
 }finally{globalThis.GPUBufferUsage=old;}
});
test('MASK missing material rejects and destroys partial ranges',async()=>{
 const old=globalThis.GPUBufferUsage;(globalThis as typeof globalThis&{GPUBufferUsage:unknown}).GPUBufferUsage={STORAGE:0x80,UNIFORM:0x40};
 try{
  const f=fake(),src=source();src.maskDraws=1;
  const owner=createWorldGiMultiRangeOwner(f.device,{maxBytes:200000,sceneReservedBytes:1000,maxPackedBytes:100000,maxRanges:8,maxGpuBuffers:16,
   retainSource:f.retainSource,workerFactory:f.workerFactory,resolveMaskRange:(range)=>{
    if(range.firstTriangle)throw Error('unsupported material');
    return {mode:'MASK',uv0:new Float64Array(12),factorAlpha:1,cutoff:.5,uncertaintyBand:.01,
     textureView:{} as GPUTextureView,sampler:{} as GPUSampler};
   }});
  await assert.rejects(owner.prepare(src,limits,{generation:4,isCurrent:()=>true}),/unsupported material/);
  assert.equal(owner.current,undefined);assert.ok(f.allocated.every(b=>b.destroyed));assert.equal(f.released,1);await owner.dispose();
 }finally{globalThis.GPUBufferUsage=old;}
});
test('buffer cap rejects before worker/GPU and releases source lease',async()=>{
 const f=fake(),owner=createWorldGiMultiRangeOwner(f.device,{maxBytes:200000,sceneReservedBytes:1000,maxPackedBytes:100000,maxRanges:8,maxGpuBuffers:7,retainSource:f.retainSource,workerFactory:f.workerFactory});
 await assert.rejects(owner.prepare(source(),limits,{generation:1,isCurrent:()=>true}),/buffer count/);
 assert.equal(f.allocated.length,0);assert.equal(f.released,1);await owner.dispose();
});
