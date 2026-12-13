import test from 'node:test';
import assert from 'node:assert/strict';
import {buildWorldGiBvh,type WorldGiBvhInput} from '../src/terra/gi/world/geometry/world-gi-bvh-builder.ts';
import {createWorldGiBvhGpuOwner} from '../src/terra/gi/world/geometry/world-gi-bvh-gpu-owner.ts';
import type {WorldGiBvhWorkerLike} from '../src/terra/gi/world/geometry/world-gi-bvh-worker.ts';
Object.assign(globalThis,{GPUBufferUsage:{STORAGE:128}});
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
const input=():WorldGiBvhInput=>({geometries:[{geometryId:7,primitiveId:9,materialId:3,doubleSided:false,
 positions:new Float32Array([0,0,0,1,0,0,0,1,0]),indices:new Uint32Array([0,1,2])}],
 instances:[{instanceId:4,geometryId:7,model:identity(),inverseModel:identity()}],excludedBlendDraws:0,maskDraws:0});
const limits={maxBytes:100000,maxTriangles:100,maxInstances:10,maxNodeBufferBytes:100000};
function mock(){
 let resolveLost!:()=>void,resolveFence!:()=>void,rejectFence!:(e:Error)=>void;
 const lost=new Promise<void>(r=>{resolveLost=r;}),fence=new Promise<void>((r,j)=>{resolveFence=r;rejectFence=j;});
 const buffers:Array<{destroyed:boolean;destroy():void}>=[];
 const device={limits:{maxStorageBuffersPerShaderStage:8,maxBufferSize:1e6,maxStorageBufferBindingSize:1e6},lost,
  queue:{onSubmittedWorkDone:()=>fence},pushErrorScope(){},popErrorScope:async()=>null,
  createBuffer(desc:{size:number}){const data=new ArrayBuffer(desc.size),b={destroyed:false,getMappedRange:()=>data,unmap(){},destroy(){this.destroyed=true;}};buffers.push(b);return b;},
 } as unknown as GPUDevice;
 const workers:WorldGiBvhWorkerLike[]=[];
 const workerFactory=()=>{const w:WorldGiBvhWorkerLike={onmessage:null,onerror:null,onmessageerror:null,postMessage(){},terminate(){}};workers.push(w);return w;};
 const reply=(i:number,result=buildWorldGiBvh(input(),limits))=>workers[i]!.onmessage!({data:{type:'result',result}});
 return {device,buffers,workers,workerFactory,reply,resolveLost,resolveFence,rejectFence};
}
const config=(m:ReturnType<typeof mock>,retainSource:()=>{release():void})=>({maxBytes:200000,sceneReservedBytes:1000,maxPackedBytes:10000,retainSource,workerFactory:m.workerFactory});
test('single-flight worker candidate is atomic, stale-safe, and old buffers retire after fence',async()=>{
 const m=mock();let leases=0,released=0;const owner=createWorldGiBvhGpuOwner(m.device,config(m,()=>{leases++;return {release(){released++;}};}));
 let current=true;const first=owner.prepare(input(),limits,{sceneGeneration:1,isCurrent:()=>current});
 await assert.rejects(owner.prepare(input(),limits,{sceneGeneration:1,isCurrent:()=>true}),/pending/);
 m.reply(0);const original=await first;assert.equal(owner.current,original);assert.equal(m.buffers.length,7);
 const stale=owner.prepare(input(),limits,{sceneGeneration:2,isCurrent:()=>current});current=false;m.reply(1);
 await assert.rejects(stale,/cancel|stale/i);assert.equal(owner.current,original);assert.equal(released,1);
 current=true;const replacement=owner.prepare(input(),limits,{sceneGeneration:3,isCurrent:()=>current});m.reply(2);await replacement;
 assert.ok(m.buffers.slice(0,7).every(b=>!b.destroyed));assert.equal(released,1);
 m.resolveFence();await new Promise(resolve=>setTimeout(resolve,0));assert.ok(m.buffers.slice(0,7).every(b=>b.destroyed));assert.equal(released,2);
 await owner.dispose();assert.equal(released,3);assert.equal(leases,3);assert.equal(owner.allocatedBytes,0);
});
test('rejected retirement fence holds GPU buffers and source lease until device loss',async()=>{
 const m=mock();let released=0;const owner=createWorldGiBvhGpuOwner(m.device,config(m,()=>({release(){released++;}})));
 const first=owner.prepare(input(),limits,{sceneGeneration:1,isCurrent:()=>true});m.reply(0);await first;
 const disposal=owner.dispose();m.rejectFence(Error('fence failed'));await new Promise(resolve=>setTimeout(resolve,0));
 assert.equal(released,0);assert.ok(m.buffers.every(b=>!b.destroyed));m.resolveLost();await disposal;
 assert.equal(released,1);assert.ok(m.buffers.every(b=>b.destroyed));
});
test('worker response identity mismatch fails before GPU allocation and releases lease',async()=>{
 const m=mock();let released=0;const owner=createWorldGiBvhGpuOwner(m.device,config(m,()=>({release(){released++;}})));
 const task=owner.prepare(input(),limits,{sceneGeneration:1,isCurrent:()=>true});
 const bad=buildWorldGiBvh(input(),limits);
 const result={...bad,geometries:[{...bad.geometries[0]!,materialId:99}]};
 m.reply(0,result);await assert.rejects(task,/identity mismatch/);
 assert.equal(m.buffers.length,0);assert.equal(released,1);assert.equal(owner.current,undefined);await owner.dispose();
});
test('budget and device binding caps fail before worker or source lease',async()=>{
 const m=mock();let leases=0;
 const owner=createWorldGiBvhGpuOwner(m.device,{...config(m,()=>{leases++;return{release(){}};}),maxBytes:1000});
 await assert.rejects(owner.prepare(input(),limits,{sceneGeneration:1,isCurrent:()=>true}),/budget/);
 assert.equal(leases,0);assert.equal(m.workers.length,0);await owner.dispose();
 assert.throws(()=>createWorldGiBvhGpuOwner({...m.device,limits:{...m.device.limits,maxStorageBuffersPerShaderStage:7}} as GPUDevice,config(m,()=>({release(){}}))),/eight/);
});
test('private snapshot callback runs only after worker identity validation',async()=>{
 const m=mock();let captures=0;const owner=createWorldGiBvhGpuOwner(m.device,config(m,()=>({release(){}})));
 const task=owner.prepare(input(),limits,{sceneGeneration:4,isCurrent:()=>true,onValidatedSnapshot:s=>{captures++;assert.equal(s.geometries[0]!.geometryId,7);}});
 m.reply(0);await task;assert.equal(captures,1);m.resolveFence();await owner.dispose();
});
