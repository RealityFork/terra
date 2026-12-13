import test from 'node:test';
import assert from 'node:assert/strict';
import { createStaticRendererWorldGi } from '../src/terra/renderer/static/static-renderer-world-gi.ts';
import { createWorldGiSceneSource } from '../src/terra/gi/world/geometry/world-gi-bvh-scene-adapter.ts';
import { planWorldGiSceneSnapshot } from '../src/terra/gi/world/geometry/world-gi-bvh-scene-snapshot.ts';
import type { StaticPrimitive } from '../src/terra/gltf/gltf-static-mesh.ts';
import {buildWorldGiBvhInWorker} from '../src/terra/gi/world/geometry/world-gi-bvh-builder.ts';

test('textured BVH reserves snapshot, upload copy and GPU UV before any worker allocation',async()=>{
 const positions=new Float32Array(3000*3),indices=new Uint32Array([0,1,2]);
 const primitive:StaticPrimitive={meshIndex:0,primitiveIndex:0,mode:4,positions,indices,normals:null,attributes:{}};
 const model=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
 const draws=[{primitive,instanceId:0,materialId:0,doubleSided:false,alphaMode:'OPAQUE' as const,model}];
 const source=createWorldGiSceneSource(draws);
 const plan=planWorldGiSceneSnapshot(source,{maxBytes:1024**3,maxNodeBufferBytes:128*1024*1024,maxTriangles:32768,maxInstances:2048});
 const uvBytes=plan.vertexCount*8+source.geometries.length*32;
 const budget=1000+262144+2*uvBytes+plan.workerLogicalBytesUpperBound+2*4096;
 const owner=createStaticRendererWorldGi({} as GPUDevice,{maxBytes:budget,maxPackedBytes:4096,sceneReservedBytes:1000});
 await assert.rejects(owner.prepare(draws,1,()=>true,true),/budget/);
 assert.equal(owner.status.state,'unavailable');assert.equal(owner.current,undefined);
 await owner.dispose();
});

test('ready source provenance is published atomically with generation and cleared on invalidate',async()=>{
 const oldWorker=Object.getOwnPropertyDescriptor(globalThis,'Worker'),oldUsage=Object.getOwnPropertyDescriptor(globalThis,'GPUBufferUsage');
 class FakeWorker {
  onmessage:((e:{data:unknown})=>void)|null=null;onerror:null=null;onmessageerror:null=null;
  postMessage(message:{input:Parameters<typeof buildWorldGiBvhInWorker>[0];limits:Parameters<typeof buildWorldGiBvhInWorker>[1]}) {
   queueMicrotask(()=>{try{this.onmessage?.({data:{type:'result',result:buildWorldGiBvhInWorker(message.input,message.limits)}});}
    catch(e){this.onmessage?.({data:{type:'error',message:String(e)}});}});
  }
  terminate(){}
 }
 Object.assign(globalThis,{Worker:FakeWorker,GPUBufferUsage:{STORAGE:128}});
 const device={limits:{maxStorageBuffersPerShaderStage:8,maxBufferSize:1_000_000,maxStorageBufferBindingSize:1_000_000},
  lost:new Promise(()=>{}),queue:{onSubmittedWorkDone:async()=>{}},pushErrorScope(){},popErrorScope:async()=>null,
  createBuffer({size}:{size:number}){const data=new ArrayBuffer(size);return {getMappedRange:()=>data,unmap(){},destroy(){}};}} as unknown as GPUDevice;
 const p:StaticPrimitive={meshIndex:0,primitiveIndex:0,mode:4,positions:new Float32Array([0,0,0,1,0,0,0,1,0]),indices:new Uint32Array([0,1,2]),normals:null,attributes:{}};
 const model=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]),draws=[{primitive:p,instanceId:0,materialId:0,doubleSided:false,alphaMode:'OPAQUE' as const,model}];
 const owner=createStaticRendererWorldGi(device,{maxBytes:2_000_000,maxPackedBytes:4096,sceneReservedBytes:1000});
 try{
  const preparing=owner.prepare(draws,7,()=>true);assert.equal(owner.currentSource,undefined);await preparing;
  assert.equal(owner.status.state,'ready');assert.equal(owner.currentSource?.sceneGeneration,7);
  assert.equal(owner.currentSource?.source.geometries[0]?.positions,p.positions);
  assert.equal(owner.currentSource?.source.geometries[0]?.indices,p.indices);
  owner.invalidate();assert.equal(owner.currentSource,undefined);await owner.dispose();
  const staleOwner=createStaticRendererWorldGi(device,{maxBytes:2_000_000,maxPackedBytes:4096,sceneReservedBytes:1000});
  const stale=staleOwner.prepare(draws,8,()=>true);staleOwner.invalidate();await assert.rejects(stale);
  assert.equal(staleOwner.currentSource,undefined);assert.equal(staleOwner.status.state,'unavailable');await staleOwner.dispose();
 }finally{
  if(oldWorker)Object.defineProperty(globalThis,'Worker',oldWorker);else Reflect.deleteProperty(globalThis,'Worker');
  if(oldUsage)Object.defineProperty(globalThis,'GPUBufferUsage',oldUsage);else Reflect.deleteProperty(globalThis,'GPUBufferUsage');
 }
});
