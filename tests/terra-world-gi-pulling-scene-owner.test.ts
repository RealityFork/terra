import test from 'node:test';
import assert from 'node:assert/strict';
import {parseStaticSceneGLB} from '../src/terra/gltf/gltf-static-scene.ts';
import {createWorldGiSceneSource} from '../src/terra/gi/world/geometry/world-gi-bvh-scene-adapter.ts';
import {createInterleavedGeometry} from '../src/terra/viewer/viewer-geometry.ts';
import {prepareWorldGiPullingScene} from '../src/terra/gi/world/world-gi-pulling-scene-owner.ts';
import {publicWorldGiBounceFixture} from './terra-public-world-gi-bounce-fixture.ts';
Object.assign(globalThis,{GPUBufferUsage:{STORAGE:128,UNIFORM:64}});
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
const fixture=()=>{
 const scene=parseStaticSceneGLB(publicWorldGiBounceFixture());
 const source=createWorldGiSceneSource(scene.primitives.map((primitive,instanceId)=>({primitive,instanceId,model:identity(),materialId:0,doubleSided:false,alphaMode:'OPAQUE' as const})));
 const streams=scene.primitives.map((primitive,geometryId)=>({...createInterleavedGeometry(primitive),geometryId,primitive,rendererStreamIdentity:{geometryId},generatedTangents:false}));
 return {source,streams};
};
function gpu(){
 const buffers:Array<{destroyed:number;size:number;usage:number;data:ArrayBuffer}>=[],device={
  limits:{maxStorageBufferBindingSize:1024*1024,maxBufferSize:1024*1024},
  createBuffer({size,usage}:{size:number;usage:number}){const x={destroyed:0,size,usage,data:new ArrayBuffer(size),getMappedRange(){return x.data;},unmap(){},destroy(){x.destroyed++;}};buffers.push(x);return x;},
  createBindGroup({entries}:{entries:unknown[]}){assert.equal(entries.length,5);return {};},
  pushErrorScope(){},popErrorScope(){return Promise.resolve(null);}
 };return {device:device as unknown as GPUDevice,buffers};
}
function options(){
 let leases=0,reservations=0,released=0;
 const opts={sceneGeneration:4,maxSamples:1,albedoByMaterial:new Map([[0,[.8,.7,.6]]]),maxCpuBytes:1_000_000,maxGpuBytes:1_000_000,maxAggregateBytes:2_000_000,sceneReservedBytes:1000,maxWork:1_000_000,
  radiance:{size:16,usage:128} as GPUBuffer,pullingLayout:{} as GPUBindGroupLayout,
  retainSource:()=>{leases++;return {release(){leases--;}};},reserve:()=>{reservations++;return {release(){released++;}};},
  isCurrent:()=>true,waitForRetirement:async()=>{},raceDeviceLoss:<T>(promise:Promise<T>)=>promise};
 return {opts,counts:()=>({leases,reservations,released})};
}
test('parsed glTF owner preserves draw identities and retires GPU buffers only after submitted fence',async()=>{
 const {source,streams}=fixture(),{device,buffers}=gpu(),{opts,counts}=options();let resolve!:()=>void;
 const owner=await prepareWorldGiPullingScene(device,source,streams,{...opts,waitForRetirement:()=>new Promise<void>(r=>{resolve=r;})});
 assert.equal(owner.sourceIdentity,source);assert.equal(owner.sceneGeneration,4);assert.equal(owner.draws.length,2);
 assert.equal(owner.lookup.selection.selectedCount,1);assert.equal(owner.draws[0]!.rendererStreamIdentity,streams[0]!.rendererStreamIdentity);
 assert.deepEqual(counts(),{leases:1,reservations:1,released:0});owner.markSubmitted();
 const disposal=owner.dispose();await Promise.resolve();assert.ok(buffers.every(b=>b.destroyed===0));resolve();await disposal;await owner.dispose();
 assert.ok(buffers.every(b=>b.destroyed===1));assert.deepEqual(counts(),{leases:0,reservations:1,released:1});
});
test('budget preflight, mismatched source and malformed stream fail without publication',async()=>{
 const {source,streams}=fixture(),{device,buffers}=gpu(),{opts,counts}=options();
 await assert.rejects(prepareWorldGiPullingScene(device,source,streams,{...opts,maxGpuBytes:1}),/budget/);
 assert.equal(buffers.length,0);assert.equal(counts().reservations,0);
 streams[0]!.vertices[3]=.5;
 await assert.rejects(prepareWorldGiPullingScene(device,source,streams,opts),/vertex mismatch/);
 assert.ok(buffers.every(b=>b.destroyed===1));assert.deepEqual(counts(),{leases:0,reservations:1,released:1});
});
test('abort while error scope is pending detaches device-loss waiters and releases resources',async()=>{
 const {source,streams}=fixture(),{device,buffers}=gpu(),{opts,counts}=options(),abort=new AbortController();
 let enter!:()=>void;const entered=new Promise<void>(r=>{enter=r;});let waiters=0;
 (device as unknown as {popErrorScope:()=>Promise<GPUError|null>}).popErrorScope=()=>{enter();return new Promise(()=>{});};
 const task=prepareWorldGiPullingScene(device,source,streams,{...opts,signal:abort.signal,
  raceDeviceLoss:<T>(p:Promise<T>)=>{waiters++;return p.finally(()=>{waiters--;});}});
 await entered;abort.abort();await assert.rejects(task,{name:'AbortError'});
 assert.equal(waiters,0);assert.ok(buffers.every(b=>b.destroyed===1));assert.deepEqual(counts(),{leases:0,reservations:1,released:1});
});
test('aggregate budget accepts multi-GiB logical scene and rejects over cap before allocation',async()=>{
 const {source,streams}=fixture(),{device,buffers}=gpu(),{opts,counts}=options(),cap=10*1024**3;
 const owner=await prepareWorldGiPullingScene(device,source,streams,{...opts,maxAggregateBytes:cap,sceneReservedBytes:3*1024**3});
 await owner.dispose();const before=buffers.length;
 await assert.rejects(prepareWorldGiPullingScene(device,source,streams,{...opts,maxAggregateBytes:cap+1,sceneReservedBytes:0}),/invalid/);
 assert.equal(buffers.length,before);assert.equal(counts().reservations,1);
});
test('large-work opt-in remains bounded and rejects before reservation',async()=>{
 const {source,streams}=fixture(),{device}=gpu(),{opts,counts}=options();
 await assert.rejects(prepareWorldGiPullingScene(device,source,streams,{...opts,maxWork:20_000_001}),/invalid/);
 await assert.rejects(prepareWorldGiPullingScene(device,source,streams,{...opts,allowLargeWork:true,maxWork:200_000_001}),/invalid/);
 assert.equal(counts().reservations,0);
 const owner=await prepareWorldGiPullingScene(device,source,streams,{...opts,allowLargeWork:true,maxWork:20_000_001});
 await owner.dispose();assert.equal(counts().released,1);
});
test('abort between bounded geometry and draw allocation batches closes scopes and releases resources',async()=>{
 for(const phase of ['geometry','draw'] as const){
  const base=fixture(),primitive=base.streams[0]!.primitive;
  const primitives=phase==='geometry'?Array.from({length:33},()=>({...primitive})): [primitive];
  const descriptors=Array.from({length:33},(_,instanceId)=>({primitive:primitives[phase==='geometry'?instanceId:0]!,instanceId,model:identity(),materialId:0,doubleSided:false,alphaMode:'OPAQUE' as const}));
  const source=createWorldGiSceneSource(descriptors);
  const streams=primitives.map((p,geometryId)=>({...createInterleavedGeometry(p),geometryId,primitive:p,rendererStreamIdentity:{},generatedTangents:false}));
  const {device,buffers}=gpu(),{opts,counts}=options(),abort=new AbortController();let depth=0,groups=0;
  device.pushErrorScope=()=>{depth++;};device.popErrorScope=()=>{depth--;return Promise.resolve(null);};
  device.createBindGroup=()=>{groups++;return {} as GPUBindGroup;};
  await assert.rejects(prepareWorldGiPullingScene(device,source,streams,{...opts,signal:abort.signal,yieldTurn:()=>{
   assert.equal(depth,0);if(phase==='draw')assert.equal(groups,32);abort.abort();return new Promise<void>(()=>{});
  }}),{name:'AbortError'});
  assert.equal(depth,0);assert.ok(buffers.every(b=>b.destroyed===1));assert.deepEqual(counts(),{leases:0,reservations:1,released:1});
 }
});
test('abort during chunked upload releases lease and all private buffers; source remains attached',async()=>{
 const original=fixture(),p=original.streams[0]!.primitive;
 const positions=new Float32Array(4097*3),normals=new Float32Array(4097*3);
 positions.set(p.positions);normals.set(p.normals!);const primitive={...p,positions,normals};
 const source=createWorldGiSceneSource([{primitive,instanceId:0,model:identity(),materialId:0,doubleSided:false,alphaMode:'OPAQUE'}]);
 const stream={...createInterleavedGeometry(primitive),geometryId:0,primitive,rendererStreamIdentity:{},generatedTangents:false};
 const {device,buffers}=gpu(),{opts,counts}=options(),abort=new AbortController();
 await assert.rejects(prepareWorldGiPullingScene(device,source,[stream],{...opts,signal:abort.signal,yieldTurn:()=>{abort.abort();return new Promise<void>(()=>{});}}),{name:'AbortError'});
 assert.ok(buffers.every(b=>b.destroyed===1));assert.deepEqual(counts(),{leases:0,reservations:1,released:1});assert.ok(positions.byteLength>0&&primitive.indices.byteLength>0);
});
