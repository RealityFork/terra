import test from 'node:test';
import assert from 'node:assert/strict';
import {planWorldGiTriangleRanges} from '../src/terra/gi/world/geometry/world-gi-bvh-ranges.ts';
import {encodeWorldGiMultiRangeBatch} from '../src/terra/gi/world/geometry/world-gi-bvh-multi-encoder.ts';
const id=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
const src=()=>({geometries:[{geometryId:5,primitiveId:9,materialId:3,doubleSided:false,
 positions:new Float32Array([0,0,0,1,0,0,0,1,0,0,0,-1,1,0,-1,0,1,-1]),indices:new Uint32Array([0,1,2,3,4,5])}],
 instances:[{instanceId:11,geometryId:5,model:id(),inverseModel:id()}],excludedBlendDraws:0,maskDraws:0});
const limits={maxBytes:100000,maxTriangles:1,maxInstances:8,maxNodeBufferBytes:100000,leafSize:1};
const plan=()=>planWorldGiTriangleRanges(src(),{limits,maxPackedBytes:100000,maxBufferBytes:100000,maxRanges:4});
test('encoder preflights, uses immutable range params, batches rays and binds both groups in init',()=>{
 const old=globalThis.GPUBufferUsage;(globalThis as typeof globalThis&{GPUBufferUsage:unknown}).GPUBufferUsage={UNIFORM:0x40};
 try{
  const p=plan(),buffers:Array<{data:ArrayBuffer;destroyed:boolean}>=[],passes:Array<{groups:number[];dispatch:number}>=[],entries=p.ranges.map(r=>({
   rangeId:r.rangeId,firstTriangle:r.firstTriangle,triangleCount:r.triangleCount,geometryId:r.geometry.geometryId,
   primitiveId:r.geometry.primitiveId,tlasRoot:0,buffers:Array(7).fill({size:256,usage:0x80} as GPUBuffer)}));
  const device={limits:{maxBindGroups:4,maxStorageBuffersPerShaderStage:8,maxComputeWorkgroupsPerDimension:65535,maxBufferSize:100000,maxStorageBufferBindingSize:100000},
   createBuffer(){const item={data:new ArrayBuffer(32),destroyed:false};buffers.push(item);return {getMappedRange:()=>item.data,unmap(){},destroy(){item.destroyed=true;}};},
   createBindGroup(descriptor:unknown){return descriptor;}} as unknown as GPUDevice;
  const encoder={beginComputePass(){const pass={groups:[] as number[],dispatch:0};passes.push(pass);return {
   setPipeline(){},setBindGroup(index:number){pass.groups.push(index);},dispatchWorkgroups(count:number){pass.dispatch=count;},end(){}};}} as unknown as GPUCommandEncoder;
  const options={plan:p,entries,initPipeline:{} as GPUComputePipeline,tracePipeline:{} as GPUComputePipeline,bvhLayout:{} as GPUBindGroupLayout,
   stateLayout:{} as GPUBindGroupLayout,state:{size:112*65,usage:0x80} as GPUBuffer,rayCount:65,maxDispatches:3,maxParamsBytes:64,isCurrent:()=>true};
  assert.throws(()=>encodeWorldGiMultiRangeBatch(device,encoder,{...options,maxParamsBytes:63}),/budget/);
  assert.equal(buffers.length,0);assert.equal(passes.length,0);
  const owned=encodeWorldGiMultiRangeBatch(device,encoder,options);
  assert.equal(owned.dispatchCount,3);assert.equal(owned.paramsBytes,64);
  assert.deepEqual(passes.map(x=>x.groups),[[0,1],[0,1],[0,1]]);assert.deepEqual(passes.map(x=>x.dispatch),[2,2,2]);
  assert.equal(new Uint32Array(buffers[0]!.data)[1],0);assert.equal(new Uint32Array(buffers[1]!.data)[1],1);
  assert.equal(new Uint32Array(buffers[1]!.data)[3],1);
  assert.ok(buffers.every(x=>!x.destroyed));owned.disposeAfterFence();owned.disposeAfterFence();assert.ok(buffers.every(x=>x.destroyed));
 }finally{globalThis.GPUBufferUsage=old;}
});
