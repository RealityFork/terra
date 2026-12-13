import test from 'node:test';
import assert from 'node:assert/strict';
import {createWorldGiPullingShader,validateWorldGiPullingGeometry,createWorldGiPullingDrawBinding,createWorldGiPullingPipeline} from '../src/terra/gi/world/world-gi-pulling-pipeline.ts';
test('pipeline closes device-global scopes before async compilation and rejects on loss',async()=>{
 let depth=0,resolveLoss!:(reason:Error)=>void,entered!:()=>void;
 const loss=new Promise<never>((_,reject)=>{resolveLoss=reject;}),compiling=new Promise<void>(r=>{entered=r;});
 const device={limits:{maxBindGroups:4,maxStorageBuffersPerShaderStage:8},
  pushErrorScope(){depth++;},popErrorScope(){depth--;return Promise.resolve(null);},
  createShaderModule(){return {getCompilationInfo(){entered();return new Promise(()=>{});}};}} as unknown as GPUDevice;
 const task=createWorldGiPullingPipeline(device,{sceneLayout:{} as GPUBindGroupLayout,materialLayout:{} as GPUBindGroupLayout,
  modelLayout:{} as GPUBindGroupLayout,pullingLayout:{} as GPUBindGroupLayout,format:'rgba8unorm',depthFormat:'depth24plus',
  frontFace:'ccw',cullMode:'back',raceDeviceLoss:<T>(p:Promise<T>)=>Promise.race([p,loss])});
 await compiling;assert.equal(depth,0,'scopes must be popped before compilation await');
 resolveLoss(Error('device lost'));await assert.rejects(task,/device lost/);assert.equal(depth,0);
});
test('production PBR shader retains transform and fragment but reads original index/vertex and sparse lookup',()=>{
 const shader=createWorldGiPullingShader();
 assert.match(shader,/@builtin\(vertex_index\) corner:u32/);
 assert.match(shader,/terraPullIndices\[corner\]/);
 assert.match(shader,/terraCompactSampleId\(corner\/3u/);
 assert.match(shader,/model\.model \* vec4<f32>\(input\.position, 1\.0\)/);
 assert.match(shader,/input\.patchIndex != 0xffffffffu/);
 assert.throws(()=>createWorldGiPullingShader('broken'),/seam/);
});
test('source geometry fails closed on bad indices, NaN, budget and mutable buffers',()=>{
 const vertices=new Float32Array(48),indices=new Uint32Array([0,1,2]);
 assert.deepEqual(validateWorldGiPullingGeometry(vertices,indices,{maxBytes:1000,maxWork:100}),{vertexCount:3,indexCount:3,bytes:204});
 assert.throws(()=>validateWorldGiPullingGeometry(vertices,indices,{maxBytes:203,maxWork:100}),/budget/);
 assert.throws(()=>validateWorldGiPullingGeometry(vertices,indices,{maxBytes:1000,maxWork:50}),/budget/);
 indices[2]=3;assert.throws(()=>validateWorldGiPullingGeometry(vertices,indices,{maxBytes:1000,maxWork:100}),/index/);indices[2]=2;
 vertices[0]=NaN;assert.throws(()=>validateWorldGiPullingGeometry(vertices,indices,{maxBytes:1000,maxWork:100}),/nonfinite/);
});
test('draw binding checks storage limits, index sizes, budget, and retires its uniform once',()=>{
 Object.assign(globalThis,{GPUBufferUsage:{STORAGE:128,UNIFORM:64}});
 let destroyed=0,created=0;
 const device={limits:{maxStorageBufferBindingSize:1024,maxBufferSize:1024},
  createBuffer(){created++;const data=new ArrayBuffer(32);return {getMappedRange:()=>data,unmap(){},destroy(){destroyed++;}};},
  createBindGroup({entries}:{entries:unknown[]}){assert.equal(entries.length,5);return {};}} as unknown as GPUDevice;
 const buf=(size:number,usage=128)=>({size,usage}) as GPUBuffer;
 const o={radiance:buf(16),lookup:buf(8),vertices:buf(192),indices:buf(12),vertexCount:3,indexCount:3,firstEntry:0,entryCount:1,sampleCount:1,maxExtraBytes:32};
 const bind=createWorldGiPullingDrawBinding(device,{} as GPUBindGroupLayout,o);assert.equal(bind.indexCount,3);bind.disposeAfterFence();bind.disposeAfterFence();assert.equal(destroyed,1);
 assert.throws(()=>createWorldGiPullingDrawBinding(device,{} as GPUBindGroupLayout,{...o,vertices:buf(192,0)}),/storage/);
 assert.throws(()=>createWorldGiPullingDrawBinding(device,{} as GPUBindGroupLayout,{...o,vertices:buf(1028)}),/limit/);
 assert.throws(()=>createWorldGiPullingDrawBinding(device,{} as GPUBindGroupLayout,{...o,indices:buf(8)}),/small/);
 assert.throws(()=>createWorldGiPullingDrawBinding(device,{} as GPUBindGroupLayout,{...o,maxExtraBytes:31}),/invalid/);
 assert.equal(created,1);
});
