import test from 'node:test';
import assert from 'node:assert/strict';
import {buildWorldGiBvh, buildWorldGiBvhInWorker, WORLD_GI_BVH_LEAF_BIT, type WorldGiBvhInput} from '../src/terra/gi/world/geometry/world-gi-bvh-builder.ts';
import {buildWorldGiBvhAsync, estimateWorldGiBvhWorker, type WorldGiBvhWorkerLike} from '../src/terra/gi/world/geometry/world-gi-bvh-worker.ts';
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
const fixture=():WorldGiBvhInput=>{
 const m=identity(),inv=identity();m[0]=-2;m[12]=5;inv[0]=-.5;inv[12]=2.5;
 return {geometries:[{geometryId:7,primitiveId:9,materialId:3,doubleSided:true,
  positions:new Float32Array([0,0,0,1,0,0,0,1,0,1,1,0]),indices:new Uint32Array([0,1,2,1,3,2])}],
  instances:[{instanceId:4,geometryId:7,model:identity(),inverseModel:identity()},{instanceId:5,geometryId:7,model:m,inverseModel:inv}],
  excludedBlendDraws:1,maskDraws:0};
};
const limits={maxBytes:100000,maxTriangles:100,maxInstances:10,maxNodeBufferBytes:100000,leafSize:1};
test('shared BLAS and mirrored TLAS retain original identities with detached snapshots',()=>{
 const input=fixture(),out=buildWorldGiBvh(input,limits),dv=new DataView(out.nodes);
 assert.equal(out.geometries.length,1);assert.equal(out.instances.length,2);assert.equal(out.excludedBlendDraws,1);
 assert.deepEqual([...out.triangleOrder].sort(),[0,1]);assert.deepEqual([...out.instanceOrder].sort(),[0,1]);
 assert.equal(out.geometries[0]!.primitiveId,9);assert.equal(out.geometries[0]!.materialId,3);
 const root=out.tlasRoot*32;assert.ok(dv.getFloat32(root,true)<0);assert.ok(dv.getFloat32(root+16,true)>5);
 assert.ok(!(dv.getUint32(root+12,true)&WORLD_GI_BVH_LEAF_BIT));
 const old=out.geometries[0]!.positions[0];input.geometries[0]!.positions[0]=100;input.instances[1]!.model[12]=99;
 assert.equal(out.geometries[0]!.positions[0],old);assert.equal(out.instances[1]!.model[12],5);
});
test('rejects unsupported MASK, malformed inputs, resource and node budgets before output',()=>{
 const f=fixture();
 assert.throws(()=>buildWorldGiBvh({...f,maskDraws:1},limits),/MASK/);
 assert.throws(()=>buildWorldGiBvh(f,{...limits,maxBytes:1}),/budget/);
 assert.throws(()=>buildWorldGiBvh(f,{...limits,maxNodeBufferBytes:1}),/buffer/);
 assert.throws(()=>buildWorldGiBvh(f,{...limits,maxTriangles:1}),/triangle cap/);
 const bad=fixture();bad.geometries[0]!.indices[0]=99;assert.throws(()=>buildWorldGiBvh(bad,limits),/index/);
 const singular=fixture();singular.instances[0]!.inverseModel[0]=0;assert.throws(()=>buildWorldGiBvh(singular,limits),/inverse/);
});
test('median node reservation covers varied odd counts and leaf sizes',()=>{
 for(let leafSize=1;leafSize<=16;leafSize++)for(let n=1;n<=65;n++){
  const f=fixture(),g=f.geometries[0]!,idx=new Uint32Array(n*3);
  for(let i=0;i<n;i++)idx.set([0,1,2],i*3);
  const out=buildWorldGiBvh({...f,geometries:[{...g,indices:idx}]},{...limits,leafSize});
  assert.ok(out.nodeCount*32<=out.nodes.byteLength);
  assert.deepEqual([...out.triangleOrder].sort((a,b)=>a-b),Array.from({length:n},(_,i)=>i));
 }
});
test('worker algorithm matches bounded builder and honors work budget',()=>{
 const a=buildWorldGiBvh(fixture(),limits),b=buildWorldGiBvhInWorker(fixture(),limits);
 const estimate=estimateWorldGiBvhWorker(fixture(),limits);
 assert.equal(estimate.workerLogicalBytesUpperBound,b.logicalBytesUpperBound);assert.equal(estimate.nodeBufferBytes,b.nodes.byteLength);
 assert.deepEqual([...new Uint8Array(a.nodes)],[...new Uint8Array(b.nodes)]);
 assert.deepEqual([...a.triangleOrder],[...b.triangleOrder]);assert.deepEqual([...a.instanceOrder],[...b.instanceOrder]);
 assert.throws(()=>buildWorldGiBvhInWorker(fixture(),{...limits,maxWorkUnits:1}),/work budget/);
});
test('worker stale and cancellation terminate without publishing',async()=>{
 let fake!:WorldGiBvhWorkerLike,terminated=0,sent=0,current=true;
 const factory=()=>fake={onmessage:null,onerror:null,onmessageerror:null,postMessage:(_m,t)=>{sent=t.length;},terminate:()=>{terminated++;}};
 const pending=buildWorldGiBvhAsync(fixture(),limits,{isCurrent:()=>current,workerFactory:factory});
 assert.equal(sent,6);current=false;fake.onmessage!({data:{type:'result',result:buildWorldGiBvh(fixture(),limits)}});
 await assert.rejects(pending,{name:'AbortError'});assert.equal(terminated,1);
 const controller=new AbortController();
 const cancelled=buildWorldGiBvhAsync(fixture(),limits,{isCurrent:()=>true,signal:controller.signal,workerFactory:factory});
 controller.abort();await assert.rejects(cancelled,{name:'AbortError'});assert.equal(terminated,2);
});
test('worker rejects oversize scene counts and input bytes before creating a worker',async()=>{
 const f=fixture();let created=false;
 const workerFactory=()=>{created=true;throw Error('unexpected');};
 await assert.rejects(buildWorldGiBvhAsync({...f,geometries:new Array(65537)},limits,{isCurrent:()=>true,workerFactory}),/scene count cap/);
 await assert.rejects(buildWorldGiBvhAsync(f,{...limits,maxBytes:1},{isCurrent:()=>true,workerFactory}),/input budget/);
 assert.equal(created,false);
});
test('worker rejects aliased snapshots without transferring',async()=>{
 const f=fixture(),i=f.instances[0]!,bad={...f,instances:[{...i,inverseModel:i.model}]};
 let created=false;await assert.rejects(buildWorldGiBvhAsync(bad,limits,{isCurrent:()=>true,workerFactory:()=>{created=true;throw Error('unexpected');}}),/exclusive/);
 assert.equal(created,false);
});
test('rejects shared and detached buffers and caps oversized synchronous work',()=>{
 const f=fixture(),g=f.geometries[0]!;
 const shared=new Float32Array(new SharedArrayBuffer(g.positions.byteLength));shared.set(g.positions);
 assert.throws(()=>buildWorldGiBvh({...f,geometries:[{...g,positions:shared}]},limits),/unshared/);
 const detached=new Float32Array(g.positions);structuredClone(detached.buffer,{transfer:[detached.buffer]});
 assert.throws(()=>buildWorldGiBvh({...f,geometries:[{...g,positions:detached}]},limits),/detached/);
 const large=new Uint32Array(3*(32768+1));
 assert.throws(()=>buildWorldGiBvh({...f,geometries:[{...g,indices:large}]},{...limits,maxTriangles:100000}),/synchronous geometry cap/);
});
