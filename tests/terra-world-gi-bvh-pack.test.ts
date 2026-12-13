import test from 'node:test';
import assert from 'node:assert/strict';
import {buildWorldGiBvh} from '../src/terra/gi/world/geometry/world-gi-bvh-builder.ts';
import {packWorldGiBvh} from '../src/terra/gi/world/geometry/world-gi-bvh-pack.ts';
const id=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
function fixture(){
 const model=id(),inverse=id();model[0]=-2;model[12]=5;inverse[0]=-.5;inverse[12]=2.5;
 return buildWorldGiBvh({geometries:[{geometryId:7,primitiveId:9,materialId:3,doubleSided:false,
  positions:new Float32Array([0,0,0,1,0,0,0,1,0,1,1,0]),indices:new Uint32Array([0,1,2,1,3,2])}],
  instances:[{instanceId:4,geometryId:7,model:id(),inverseModel:id()},{instanceId:5,geometryId:7,model,inverseModel:inverse}],
  excludedBlendDraws:1,maskDraws:0},{maxBytes:100000,maxTriangles:100,maxInstances:10,maxNodeBufferBytes:100000,leafSize:1});
}
test('packed 32/144-byte records retain identities and independent indexed geometry',()=>{
 const source=fixture(),packed=packWorldGiBvh(source,{maxBytes:100000,maxBufferBytes:100000}),g=new DataView(packed.geometries),i=new DataView(packed.instances);
 assert.equal(g.getUint32(0,true),source.geometries[0]!.root);assert.equal(g.getUint32(12,true),2);
 assert.equal(g.getUint32(20,true),3);assert.equal(g.getUint32(24,true),9);
 assert.equal(i.getUint32(132,true),4);assert.equal(i.getUint32(144+132,true),5);assert.equal(i.getUint32(144+136,true),7);
 assert.equal(i.getFloat32(144,true),-2);assert.equal(i.getFloat32(144+64,true),-.5);
 source.geometries[0]!.positions[0]=10;assert.equal(new Float32Array(packed.positions)[0],0);
});
test('packing rejects mutated topology, escaped geometry and duplicate leaf ownership',()=>{
 const cyclic=fixture(),node=new DataView(cyclic.nodes),root=cyclic.tlasRoot;
 node.setUint32(root*32+12,root,true);
 assert.throws(()=>packWorldGiBvh(cyclic,{maxBytes:100000,maxBufferBytes:100000}),/topology/);
 const outside=fixture();outside.geometries[0]!.positions[4]=9;
 assert.throws(()=>packWorldGiBvh(outside,{maxBytes:100000,maxBufferBytes:100000}),/bounds/);
 const duplicate=fixture();duplicate.triangleOrder[1]=duplicate.triangleOrder[0]!;
 assert.throws(()=>packWorldGiBvh(duplicate,{maxBytes:100000,maxBufferBytes:100000}),/triangle order/);
});
test('packing refuses budgets, corrupt indices and singular instance snapshots',()=>{
 const s=fixture();assert.throws(()=>packWorldGiBvh(s,{maxBytes:1,maxBufferBytes:100000}),/budget/);
 assert.throws(()=>packWorldGiBvh(s,{maxBytes:100000,maxBufferBytes:16}),/budget/);
 s.geometries[0]!.indices[0]=999;assert.throws(()=>packWorldGiBvh(s,{maxBytes:100000,maxBufferBytes:100000}),/index/);
 const other=fixture();other.instances[0]!.inverseModel[0]=0;assert.throws(()=>packWorldGiBvh(other,{maxBytes:100000,maxBufferBytes:100000}),/inverse/);
});
