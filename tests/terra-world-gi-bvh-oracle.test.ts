import test from 'node:test';
import assert from 'node:assert/strict';
import {buildWorldGiBvh,type WorldGiBvhInput} from '../src/terra/gi/world/geometry/world-gi-bvh-builder.ts';
import {traceWorldGiBruteForce} from './support/terra/world-gi-bvh-oracle.ts';

const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
function fixture(){
 const model=identity(),inverse=identity();model[0]=-2;model[12]=5;inverse[0]=-.5;inverse[12]=2.5;
 const farther=identity(),fartherInverse=identity();farther[14]=-1;fartherInverse[14]=1;
 const input:WorldGiBvhInput={geometries:[{geometryId:7,primitiveId:9,materialId:3,doubleSided:false,
  positions:new Float32Array([0,0,0,1,0,0,0,1,0,1,1,0]),indices:new Uint32Array([0,1,2,1,3,2])}],
  instances:[{instanceId:4,geometryId:7,model:identity(),inverseModel:identity()},{instanceId:5,geometryId:7,model,inverseModel:inverse},{instanceId:6,geometryId:7,model:farther,inverseModel:fartherInverse}],
  excludedBlendDraws:1,maskDraws:0};
 return buildWorldGiBvh(input,{maxBytes:100000,maxTriangles:100,maxInstances:10,maxNodeBufferBytes:100000,leafSize:1});
}
test('brute world oracle resolves original triangle and identity for normal and mirrored instances',()=>{
 const snapshot=fixture();
 const first=traceWorldGiBruteForce(snapshot,[.2,.2,1],[0,0,-1],.001,10);
 assert.equal(first?.instanceId,4);assert.equal(first?.geometryId,7);assert.equal(first?.primitiveId,9);assert.equal(first?.triangleId,0);
 assert.equal(first?.materialId,3);assert.ok(Math.abs(first!.distance-1)<1e-12);
 const second=traceWorldGiBruteForce(snapshot,[4.6,.2,1],[0,0,-1],.001,10);
 assert.equal(second?.instanceId,5);assert.equal(second?.triangleId,0);assert.ok(second?.normal.every((value,index)=>Math.abs(value-[0,0,1][index]!)<1e-12));
 const next=traceWorldGiBruteForce(snapshot,[.2,.2,1],[0,0,-1],1.5,10);assert.equal(next?.instanceId,6);assert.equal(next?.distance,2);
 assert.equal(traceWorldGiBruteForce(snapshot,[8,8,1],[0,0,-1],.001,10),null);
});
