import test from 'node:test';
import assert from 'node:assert/strict';
import {parseStaticSceneGLB} from '../src/terra/gltf/gltf-static-scene.ts';
import {createWorldGiSceneSource} from '../src/terra/gi/world/geometry/world-gi-bvh-scene-adapter.ts';
import {prepareWorldGiReceiverSelection} from '../src/terra/gi/world/world-gi-receiver-selection.ts';
import {buildWorldGiBvh} from '../src/terra/gi/world/geometry/world-gi-bvh-builder.ts';
import {traceWorldGiBruteForce} from './support/terra/world-gi-bvh-oracle.ts';
import {publicSparseFixture,publicSparseMultiFixture} from './terra-public-sparse-fixture.ts';
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
test('multi-range blocker changes donor-to-light visibility while preserving primary hit',()=>{
 const positions:Float32Array[]=[];
 for(const blocked of [false,true]){
  const scene=parseStaticSceneGLB(publicSparseMultiFixture(blocked)),primitive=scene.primitives[0]!;
  positions.push(primitive.positions);
  const source=createWorldGiSceneSource([{primitive,instanceId:0,model:identity(),materialId:0,doubleSided:false,alphaMode:'OPAQUE'}]);
  const selected=prepareWorldGiReceiverSelection(source,{sceneGeneration:1,maxSamples:1,maxBytes:10000,maxWork:10000,albedoByMaterial:new Map([[0,[.8,.7,.6]]]),isCurrent:()=>true});
  assert.equal(selected.totalTriangles,131);assert.equal(selected.receivers[0]!.originalTriangleId,65);
  const bvh=buildWorldGiBvh({geometries:[source.geometries[0]!],instances:[{...source.instances[0]!,inverseModel:identity()}],excludedBlendDraws:0,maskDraws:0},
   {maxBytes:1000000,maxTriangles:256,maxInstances:4,maxNodeBufferBytes:1000000,leafSize:4});
  const v=selected.records,origin=[v[0]!,v[1]!,v[2]!] as const,ray=[v[12]!,v[13]!,v[14]!] as const;
  const hit=traceWorldGiBruteForce(bvh,origin,ray,.001,20);assert.ok(hit);assert.equal(hit.triangleId,129);
  const lightOrigin=origin.map((x,i)=>x+ray[i]!*hit.distance+hit.normal[i]!*.001) as [number,number,number];
  const shadow=traceWorldGiBruteForce(bvh,lightOrigin,[0,.8,.6],.001,20);
  if(blocked){assert.ok(shadow);assert.equal(shadow.triangleId,130);}else assert.equal(shadow,null);
 }
 const bounds=(a:Float32Array)=>[0,1,2].map(j=>[Math.min(...a.filter((_,i)=>i%3===j)),Math.max(...a.filter((_,i)=>i%3===j))]);
 assert.deepEqual(bounds(positions[0]!),bounds(positions[1]!),'reversed winding must preserve fit');
});

test('sparse selected original triangle hits the distinct tilted lit donor',()=>{
 const parsed=parseStaticSceneGLB(publicSparseFixture()),primitive=parsed.primitives[0]!;
 const source=createWorldGiSceneSource([{primitive,instanceId:0,model:identity(),materialId:0,doubleSided:false,alphaMode:'OPAQUE'}]);
 const selection=prepareWorldGiReceiverSelection(source,{sceneGeneration:1,maxSamples:1,maxBytes:10000,maxWork:10000,albedoByMaterial:new Map([[0,[.8,.7,.6]]]),isCurrent:()=>true});
 assert.equal(selection.totalTriangles,130);assert.equal(selection.unselectedCount,129);assert.equal(selection.receivers[0]!.originalTriangleId,65);
 const geometry=source.geometries[0]!,bvh=buildWorldGiBvh({geometries:[geometry],instances:[{...source.instances[0]!,inverseModel:identity()}],excludedBlendDraws:0,maskDraws:0},
  {maxBytes:1000000,maxTriangles:256,maxInstances:4,maxNodeBufferBytes:1000000,leafSize:4});
 const record=selection.records,origin=[record[0]!,record[1]!,record[2]!] as const,ray=[record[12]!,record[13]!,record[14]!] as const;
 const hit=traceWorldGiBruteForce(bvh,origin,ray,.001,20);assert.ok(hit);assert.equal(hit.triangleId,129);
 assert.ok(hit.normal[1]*.8+hit.normal[2]*.6>.5,'donor receives the same light as receiver');
 const shadowOrigin=origin.map((v,i)=>v+ray[i]!*hit.distance+hit.normal[i]!*.001) as [number,number,number];
 assert.equal(traceWorldGiBruteForce(bvh,shadowOrigin,[0,.8,.6],.001,20),null,'donor-to-light ray must be unoccluded');
});
