import test from 'node:test';
import assert from 'node:assert/strict';
import {parseStaticSceneGLB} from '../src/terra/gltf/gltf-static-scene.ts';
import {createWorldGiSceneSource} from '../src/terra/gi/world/geometry/world-gi-bvh-scene-adapter.ts';
import {prepareWorldGiReceiverSelection} from '../src/terra/gi/world/world-gi-receiver-selection.ts';
import {buildWorldGiBvh} from '../src/terra/gi/world/geometry/world-gi-bvh-builder.ts';
import {traceWorldGiBruteForce} from './support/terra/world-gi-bvh-oracle.ts';
import {publicSparseMultiTexturedFixture} from './terra-public-sparse-multi-textured-fixture.ts';
const id=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
test('selected receiver finds textured donor in a different glTF primitive and blocker flips visibility',()=>{
 for(const blocked of [false,true]){
  const scene=parseStaticSceneGLB(publicSparseMultiTexturedFixture(new Uint8Array([1,2,3,4]),{blocked}),undefined,{textureHandling:'external'});
  assert.equal(scene.primitives.length,2);assert.equal(scene.primitives[0]!.indices.length,129*3);assert.equal(scene.primitives[1]!.indices.length,6);
  const source=createWorldGiSceneSource(scene.primitives.map((primitive,instanceId)=>({primitive,instanceId,model:id(),materialId:instanceId,doubleSided:false,alphaMode:'OPAQUE' as const})));
  const selection=prepareWorldGiReceiverSelection(source,{sceneGeneration:1,maxSamples:1,maxBytes:10000,maxWork:10000,albedoByMaterial:new Map([[0,[.8,.7,.6]],[1,[.2,.9,.3]]]),isCurrent:()=>true});
  assert.equal(selection.totalTriangles,131);assert.equal(selection.receivers[0]!.geometryId,0);assert.equal(selection.receivers[0]!.originalTriangleId,65);
  const bvh=buildWorldGiBvh({geometries:source.geometries,instances:source.instances.map(i=>({...i,inverseModel:id()})),excludedBlendDraws:0,maskDraws:0},
   {maxBytes:1000000,maxTriangles:256,maxInstances:4,maxNodeBufferBytes:1000000,leafSize:4});
  const v=selection.records,origin=[v[0]!,v[1]!,v[2]!] as const,ray=[v[12]!,v[13]!,v[14]!] as const;
  const donor=traceWorldGiBruteForce(bvh,origin,ray,.001,20);assert.ok(donor);assert.equal(donor.geometryId,1);assert.equal(donor.primitiveId,1);assert.equal(donor.materialId,1);assert.equal(donor.triangleId,0);
  const p=origin.map((x,i)=>x+ray[i]!*donor.distance+donor.normal[i]!*.001) as [number,number,number];
  const shadow=traceWorldGiBruteForce(bvh,p,[0,.8,.6],.001,20);if(blocked){assert.ok(shadow);assert.equal(shadow.geometryId,1);assert.equal(shadow.triangleId,1);}else assert.equal(shadow,null);
 }
});
