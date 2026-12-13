import test from 'node:test';
import assert from 'node:assert/strict';
import {parseStaticSceneGLB} from '../src/terra/gltf/gltf-static-scene.ts';
import {buildWorldGiBvh} from '../src/terra/gi/world/geometry/world-gi-bvh-builder.ts';
import {snapshotWorldGiUv0} from '../src/terra/gi/world/world-gi-uv-snapshot.ts';
import {uv0UnderUv1LodGpuFixture} from './terra-public-uv0-under-uv1-lod-fixture.ts';
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
function setup(){
 const scene=parseStaticSceneGLB(uv0UnderUv1LodGpuFixture(),undefined,{textureHandling:'external',textureTransformHandling:'external',punctualLightsHandling:'external'});
 const primitive=scene.primitives[0]!,snapshot=buildWorldGiBvh({geometries:[{geometryId:7,primitiveId:primitive.primitiveIndex,materialId:0,doubleSided:false,positions:primitive.positions,indices:primitive.indices}],
 instances:[{instanceId:2,geometryId:7,model:identity(),inverseModel:identity()}],excludedBlendDraws:0,maskDraws:0},
 {maxBytes:4*1024*1024,maxTriangles:32768,maxInstances:10,maxNodeBufferBytes:1024*1024});
 return {primitive,snapshot};
}
test('copies real glTF decoded UV and keeps original geometry/index identity',()=>{
 const {primitive,snapshot}=setup();const plan=snapshotWorldGiUv0(snapshot,[{geometryId:7,primitive}],{sceneGeneration:4,maxBytes:1024*1024});
 assert.equal(plan.state,'ready');if(plan.state!=='ready')return;
 assert.equal(plan.sceneGeneration,4);assert.equal(plan.geometry[0],7);assert.equal(plan.geometry[3],primitive.indices.length/3);
 assert.ok(Math.abs(plan.uv[0]!-primitive.attributes.TEXCOORD_0!.values[0]!)<1e-6);
 const saved=plan.uv[0];primitive.attributes.TEXCOORD_0!.values[0]=.99;assert.equal(plan.uv[0],saved);
});
test('missing UV, mismatched triangles and budget are unavailable',()=>{
 const {primitive,snapshot}=setup();const opts={sceneGeneration:1,maxBytes:1024*1024};
 assert.equal(snapshotWorldGiUv0(snapshot,[{geometryId:7,primitive:{...primitive,attributes:{}}}],opts).state,'unavailable');
 assert.equal(snapshotWorldGiUv0(snapshot,[{geometryId:7,primitive}],{...opts,maxBytes:1}).state,'unavailable');
 const indices=primitive.indices.slice();indices[0]=(indices[0]!+1)%(primitive.positions.length/3);
 assert.equal(snapshotWorldGiUv0(snapshot,[{geometryId:7,primitive:{...primitive,indices}}],opts).state,'unavailable');
});
