import test from 'node:test';
import assert from 'node:assert/strict';
import {parseStaticSceneGLB} from '../src/terra/gltf/gltf-static-scene.ts';
import {buildWorldGiBvh} from '../src/terra/gi/world/geometry/world-gi-bvh-builder.ts';
import {traceWorldGiBruteForce} from './support/terra/world-gi-bvh-oracle.ts';
import {prepareWorldGiBounceSamples} from '../src/terra/renderer/static/static-renderer-world-gi-samples.ts';
import {multiTexturedFixture} from './terra-public-world-gi-multi-textured-fixture.ts';
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
test('actual original triangle 1 is the hit, independent of shadow blocker winding',()=>{
 for(const blocked of [false,true]){
  const scene=parseStaticSceneGLB(multiTexturedFixture(new Uint8Array([1,2,3,4]),{blocker:blocked?'on':'off'}),undefined,{textureHandling:'external',textureTransformHandling:'external'});
  assert.equal(scene.primitives.length,3);assert.equal(scene.primitives[1]!.indices.length,6);
  const geo=scene.primitives.map((p,i)=>({geometryId:i,primitiveId:p.primitiveIndex,materialId:p.materialIndex!,doubleSided:false,positions:p.positions,indices:p.indices}));
  const bvh=buildWorldGiBvh({geometries:geo,instances:geo.map((g,i)=>({instanceId:i,geometryId:g.geometryId,model:identity(),inverseModel:identity()})),excludedBlendDraws:0,maskDraws:0},
   {maxBytes:100000,maxTriangles:10,maxInstances:10,maxNodeBufferBytes:100000,leafSize:1});
  const samples=Array.from({length:4},()=>({position:[0,0,.05] as const,normal:[0,0,1] as const})),records=prepareWorldGiBounceSamples(samples,[1,1,1]);
  const ray=[records[12]!,records[13]!,records[14]!] as const,origin=[0,0,.001] as const;
  const hit=traceWorldGiBruteForce(bvh,origin,ray,.001,10);assert.ok(hit);assert.equal(hit.geometryId,1);assert.equal(hit.triangleId,1);
  const shadowOrigin=[origin[0]+ray[0]*hit.distance+hit.normal[0]*.001,origin[1]+ray[1]*hit.distance+hit.normal[1]*.001,origin[2]+ray[2]*hit.distance+hit.normal[2]*.001] as const;
  const shadow=traceWorldGiBruteForce(bvh,shadowOrigin,[0,-Math.SQRT1_2,-Math.SQRT1_2],.001,10);
  if(blocked){assert.ok(shadow);assert.equal(shadow.geometryId,2);}else assert.equal(shadow,null);
 }
});
