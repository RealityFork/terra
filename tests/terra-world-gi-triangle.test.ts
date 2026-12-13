import test from 'node:test';
import assert from 'node:assert/strict';
import { intersectWorldGiTriangle, WORLD_GI_TRIANGLE_WGSL, type WorldGiTriangle } from '../src/terra/gi/world/world-gi-triangle.ts';

const triangle:WorldGiTriangle={p0:[0,0,0],p1:[1,0,0],p2:[0,1,0],materialId:12,primitiveId:7,doubleSided:false,mirrored:false};
test('world ray reports distance, barycentric, material and oriented normal',()=>{
 const hit=intersectWorldGiTriangle([.25,.25,1],[0,0,-2],triangle,.001,10);
 assert.deepEqual(hit,{distance:1,barycentric:[.5,.25,.25],normal:[0,0,1],materialId:12,primitiveId:7});
 assert.match(WORLD_GI_TRIANGLE_WGSL,/terraWorldTriangleHit/);
 assert.doesNotMatch(WORLD_GI_TRIANGLE_WGSL,/\bmeta\b/);
 assert.match(WORLD_GI_TRIANGLE_WGSL,/flagsAndIds/);
});
test('source sidedness and mirrored winding agree with raster facing',()=>{
 assert.equal(intersectWorldGiTriangle([.25,.25,-1],[0,0,1],triangle,.001,10),null);
 assert.deepEqual(intersectWorldGiTriangle([.25,.25,-1],[0,0,1],{...triangle,doubleSided:true},.001,10)?.normal,[-0,-0,-1]);
 assert.equal(intersectWorldGiTriangle([.25,.25,1],[0,0,-1],{...triangle,mirrored:true},.001,10),null);
 assert.deepEqual(intersectWorldGiTriangle([.25,.25,-1],[0,0,1],{...triangle,mirrored:true},.001,10)?.normal,[-0,-0,-1]);
});
test('misses, degenerates, bounds and invalid values fail closed',()=>{
 assert.equal(intersectWorldGiTriangle([2,2,1],[0,0,-1],triangle,.001,10),null);
 assert.equal(intersectWorldGiTriangle([.25,.25,1],[0,0,-1],triangle,.001,.5),null);
 assert.equal(intersectWorldGiTriangle([.25,.25,1],[0,0,-1],{...triangle,p2:[2,0,0]},.001,10),null);
 assert.throws(()=>intersectWorldGiTriangle([0,0,0],[0,0,0],triangle,.001,10),/zero/);
 assert.throws(()=>intersectWorldGiTriangle([0,0,0],[0,0,-1],{...triangle,materialId:-1},.001,10),/Invalid/);
 assert.throws(()=>intersectWorldGiTriangle([0,0,0],[0,0,-1],triangle,0,10001),/Invalid/);
});
