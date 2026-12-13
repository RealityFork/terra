import test from 'node:test';
import assert from 'node:assert/strict';
import { prepareTerraPatchGiLodReducedGeometry, type TerraPatchGiLodReducedItem } from '../src/terra/gi/patch/patch-gi-lod-geometry.ts';

const matrix=(x=0,mirror=false)=>new Float32Array([mirror?-1:1,0,0,0,0,1,0,0,0,0,1,0,x,0,0,1]);
function item(draw:number,x=0,mirror=false):TerraPatchGiLodReducedItem {
 const vertices=new Float32Array(3*16);
 vertices.set([0,0,0,0,0,1],0);vertices.set([1,0,0,0,0,1],16);vertices.set([0,1,0,0,0,1],32);
 return {sourceDrawIndex:draw,levelIndex:1,worldMatrix:matrix(x,mirror),vertices,indices:new Uint32Array([0,1,2])};
}
test('reduced instance samples get distinct absolute flat IDs, correct world orientation and detached streams',()=>{
 const a=item(0,0),b=item(1,4,true),result=prepareTerraPatchGiLodReducedGeometry(3,[a,b]);
 assert.equal(result.totalSampleCount,5);assert.equal(result.gpuBytes,432);
 assert.equal(result.logicalBytes,432+2*256+2*128);
 assert.deepEqual(result.draws.map(d=>d.firstSampleIndex),[3,4]);
 assert.deepEqual([...result.draws[0]!.patchIndices],[3,3,3]);assert.deepEqual([...result.draws[1]!.patchIndices],[4,4,4]);
 assert.deepEqual([...result.draws[0]!.indices],[0,1,2]);
 assert.deepEqual(result.surfaceSamples.map(s=>s.normal.map(v=>v+0)),[[0,0,1],[0,0,1]]);
 assert.ok(Math.abs(result.surfaceSamples[0]!.position[0]-1/3)<1e-6);
 assert.ok(Math.abs(result.surfaceSamples[1]!.position[0]-(4-1/3))<1e-6);
 assert.ok(result.surfaceSamples.every(s=>Math.abs(s.position[2]-.05)<1e-6));
 a.vertices[0]=999;a.indices[1]=0;a.worldMatrix[12]=99;
 assert.equal(result.draws[0]!.vertices[0],0);assert.equal(result.draws[0]!.indices[1],1);
 assert.ok(Math.abs(result.surfaceSamples[0]!.position[0]-1/3)<1e-6);
});
test('preflight rejects sample/draw caps, duplicates and budget before output',()=>{
 const a=item(0),b=item(1);
 assert.throws(()=>prepareTerraPatchGiLodReducedGeometry(127,[a,b]),/cap/);
 assert.throws(()=>prepareTerraPatchGiLodReducedGeometry(3,[a,a]),/duplicate/);
 const used=prepareTerraPatchGiLodReducedGeometry(3,[a]).logicalBytes;
 assert.throws(()=>prepareTerraPatchGiLodReducedGeometry(3,[a],{maxBytes:used-1}),/budget/);
 assert.equal(prepareTerraPatchGiLodReducedGeometry(3,[a],{maxBytes:used}).logicalBytes,used);
 assert.equal(prepareTerraPatchGiLodReducedGeometry(128,[]).totalSampleCount,128);
});
test('invalid geometry, world transform, finite range and shared input fail closed',()=>{
 const a=item(0),badIndex={...a,indices:new Uint32Array([0,1,3])};
 assert.throws(()=>prepareTerraPatchGiLodReducedGeometry(1,[badIndex]),/index/);
 assert.throws(()=>prepareTerraPatchGiLodReducedGeometry(1,[{...a,indices:new Uint32Array([0,0,1])}]),/degenerate/);
 const badVertex=a.vertices.slice();badVertex[0]=NaN;
 assert.throws(()=>prepareTerraPatchGiLodReducedGeometry(1,[{...a,vertices:badVertex}]),/non-finite/);
 const singular=matrix();singular[0]=0;
 assert.throws(()=>prepareTerraPatchGiLodReducedGeometry(1,[{...a,worldMatrix:singular}]),/invertible/);
 assert.throws(()=>prepareTerraPatchGiLodReducedGeometry(1,[{...a,worldMatrix:matrix(10001)}]),/range/);
 if(typeof SharedArrayBuffer!=='undefined'){
  const shared=new Float32Array(new SharedArrayBuffer(a.vertices.byteLength));shared.set(a.vertices);
  assert.throws(()=>prepareTerraPatchGiLodReducedGeometry(1,[{...a,vertices:shared}]),/geometry/);
 }
});
