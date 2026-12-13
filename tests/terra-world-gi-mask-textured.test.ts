import test from 'node:test';
import assert from 'node:assert/strict';
import {packWorldGiMaskVertices} from '../src/terra/gi/world/world-gi-mask-vertices.ts';
import {packWorldGiMaskTextureParams} from '../src/terra/gi/world/world-gi-mask-textured-material.ts';
import {WORLD_GI_MASK_TEXTURED_MULTI_TRAVERSAL_WGSL} from '../src/terra/gi/world/world-gi-mask-textured-traversal.ts';

function input(){
 const sourcePositions=new Float32Array([1,2,3,4,5,6,7,8,9]);
 return {packedPositions:new Float32Array([7,8,9,0,1,2,3,0,0,0,0,0]),sourcePositions,
  vertexSourceIndices:new Uint32Array([2,0,0]),usedVertexCount:2,packedIndices:new Uint32Array([0,1,0]),sourceIndices:new Uint32Array([2,0,2]),firstTriangle:0,uv0:new Float64Array([.25,.5,.5,.5,.75,.125]),
  color0:{values:new Float64Array([1,1,1,.25,1,1,1,.5,1,1,1,.75]),components:4 as const},
  requireUv0:true,maxBytes:96,isCurrent:()=>true};
}
test('range vertex remap preserves original UV0 and vertex alpha with capacity padding',async()=>{
 const i=input(),out=await packWorldGiMaskVertices(i);
 assert.deepEqual(Array.from(out),[7,8,9,0,.75,.125,.75,0,1,2,3,0,.25,.5,.25,0,0,0,0,0,0,0,1,0]);
 assert.ok(i.sourcePositions.byteLength>0&&i.vertexSourceIndices.byteLength>0);
 await assert.rejects(packWorldGiMaskVertices({...i,maxBytes:95}),/budget/);
 await assert.rejects(packWorldGiMaskVertices({...i,uv0:undefined}),/invalid/);
 const bad=input();bad.vertexSourceIndices[0]=1;await assert.rejects(packWorldGiMaskVertices(bad),/provenance/);
 const badIndex=input();badIndex.sourceIndices[1]=2;await assert.rejects(packWorldGiMaskVertices(badIndex),/index provenance/);
});
test('material parameters and approximate shader keep identity and midpoint uncertainty',()=>{
 const bytes=packWorldGiMaskTextureParams({geometryId:5,materialId:3,mode:'MASK',factorAlpha:.8,cutoff:.5,uncertaintyBand:.01});
 assert.deepEqual(Array.from(new Uint32Array(bytes,0,4)),[5,3,1,1]);
 assert.throws(()=>packWorldGiMaskTextureParams({geometryId:5,materialId:3,mode:'MASK',factorAlpha:1,cutoff:.5,uncertaintyBand:0}),/invalid/);
 assert.match(WORLD_GI_MASK_TEXTURED_MULTI_TRAVERSAL_WGSL,/textureSampleLevel\(worldMaskTexture,worldMaskSampler,uv,0\.0\)/);
});
test('cancellation during chunked packing leaves active source attached',async()=>{
 const n=4097,positions=new Float32Array(n*3),packed=new Float32Array(n*4),remap=new Uint32Array(n),uv=new Float64Array(n*2);
 for(let i=0;i<n;i++){remap[i]=i;}
 const abort=new AbortController();
 await assert.rejects(packWorldGiMaskVertices({packedPositions:packed,sourcePositions:positions,vertexSourceIndices:remap,usedVertexCount:n,
  packedIndices:new Uint32Array([0,1,2]),sourceIndices:new Uint32Array([0,1,2]),firstTriangle:0,uv0:uv,requireUv0:true,maxBytes:n*32,isCurrent:()=>true,signal:abort.signal,yieldTurn:()=>{abort.abort();return new Promise<void>(()=>{});}}),{name:'AbortError'});
 assert.ok(positions.byteLength>0&&remap.byteLength>0);
});
