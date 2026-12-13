import assert from 'node:assert/strict';
import test from 'node:test';
import { prepareTerraStaticLodGiMapping, prepareTerraStaticCompactLodGiMapping } from '../src/terra/renderer/static/static-renderer-lod-gi-mapping.ts';

test('compact mapping preserves sparse reordered instance sample bases per group and level',()=>{
 const primitive={},material={},world=(x:number)=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,x,0,0,1]);
 const vertices=new Float32Array(48);vertices[16]=1;vertices[33]=1;
 const draws=Array.from({length:3},(_,i)=>({identity:{},instanceIdentity:{},primitiveIdentity:primitive,materialIdentity:material,worldMatrix:world(i),indexCount:3}));
 const sourceRasters=draws.map((d,i)=>({source:d.identity,raster:{vertices:vertices.slice(),indices:new Uint32Array([0,1,2]),
   patchIndices:new Uint32Array([i,i,i]),firstPatchIndex:i,patchCount:1}}));
 const samples=draws.map((_,i)=>({position:[i,0,.05] as const,normal:[0,0,1] as const}));
 const reduced=draws.map(d=>({drawIdentity:d.identity,instanceIdentity:d.instanceIdentity,primitiveIdentity:primitive,materialIdentity:material,
   levelIndex:1 as const,vertices:vertices.slice(),indices:new Uint32Array([0,1,2]),worldMatrix:d.worldMatrix}));
 const legacy=prepareTerraStaticLodGiMapping(draws,sourceRasters,samples,reduced,10000);
 const groups=[{drawIdentities:[draws[2]!.identity,draws[0]!.identity,draws[1]!.identity],levelCount:2}];
 const result=prepareTerraStaticCompactLodGiMapping(draws,legacy,groups,{maxCpuBytes:10000,maxGpuBytes:10000});
 assert.equal(result.levels.length,2);assert.equal(result.totalSampleCount,6);
 assert.deepEqual([...result.levels[0]!.bases],[2,0,1]);assert.deepEqual([...result.levels[1]!.bases],[5,3,4]);
 assert.deepEqual([...result.levels[0]!.localFaceIds],[0,0,0]);
 // A sparse, reordered compacted bucket maps slots to original group instances 2 then 0.
 const compactMap=[2,0];assert.deepEqual(compactMap.map(i=>result.levels[0]!.bases[i]),[1,2]);
 assert.deepEqual(compactMap.map(i=>result.levels[1]!.bases[i]),[4,5]);
 assert.throws(()=>prepareTerraStaticCompactLodGiMapping(draws,legacy,groups,{maxCpuBytes:result.logicalBytes-1,maxGpuBytes:10000}),/budget/);
 assert.throws(()=>prepareTerraStaticCompactLodGiMapping(draws,legacy,groups,{maxCpuBytes:10000,maxGpuBytes:result.gpuBytes-1}),/budget/);
 const changed=sourceRasters[1]!.raster.vertices;changed[0]=7;
 assert.throws(()=>prepareTerraStaticCompactLodGiMapping(draws,legacy,groups,{maxCpuBytes:10000,maxGpuBytes:10000}),/geometry differs/);
 changed[0]=0;sourceRasters[1]!.raster.patchIndices[1]=2;
 assert.throws(()=>prepareTerraStaticCompactLodGiMapping(draws,legacy,groups,{maxCpuBytes:10000,maxGpuBytes:10000}),/not contiguous/);
 sourceRasters[1]!.raster.patchIndices[1]=1;sourceRasters[1]!.raster.firstPatchIndex=0;sourceRasters[1]!.raster.patchIndices.fill(0);
 assert.throws(()=>prepareTerraStaticCompactLodGiMapping(draws,legacy,groups,{maxCpuBytes:10000,maxGpuBytes:10000}),/overlap/);
});

test('maps exact per-instance reduced GI samples and rejects changed identities', () => {
  const identity={}, instance={}, primitive={}, material={}, world=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
  const source={identity,instanceIdentity:instance,primitiveIdentity:primitive,materialIdentity:material,worldMatrix:world,indexCount:3};
  const raster={source:identity,raster:{indices:new Uint32Array([0,1,2])}};
  const samples=[{position:[0,0,.05] as const,normal:[0,0,1] as const}];
  const vertices=new Float32Array(48); vertices[16]=1; vertices[33]=1;
  const reduced={drawIdentity:identity,instanceIdentity:instance,primitiveIdentity:primitive,materialIdentity:material,
    levelIndex:1 as const,vertices,indices:new Uint32Array([0,1,2]),worldMatrix:world};
  const result=prepareTerraStaticLodGiMapping([source],[raster],samples,[reduced as any],2*1024*1024);
  assert.equal(result.geometry.totalSampleCount,2);
  assert.deepEqual(Array.from(result.geometry.draws[0]!.patchIndices),[1,1,1]);
  assert.equal(result.sourceDraws.get(identity),raster);
  const sourceOnly=prepareTerraStaticLodGiMapping([source],[{source:identity,raster:{indices:new Uint32Array([0,1,2]),vertices:vertices.slice(),patchIndices:new Uint32Array([0,0,0]),firstPatchIndex:0,patchCount:1}}],samples,[],4096);
  const compact=prepareTerraStaticCompactLodGiMapping([source],sourceOnly,[{drawIdentities:[identity],levelCount:1}],{maxCpuBytes:4096,maxGpuBytes:4096});
  assert.deepEqual([...compact.levels[0]!.bases],[0]);assert.equal(compact.levels.length,1);
  assert.throws(()=>prepareTerraStaticCompactLodGiMapping([source],sourceOnly,[{drawIdentities:[identity],levelCount:2}],{maxCpuBytes:4096,maxGpuBytes:4096}),/level mapping/);
  assert.throws(()=>prepareTerraStaticLodGiMapping([source],[raster],samples,[{...reduced,materialIdentity:{}} as any],4096),/identity/);
  const moved=world.slice(); moved[12]=1;
  assert.throws(()=>prepareTerraStaticLodGiMapping([source],[raster],samples,[{...reduced,worldMatrix:moved} as any],4096),/transform/);
  assert.throws(()=>prepareTerraStaticLodGiMapping([source],[raster],samples,[reduced as any],0),/budget/);
});
