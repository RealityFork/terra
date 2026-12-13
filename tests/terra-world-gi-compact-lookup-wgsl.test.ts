import test from 'node:test';
import assert from 'node:assert/strict';
import {lookupWorldGiCompactSample,WORLD_GI_COMPACT_LOOKUP_WGSL} from '../src/terra/gi/world/world-gi-compact-lookup-wgsl.ts';
const none=0xffffffff;
test('sorted per-draw table maps original triangle IDs to records, others to sentinel',()=>{
 const table=new Uint32Array([1,2,7,4,10,6,0,3,9,1]);
 assert.equal(lookupWorldGiCompactSample(table,0,3,7,12,8),4);
 assert.equal(lookupWorldGiCompactSample(table,0,3,6,12,8),none);
 assert.equal(lookupWorldGiCompactSample(table,3,2,0,10,8),3);
 assert.equal(lookupWorldGiCompactSample(table,3,2,9,10,8),1);
 assert.equal(lookupWorldGiCompactSample(table,3,2,10,10,8),none);
 assert.equal(lookupWorldGiCompactSample(table,0,0,0,10,8),none);
});
test('full bounded table, bad ranges and non-unique/out-of-range entries fail closed',()=>{
 const full=new Uint32Array(256);for(let i=0;i<128;i++){full[i*2]=i*2;full[i*2+1]=i;}
 assert.equal(lookupWorldGiCompactSample(full,0,128,254,256,128),127);
 assert.equal(lookupWorldGiCompactSample(full,0,128,253,256,128),none);
 assert.throws(()=>lookupWorldGiCompactSample(full,1,128,1,256,128),/bounds/);
 assert.throws(()=>lookupWorldGiCompactSample(full,0,128,1,256,127),/entry/);
 assert.throws(()=>lookupWorldGiCompactSample(new Uint32Array([3,0,3,1]),0,2,3,4,2),/entry/);
 assert.throws(()=>lookupWorldGiCompactSample(new Uint32Array([4,0,3,1]),0,2,3,5,2),/entry/);
});
test('WGSL uses separate bound storage and checks range before indexing',()=>{
 assert.match(WORLD_GI_COMPACT_LOOKUP_WGSL,/@group\(3\) @binding\(2\)/);
 assert.ok(WORLD_GI_COMPACT_LOOKUP_WGSL.indexOf('count>size-first')<WORLD_GI_COMPACT_LOOKUP_WGSL.indexOf('terraCompactLookup[first+mid]'));
 assert.match(WORLD_GI_COMPACT_LOOKUP_WGSL,/0xffffffffu/);
});
