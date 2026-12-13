import test from 'node:test';
import assert from 'node:assert/strict';
import {summarizeWorldGiReasons} from '../src/terra/gi/world/world-gi-reason-summary.ts';
import {WORLD_GI_BVH_REASON_DIAGNOSTIC_WGSL} from '../src/terra/gi/world/geometry/world-gi-bvh-reason-diagnostics.ts';

test('reason sample separates primary, shadow and non-traversal invalids without counting valid samples',()=>{
 const count=4,buffer=new ArrayBuffer(count*224),u=new Uint32Array(buffer),f=new Float32Array(buffer);
 const statuses=new Float32Array([0,0,0,2, 0,0,0,2, 0,0,0,2, 0,0,0,1]);
 u[2]=2;u[9]=6;u[10]=17;u[11]=42;u.set([8,9,10,42],4);f.set([1,2,3,.001],20);
 const b=count*28+28;u[b+2]=2;u[b+9]=3;u[b+10]=21;u[b+11]=7;
 const report=summarizeWorldGiReasons(9,statuses,buffer,count);
 assert.deepEqual([report.primary,report.shadow,report.other],[1,1,1]);
 assert.deepEqual({...report.counts},{'primary:6':1,'shadow:3':1,'other:0':1});
 assert.deepEqual(report.examples[0]!.ids,[8,9,10,42]);assert.equal(report.examples[1]!.range,21);
 assert.throws(()=>summarizeWorldGiReasons(9,statuses,new ArrayBuffer(1),count),/invalid/);
});
test('instrumented traversal retains conservative unavailable branches',()=>{
 assert.ok(WORLD_GI_BVH_REASON_DIAGNOSTIC_WGSL.includes('return 3u+axis'));
 assert.ok(WORLD_GI_BVH_REASON_DIAGNOSTIC_WGSL.includes('answer._p0=6u'));
 assert.ok(WORLD_GI_BVH_REASON_DIAGNOSTIC_WGSL.includes('terraMultiUnavailable(index)'));
});
