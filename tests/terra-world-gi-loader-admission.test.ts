import test from 'node:test';
import assert from 'node:assert/strict';
import {createWorldGiResourceLedger} from '../src/terra/gi/world/world-gi-resource-ledger.ts';
import {reserveWorldGiLoaderAdmission,reserveWorldGiLoaderConversion} from '../src/terra/gi/world/geometry/world-gi-loader-admission.ts';
const bounds={boundsCertified:true as const,sourceBytes:100,jsonBytes:10,retainedDocumentUpperBytes:40,sceneCpuUpperBytes:200,
 decodedPixelsUpper:10,decodeWorkspaceUpperBytes:20,sceneGpuBufferUpperBytes:300,sceneGpuTextureUpperBytes:400,transientUpperBytes:30};
test('conversion workspace yields to source and candidate without losing source lease',()=>{
 const ledger=createWorldGiResourceLedger(2000),conversion=reserveWorldGiLoaderConversion(ledger,1000);
 assert.equal(ledger.snapshot().totalBytes,1000);
 const scene=conversion.finish(bounds);assert.equal(ledger.snapshot().totalBytes,1130);
 scene.releaseSource();scene.releaseTemporary();scene.rollbackAfterRetirement();
 assert.equal(ledger.snapshot().totalBytes,0);
 const low=createWorldGiResourceLedger(1050),failed=reserveWorldGiLoaderConversion(low,1000);
 assert.throws(()=>failed.finish(bounds),/budget/);assert.equal(low.snapshot().totalBytes,0);
});
test('candidate overlap, phase transitions and distinct input/decode lifetimes',()=>{
 const ledger=createWorldGiResourceLedger(10000);
 const old=reserveWorldGiLoaderAdmission(ledger,bounds);old.releaseTemporary();old.releaseSource();old.activate();
 const next=reserveWorldGiLoaderAdmission(ledger,bounds);assert.equal(ledger.snapshot().ownerCount,4);
 old.retire();next.releaseTemporary();next.releaseSource();next.activate();
 assert.equal(ledger.snapshot().phases.retired,1);assert.equal(ledger.snapshot().phases.active,1);
 old.releaseSceneAfterRetirement();next.retire();next.releaseSceneAfterRetirement();assert.equal(ledger.snapshot().totalBytes,0);
});
test('failed admission rolls back all leases before allocation and bounds fail closed',()=>{
 const ledger=createWorldGiResourceLedger(500);
 assert.throws(()=>reserveWorldGiLoaderAdmission(ledger,bounds),/budget/);assert.equal(ledger.snapshot().ownerCount,0);
 for(const invalid of [{...bounds,boundsCertified:false},{...bounds,retainedDocumentUpperBytes:19},
  {...bounds,decodedPixelsUpper:Number.MAX_SAFE_INTEGER},{...bounds,sceneCpuUpperBytes:undefined}]){
  assert.throws(()=>reserveWorldGiLoaderAdmission(createWorldGiResourceLedger(10000),invalid as any),/invalid|overflow/);
 }
 const good=reserveWorldGiLoaderAdmission(createWorldGiResourceLedger(10000),bounds);
 assert.throws(()=>good.releaseSceneAfterRetirement(),/retired/);good.rollbackAfterRetirement();
});
