import test from 'node:test';
import assert from 'node:assert/strict';
import {createWorldGiResourceLedger} from '../src/terra/gi/world/world-gi-resource-ledger.ts';
const charge=(cpuBytes:number,gpuBufferBytes:number,gpuTextureBytes:number,decodedImageBytes:number,transientBytes:number)=>({cpuBytes,gpuBufferBytes,gpuTextureBytes,decodedImageBytes,transientBytes});
test('active, candidate and retired allocations remain charged until explicit retirement',()=>{
 const ledger=createWorldGiResourceLedger(1000),first={},second={},temporary={};
 const a=ledger.reserve(first,charge(100,200,100,50,0),'decoded scene and GPU mip estimate','active');
 const b=ledger.reserve(second,charge(80,50,40,25,5),'replacement scene candidate');
 const c=ledger.reserve(temporary,charge(0,0,0,10,10),'decode/upload staging');
 assert.equal(ledger.snapshot().totalBytes,670);
 a.setPhase('retired');b.setPhase('active');assert.deepEqual(ledger.snapshot().phases,{candidate:1,active:1,retired:1});
 assert.throws(()=>ledger.reserve({},charge(331,0,0,0,0),'BVH candidate'),/budget/);
 assert.equal(ledger.snapshot().totalBytes,670);
 c.release();c.release();assert.equal(ledger.snapshot().totalBytes,650);
 a.release();assert.equal(ledger.snapshot().totalBytes,200);
 const d=ledger.reserve({},charge(700,0,0,0,0),'BVH candidate');assert.equal(ledger.snapshot().totalBytes,900);
 d.release();b.release();assert.equal(ledger.snapshot().totalBytes,0);
});
test('admission rejects duplicate, overflow, missing provenance and invalid transitions atomically',()=>{
 const ledger=createWorldGiResourceLedger(100),owner={},original=charge(10,20,5,0,0);
 const token=ledger.reserve(owner,original,'measured buffer sizes, bounded texture estimate');original.cpuBytes=100;
 assert.equal(token.charge.cpuBytes,10);
 assert.throws(()=>ledger.reserve(owner,charge(1,0,0,0,0),'duplicate'),/duplicate/);
 assert.throws(()=>ledger.reserve({},charge(NaN,0,0,0,0),'invalid'),/charge/);
 assert.throws(()=>ledger.reserve({},charge(Number.MAX_SAFE_INTEGER,1,0,0,0),'overflow'),/budget/);
 assert.throws(()=>ledger.reserve({},charge(1,0,0,0,0),' '),/owner/);
 assert.throws(()=>token.setPhase('bogus' as any),/transition/);
 token.setPhase('active');assert.throws(()=>token.setPhase('candidate'),/transition/);
 assert.deepEqual(ledger.snapshot().categories,charge(10,20,5,0,0));
 token.release();assert.throws(()=>token.setPhase('retired'),/transition/);assert.equal(ledger.snapshot().totalBytes,0);
 for(const n of [8,9,10]){const large=createWorldGiResourceLedger(n*1024**3),big=large.reserve({},charge(n*1024**3,0,0,0,0),'aggregate only');assert.equal(large.snapshot().totalBytes,n*1024**3);assert.throws(()=>large.reserve({},charge(1,0,0,0,0),'overflow'),/budget/);big.release();}
 assert.throws(()=>createWorldGiResourceLedger(10*1024**3+1),/budget/);
 const bounded=createWorldGiResourceLedger(100,1),empty=bounded.reserve({},charge(0,0,0,0,0),'metadata');
 assert.throws(()=>bounded.reserve({},charge(0,0,0,0,0),'another'),/owner/);empty.release();
 assert.equal(bounded.snapshot().ownerCount,0);
});
