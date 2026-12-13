import test from 'node:test';
import assert from 'node:assert/strict';
import {raceAbortThenLoss} from '../src/terra/renderer/static/static-renderer-abort-race.ts';
test('abort settles loss waiter even when underlying operation never completes',async()=>{
 const controller=new AbortController();let waiters=0;
 const raceLoss=<T>(p:Promise<T>)=>{waiters++;return p.finally(()=>{waiters--;});};
 let lateReject!:(e:Error)=>void;
 const operation=new Promise<void>((_,reject)=>{lateReject=reject;});
 const pending=raceAbortThenLoss(operation,controller.signal,raceLoss);assert.equal(waiters,1);
 controller.abort();await assert.rejects(pending,{name:'AbortError'});assert.equal(waiters,0);
 lateReject(Error('late failure'));await new Promise(resolve=>setTimeout(resolve,0));assert.equal(waiters,0);
});
