import test from 'node:test';
import assert from 'node:assert/strict';
import {screenScopedSetup} from '../src/terra/renderer/static/static-renderer-screen-scopes.ts';
test('screen setup pops both scopes before yielding and propagates GPU errors',async()=>{
 let depth=0,release!:()=>void;const gate=new Promise<void>(r=>{release=r;});
 const device:any={pushErrorScope(){depth++;},popErrorScope(){depth--;return gate.then(()=>null);}};
 const pending=screenScopedSetup(device,()=>42,p=>p);assert.equal(depth,0);
 device.pushErrorScope();assert.equal(depth,1);device.popErrorScope();release();assert.equal(await pending,42);assert.equal(depth,0);
 const bad:any={pushErrorScope(){depth++;},popErrorScope(){depth--;return Promise.resolve({message:'gpu error'});}};
 await assert.rejects(screenScopedSetup(bad,()=>42,p=>p));assert.equal(depth,0);
});
