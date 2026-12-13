import test from 'node:test';
import assert from 'node:assert/strict';
import {createScreenDiffuseAttachmentOwner} from '../src/terra/gi/screen/screen-diffuse-attachments.ts';
(globalThis as any).GPUTextureUsage={RENDER_ATTACHMENT:16,TEXTURE_BINDING:4,STORAGE_BINDING:8};
const deferred=()=>{let resolve!:(v:any)=>void,reject!:(e:any)=>void;const promise=new Promise<any>((a,b)=>{resolve=a;reject=b;});return {promise,resolve,reject};};
const tick=()=>new Promise(resolve=>setTimeout(resolve,0));
function fixture(){
 const loss=deferred(),fences:ReturnType<typeof deferred>[]=[],created:Array<{destroyed:boolean;format:string;usage:number}>=[],scopes:Array<ReturnType<typeof deferred>>=[];
 let lossSubscriptions=0;const originalThen=loss.promise.then.bind(loss.promise);loss.promise.then=(...args:any[])=>{lossSubscriptions++;return originalThen(...args);};
 let deferScope=false;
 const device={limits:{maxTextureDimension2D:4096},lost:loss.promise,queue:{onSubmittedWorkDone(){const f=deferred();fences.push(f);return f.promise;}},
  pushErrorScope(){},popErrorScope(){if(!deferScope)return Promise.resolve(null);const p=deferred();scopes.push(p);return p.promise;},
  createTexture(desc:any){const t={destroyed:false,format:desc.format,usage:desc.usage,createView(){return {};},destroy(){this.destroyed=true;}};created.push(t);return t;}};
 return {device:device as unknown as GPUDevice,created,loss,fences,scopes,get lossSubscriptions(){return lossSubscriptions;},deferScopes(v:boolean){deferScope=v;}};
}
test('allocates actual MRT/depth formats and retires old revision only after fence',async()=>{
 const f=fixture(),owner=createScreenDiffuseAttachmentOwner(f.device,{maxBytes:28*8*8*2}),a={},b={};
 const first=await owner.prepare(8,8,a,()=>true);assert.equal(first.logicalBytes,1792);assert.equal(owner.get(a),first);assert.equal(owner.get(b),null);
 assert.deepEqual(f.created.map(x=>[x.format,x.usage]),[['depth32float',20],['rgba16float',20],['rgba16float',20],['rgba16float',12]]);
 const next=await owner.prepare(8,8,b,()=>true);assert.equal(f.lossSubscriptions,1);assert.equal(owner.get(a),null);assert.equal(owner.get(b),next);assert.equal(owner.logicalBytes,3584);
 await assert.rejects(owner.prepare(1,1,{},()=>true),/budget/);assert.ok(f.created.slice(0,4).every(x=>!x.destroyed));
 f.fences[0]!.resolve();await tick();assert.ok(f.created.slice(0,4).every(x=>x.destroyed));assert.equal(owner.logicalBytes,1792);
 const done=owner.dispose();assert.equal(owner.get(b),null);f.fences[1]!.resolve();await done;assert.equal(owner.logicalBytes,0);
});
test('both creation scopes pop before yielding to another device user',async()=>{
 const f=fixture(),owner=createScreenDiffuseAttachmentOwner(f.device,{maxBytes:10000});f.deferScopes(true);
 const candidate=owner.prepare(4,4,{},()=>true);
 assert.equal(f.scopes.length,2,'both owner pops must happen before another actor');
 f.device.pushErrorScope('validation');const actor=f.device.popErrorScope();assert.equal(f.scopes.length,3);
 f.scopes[0]!.resolve(null);f.scopes[1]!.resolve(null);await candidate;
 f.scopes[2]!.resolve({message:'other actor'});assert.equal((await actor)?.message,'other actor');
 const done=owner.dispose();f.fences[0]!.resolve();await done;
});
test('synchronous pop failure drains remaining owner scope and releases candidate',async()=>{
 const f=fixture(),owner=createScreenDiffuseAttachmentOwner(f.device,{maxBytes:10000});let pops=0;
 (f.device as any).popErrorScope=()=>{pops++;if(pops===1)throw Error('scope pop failure');return Promise.resolve(null);};
 await assert.rejects(owner.prepare(4,4,{},()=>true),/scope pop failure/);
 assert.equal(pops,2);assert.equal(owner.logicalBytes,0);assert.ok(f.created.every(x=>x.destroyed));await owner.dispose();
});
test('retag waits for submitted or cancelled private encoder and reuses views',async()=>{
 const f=fixture(),owner=createScreenDiffuseAttachmentOwner(f.device,{maxBytes:10000}),a={},b={},c={};
 const first=await owner.prepare(4,4,a,()=>true),tx=owner.begin(first);
 assert.throws(()=>owner.retag(b,()=>true),/pending/);assert.throws(()=>owner.invalidate(),/pending/);assert.throws(()=>owner.dispose(),/pending/);
 await assert.rejects(owner.prepare(8,8,b,()=>true),/pending/);tx.submitted();
 const next=owner.retag(b,()=>true);assert.equal(owner.get(a),null);assert.equal(owner.get(b),next);
 assert.equal(next.visible,first.visible);assert.equal(f.created.length,4);assert.throws(()=>owner.begin(first),/unavailable/);
 const cancelled=owner.begin(next);cancelled.cancel();const third=owner.retag(c,()=>true);assert.equal(third.depth,first.depth);
 const done=owner.dispose();f.fences[0]!.resolve();await done;assert.equal(owner.logicalBytes,0);
});
test('retag invalidates an in-flight resize candidate',async()=>{
 const f=fixture(),owner=createScreenDiffuseAttachmentOwner(f.device,{maxBytes:10000}),a={},b={},c={};
 await owner.prepare(4,4,a,()=>true);f.deferScopes(true);const candidate=owner.prepare(4,4,b,()=>true);
 const next=owner.retag(c,()=>true);f.scopes[0]!.resolve(null);await tick();f.scopes[1]!.resolve(null);
 await assert.rejects(candidate,/stale/);assert.equal(owner.get(c),next);assert.equal(owner.logicalBytes,448);
 const done=owner.dispose();f.fences[0]!.resolve();await done;
});
test('GPU allocation failure preserves active revision and releases candidate',async()=>{
 const f=fixture(),owner=createScreenDiffuseAttachmentOwner(f.device,{maxBytes:10000}),a={},b={};
 const first=await owner.prepare(4,4,a,()=>true);f.deferScopes(true);
 const candidate=owner.prepare(4,4,b,()=>true);f.scopes[0]!.resolve({message:'out of memory'});await tick();f.scopes[1]!.resolve(null);
 await assert.rejects(candidate,/out of memory/);assert.equal(owner.get(a),first);assert.equal(owner.get(b),null);
 assert.equal(owner.logicalBytes,448);assert.ok(f.created.slice(0,4).every(x=>!x.destroyed));assert.ok(f.created.slice(4).every(x=>x.destroyed));
 const done=owner.dispose();f.fences[0]!.resolve();await done;assert.equal(owner.logicalBytes,0);
});
test('invalidation during candidate does not publish and keeps prior snapshot invalid',async()=>{
 const f=fixture(),owner=createScreenDiffuseAttachmentOwner(f.device,{maxBytes:10000}),rev={};
 f.deferScopes(true);const candidate=owner.prepare(4,4,rev,()=>true);owner.invalidate();
 f.scopes[0]!.resolve(null);await tick();f.scopes[1]!.resolve(null);await assert.rejects(candidate,/stale/);
 assert.equal(owner.get(rev),null);assert.equal(owner.logicalBytes,0);assert.ok(f.created.every(x=>x.destroyed));await owner.dispose();
});
test('loss during scope cleanup observes late rejected scope promises',async()=>{
 const f=fixture(),owner=createScreenDiffuseAttachmentOwner(f.device,{maxBytes:10000});f.deferScopes(true);
 const candidate=owner.prepare(4,4,{},()=>true);f.loss.resolve({reason:'unknown'});await tick();
 await assert.rejects(candidate,/device lost/);f.scopes[0]!.reject(Error('late scope'));f.scopes[1]!.reject(Error('late scope'));
 await tick();assert.equal(owner.logicalBytes,0);assert.ok(f.created.every(x=>x.destroyed));await owner.dispose();
});
test('rejected fence retains resources until device loss',async()=>{
 const f=fixture(),owner=createScreenDiffuseAttachmentOwner(f.device,{maxBytes:10000}),rev={};await owner.prepare(4,4,rev,()=>true);
 owner.invalidate();f.fences[0]!.reject(Error('queue failure'));await tick();assert.ok(f.created.every(x=>!x.destroyed));assert.equal(owner.logicalBytes,448);
 f.loss.resolve({reason:'unknown'});await tick();assert.ok(f.created.every(x=>x.destroyed));assert.equal(owner.get(rev),null);await owner.dispose();
});
