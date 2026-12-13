import test from 'node:test';
import assert from 'node:assert/strict';
import {parseStaticSceneGLB} from '../src/terra/gltf/gltf-static-scene.ts';
import {createWorldGiSceneSource} from '../src/terra/gi/world/geometry/world-gi-bvh-scene-adapter.ts';
import {snapshotWorldGiOriginalUv0} from '../src/terra/gi/world/geometry/world-gi-original-uv-snapshot.ts';
import {planWorldGiOriginalUvAsync,snapshotWorldGiOriginalUvAsync} from '../src/terra/gi/world/geometry/world-gi-original-uv-async.ts';
import {validateWorldGiOriginalUvPayload} from '../src/terra/gi/world/geometry/world-gi-original-uv-validation.ts';
import {publicSparseMultiTexturedFixture} from './terra-public-sparse-multi-textured-fixture.ts';
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
function fixture(large=false){
 const scene=parseStaticSceneGLB(publicSparseMultiTexturedFixture(new Uint8Array([1,2,3,4])),undefined,{textureHandling:'external'});
 const primitives=scene.primitives.map((p,i)=>{if(!large||i!==0)return p;const indices=new Uint32Array(33000*3);
  for(let j=0;j<indices.length;j++)indices[j]=j%3;return {...p,indices};});
 const source=createWorldGiSceneSource(primitives.map((primitive,i)=>({primitive,instanceId:i,model:identity(),materialId:i,doubleSided:false,alphaMode:'OPAQUE' as const})));
 return {source,entries:primitives.map((primitive,geometryId)=>({primitive,geometryId}))};
}
function worker(){return {onmessage:null as any,onerror:null as any,onmessageerror:null as any,terminated:false,
 postMessage(message:any,transfer:Transferable[]){const value=structuredClone(message,{transfer});queueMicrotask(()=>{
  try{validateWorldGiOriginalUvPayload(value.uv,value.indices,value.geometry);
   const result=structuredClone({type:'ready',...value},{transfer:[value.uv.buffer,value.indices.buffer,value.geometry.buffer]});this.onmessage?.({data:result});
  }catch(e){this.onmessage?.({data:{type:'error',message:String(e)}});}
 });},terminate(){this.terminated=true;}};}
function opts(){
 let leased=0,reserved=0;
 return {options:{sceneGeneration:4,maxBytes:20_000_000,maxBufferBytes:10_000_000,sceneReservedBytes:1024,isCurrent:()=>true,
  retainSource:()=>{leased++;return {release(){leased--;}};},reserve:()=>{reserved++;return {release(){reserved--;}};},
  yieldTurn:async()=>{},workerFactory:worker},counts:()=>[leased,reserved]};
}
test('worker snapshot preserves original payload, ownership and budget beyond 32768 triangles',async()=>{
 const {source,entries}=fixture(true),{options,counts}=opts();
 const plan=planWorldGiOriginalUvAsync(source,entries,options);assert.equal(plan.triangles,33002);
 const previous=source.geometries[0]!.indices.byteLength;
 const out=await snapshotWorldGiOriginalUvAsync(source,entries,options);
 assert.equal(out.sourceIdentity,source);assert.equal(out.sceneGeneration,4);assert.equal(out.indices.length,33002*3);
 assert.deepEqual([...out.indices.slice(0,6)],[0,1,2,0,1,2]);assert.equal(out.geometry[3],33000);
 assert.equal(source.geometries[0]!.indices.byteLength,previous);assert.deepEqual(counts(),[1,1]);
 out.release();out.release();assert.deepEqual(counts(),[0,0]);
});
test('small async payload matches synchronous snapshot bytes',async()=>{
 const {source,entries}=fixture(),{options}=opts(),out=await snapshotWorldGiOriginalUvAsync(source,entries,options);
 const sync=snapshotWorldGiOriginalUv0(source,entries,{sceneGeneration:4,maxBytes:1_000_000,isCurrent:()=>true});
 assert.equal(sync.state,'ready');if(sync.state!=='ready')throw Error(sync.reason);
 assert.deepEqual(out.uv,sync.uv);assert.deepEqual(out.indices,sync.indices);assert.deepEqual(out.geometry,sync.geometry);out.release();
});
test('preflight rejects budgets and worker validation fails closed without releasing scene arrays',async()=>{
 const {source,entries}=fixture(),{options,counts}=opts();
 assert.throws(()=>planWorldGiOriginalUvAsync(source,entries,{...options,maxBufferBytes:1}),/cap/);
 assert.throws(()=>planWorldGiOriginalUvAsync(source,entries,{...options,maxBytes:1}),/budget/);
 for(const n of [8,9,10]){const large=planWorldGiOriginalUvAsync(source,entries,{...options,maxBytes:n*1024**3,sceneReservedBytes:3*1024**3});assert.ok(large.aggregateBytes>3*1024**3);}
 assert.throws(()=>planWorldGiOriginalUvAsync(source,entries,{...options,maxBytes:10*1024**3+1}),/preflight/);
 source.geometries[0]!.indices[0]=999999;
 await assert.rejects(snapshotWorldGiOriginalUvAsync(source,entries,options),/outside geometry/);
 assert.ok(source.geometries[0]!.indices.byteLength>0);assert.deepEqual(counts(),[0,0]);
});
test('cancellation during chunk copy and in worker releases reservations once',async()=>{
 const {source,entries}=fixture(true),{options,counts}=opts(),controller=new AbortController();
 await assert.rejects(snapshotWorldGiOriginalUvAsync(source,entries,{...options,signal:controller.signal,
  yieldTurn:async()=>{controller.abort();}}),{name:'AbortError'});assert.deepEqual(counts(),[0,0]);
 const next=new AbortController();let started!:()=>void;const entered=new Promise<void>(r=>{started=r;});let stopped=false;
 const pending=snapshotWorldGiOriginalUvAsync(source,entries,{...options,signal:next.signal,workerFactory:()=>({
  onmessage:null,onerror:null,onmessageerror:null,postMessage(){started();},terminate(){stopped=true;}})});
 await entered;next.abort();await assert.rejects(pending,{name:'AbortError'});assert.equal(stopped,true);assert.deepEqual(counts(),[0,0]);
 assert.ok(source.geometries[0]!.indices.byteLength>0);
});
test('detachment during a yielded copy rejects instead of publishing partial data',async()=>{
 const {source,entries}=fixture(true),{options,counts}=opts();let once=false;
 await assert.rejects(snapshotWorldGiOriginalUvAsync(source,entries,{...options,yieldTurn:async()=>{
  if(!once){once=true;const buffer=source.geometries[0]!.indices.buffer as ArrayBuffer;structuredClone(buffer,{transfer:[buffer]});}
 }}),/buffers changed/);assert.deepEqual(counts(),[0,0]);
});
