import test from 'node:test';
import assert from 'node:assert/strict';
import {parseStaticSceneGLB} from '../src/terra/gltf/gltf-static-scene.ts';
import {createWorldGiSceneSource} from '../src/terra/gi/world/geometry/world-gi-bvh-scene-adapter.ts';
import {snapshotWorldGiOriginalUv0} from '../src/terra/gi/world/geometry/world-gi-original-uv-snapshot.ts';
import {snapshotWorldGiOriginalColors} from '../src/terra/gi/world/world-gi-original-color-async.ts';
import {createWorldGiReceiverView} from '../src/terra/gi/world/world-gi-receiver-view.ts';
import {prepareWorldGiReceiverSelection} from '../src/terra/gi/world/world-gi-receiver-selection.ts';
import {prepareWorldGiSparseTexturedRecords} from '../src/terra/gi/world/world-gi-sparse-textured-records.ts';
import {prepareWorldGiSparseColorRecords} from '../src/terra/gi/world/world-gi-sparse-color-records.ts';
import {publicSparseMultiTexturedFixture} from './terra-public-sparse-multi-textured-fixture.ts';
const id=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
function fixture(){
 const parsed=parseStaticSceneGLB(publicSparseMultiTexturedFixture(new Uint8Array([1,2,3,4])),undefined,{textureHandling:'external'});
 const primitives=parsed.primitives.map((p,i)=>{if(i)return p;const values=new Float64Array(p.positions.length);
  for(let v=0;v<values.length;v+=3)values.set([.2,.4,.6],v);
  return {...p,attributes:{...p.attributes,COLOR_0:{values,count:p.positions.length/3,componentsPerElement:3,componentType:5126,normalized:false}}};});
 const draws=primitives.map((primitive,instanceId)=>({primitive,instanceId,model:id(),materialId:instanceId,drawIdentity:{},vertex:{} as GPUBuffer,index:{} as GPUBuffer,indexCount:primitive.indices.length,doubleSided:false,blend:false,unsupportedPipeline:false,material:{} as any}));
 const source=createWorldGiSceneSource(draws.map(d=>({...d,alphaMode:'OPAQUE' as const})));
 const entries=primitives.map((primitive,geometryId)=>({primitive,geometryId}));
 const uv=snapshotWorldGiOriginalUv0(source,entries,{sceneGeneration:9,maxBytes:1_000_000,isCurrent:()=>true});if(uv.state!=='ready')throw Error(uv.reason);
 return {source,draws,entries,uv};
}
function opts(){let lease=0,reserved=0;return {options:{sceneGeneration:9,maxBytes:1_000_000,maxBufferBytes:1_000_000,sceneReservedBytes:100,maxWork:100000,
 isCurrent:()=>true,yieldTurn:async()=>{},retainSource:()=>{lease++;return{release(){lease--;}};},reserve:()=>{reserved++;return{release(){reserved--;}};}},counts:()=>[lease,reserved]};}
test('original colors preserve UV geometry layout, validate white fallback and upgrade sparse centroid',async()=>{
 const {source,draws,entries,uv}=fixture(),{options,counts}=opts(),snapshot=await snapshotWorldGiOriginalColors(source,entries,uv,options);
 assert.equal(snapshot.colors[0],Math.fround(.2));assert.equal(snapshot.colors[3],1);
 const secondBase=uv.geometry[10]!;assert.deepEqual([...snapshot.colors.slice(secondBase*4,secondBase*4+4)],[1,1,1,1]);assert.deepEqual(counts(),[1,1]);
 const receiver=createWorldGiReceiverView(source,[true,false],{sceneGeneration:9,maxBytes:10000,isCurrent:()=>true}).receiverSource;
 const selection=prepareWorldGiReceiverSelection(receiver,{sceneGeneration:9,maxSamples:1,maxBytes:10000,maxWork:10000,albedoByMaterial:new Map([[0,[.8,.7,.6]]]),isCurrent:()=>true});
 const records=prepareWorldGiSparseTexturedRecords(receiver,[draws[0]!],selection,{sceneGeneration:9,maxBytes:112,isCurrent:()=>true});
 const out=prepareWorldGiSparseColorRecords(source,receiver,[draws[0]!],selection,records,uv,snapshot,{sceneGeneration:9,maxBytes:144,isCurrent:()=>true});
 assert.deepEqual([...out.slice(0,28)],[...records]);assert.deepEqual([...out.slice(28,32)],[Math.fround(.2),Math.fround(.4),Math.fround(.6),1]);assert.deepEqual([...out.slice(32)],[0,0,0,0]);
 const altered=new Float32Array(records);altered[10]=1;
 assert.throws(()=>prepareWorldGiSparseColorRecords(source,receiver,[draws[0]!],selection,altered,uv,snapshot,{sceneGeneration:9,maxBytes:144,isCurrent:()=>true}),/record mismatch/);
 const wrongUv={...uv,geometry:new Uint32Array(uv.geometry)};
 assert.throws(()=>prepareWorldGiSparseColorRecords(source,receiver,[draws[0]!],selection,records,wrongUv,snapshot,{sceneGeneration:9,maxBytes:144,isCurrent:()=>true}),/invalid/);
 snapshot.release();snapshot.release();assert.deepEqual(counts(),[0,0]);
});
test('color snapshot rejects stale geometry, invalid color and budgets without leaking lease',async()=>{
 const {source,entries,uv}=fixture(),{options,counts}=opts();
 await assert.rejects(snapshotWorldGiOriginalColors(source,entries,uv,{...options,maxBufferBytes:1}),/budget/);
 await assert.rejects(snapshotWorldGiOriginalColors(source,entries,uv,{...options,sceneGeneration:10}),/invalid/);
 for(const n of [8,9,10]){const large=await snapshotWorldGiOriginalColors(source,entries,uv,{...options,maxBytes:n*1024**3,sceneReservedBytes:3*1024**3});assert.ok(large.aggregateBytes>3*1024**3);large.release();}
 await assert.rejects(snapshotWorldGiOriginalColors(source,entries,uv,{...options,maxBytes:10*1024**3+1}),/invalid/);
 const wrong={...uv,geometry:new Uint32Array(uv.geometry)};wrong.geometry[2]=1;
 await assert.rejects(snapshotWorldGiOriginalColors(source,entries,wrong,options),/geometry mismatch/);
 entries[0]!.primitive.attributes.COLOR_0!.values[0]=NaN;
 await assert.rejects(snapshotWorldGiOriginalColors(source,entries,uv,options),/COLOR_0/);assert.deepEqual(counts(),[0,0]);
});
test('normalized VEC4 color and cancellation during chunking preserve source buffers',async()=>{
 const base=fixture(),p=base.entries[0]!.primitive,count=4097,positions=new Float32Array(count*3),normals=new Float32Array(count*3),values=new Float64Array(count*4);
 for(let i=0;i<count;i++)values.set([.1,.3,.8,.5],i*4);
 const primitive={...p,positions,normals,attributes:{...p.attributes,COLOR_0:{values,count,componentsPerElement:4,componentType:5121,normalized:true}}};
 const source=createWorldGiSceneSource([{primitive,instanceId:0,model:id(),materialId:0,doubleSided:false,alphaMode:'OPAQUE'}]);
 const uv={sourceIdentity:source,sceneGeneration:9,geometry:new Uint32Array([0,0,0,primitive.indices.length/3,count,0,0,0])},entries=[{geometryId:0,primitive}],{options,counts}=opts();
 const ok=await snapshotWorldGiOriginalColors(source,entries,uv,options);assert.deepEqual([...ok.colors.slice(0,4)],[Math.fround(.1),Math.fround(.3),Math.fround(.8),.5]);ok.release();
 const controller=new AbortController();await assert.rejects(snapshotWorldGiOriginalColors(source,entries,uv,{...options,signal:controller.signal,yieldTurn:async()=>{controller.abort();}}),{name:'AbortError'});
 assert.deepEqual(counts(),[0,0]);assert.equal(values.length,count*4);
});
