import test from 'node:test';
import assert from 'node:assert/strict';
import {parseStaticSceneGLB} from '../src/terra/gltf/gltf-static-scene.ts';
import {parseGLB} from '../src/terra/gltf/glb.ts';
import {resolveGltfMaterialDescriptors} from '../src/terra/gltf/materials/gltf-materials.ts';
import {createWorldGiSceneSource} from '../src/terra/gi/world/geometry/world-gi-bvh-scene-adapter.ts';
import {prepareWorldGiPullingProductionCandidate} from '../src/terra/gi/world/world-gi-pulling-production-adapter.ts';
import {publicWorldGiBounceFixture} from './terra-public-world-gi-bounce-fixture.ts';
import {publicSparseMultiTexturedFixture} from './terra-public-sparse-multi-textured-fixture.ts';
import {publicSparseColorEmissionFixture} from './terra-public-sparse-color-emissive-fixture.ts';
import {createInterleavedGeometry} from '../src/terra/viewer/viewer-geometry.ts';
Object.assign(globalThis,{GPUBufferUsage:{STORAGE:128,UNIFORM:64,VERTEX:32,INDEX:16}});
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
function fixture(){
 const bytes=publicWorldGiBounceFixture(),scene=parseStaticSceneGLB(bytes),material=resolveGltfMaterialDescriptors(parseGLB(bytes).json,0).materials[0]!;
 const source=createWorldGiSceneSource(scene.primitives.map((primitive,instanceId)=>({primitive,instanceId,model:identity(),materialId:0,doubleSided:false,alphaMode:'OPAQUE' as const})));
 const draws=scene.primitives.map((primitive,instanceId)=>({drawIdentity:{},primitive,instanceId,model:identity(),materialId:0,material,doubleSided:false,blend:false,unsupportedPipeline:false,
  vertex:{size:primitive.positions.length/3*64,usage:32} as GPUBuffer,index:{size:primitive.indices.byteLength,usage:16} as GPUBuffer,indexCount:primitive.indices.length}));
 return {source,draws};
}
const directLights={size:400,usage:128} as GPUBuffer;
function gpu(){
 const buffers:Array<{destroyed:number}>=[],device={limits:{maxStorageBufferBindingSize:1024*1024,maxBufferSize:1024*1024},
  createBuffer({size,usage}:{size:number;usage:number}){const data=new ArrayBuffer(size);const b={size,usage,data,destroyed:0,getMappedRange:()=>data,unmap(){},destroy(){b.destroyed++;}};buffers.push(b);return b;},
  createBindGroup({entries}:{entries:Array<{binding:number;resource:{buffer:GPUBuffer}}>}){assert.equal(entries.length,6);assert.equal(entries.find(e=>e.binding===1)?.resource.buffer,directLights);return {};},pushErrorScope(){},popErrorScope(){return Promise.resolve(null);}};
 return {device:device as unknown as GPUDevice,buffers};
}
function setup(){
 let leases=0,reservations=0,releases=0,live=true;
 const opts={sceneGeneration:7,poseRevision:2,staticScene:true,completeBvhCoverage:true,maxSamples:1,maxCpuBytes:1_000_000,maxGpuBytes:1_000_000,maxAggregateBytes:2_000_000,sceneReservedBytes:1000,maxWork:1_000_000,
  radiance:{size:16,usage:128} as GPUBuffer,directLights,pullingLayout:{} as GPUBindGroupLayout,isCurrent:()=>live,validateDraw:()=>live,
  retainSource:()=>{leases++;return {release(){leases--;}};},reserve:()=>{reservations++;return {release(){releases++;}};},
  waitForRetirement:async()=>{},raceDeviceLoss:<T>(p:Promise<T>)=>p};
 return {opts,counts:()=>({leases,reservations,releases}),invalidate:()=>{live=false;}};
}
test('production descriptors preserve canonical draw order, sparse coverage and source lease until fence',async()=>{
 const {source,draws}=fixture(),{device,buffers}=gpu(),{opts,counts,invalidate}=setup();let finish!:()=>void;
 const c=await prepareWorldGiPullingProductionCandidate(device,source,draws,{...opts,waitForRetirement:()=>new Promise<void>(r=>{finish=r;})});
 assert.equal(c.sourceIdentity,source);assert.equal(c.sceneGeneration,7);assert.equal(c.poseRevision,2);
 assert.deepEqual(c.coverage,{totalTriangles:2,selectedTriangles:1,unselectedTriangles:1,visibleCoverage:'unknown'});
 assert.equal(c.owner.draws[0]!.instanceId,draws[0]!.instanceId);assert.deepEqual(counts(),{leases:1,reservations:1,releases:0});
 c.assertCurrent();c.markSubmitted();invalidate();assert.throws(()=>c.assertCurrent(),{name:'AbortError'});
 const retirement=c.dispose();await Promise.resolve();assert.ok(buffers.every(b=>b.destroyed===0));finish();await retirement;await c.dispose();
 assert.ok(buffers.every(b=>b.destroyed===1));assert.deepEqual(counts(),{leases:0,reservations:1,releases:1});
});
test('budget, unsupported material and mismatched model reject before publication',async()=>{
 const {source,draws}=fixture(),{device,buffers}=gpu(),{opts,counts}=setup();
 await assert.rejects(prepareWorldGiPullingProductionCandidate(device,source,draws,{...opts,maxAggregateBytes:1}),/budget/);
 assert.equal(counts().reservations,0);assert.equal(buffers.length,0);
 const invalid=draws.map((d,i)=>i?d:{...d,blend:true});
 await assert.rejects(prepareWorldGiPullingProductionCandidate(device,source,invalid,opts),/unsupported/);
 const bad=draws.map((d,i)=>i?d:{...d,model:new Float32Array(16)});
 await assert.rejects(prepareWorldGiPullingProductionCandidate(device,source,bad,opts),/mismatched/);
 assert.equal(counts().leases,0);assert.equal(counts().releases,2);
});
test('textured base-color materials require opt-in and preserve per-material provenance',async()=>{
 const bytes=publicSparseMultiTexturedFixture(new Uint8Array([1,2,3,4]));
 const scene=parseStaticSceneGLB(bytes,undefined,{textureHandling:'external'});
 const materials=resolveGltfMaterialDescriptors(parseGLB(bytes).json,1).materials;
 const draws=scene.primitives.map((primitive,instanceId)=>({drawIdentity:{},primitive,instanceId,model:identity(),materialId:instanceId,material:materials[instanceId]!,
  doubleSided:false,blend:false,unsupportedPipeline:false,vertex:{size:primitive.positions.length/3*64,usage:32} as GPUBuffer,
  index:{size:primitive.indices.byteLength,usage:16} as GPUBuffer,indexCount:primitive.indices.length}));
 const source=createWorldGiSceneSource(draws.map(d=>({...d,alphaMode:'OPAQUE' as const}))),{device}=gpu(),{opts}=setup();
 await assert.rejects(prepareWorldGiPullingProductionCandidate(device,source,draws,opts),/unsupported/);
 const candidate=await prepareWorldGiPullingProductionCandidate(device,source,draws,{...opts,texturedBaseColor:true});
 assert.equal(candidate.coverage.totalTriangles,131);assert.equal(candidate.owner.draws.length,2);await candidate.dispose();
 const material=draws[0]!.material,mr={...material,parameters:{...material.parameters,pbrMetallicRoughness:{...material.parameters.pbrMetallicRoughness,metallicFactor:.7}},
  textures:{...material.textures,metallicRoughness:{index:0,texCoord:0,colorSpace:'linear' as const},normal:{index:0,texCoord:0,colorSpace:'linear' as const,scale:1}}};
 const diagnostic=draws.map((d,i)=>i?d:{...d,material:mr});
 await assert.rejects(prepareWorldGiPullingProductionCandidate(device,source,diagnostic,{...opts,texturedBaseColor:true}),/unsupported/);
 const allowed=await prepareWorldGiPullingProductionCandidate(device,source,diagnostic,{...opts,texturedBaseColor:true,geometricNormalMr:true});await allowed.dispose();
 const badUv=diagnostic.map((d,i)=>i?d:{...d,material:{...mr,textures:{...mr.textures,normal:{...mr.textures.normal,texCoord:1}}}});
 await assert.rejects(prepareWorldGiPullingProductionCandidate(device,source,badUv,{...opts,texturedBaseColor:true,geometricNormalMr:true}),/linear UV0/);
 const missing=draws.map((d,i)=>i?d:{...d,primitive:{...d.primitive,attributes:{...d.primitive.attributes,TEXCOORD_0:undefined}}});
 await assert.rejects(prepareWorldGiPullingProductionCandidate(device,source,missing,{...opts,texturedBaseColor:true}),/UV0/);
});
test('diagnostic COLOR_0 and emissive preserve the original production vertex bytes',async()=>{
 const bytes=publicSparseColorEmissionFixture(new Uint8Array([1,2,3,4]),new Uint8Array([5,6,7,8]),{emission:.8});
 const scene=parseStaticSceneGLB(bytes,undefined,{textureHandling:'external'}),materials=resolveGltfMaterialDescriptors(parseGLB(bytes).json,2).materials;
 const draws=scene.primitives.map((primitive,instanceId)=>({drawIdentity:{},primitive,instanceId,model:identity(),materialId:instanceId,material:materials[instanceId]!,
  doubleSided:false,blend:false,unsupportedPipeline:false,vertex:{size:primitive.positions.length/3*64,usage:32} as GPUBuffer,
  index:{size:primitive.indices.byteLength,usage:16} as GPUBuffer,indexCount:primitive.indices.length}));
 const source=createWorldGiSceneSource(draws.map(d=>({...d,alphaMode:'OPAQUE' as const}))),{device,buffers}=gpu(),{opts}=setup();
 await assert.rejects(prepareWorldGiPullingProductionCandidate(device,source,draws,{...opts,texturedBaseColor:true,geometricNormalMr:true}),/unsupported/);
 const candidate=await prepareWorldGiPullingProductionCandidate(device,source,draws,{...opts,texturedBaseColor:true,geometricNormalMr:true,allowVertexColors:true,allowEmissive:true});
 const expected=createInterleavedGeometry(draws[0]!.primitive).vertices;
 const actual=(buffers as any[]).find(b=>b.size===expected.byteLength&&!b.destroyed);
 assert.ok(actual);assert.deepEqual(new Float32Array(actual.data),expected);
 await candidate.dispose();
});
test('stale draw identity during asynchronous source staging rolls back once',async()=>{
 const {source,draws}=fixture(),p=draws[0]!.primitive,positions=new Float32Array(4097*3),normals=new Float32Array(4097*3);
 positions.set(p.positions);normals.set(p.normals!);const primitive={...p,positions,normals};
 const nextSource=createWorldGiSceneSource([{primitive,instanceId:0,model:identity(),materialId:0,doubleSided:false,alphaMode:'OPAQUE'}]);
 const nextDraw=[{...draws[0]!,primitive,vertex:{size:4097*64,usage:32} as GPUBuffer}];
 const {device,buffers}=gpu(),{opts,counts,invalidate}=setup();
 await assert.rejects(prepareWorldGiPullingProductionCandidate(device,nextSource,nextDraw,{...opts,yieldTurn:async()=>{invalidate();}}),{name:'AbortError'});
 assert.equal(buffers.length,0);assert.deepEqual(counts(),{leases:0,reservations:1,releases:1});assert.ok(positions.byteLength>0);
});
