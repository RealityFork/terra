import test from 'node:test';
import assert from 'node:assert/strict';
import {parseStaticSceneGLB} from '../src/terra/gltf/gltf-static-scene.ts';
import {createWorldGiSceneSource} from '../src/terra/gi/world/geometry/world-gi-bvh-scene-adapter.ts';
import {snapshotWorldGiOriginalUv0} from '../src/terra/gi/world/geometry/world-gi-original-uv-snapshot.ts';
import {worldGiTexturedFixture} from './terra-world-gi-textured-fixture.ts';
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
function fixture(){
 const scene=parseStaticSceneGLB(worldGiTexturedFixture(),undefined,{textureHandling:'external',textureTransformHandling:'external'});
 const source=createWorldGiSceneSource(scene.primitives.map((primitive,instanceId)=>({primitive,instanceId,model:identity(),materialId:0,doubleSided:false,alphaMode:'OPAQUE' as const})));
 return {scene,source,entries:scene.primitives.map((primitive,geometryId)=>({geometryId,primitive}))};
}
const opts={sceneGeneration:4,maxBytes:10000,isCurrent:()=>true};
test('original UV and indices retain source geometry/triangle IDs and detach storage',()=>{
 const {source,entries}=fixture(),s=snapshotWorldGiOriginalUv0(source,entries,opts);assert.equal(s.state,'ready');if(s.state!=='ready')return;
 assert.equal(s.sourceIdentity,source);assert.equal(s.sceneGeneration,4);assert.equal(s.bytes,136);
 assert.deepEqual([...s.geometry],[0,0,0,1,3,0,0,0,1,3,3,1,3,0,0,0]);
 assert.deepEqual([...s.indices],[0,1,2,0,1,2]);
 assert.deepEqual([...s.uv],[.125,.5,.125,.5,.125,.5,.375,.5,.375,.5,.375,.5]);
 source.geometries[1]!.indices[0]=2;assert.equal(s.indices[3],0);
});
test('range-local vertex IDs are never used as original UV indices',()=>{
 const {source,entries}=fixture(),g=source.geometries[0]!,primitive=entries[0]!.primitive;
 // A second original triangle reuses vertices in a different order, as a
 // range-local compactor is free to remap them.
 const indices=new Uint32Array([0,1,2,2,0,1]);
 const replacement={...primitive,indices};
 const expanded={...source,geometries:[{...g,indices},...source.geometries.slice(1)]};
 const s=snapshotWorldGiOriginalUv0(expanded,[{geometryId:0,primitive:replacement},entries[1]!],opts);
 assert.equal(s.state,'ready');if(s.state!=='ready')return;
 const firstTriangle=1,tri=firstTriangle;assert.deepEqual([...s.indices.slice(tri*3,tri*3+3)],[2,0,1]);
});
test('rejects identity, stale, limits, malformed UV and invalid index without publishing payload',()=>{
 const {source,entries}=fixture();
 assert.equal(snapshotWorldGiOriginalUv0(source,entries,{...opts,maxBytes:135}).state,'unavailable');
 assert.equal(snapshotWorldGiOriginalUv0(source,entries,{...opts,isCurrent:()=>false}).state,'unavailable');
 assert.equal(snapshotWorldGiOriginalUv0(source,[{...entries[0]!,geometryId:1},entries[1]!],opts).state,'unavailable');
 const wrong={...entries[0]!.primitive,indices:entries[0]!.primitive.indices.slice()};
 assert.equal(snapshotWorldGiOriginalUv0(source,[{...entries[0]!,primitive:wrong},entries[1]!],opts).state,'unavailable');
 const uv=entries[0]!.primitive.attributes.TEXCOORD_0!;const old=uv.values[0]!;uv.values[0]=Number.NaN;
 assert.equal(snapshotWorldGiOriginalUv0(source,entries,opts).state,'unavailable');uv.values[0]=old;
 source.geometries[1]!.indices[0]=99;
 assert.equal(snapshotWorldGiOriginalUv0(source,entries,opts).state,'unavailable');
});
