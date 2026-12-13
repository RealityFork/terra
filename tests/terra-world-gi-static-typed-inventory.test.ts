import test from 'node:test';
import assert from 'node:assert/strict';
import {parseStaticSceneGLB} from '../src/terra/gltf/gltf-static-scene.ts';
import {collectWorldGiStaticTypedInventory} from '../src/terra/gi/world/world-gi-static-typed-inventory.ts';
import {publicSparseMultiTexturedFixture} from './terra-public-sparse-multi-textured-fixture.ts';
const opts={maxPrimitives:10,maxNodes:10,maxMaterials:10,maxAttributes:100,maxBytes:1_000_000,isCurrent:()=>true};
function fixture(){return parseStaticSceneGLB(publicSparseMultiTexturedFixture(new Uint8Array([1,2,3,4])),undefined,{textureHandling:'external'});}
test('static parser typed buffers are identity-deduplicated and node matrices accounted without getter copies',()=>{
 const scene=fixture(),result=collectWorldGiStaticTypedInventory(scene,opts),expected=new Set<ArrayBuffer>();
 for(const p of scene.primitives){expected.add(p.positions.buffer as ArrayBuffer);expected.add(p.indices.buffer as ArrayBuffer);if(p.normals)expected.add(p.normals.buffer as ArrayBuffer);
  for(const a of Object.values(p.attributes))expected.add(a.values.buffer as ArrayBuffer);}
 for(const m of scene.materials){expected.add(m.baseColorFactor.buffer as ArrayBuffer);expected.add(m.emissiveFactor.buffer as ArrayBuffer);}
 const bytes=[...expected].reduce((sum,b)=>sum+b.byteLength,0);
 assert.equal(result.sourceIdentity,scene);assert.equal(result.typedBytes,bytes);assert.equal(result.buffers.length,expected.size);
 assert.equal(result.nodeMatrixBytes,scene.scene.nodes.length*128);assert.equal(result.logicalBytes,bytes+result.nodeMatrixBytes);
});
test('unsupported feature payload, counts, stale revision and budget reject',()=>{
 const scene=fixture();assert.throws(()=>collectWorldGiStaticTypedInventory({...scene,animations:[]} as any,opts),/unsupported/);
 assert.throws(()=>collectWorldGiStaticTypedInventory(scene,{...opts,maxAttributes:0}),/attribute/);
 assert.throws(()=>collectWorldGiStaticTypedInventory(scene,{...opts,maxBytes:1}),/budget/);
 let n=0;assert.throws(()=>collectWorldGiStaticTypedInventory(scene,{...opts,isCurrent:()=>++n===1}),{name:'AbortError'});
});
