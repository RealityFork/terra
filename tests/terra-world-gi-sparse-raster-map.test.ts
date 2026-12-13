import test from 'node:test';
import assert from 'node:assert/strict';
import {parseStaticSceneGLB} from '../src/terra/gltf/gltf-static-scene.ts';
import {createWorldGiSceneSource} from '../src/terra/gi/world/geometry/world-gi-bvh-scene-adapter.ts';
import {prepareWorldGiSparseRasterMap} from '../src/terra/gi/world/world-gi-sparse-raster-map.ts';
import {TERRA_PATCH_GI_PBR_RASTER_SENTINEL,createTerraPatchGiPbrRasterShader} from '../src/terra/gi/patch/patch-gi-pbr-raster.ts';
import {publicWorldGiBounceFixture} from './terra-public-world-gi-bounce-fixture.ts';
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
const fixture=()=>{const parsed=parseStaticSceneGLB(publicWorldGiBounceFixture());
 return createWorldGiSceneSource(parsed.primitives.map((primitive,instanceId)=>({primitive,instanceId,model:identity(),materialId:0,doubleSided:false,alphaMode:'OPAQUE' as const})));};
const options={sceneGeneration:17,maxSamples:1,maxCpuBytes:100000,maxGpuBytes:100000,maxWork:10000,
 albedoByMaterial:new Map([[0,[.8,.7,.6]]]),isCurrent:()=>true};
test('parsed glTF maps selected triangle to production bounce ID and uncovered triangle to direct-only sentinel',()=>{
 const source=fixture(),result=prepareWorldGiSparseRasterMap(source,options);
 assert.equal(result.selection.totalTriangles,2);assert.equal(result.selection.selectedCount,1);assert.equal(result.selection.unselectedCount,1);
 assert.equal(result.draws.length,2);assert.deepEqual([...result.draws[0]!.patchIndices],Array(3).fill(TERRA_PATCH_GI_PBR_RASTER_SENTINEL));
 assert.deepEqual([...result.draws[1]!.patchIndices],[0,0,0]);
 const selected=result.selection.receivers[0]!,draw=result.draws[1]!;
 assert.deepEqual([selected.instanceId,selected.geometryId,selected.primitiveId,selected.originalTriangleId],[draw.instanceId,draw.geometryId,draw.primitiveId,0]);
 assert.deepEqual([...draw.sourceVertexIndices],[...source.geometries[1]!.indices]);
 assert.ok(Math.abs(result.selection.records[2]!-1)<1e-6);
 assert.equal(result.expandedGpuBytes,432);assert.equal(result.expandedVertexCount,6);
 const shader=createTerraPatchGiPbrRasterShader();
 assert.match(shader,/input\.patchIndex != 0xffffffffu/);
 assert.ok(shader.indexOf('input.patchIndex != 0xffffffffu')<shader.indexOf('terraPatchGiSurface[input.patchIndex]'));
});
test('identity mismatch, invalid indices, stale generation and budgets fail closed',()=>{
 const source=fixture();assert.throws(()=>prepareWorldGiSparseRasterMap(source,{...options,maxCpuBytes:1}),/budget/);
 assert.throws(()=>prepareWorldGiSparseRasterMap(source,{...options,maxGpuBytes:431}),/budget/);
 assert.throws(()=>prepareWorldGiSparseRasterMap(source,{...options,maxWork:1}),/budget/);
 assert.throws(()=>prepareWorldGiSparseRasterMap(source,{...options,isCurrent:()=>false}),/stale/);
 const bad=fixture();bad.geometries[0]!.indices[0]=99;
 assert.throws(()=>prepareWorldGiSparseRasterMap(bad,options),/outside/);
 const original=fixture(),duplicate={...original,instances:[original.instances[0]!,{...original.instances[1]!,instanceId:original.instances[0]!.instanceId}]};
 assert.throws(()=>prepareWorldGiSparseRasterMap(duplicate,options),/instance/);
});
test('two instances of shared geometry do not share sample IDs',()=>{
 const source=fixture(),shared={...source,instances:[source.instances[0]!,{...source.instances[0]!,instanceId:42}]};
 const result=prepareWorldGiSparseRasterMap(shared,{...options,maxSamples:2});
 assert.deepEqual(result.draws.map(x=>[x.instanceId,...x.patchIndices]),[[0,0,0,0],[42,1,1,1]]);
 assert.deepEqual(result.selection.receivers.map(x=>x.instanceId),[0,42]);
});
