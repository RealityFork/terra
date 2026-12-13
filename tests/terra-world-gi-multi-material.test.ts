import test from 'node:test';
import assert from 'node:assert/strict';
import {parseStaticSceneGLB} from '../src/terra/gltf/gltf-static-scene.ts';
import {buildWorldGiBvh} from '../src/terra/gi/world/geometry/world-gi-bvh-builder.ts';
import {snapshotWorldGiUv0} from '../src/terra/gi/world/world-gi-uv-snapshot.ts';
import {prepareTerraWorldGiTexturedRasterScene} from '../src/terra/gi/patch/patch-gi-pbr-raster.ts';
import {prepareWorldGiTexturedReceiverRecords} from '../src/terra/gi/world/world-gi-textured-receiver.ts';
import {validateWorldGiMaterialBatches} from '../src/terra/gi/world/world-gi-multi-material-bounce.ts';
import {worldGiTexturedFixture} from './terra-world-gi-textured-fixture.ts';
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
test('two actual glTF materials retain hit/receiver IDs and require complete unique batches',()=>{
 const scene=parseStaticSceneGLB(worldGiTexturedFixture(undefined,{donorMaterial:true}),undefined,{textureHandling:'external',textureTransformHandling:'external'});
 assert.deepEqual(scene.primitives.map(p=>p.materialIndex),[0,1]);
 const geometries=scene.primitives.map((p,i)=>({geometryId:i,primitiveId:p.primitiveIndex,materialId:p.materialIndex!,doubleSided:false,positions:p.positions,indices:p.indices}));
 const snapshot=buildWorldGiBvh({geometries,instances:geometries.map((g,i)=>({instanceId:i,geometryId:g.geometryId,model:identity(),inverseModel:identity()})),excludedBlendDraws:0,maskDraws:0},
 {maxBytes:100000,maxTriangles:10,maxInstances:10,maxNodeBufferBytes:100000,leafSize:1});
 const uv=snapshotWorldGiUv0(snapshot,scene.primitives.map((primitive,geometryId)=>({geometryId,primitive})),{sceneGeneration:1,maxBytes:100000});
 assert.equal(uv.state,'ready');if(uv.state!=='ready')return;
 assert.deepEqual([uv.geometry[5],uv.geometry[13]],[0,1]);
 const raster=prepareTerraWorldGiTexturedRasterScene(scene,2);
 const samples=[{position:[0,0,.05],normal:[0,0,1]},{position:[0,-.583,.95],normal:[0,0,-1]}] as const;
 const records=prepareWorldGiTexturedReceiverRecords(scene,raster,samples);
 assert.deepEqual([records[10],records[38]],[0,1]);
 assert.doesNotThrow(()=>validateWorldGiMaterialBatches(uv.geometry,records,[1,0]));
 assert.throws(()=>validateWorldGiMaterialBatches(uv.geometry,records,[0]),/coverage/);
 assert.throws(()=>validateWorldGiMaterialBatches(uv.geometry,records,[0,0]),/duplicate/);
});

test('36-float receiver manifest preserves stride, coverage and caps',()=>{
 const geometry=new Uint32Array([0,0,0,1,3,0,0,0,1,0,0,1,3,1,0,0]),records=new Float32Array(72);
 records[10]=0;records[46]=1;assert.doesNotThrow(()=>validateWorldGiMaterialBatches(geometry,records,[0,1],36));
 records[46]=2;assert.throws(()=>validateWorldGiMaterialBatches(geometry,records,[0,1],36),/coverage/);
 assert.throws(()=>validateWorldGiMaterialBatches(geometry,new Float32Array(37),[0,1],36),/manifest/);
 assert.throws(()=>validateWorldGiMaterialBatches(geometry,new Float32Array(36*129),[0,1],36),/manifest/);
 assert.throws(()=>validateWorldGiMaterialBatches(geometry,records,[0,1],32 as 36),/manifest/);
});

test('donor material control preserves receiver geometry, UV and material',()=>{
 const opts={textureHandling:'external',textureTransformHandling:'external'} as const;
 const a=parseStaticSceneGLB(worldGiTexturedFixture(undefined,{donorMaterial:true}),undefined,opts);
 const b=parseStaticSceneGLB(worldGiTexturedFixture(),undefined,opts);
 assert.deepEqual(a.primitives.map(p=>[...p.positions]),b.primitives.map(p=>[...p.positions]));
 assert.deepEqual(a.primitives.map(p=>[...p.attributes.TEXCOORD_0!.values]),b.primitives.map(p=>[...p.attributes.TEXCOORD_0!.values]));
 assert.deepEqual(a.materials[0],b.materials[0]);assert.deepEqual(a.primitives.map(p=>p.materialIndex),[0,1]);assert.deepEqual(b.primitives.map(p=>p.materialIndex),[0,0]);
});
