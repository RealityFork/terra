import test from 'node:test';
import assert from 'node:assert/strict';
import {createWorldGiSceneSource,createWorldGiMaskSceneSource,type WorldGiSourceDraw} from '../src/terra/gi/world/geometry/world-gi-bvh-scene-adapter.ts';
import {snapshotWorldGiScene} from '../src/terra/gi/world/geometry/world-gi-bvh-scene-snapshot.ts';
import type {StaticPrimitive} from '../src/terra/gltf/gltf-static-mesh.ts';
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
const primitive=():StaticPrimitive=>({meshIndex:2,primitiveIndex:5,mode:4,positions:new Float32Array([0,0,0,1,0,0,0,1,0]),normals:null,
 indices:new Uint32Array([0,1,2]),attributes:{},materialIndex:3});
const draw=(p:StaticPrimitive,id:number,alphaMode:WorldGiSourceDraw['alphaMode']='OPAQUE'):WorldGiSourceDraw=>
 ({primitive:p,instanceId:id,model:identity(),materialId:3,doubleSided:true,alphaMode});
test('actual draw mapping preserves primitive identity, mirrored model, and excludes BLEND only from GI',async()=>{
 const p=primitive(),m=identity();m[0]=-2;m[12]=5;
 const draws=[draw(p,11),{...draw(p,12),model:m},draw(primitive(),13,'BLEND')];
 const view=createWorldGiSceneSource(draws);
 assert.equal(view.geometries.length,1);assert.equal(view.instances.length,2);assert.equal(view.excludedBlendDraws,1);
 assert.equal(view.geometries[0]!.primitiveId,5);assert.equal(view.geometries[0]!.materialId,3);
 assert.equal(view.instances[1]!.instanceId,12);assert.equal(view.instances[1]!.model[0],-2);assert.equal(view.instances[1]!.inverseModel[0],-.5);
 m[12]=99;assert.equal(view.instances[1]!.model[12],5);
 const before=[...p.positions],out=await snapshotWorldGiScene(view,{maxBytes:100000,maxTriangles:10,maxInstances:10,maxNodeBufferBytes:100000},{
  isCurrent:()=>true,reserve:()=>({release(){}}),yieldTurn:async()=>{}});
 assert.deepEqual([...p.positions],before);assert.notEqual(out.input.geometries[0]!.positions.buffer,p.positions.buffer);
});
test('alpha-aware manifest preserves every opaque and MASK geometry while excluding BLEND',()=>{
 const opaque=primitive(),mask=primitive(),blend=primitive();
 const draws=[draw(opaque,1),draw(mask,2,'MASK'),draw(mask,3,'MASK'),draw(blend,4,'BLEND')];
 const {source,manifest}=createWorldGiMaskSceneSource(draws);
 assert.equal(source.maskDraws,2);assert.equal(source.excludedBlendDraws,1);assert.equal(source.instances.length,3);
 assert.deepEqual(manifest.map(x=>x.alphaMode),['OPAQUE','MASK']);
 assert.equal(manifest[0]!.primitive,opaque);assert.equal(manifest[1]!.primitive,mask);
 assert.equal(source.geometries[1]!.positions,mask.positions);
 assert.throws(()=>createWorldGiMaskSceneSource([draw(mask,1),draw(mask,2,'MASK')]),/inconsistent/);
});
test('MASK, inconsistent material, duplicate draw and singular model fail closed',()=>{
 const p=primitive();
 assert.throws(()=>createWorldGiSceneSource([draw(p,1,'MASK')]),/MASK/);
 assert.throws(()=>createWorldGiSceneSource([draw(p,1),{...draw(p,2),materialId:4}]),/inconsistent/);
 assert.throws(()=>createWorldGiSceneSource([draw(p,1),draw(p,1)]),/duplicate/);
 const m=identity();m[0]=0;assert.throws(()=>createWorldGiSceneSource([{...draw(p,1),model:m}]),/singular/);
 assert.throws(()=>createWorldGiSceneSource([draw(p,1,'BLEND')]),/no opaque/);
});
