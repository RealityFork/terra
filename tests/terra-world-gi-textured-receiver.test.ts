import test from 'node:test';
import assert from 'node:assert/strict';
import {parseStaticSceneGLB} from '../src/terra/gltf/gltf-static-scene.ts';
import {prepareTerraPatchGiPbrRasterScene,prepareTerraWorldGiTexturedRasterScene} from '../src/terra/gi/patch/patch-gi-pbr-raster.ts';
import {prepareViewerPatchGiScene,prepareViewerWorldGiTexturedGeometry} from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';
import {prepareWorldGiTexturedReceiverRecords} from '../src/terra/gi/world/world-gi-textured-receiver.ts';
import {worldGiTexturedFixture} from './terra-world-gi-textured-fixture.ts';
function setup(){
 const scene=parseStaticSceneGLB(worldGiTexturedFixture(),undefined,{textureHandling:'external',textureTransformHandling:'external'});
 const raster=prepareTerraWorldGiTexturedRasterScene(scene,2);
 const samples=[{position:[0,0,.05],normal:[0,0,1]},{position:[0,-.583,.95],normal:[0,0,-1]}] as const;
 return {scene,raster,samples};
}
test('receiver records preserve flat triangle order and actual glTF UV0 centroids',()=>{
 const {scene,raster,samples}=setup();
 const world=prepareViewerWorldGiTexturedGeometry(scene);assert.equal(world.patches.length,2);
 assert.ok(world.patches.every(p=>p.albedo.every(x=>x===0)));
 assert.throws(()=>prepareViewerPatchGiScene(scene),/textured/);
 assert.throws(()=>prepareTerraPatchGiPbrRasterScene(scene,2),/textured/);
 const records=prepareWorldGiTexturedReceiverRecords(scene,raster,samples);
 assert.equal(records.length,56);assert.equal(records[8],.125);assert.equal(records[28+8],.375);
 assert.ok(Math.abs(records[14]!-.8660254)<1e-6);
});
test('world-only geometry rejects UV1, missing UV, extra maps and metallic',()=>{
 const {scene}=setup(),material=scene.materials[0]!,infos=material.textureInfos!;
 const withMaterial=(m:typeof material)=>({...scene,materials:[m]});
 const cases=[
  withMaterial({...material,metallicFactor:1}),
  withMaterial({...material,textureInfos:{...infos,normal:{index:0}}}),
  withMaterial({...material,textureInfos:{...infos,baseColor:{...infos.baseColor!,extensions:{KHR_texture_transform:{texCoord:1}}}}}),
  {...scene,primitives:[{...scene.primitives[0]!,attributes:{}},...scene.primitives.slice(1)]}
 ];
 for(const input of cases){
  assert.throws(()=>prepareViewerWorldGiTexturedGeometry(input));
  assert.throws(()=>prepareTerraWorldGiTexturedRasterScene(input,2));
 }
});
test('missing UV and mismatched flat patch indices are rejected',()=>{
 const {scene,raster,samples}=setup();const first=scene.primitives[0]!;
 const absent={...scene,primitives:[{...first,attributes:{}},...scene.primitives.slice(1)]};
 assert.throws(()=>prepareWorldGiTexturedReceiverRecords(absent,raster,samples),/TEXCOORD_0/);
 const draw=raster.draws[0]!,patchIndices=draw.patchIndices.slice();patchIndices[0]=99;
 assert.throws(()=>prepareWorldGiTexturedReceiverRecords(scene,{...raster,draws:[{...draw,patchIndices},...raster.draws.slice(1)]},samples),/index mismatch/);
});
