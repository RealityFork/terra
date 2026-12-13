import test from 'node:test';
import assert from 'node:assert/strict';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import { selectedUvValidationFixture } from './terra-public-selected-uv-validation-fixture.ts';

test('all fixture variants pass strict mesh parsing and only intended malformed materials fail structural validation',()=>{
  for(const variant of ['valid','texture-off','negative-uv','bad-texture-index'] as const) {
    const bytes=selectedUvValidationFixture(variant);
    assert.doesNotThrow(()=>parseStaticGLB(bytes,{sceneHandling:'external',textureHandling:'external'}),variant);
    const doc=parseGLB(bytes).json;
    const resolve=()=>resolveGltfMaterialDescriptors(doc,2,{textureCoordinateHandling:'external'});
    if(variant==='valid'||variant==='texture-off')assert.doesNotThrow(resolve,variant);
    else assert.throws(resolve,variant==='negative-uv'?/non-negative safe integer/:/missing texture/,variant);
  }
});

test('multi-scene UV fixture has an embedded texture and valid but unsupported UV2 only in scene 1',()=>{
  const valid=parseGLB(selectedUvValidationFixture('valid'));
  const d=valid.json as Record<string,any>;
  assert.ok(valid.bin);assert.equal(d.images[1].mimeType,'image/png');
  assert.deepEqual(d.scenes.map((s:any)=>s.nodes),[[0],[1]]);
  assert.equal(d.meshes[d.nodes[0].mesh].primitives[0].material,0);
  assert.equal(d.meshes[d.nodes[1].mesh].primitives[0].material,1);
  assert.equal(d.materials[0].pbrMetallicRoughness.baseColorTexture.texCoord,0);
  assert.equal(d.materials[1].pbrMetallicRoughness.baseColorTexture.texCoord,2);
  assert.notEqual(d.meshes[1].primitives[0].attributes.TEXCOORD_2,undefined);
  const off=parseGLB(selectedUvValidationFixture('texture-off')).json as Record<string,any>;
  assert.equal(off.materials[0].pbrMetallicRoughness.baseColorTexture,undefined);
  for(const [variant,property,value] of [['negative-uv','texCoord',-1],['bad-texture-index','index',99]] as const){
    const invalid=parseGLB(selectedUvValidationFixture(variant)).json as Record<string,any>;
    assert.equal(invalid.materials[1].pbrMetallicRoughness.baseColorTexture[property],value);
  }
});
