import test from 'node:test';
import assert from 'node:assert/strict';
import {parseGLB} from '../src/terra/gltf/glb.ts';
import {resolveGltfMaterialDescriptors} from '../src/terra/gltf/materials/gltf-materials.ts';
import {publicSparseMultiMrFixture} from './terra-public-sparse-multi-mr-fixture.ts';
test('MR control preserves two distinct materials with shared linear metallic-roughness texture',()=>{
 const parsed=parseGLB(publicSparseMultiMrFixture(new Uint8Array([1,2,3,4]),new Uint8Array([5,6,7,8]),{receiverMetallic:0,donorMetallic:1}));
 const materials=resolveGltfMaterialDescriptors(parsed.json,2).materials;
 assert.equal(materials.length,2);assert.equal(materials[0]!.parameters.pbrMetallicRoughness.metallicFactor,0);
 assert.equal(materials[1]!.parameters.pbrMetallicRoughness.metallicFactor,1);
 for(const m of materials){assert.equal(m.textures.metallicRoughness?.index,1);assert.equal(m.textures.metallicRoughness?.colorSpace,'linear');assert.equal(m.textures.metallicRoughness?.texCoord,0);}
});
