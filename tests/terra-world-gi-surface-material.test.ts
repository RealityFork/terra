import test from 'node:test';
import assert from 'node:assert/strict';
import {resolveGltfMaterialDescriptors} from '../src/terra/gltf/materials/gltf-materials.ts';
import {prepareWorldGiSurfaceMaterial} from '../src/terra/gi/world/world-gi-surface-material.ts';
const material=resolveGltfMaterialDescriptors({
 extensionsUsed:['KHR_texture_transform'],textures:[{},{}],materials:[{
  pbrMetallicRoughness:{baseColorFactor:[.5,.5,.5,1],baseColorTexture:{index:0,extensions:{KHR_texture_transform:{offset:[.5,0]}}}},
  emissiveFactor:[1,.5,.25],emissiveTexture:{index:1,texCoord:1}
 }]
},2,{textureTransformHandling:'external'}).materials[0]!;
const options={uv0:true,uv1:true,emissiveStrength:2,baseMip:0,emissiveMip:0};
test('prepares detached factor, UV override and transform values',()=>{
 const result=prepareWorldGiSurfaceMaterial(material,options);assert.equal(result.state,'ready');
 if(result.state!=='ready')return;
 assert.deepEqual(result.textureIndices,[0,1]);assert.equal(result.uniforms.length,28);
 assert.equal(result.uniforms[10],.5);assert.equal(result.uniforms[25],1);
 result.uniforms[0]=0;const again=prepareWorldGiSurfaceMaterial(material,options);
 assert.equal(again.state,'ready');if(again.state==='ready')assert.equal(again.uniforms[0],.5);
});
test('unsupported texture, UV, alpha and invalid values are unavailable',()=>{
 assert.equal(prepareWorldGiSurfaceMaterial(material,{...options,uv1:false}).state,'unavailable');
 assert.equal(prepareWorldGiSurfaceMaterial({...material,parameters:{...material.parameters,alphaMode:'BLEND'}},options).state,'unavailable');
 assert.equal(prepareWorldGiSurfaceMaterial({...material,textures:{...material.textures,emissive:null}},options).state,'unavailable');
 assert.equal(prepareWorldGiSurfaceMaterial(material,{...options,baseMip:-1}).state,'unavailable');
});
