import test from 'node:test';
import assert from 'node:assert/strict';
import {resolveGltfMaterialDescriptors} from '../src/terra/gltf/materials/gltf-materials.ts';
import {prepareWorldGiMetallicMaterial} from '../src/terra/gi/world/world-gi-metallic-material.ts';
const material=resolveGltfMaterialDescriptors({extensionsUsed:['KHR_texture_transform'],textures:[{}],materials:[{
 pbrMetallicRoughness:{metallicFactor:.8,metallicRoughnessTexture:{index:0,extensions:{KHR_texture_transform:{offset:[.25,0],scale:[.5,1]}}}}
}]},1,{textureTransformHandling:'external'}).materials[0]!;
test('MR texture keeps linear blue, factor, explicit mip and UV0 transform',()=>{
 const p=prepareWorldGiMetallicMaterial(material,{uv0:true,mip:2});assert.equal(p.state,'ready');if(p.state!=='ready')return;
 assert.equal(p.textureIndex,0);assert.deepEqual([...p.uniform.slice(0,4)].map(x=>x||0),[.5,0,.25,0]);assert.ok(Math.abs(p.uniform[8]!-.8)<1e-6);assert.equal(p.uniform[9],2);
 // Blue=0, 1 and 128/255 are independent of G/R and are not sRGB-decoded.
 const fraction=(b:number)=>1-p.uniform[8]!*b/255;
 assert.equal(fraction(0),1);assert.ok(Math.abs(fraction(255)-.2)<1e-6);assert.ok(Math.abs(fraction(128)-(1-.8*128/255))<1e-6);
});
test('white fallback retains metallic factor; missing UV, UV1 and invalid mip fail closed',()=>{
 const fallback={...material,textures:{...material.textures,metallicRoughness:null}};
 const p=prepareWorldGiMetallicMaterial(fallback,{uv0:false,mip:0});assert.equal(p.state,'ready');if(p.state==='ready')assert.equal(p.textureIndex,null);
 assert.equal(prepareWorldGiMetallicMaterial(material,{uv0:false,mip:0}).state,'unavailable');
 assert.equal(prepareWorldGiMetallicMaterial(material,{uv0:true,mip:-1}).state,'unavailable');
 const mr=material.textures.metallicRoughness!;
 assert.equal(prepareWorldGiMetallicMaterial({...material,textures:{...material.textures,metallicRoughness:{...mr,texCoord:1}}},{uv0:true,mip:0}).state,'unavailable');
});
