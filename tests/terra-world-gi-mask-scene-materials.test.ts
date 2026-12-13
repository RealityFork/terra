import test from 'node:test';
import assert from 'node:assert/strict';
import {createWorldGiMaskSceneSource,type WorldGiSourceDraw} from '../src/terra/gi/world/geometry/world-gi-bvh-scene-adapter.ts';
import {createWorldGiMaskMaterialResolver} from '../src/terra/gi/world/world-gi-mask-scene-materials.ts';
import type {StaticPrimitive,StaticMaterial} from '../src/terra/gltf/gltf-static-mesh.ts';
import type {WorldGiTriangleRange} from '../src/terra/gi/world/geometry/world-gi-bvh-ranges.ts';
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
function make(){
 const uv=new Float64Array([0,0,1,0,0,1]);
 const primitive:StaticPrimitive={meshIndex:0,primitiveIndex:0,mode:4,positions:new Float32Array([0,0,0,1,0,0,0,1,0]),normals:null,
  indices:new Uint32Array([0,1,2]),attributes:{TEXCOORD_0:{values:uv,count:3,componentsPerElement:2,componentType:5126,normalized:false}},materialIndex:0};
 const draw:WorldGiSourceDraw={primitive,instanceId:0,model:identity(),materialId:0,doubleSided:false,alphaMode:'MASK'};
 const material:StaticMaterial={baseColorFactor:new Float32Array([1,1,1,.8]),metallicFactor:0,roughnessFactor:1,emissiveFactor:new Float32Array(3),
  alphaMode:'MASK',alphaCutoff:.5,doubleSided:false,textureInfos:{baseColor:{index:2},metallicRoughness:null,normal:null,occlusion:null,emissive:null}};
 const {source,manifest}=createWorldGiMaskSceneSource([draw]),textureView={} as GPUTextureView,sampler={} as GPUSampler;
 const args={source,manifest,materials:[material],generation:3,uncertaintyBand:.01,textureForMaterial:(id:number,index:number|null)=>{
  assert.equal(id,0);assert.equal(index,2);return {textureView,sampler};}};
 const range={geometry:source.geometries[0]} as WorldGiTriangleRange;
 return {args,range,primitive,material,uv,textureView,sampler};
}
test('MASK material resolver binds original primitive UV and exact scene material/texture',()=>{
 const x=make(),resolve=createWorldGiMaskMaterialResolver(x.args),value=resolve(x.range,3);
 assert.equal(value.uv0,x.uv);assert.equal(value.mode,'MASK');assert.equal(value.textureView,x.textureView);
 assert.equal(value.factorAlpha,Math.fround(.8));assert.throws(()=>resolve(x.range,4),/changed/);
 const wrong={...x.range,geometry:{...x.range.geometry}};assert.throws(()=>resolve(wrong,3),/changed/);
});
test('MASK resolver fails closed on missing UV, texture transforms or unavailable views',()=>{
 const a=make();delete a.primitive.attributes.TEXCOORD_0;assert.throws(()=>createWorldGiMaskMaterialResolver(a.args),/TEXCOORD/);
 const b=make();b.material.textureInfos!.baseColor={index:2,extensions:{KHR_texture_transform:{}}};
 assert.throws(()=>createWorldGiMaskMaterialResolver(b.args),/unsupported/);
 const c=make();assert.throws(()=>createWorldGiMaskMaterialResolver({...c.args,textureForMaterial:()=>({textureView:null as never,sampler:c.sampler})}),/unavailable/);
});
