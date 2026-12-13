import { Node, type TerraProgrammaticSceneInput } from '../src/terra/index.ts';

/** A planar receiver and an elevated caster; mirrored/back-facing caster variants share bounds. */
export function programmaticShadowFixture(variant:'front'|'mirrored-double'|'front-off'|'mirrored-off'='front'):TerraProgrammaticSceneInput{
 const mirrored=variant.startsWith('mirrored'),off=variant.endsWith('off');
 const receiver=new Node('receiver'),caster=new Node('caster',new Float32Array([mirrored?-1:1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]));
 const light=new Node('scene point',new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,1,3,1]));
 const positions=new Float32Array([-.4,-.3,.5, .4,-.3,.5, .4,.3,.5, -.4,.3,.5]);
 const base=[0,1,2,0,2,3],reverse=[0,2,1,0,3,2];
 // Reverse the caster winding for the same-fit single-sided no-caster control.
 const useReverse=off;
 return {roots:[receiver,caster,light],meshes:[
  {positions:new Float32Array([-1.5,-1.5,0,1.5,-1.5,0,1.5,1.5,0,-1.5,1.5,0]),
   normals:new Float32Array([0,0,1,0,0,1,0,0,1,0,0,1]),indices:new Uint32Array(base)},
  {positions,normals:new Float32Array([0,0,1,0,0,1,0,0,1,0,0,1]),indices:new Uint32Array(useReverse?reverse:base)},
 ],materials:[
  {pbrMetallicRoughness:{baseColorFactor:[.7,.7,.7,1],metallicFactor:0,roughnessFactor:1}},
  {pbrMetallicRoughness:{baseColorFactor:[.8,.15,.08,1],metallicFactor:0,roughnessFactor:1},doubleSided:mirrored&&!off},
 ],meshBindings:[{node:receiver,meshIndex:0,materialIndex:0},{node:caster,meshIndex:1,materialIndex:1}],
 lights:[{node:light,kind:'point',color:[1,1,1],intensity:8}]};
}
