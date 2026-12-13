import { Node, type TerraProgrammaticSceneInput } from '../src/terra/index.ts';

/** Two instances of one mesh, with two materials and an independently movable point light. */
export function programmaticGpuFixture(parentY=0,lightX=0):TerraProgrammaticSceneInput {
 const parent=new Node('parent',new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,parentY,0,1]));
 const child=(x:number)=>new Node('panel',new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, x,0,0,1]));
 const left=child(-.65),right=child(.65);parent.add(left).add(right);
 const light=new Node('point',new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, lightX,1,2,1]));
 return {roots:[parent,light],meshes:[{
  positions:new Float32Array([-.45,-.45,0,.45,-.45,0,.45,.45,0,-.45,.45,0]),
  normals:new Float32Array([0,0,1,0,0,1,0,0,1,0,0,1]),indices:new Uint32Array([0,1,2,0,2,3]),
 }],materials:[
  {pbrMetallicRoughness:{baseColorFactor:[.8,.15,.08,1],metallicFactor:0,roughnessFactor:1}},
  {pbrMetallicRoughness:{baseColorFactor:[.08,.35,.8,1],metallicFactor:0,roughnessFactor:1}},
 ],meshBindings:[{node:left,meshIndex:0,materialIndex:0},{node:right,meshIndex:0,materialIndex:1}],
 lights:[{node:light,kind:'point',color:[1,1,1],intensity:10}]};
}
