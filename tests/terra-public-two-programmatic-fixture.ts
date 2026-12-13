import { Node, type TerraProgrammaticSceneInput } from '../src/terra/index.ts';
import { programmaticGpuFixture } from './terra-public-programmatic-fixture.ts';

export function twoProgrammaticSceneA(): TerraProgrammaticSceneInput { return programmaticGpuFixture(); }

/** Two different meshes under a parent and a separate directional light. */
export function twoProgrammaticSceneB(): TerraProgrammaticSceneInput {
 const root=new Node('B parent'),upper=new Node('B triangle',new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,.5,0,1]));
 const lower=new Node('B rectangle',new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,-.5,0,1]));
 const light=new Node('B directional');root.add(upper).add(lower);
 return {roots:[root,light],meshes:[
  {positions:new Float32Array([-.7,-.3,0,.7,-.3,0,0,.4,0]),normals:new Float32Array([0,0,1,0,0,1,0,0,1]),indices:new Uint32Array([0,1,2])},
  {positions:new Float32Array([-.65,-.25,0,.65,-.25,0,.65,.25,0,-.65,.25,0]),normals:new Float32Array([0,0,1,0,0,1,0,0,1,0,0,1]),indices:new Uint32Array([0,1,2,0,2,3])},
 ],materials:[{pbrMetallicRoughness:{baseColorFactor:[.05,.8,.2,1],metallicFactor:0,roughnessFactor:.8}},
  {pbrMetallicRoughness:{baseColorFactor:[.9,.65,.05,1],metallicFactor:0,roughnessFactor:.8}}],
 meshBindings:[{node:upper,meshIndex:0,materialIndex:0},{node:lower,meshIndex:1,materialIndex:1}],
 lights:[{node:light,kind:'directional',color:[1,1,1],intensity:2}]};
}
