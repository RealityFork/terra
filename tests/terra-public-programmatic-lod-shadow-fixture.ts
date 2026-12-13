import { Node, type TerraProgrammaticSceneInput } from '../src/terra/index.ts';
import { programmaticLodFixture } from './terra-public-programmatic-lod-fixture.ts';

/** A raised source caster attached to the left grid; reverse winding yields a same-fit no-caster control. */
export function programmaticLodShadowFixture(off=false):TerraProgrammaticSceneInput {
 const source=programmaticLodFixture(),left=source.roots[0]!;
 const caster=new Node('raised caster',new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,.5,1]));left.add(caster);
 const mesh={positions:new Float32Array([-1,-1,0,1,-1,0,1,1,0,-1,1,0]),
  normals:new Float32Array([0,0,1,0,0,1,0,0,1,0,0,1]),
  indices:new Uint32Array(off?[0,2,1,0,3,2]:[0,1,2,0,2,3])};
 return {...source,meshes:[...source.meshes,mesh],
  materials:[...source.materials,{pbrMetallicRoughness:{baseColorFactor:[.75,.75,.1,1],metallicFactor:0,roughnessFactor:1}}],
  meshBindings:[...source.meshBindings,{node:caster,meshIndex:source.meshes.length,materialIndex:source.materials.length}]};
}
