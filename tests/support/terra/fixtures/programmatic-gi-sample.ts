import { Node, type TerraProgrammaticSceneInput, type TerraStaticGlbRenderer } from '../../../../src/terra/index.ts';

/** Atomically move or reset the known sample surfaces, leaving light and materials alone. */
export async function updateExampleGiSurfaces(target: Pick<TerraStaticGlbRenderer, 'getProgrammaticSceneState' | 'updateProgrammaticScene'>, moved: boolean): Promise<void> {
 const state=target.getProgrammaticSceneState();
 if(!state || !state.nodes.some(node=>node.nodeIndex===0 && node.parentIndex===null) ||
    !state.nodes.some(node=>node.nodeIndex===1 && node.parentIndex===null))
   throw new Error('Programmatic GI surfaces are unavailable');
 const matrix=(x:number)=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,x,0,0,1]);
 await target.updateProgrammaticScene({sceneGeneration:state.sceneGeneration,nodes:[
  {nodeIndex:0,localMatrix:matrix(moved ? .2 : 0)},{nodeIndex:1,localMatrix:matrix(moved ? -.5 : 0)},
 ]});
}

/** Four static diffuse triangles: a receiver and an offset, facing bounce donor. */
export function programmaticGiSample(): TerraProgrammaticSceneInput {
 const receiver=new Node('GI receiver'),donor=new Node('GI donor');
 const light=new Node('Point light',new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,1.5,0,1,1]));
 return {roots:[receiver,donor,light],meshes:[
  {positions:new Float32Array([-2,-2,0,2,-2,0,2,2,0,-2,2,0]),
   normals:new Float32Array([0,0,1,0,0,1,0,0,1,0,0,1]),indices:new Uint32Array([0,1,2,0,2,3])},
  {positions:new Float32Array([.5,-1,2,2.5,-1,2,2.5,1,2,.5,1,2]),
   normals:new Float32Array([0,0,-1,0,0,-1,0,0,-1,0,0,-1]),indices:new Uint32Array([0,2,1,0,3,2])},
 ],materials:[{pbrMetallicRoughness:{baseColorFactor:[.8,.7,.6,1],metallicFactor:0,roughnessFactor:.9}}],
 meshBindings:[{node:receiver,meshIndex:0,materialIndex:0},{node:donor,meshIndex:1,materialIndex:0}],
 lights:[{node:light,kind:'point',color:[1,1,1],intensity:2}]};
}
