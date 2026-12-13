import { Node, type TerraProgrammaticSceneInput } from '../src/terra/index.ts';

/** Shared receivers in far, culled, near, near order; donors and black blocker are source-only. */
export function compactLodGiFixture(blocker=true): TerraProgrammaticSceneInput {
 const positions:number[]=[],normals:number[]=[],indices:number[]=[],columns=4,rows=3;
 for(let y=0;y<rows;y++)for(let x=0;x<columns;x++){
  positions.push(-.8+1.6*x/(columns-1),-.8+.8*y,0);normals.push(0,0,1);
 }
 for(let y=0;y<rows-1;y++)for(let x=0;x<columns-1;x++){
  const a=y*columns+x,b=a+1,d=a+columns,c=d+1;indices.push(a,b,c,a,c,d);
 }
 const matrix=(x:number,z:number)=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,x,0,z,1]);
 // Second instance is fully behind the near plane; offscreen alone is fail-open.
 const coords=[{x:0,z:-24},{x:60,z:10},{x:-2,z:-10},{x:2,z:-10}];
 const receivers=coords.map((p,i)=>new Node('receiver '+i,matrix(p.x,p.z)));
 const donors=coords.map((p,i)=>new Node('donor '+i,matrix(p.x,p.z)));
 const obstacle=new Node('black blocker');
 const lights=[new Node('far point',matrix(.5,-23.5)),new Node('left point',matrix(-1.5,-9.5)),new Node('right point',matrix(2.5,-9.5))];
 return {roots:[...receivers,...donors,...lights,...(blocker?[obstacle]:[])],meshes:[
  {positions:new Float32Array(positions),normals:new Float32Array(normals),indices:new Uint32Array(indices)},
  {positions:new Float32Array([.15,-.7,1,.95,-.7,1,.95,.7,1,.15,.7,1]),
   normals:new Float32Array([0,0,-1,0,0,-1,0,0,-1,0,0,-1]),indices:new Uint32Array([0,2,1,0,3,2])},
  {positions:new Float32Array([-1.65,-.6,-9.5,-1.05,-.6,-9.5,-1.35,.6,-9.5]),
   normals:new Float32Array([0,0,1,0,0,1,0,0,1]),indices:new Uint32Array([0,1,2])},
 ],materials:[
  {pbrMetallicRoughness:{baseColorFactor:[.8,.7,.6,1],metallicFactor:0,roughnessFactor:.9}},
  {pbrMetallicRoughness:{baseColorFactor:[0,0,0,1],metallicFactor:0,roughnessFactor:1}},
 ],meshBindings:[
  ...receivers.map(node=>({node,meshIndex:0,materialIndex:0})),
  ...donors.map(node=>({node,meshIndex:1,materialIndex:0})),
  ...(blocker?[{node:obstacle,meshIndex:2,materialIndex:1}]:[]),
 ],lights:lights.map(node=>({node,kind:'point' as const,color:[1,1,1] as const,intensity:2}))};
}
