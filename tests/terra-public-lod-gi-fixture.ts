import { Node, type TerraProgrammaticSceneInput } from '../src/terra/index.ts';

/** Two small diffuse grids and two offset donors; black source-only triangle is an optional blocker. */
export function lodGiFixture(blocker=true): TerraProgrammaticSceneInput {
 const positions:number[]=[],normals:number[]=[],indices:number[]=[],side=4;
 for(let y=0;y<side;y++)for(let x=0;x<side;x++){
  positions.push(-1.7+3.4*x/(side-1),-1.7+3.4*y/(side-1),0);normals.push(0,0,1);
 }
 for(let y=0;y<side-1;y++)for(let x=0;x<side-1;x++){
  const a=y*side+x,b=a+1,d=a+side,c=d+1;indices.push(a,b,c,a,c,d);
 }
 const translate=(x:number,y:number,z:number)=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,x,y,z,1]);
 const left=new Node('receiver left',translate(-2.5,0,-18)),right=new Node('receiver right',translate(2.5,0,-18));
 const donorLeft=new Node('donor left',translate(-2.5,0,-18)),donorRight=new Node('donor right',translate(2.5,0,-18));
 const block=new Node('source-only blocker');
 const light=new Node('point light',translate(-1,0,-17));
 const material={pbrMetallicRoughness:{baseColorFactor:[.8,.7,.6,1] as const,metallicFactor:0,roughnessFactor:.9}};
 return {roots:[left,right,donorLeft,donorRight,light,...(blocker?[block]:[])],meshes:[
  {positions:new Float32Array(positions),normals:new Float32Array(normals),indices:new Uint32Array(indices)},
  {positions:new Float32Array([.5,-1,2,2.5,-1,2,2.5,1,2,.5,1,2]),normals:new Float32Array([0,0,-1,0,0,-1,0,0,-1,0,0,-1]),indices:new Uint32Array([0,2,1,0,3,2])},
  {positions:new Float32Array([-2.2,-.7,-17,-1.2,-.7,-17,-1.7,.9,-17]),normals:new Float32Array([0,0,1,0,0,1,0,0,1]),indices:new Uint32Array([0,1,2])},
 ],materials:[material,{pbrMetallicRoughness:{baseColorFactor:[0,0,0,1],metallicFactor:0,roughnessFactor:1}}],
 meshBindings:[{node:left,meshIndex:0,materialIndex:0},{node:right,meshIndex:0,materialIndex:0},
  {node:donorLeft,meshIndex:1,materialIndex:0},{node:donorRight,meshIndex:1,materialIndex:0},
  ...(blocker?[{node:block,meshIndex:2,materialIndex:1}]:[])],lights:[{node:light,kind:'point',color:[1,1,1],intensity:2}]};
}
