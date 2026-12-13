import { Node, type TerraProgrammaticSceneInput } from '../src/terra/index.ts';

/** Real programmatic grid shared by two instances plus an irreducible triangle. */
export function programmaticLodFixture(lightX=0,lightIntensity=150): TerraProgrammaticSceneInput {
 const size=12,positions:number[]=[],normals:number[]=[],indices:number[]=[];
 for(let y=0;y<size;y++)for(let x=0;x<size;x++){
  positions.push(x-(size-1)/2,y-(size-1)/2,0);normals.push(0,0,1);
 }
 for(let y=0;y<size-1;y++)for(let x=0;x<size-1;x++){
  const a=y*size+x,b=a+1,d=a+size,c=d+1;indices.push(a,b,c,a,c,d);
 }
 const transform=(x:number,y:number,scaleX:number)=>new Float32Array([scaleX,0,0,0,0,.65,0,0,0,0,1,0,x,y,-18,1]);
 const left=new Node('left',transform(-4,0,.65)),right=new Node('mirrored',transform(4,0,-.65));
 const single=new Node('source triangle',transform(0,4.5,.65));
 const light=new Node('point',new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,lightX,1,-12,1]));
 return {roots:[left,right,single,light],meshes:[
  {positions:new Float32Array(positions),normals:new Float32Array(normals),indices:new Uint32Array(indices)},
  {positions:new Float32Array([-.4,-.35,0,.4,-.35,0,0,.4,0]),normals:new Float32Array([0,0,1,0,0,1,0,0,1]),indices:new Uint32Array([0,1,2])}
 ],materials:[
  {pbrMetallicRoughness:{baseColorFactor:[.8,.18,.1,1],metallicFactor:0,roughnessFactor:.8}},
  {pbrMetallicRoughness:{baseColorFactor:[.1,.42,.8,1],metallicFactor:0,roughnessFactor:.8}},
  {pbrMetallicRoughness:{baseColorFactor:[.2,.8,.2,1],metallicFactor:0,roughnessFactor:.8}},
 ],meshBindings:[
  {node:left,meshIndex:0,materialIndex:0},{node:right,meshIndex:0,materialIndex:1},{node:single,meshIndex:1,materialIndex:2}
 ],lights:[{node:light,kind:'point',color:[1,1,1],intensity:lightIntensity}]};
}
