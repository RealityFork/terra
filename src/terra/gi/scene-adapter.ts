import type {TexturedSceneGLB} from '../gltf/gltf-textured-scene.ts';
import type {StaticPrimitive} from '../gltf/gltf-static-mesh.ts';
import type {GltfMaterialDescriptor} from '../gltf/materials/gltf-materials.ts';

/** One primitive of one mesh instance, with positions transformed to world
 * space. Source data remains available for material/normal/UV interpolation.
 * IDs refer to original triangles and remain stable within this extraction. */
export interface GiSourcePrimitive {
 readonly meshInstanceIndex:number;
 readonly nodeIndex:number;
 readonly source:StaticPrimitive;
 readonly material:GltfMaterialDescriptor;
 readonly worldMatrix:Float32Array;
 readonly positions:Float32Array;
 /** Winding is flipped for negative-determinant world transforms. */
 readonly indices:Uint32Array;
 readonly triangleIds:Uint32Array;
 readonly windingFlipped:boolean;
}
export interface GiSourceScene {
 readonly primitives:readonly GiSourcePrimitive[];
 readonly triangleCount:number;
 /** Packed geometry only; excludes retained source scene and JS overhead. */
 readonly packedGeometryBytes:number;
}

/** Extract without replacing textured/PBR materials by flat approximations.
 * The result borrows source primitives and material descriptors: the caller
 * must retain the imported scene and its image resources until baking ends. */
export function extractStaticGeometry(scene:Pick<TexturedSceneGLB,'scene'|'primitives'|'materialDescriptors'>,
 options:{maxTriangles?:number;maxPackedBytes?:number;worldOffset?:readonly [number,number,number]}={}):GiSourceScene {
 const maxTriangles=options.maxTriangles??1_000_000,maxPackedBytes=options.maxPackedBytes??256*1024*1024;
 if(!scene||!Number.isSafeInteger(maxTriangles)||maxTriangles<1||!Number.isSafeInteger(maxPackedBytes)||maxPackedBytes<1)
  throw new RangeError('invalid static GI extraction budget');
 const [offsetX,offsetY,offsetZ]=options.worldOffset??[0,0,0];
 const byMesh=new Map<number,StaticPrimitive[]>();
 for(const p of scene.primitives){const list=byMesh.get(p.meshIndex)??[];list.push(p);byMesh.set(p.meshIndex,list);}
 let triangleCount=0,packedGeometryBytes=0;
 const primitives:GiSourcePrimitive[]=[];
 for(let instanceIndex=0;instanceIndex<scene.scene.meshInstances.length;instanceIndex++){
  const instance=scene.scene.meshInstances[instanceIndex]!,matrix=instance.node.worldMatrix;
  if(matrix.length!==16||!Array.from(matrix).every(Number.isFinite)||
   Math.abs(matrix[3]!)>1e-8||Math.abs(matrix[7]!)>1e-8||Math.abs(matrix[11]!)>1e-8||Math.abs(matrix[15]!-1)>1e-8)
   throw new Error('GI mesh instance requires a finite affine world matrix');
  const det=matrix[0]!*(matrix[5]!*matrix[10]!-matrix[6]!*matrix[9]!)
   -matrix[4]!*(matrix[1]!*matrix[10]!-matrix[2]!*matrix[9]!)
   +matrix[8]!*(matrix[1]!*matrix[6]!-matrix[2]!*matrix[5]!);
  if(!Number.isFinite(det)||Math.abs(det)<1e-12)throw new Error('GI mesh instance has singular world transform');
  for(const source of byMesh.get(instance.meshIndex)??[]){
   if(source.mode!==4||source.positions.length%3||source.indices.length%3||
    source.indices.some(i=>i>=source.positions.length/3))throw new Error('invalid GI source primitive');
   const count=source.indices.length/3;
   if(triangleCount+count>maxTriangles||triangleCount+count>0xffffffff)throw new RangeError('GI triangle budget exceeded');
   const bytes=source.positions.byteLength+source.indices.byteLength+count*4;
   if(packedGeometryBytes+bytes>maxPackedBytes)throw new RangeError('GI geometry budget exceeded');
   const material=source.materialIndex===undefined?scene.materialDescriptors.defaultMaterial:scene.materialDescriptors.materials[source.materialIndex];
   if(!material)throw new Error('GI primitive references missing material');
   const positions=new Float32Array(source.positions.length);
   for(let i=0;i<source.positions.length;i+=3){
    const x=source.positions[i]!,y=source.positions[i+1]!,z=source.positions[i+2]!;
    positions[i]=matrix[0]!*x+matrix[4]!*y+matrix[8]!*z+matrix[12]!+offsetX;
    positions[i+1]=matrix[1]!*x+matrix[5]!*y+matrix[9]!*z+matrix[13]!+offsetY;
    positions[i+2]=matrix[2]!*x+matrix[6]!*y+matrix[10]!*z+matrix[14]!+offsetZ;
   }
   if(!positions.every(Number.isFinite))throw new Error('GI world coordinates are not finite');
   const indices=source.indices.slice(),flipped=det<0;
   if(flipped)for(let i=0;i<indices.length;i+=3){const t=indices[i+1]!;indices[i+1]=indices[i+2]!;indices[i+2]=t;}
   const triangleIds=new Uint32Array(count);for(let i=0;i<count;i++)triangleIds[i]=triangleCount+i;
   const worldMatrix=new Float32Array(matrix);
   worldMatrix[12]=worldMatrix[12]!+offsetX;worldMatrix[13]=worldMatrix[13]!+offsetY;worldMatrix[14]=worldMatrix[14]!+offsetZ;
   primitives.push({meshInstanceIndex:instanceIndex,nodeIndex:instance.nodeIndex,source,material,
    worldMatrix,positions,indices,triangleIds,windingFlipped:flipped});
   triangleCount+=count;packedGeometryBytes+=bytes;
  }
 }
 if(!triangleCount)throw new Error('GI scene contains no triangles');
 return {primitives,triangleCount,packedGeometryBytes};
}
