import { intersectWorldGiTriangle, type WorldGiVec3, type WorldGiHit } from '../../../src/terra/gi/world/world-gi-triangle.ts';
import type { WorldGiBvhSnapshot } from '../../../src/terra/gi/world/geometry/world-gi-bvh-builder.ts';

export interface WorldGiBvhOracleHit extends WorldGiHit {readonly instanceId:number;readonly geometryId:number;readonly triangleId:number}
const MAX_ORACLE_TRIANGLE_INSTANCES=65536;
function transform(m:Float32Array,x:number,y:number,z:number):WorldGiVec3{
 return [m[0]!*x+m[4]!*y+m[8]!*z+m[12]!,m[1]!*x+m[5]!*y+m[9]!*z+m[13]!,m[2]!*x+m[6]!*y+m[10]!*z+m[14]!];
}
function determinant(m:Float32Array):number{
 return m[0]!*(m[5]!*m[10]!-m[9]!*m[6]!)-m[4]!*(m[1]!*m[10]!-m[9]!*m[2]!)+m[8]!*(m[1]!*m[6]!-m[5]!*m[2]!);
}
/** Independent bounded brute-force world triangle oracle, not a BVH traversal. */
export function traceWorldGiBruteForce(snapshot:WorldGiBvhSnapshot,origin:WorldGiVec3,direction:WorldGiVec3,minDistance:number,maxDistance:number):WorldGiBvhOracleHit|null{
 const byId=new Map(snapshot.geometries.map(g=>[g.geometryId,g]));let total=0;
 for(const instance of snapshot.instances){const g=byId.get(instance.geometryId);if(!g)throw Error('Missing world GI geometry');total+=g.triangleCount;if(total>MAX_ORACLE_TRIANGLE_INSTANCES)throw Error('Oracle triangle-instance cap exceeded');}
 let nearest:WorldGiBvhOracleHit|null=null;
 for(const instance of snapshot.instances){
  const geometry=byId.get(instance.geometryId)!,positions=geometry.positions,indices=geometry.indices,m=instance.model;
  const mirrored=determinant(m)<0;
  for(let id=0;id<geometry.triangleCount;id++){
   const point=(n:number)=>{const i=indices[id*3+n]!;if(i*4+2>=positions.length)throw Error('Invalid geometry index');
    return transform(m,positions[i*4]!,positions[i*4+1]!,positions[i*4+2]!);};
   const hit=intersectWorldGiTriangle(origin,direction,{p0:point(0),p1:point(1),p2:point(2),
    materialId:geometry.materialId,primitiveId:geometry.primitiveId,doubleSided:geometry.doubleSided,mirrored},minDistance,nearest?.distance??maxDistance);
   if(hit && (!nearest||hit.distance<nearest.distance))nearest={...hit,instanceId:instance.instanceId,geometryId:geometry.geometryId,triangleId:id};
  }
 }
 return nearest;
}
