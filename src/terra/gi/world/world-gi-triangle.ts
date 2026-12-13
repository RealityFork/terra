/**
 * World-space triangle intersection for a bounded software GI trace.
 * This primitive does not build an acceleration structure, evaluate textures,
 * resolve visibility through transparent geometry, or implement a cache.
 */
export type WorldGiVec3=readonly [number,number,number];
export interface WorldGiTriangle {
 readonly p0:WorldGiVec3; readonly p1:WorldGiVec3; readonly p2:WorldGiVec3;
 readonly materialId:number; readonly primitiveId:number;
 /** Same sidedness and determinant-sign convention as the raster draw. */
 readonly doubleSided:boolean; readonly mirrored:boolean;
}
export interface WorldGiHit {
 readonly distance:number; readonly barycentric:WorldGiVec3; readonly normal:WorldGiVec3;
 readonly materialId:number; readonly primitiveId:number;
}
const MAX_COORD=10000, EPS=1e-8;
const finite3=(v:readonly number[])=>Array.isArray(v)&&v.length===3&&v.every(x=>Number.isFinite(x)&&Math.abs(x)<=MAX_COORD);
const sub=(a:WorldGiVec3,b:WorldGiVec3):WorldGiVec3=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]];
const dot=(a:WorldGiVec3,b:WorldGiVec3)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const cross=(a:WorldGiVec3,b:WorldGiVec3):WorldGiVec3=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];

/** CPU numerical oracle; directions are normalized before distance calculation. */
export function intersectWorldGiTriangle(origin:WorldGiVec3,direction:WorldGiVec3,triangle:WorldGiTriangle,minDistance:number,maxDistance:number):WorldGiHit|null {
 if(!finite3(origin)||!finite3(direction)||!triangle||!finite3(triangle.p0)||!finite3(triangle.p1)||!finite3(triangle.p2)||
    !Number.isSafeInteger(triangle.materialId)||triangle.materialId<0||triangle.materialId>0xffffffff||
    !Number.isSafeInteger(triangle.primitiveId)||triangle.primitiveId<0||triangle.primitiveId>0xffffffff||
    typeof triangle.doubleSided!=='boolean'||typeof triangle.mirrored!=='boolean'||
    !Number.isFinite(minDistance)||minDistance<0||!Number.isFinite(maxDistance)||maxDistance<=minDistance||maxDistance>MAX_COORD)
  throw new RangeError('Invalid bounded world GI ray or triangle');
 const length=Math.hypot(...direction);if(!Number.isFinite(length)||length<EPS)throw new RangeError('World GI ray direction is zero');
 const ray=direction.map(v=>v/length) as unknown as WorldGiVec3;
 const e1=sub(triangle.p1,triangle.p0),e2=sub(triangle.p2,triangle.p0),p=cross(ray,e2),det=dot(e1,p);
 const facing=triangle.mirrored?-det:det;
 if(Math.abs(det)<EPS||(!triangle.doubleSided&&facing<=EPS))return null;
 const inv=1/det,tvec=sub(origin,triangle.p0),u=dot(tvec,p)*inv;
 if(u<0||u>1)return null;
 const q=cross(tvec,e1),v=dot(ray,q)*inv;if(v<0||u+v>1)return null;
 const distance=dot(e2,q)*inv;if(distance<minDistance||distance>maxDistance)return null;
 const raw=cross(e1,e2),nlen=Math.hypot(...raw);if(!Number.isFinite(nlen)||nlen<EPS)return null;
 let sign=triangle.mirrored?-1:1;
 if(triangle.doubleSided&&facing<0)sign=-sign;
 return {distance,barycentric:[1-u-v,u,v],normal:[sign*raw[0]/nlen,sign*raw[1]/nlen,sign*raw[2]/nlen],
  materialId:triangle.materialId,primitiveId:triangle.primitiveId};
}

/**
 * Narrow GPU primitive matching the CPU oracle. Caller provides validated finite
 * bounded points, a unit ray, ordered distance bounds and renderer-owned metadata.
 * Triangles/indices and acceleration remain caller-owned; no hardware RT is used.
 */
export const WORLD_GI_TRIANGLE_WGSL=/* wgsl */ `
struct TerraWorldTriangle {
 p0:vec4<f32>, p1:vec4<f32>, p2:vec4<f32>, flagsAndIds:vec4<u32>,
}
struct TerraWorldTriangleHit {
 valid:u32, materialId:u32, primitiveId:u32, _pad:u32,
 distance:f32, barycentric:vec3<f32>, normal:vec3<f32>,
}
fn terraWorldTriangleHit(origin:vec3<f32>, ray:vec3<f32>, tri:TerraWorldTriangle,
 minDistance:f32, maxDistance:f32) -> TerraWorldTriangleHit {
 var result:TerraWorldTriangleHit;
 let e1=tri.p1.xyz-tri.p0.xyz;let e2=tri.p2.xyz-tri.p0.xyz;
 let p=cross(ray,e2);let det=dot(e1,p);
 let mirrored=(tri.flagsAndIds.y & 2u)!=0u;let doubleSided=(tri.flagsAndIds.y & 1u)!=0u;
 let facing=select(det,-det,mirrored);
 if(abs(det)<1e-8 || (!doubleSided && facing<=1e-8)){return result;}
 let inv=1.0/det;let tvec=origin-tri.p0.xyz;let u=dot(tvec,p)*inv;
 if(u<0.0 || u>1.0){return result;}
 let q=cross(tvec,e1);let v=dot(ray,q)*inv;
 if(v<0.0 || u+v>1.0){return result;}
 let distance=dot(e2,q)*inv;
 if(distance<minDistance || distance>maxDistance){return result;}
 let raw=cross(e1,e2);let lengthSquared=dot(raw,raw);
 if(lengthSquared<1e-16){return result;}
 var sign=select(1.0,-1.0,mirrored);
 if(doubleSided && facing<0.0){sign= -sign;}
 result.valid=1u;result.materialId=tri.flagsAndIds.x;result.primitiveId=tri.flagsAndIds.z;
 result.distance=distance;result.barycentric=vec3<f32>(1.0-u-v,u,v);result.normal=sign*normalize(raw);
 return result;
}
`;
