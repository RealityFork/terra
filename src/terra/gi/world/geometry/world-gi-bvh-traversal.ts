import { WORLD_GI_TRIANGLE_WGSL } from '../world-gi-triangle.ts';

/**
 * Storage ABI for an indexed BLAS/TLAS snapshot:
 * nodes 32B {min.xyz,leftOrStart,max.xyz,rightOrCount}; order arrays contain
 * original triangle indices and snapshot-instance indices respectively.
 * geometry 32B = root,positionBase,indexBase,triangleCount,vertexCount,
 * materialId,primitiveId,doubleSided; instance 144B = model,inverse,metadata
 * (geometryIndex,instanceId,geometryId,reserved).
 * Input snapshots and all buffer sizes/contents must be independently validated.
 * Status 0=miss, 1=hit, 2=invalid/ambiguous; never treat 2 as visible sky.
 * This is bounded software traversal, not hardware RT or a production integration.
 */
export const WORLD_GI_BVH_TRAVERSAL_WGSL=WORLD_GI_TRIANGLE_WGSL+/* wgsl */ `
struct TerraWorldBvhNode { lo:vec3<f32>, left:u32, hi:vec3<f32>, right:u32 }
struct TerraWorldGeometry {
 root:u32, positionBase:u32, indexBase:u32, triangleCount:u32,
 vertexCount:u32, materialId:u32, primitiveId:u32, flags:u32,
}
struct TerraWorldInstance { model:mat4x4<f32>, inverseModel:mat4x4<f32>, info:vec4<u32> }
struct TerraWorldBvhHit {
 status:u32, instanceId:u32, geometryId:u32, primitiveId:u32,
 triangleId:u32, materialId:u32, _p0:u32, _p1:u32,
 distance:f32, barycentric:vec3<f32>, normal:vec3<f32>,
}
@group(0) @binding(0) var<storage,read> worldNodes:array<TerraWorldBvhNode>;
@group(0) @binding(1) var<storage,read> worldTriangleOrder:array<u32>;
@group(0) @binding(2) var<storage,read> worldInstanceOrder:array<u32>;
@group(0) @binding(3) var<storage,read> worldGeometries:array<TerraWorldGeometry>;
@group(0) @binding(4) var<storage,read> worldPositions:array<vec4<f32>>;
@group(0) @binding(5) var<storage,read> worldIndices:array<u32>;
@group(0) @binding(6) var<storage,read> worldInstances:array<TerraWorldInstance>;
fn terraWorldFinite(v:vec3<f32>)->bool{return all(abs(v)<vec3<f32>(1e20));}
// Exact bit tests reject subnormals even on devices that flush them to zero.
fn terraWorldNormalOrZero(x:f32)->bool {
 let b=bitcast<u32>(x)&0x7fffffffu;return b==0u || (b>=0x00800000u && b<0x7f800000u);
}
// Prove separation only for an exact translation and exact world-ray zero.
// Let M be the largest absolute input or 1. The rounded world bound and gap
// each stay within 4M; their combined error is at most 12M*2^-23 plus
// subnormal flushing. M*2^-16 is a strictly larger conservative allowance,
// including at exponent boundaries and with reassociation.
fn terraWorldTranslationSeparated(m:mat4x4<f32>,origin:vec3<f32>,ray:vec3<f32>,
                                  p0:vec3<f32>,p1:vec3<f32>,p2:vec3<f32>)->bool {
 let mask=vec4<u32>(0x7fffffffu);
 if(any((bitcast<vec4<u32>>(m[0]) & mask)!=vec4<u32>(0x3f800000u,0u,0u,0u)) ||
    any((bitcast<vec4<u32>>(m[1]) & mask)!=vec4<u32>(0u,0x3f800000u,0u,0u)) ||
    any((bitcast<vec4<u32>>(m[2]) & mask)!=vec4<u32>(0u,0u,0x3f800000u,0u)) ||
    bitcast<u32>(m[3].w)!=0x3f800000u ||
    m[0].x!=1.0 || m[1].y!=1.0 || m[2].z!=1.0){return false;}
 for(var axis=0u;axis<3u;axis=axis+1u){
  if((bitcast<u32>(ray[axis]) & 0x7fffffffu)!=0u){continue;}
  let o=origin[axis];let t=m[3][axis];let x=p0[axis];let y=p1[axis];let z=p2[axis];
  if(!terraWorldNormalOrZero(o)||!terraWorldNormalOrZero(t)||
     !terraWorldNormalOrZero(x)||!terraWorldNormalOrZero(y)||!terraWorldNormalOrZero(z)||
     abs(o)>=10000.0||abs(t)>=10000.0||abs(x)>=10000.0||abs(y)>=10000.0||abs(z)>=10000.0){continue;}
  let lo=min(x,min(y,z))+t;let hi=max(x,max(y,z))+t;
  let magnitude=max(1.0,max(abs(o),max(abs(t),max(abs(x),max(abs(y),abs(z))))));
  let allowance=magnitude*0.0000152587890625; // exactly 2^-16
  if(o-hi>allowance || lo-o>allowance){return true;}
 }
 return false;
}
// General affine version, deliberately limited to matrix coefficients <=1
// and finite normal-or-zero input coordinates below 10000. Three products,
// three sums and a gap have combined error below 56*M*2^-23 plus FTZ, where M
// is the maximum input magnitude or 1. M*2^-14 is a conservative allowance.
fn terraWorldAffineSeparated(m:mat4x4<f32>,origin:vec3<f32>,ray:vec3<f32>,
                             p0:vec3<f32>,p1:vec3<f32>,p2:vec3<f32>)->bool {
 if((bitcast<u32>(m[0].w)&0x7fffffffu)!=0u ||
    (bitcast<u32>(m[1].w)&0x7fffffffu)!=0u ||
    (bitcast<u32>(m[2].w)&0x7fffffffu)!=0u ||
    bitcast<u32>(m[3].w)!=0x3f800000u){return false;}
 var magnitude=1.0;
 for(var j=0u;j<3u;j=j+1u){
  let x=p0[j];let y=p1[j];let z=p2[j];
  if(!terraWorldNormalOrZero(x)||!terraWorldNormalOrZero(y)||!terraWorldNormalOrZero(z)||
     abs(x)>=10000.0||abs(y)>=10000.0||abs(z)>=10000.0){return false;}
  magnitude=max(magnitude,max(abs(x),max(abs(y),abs(z))));
 }
 for(var axis=0u;axis<3u;axis=axis+1u){
  if((bitcast<u32>(ray[axis])&0x7fffffffu)!=0u){continue;}
  let o=origin[axis];let t=m[3][axis];let x=m[0][axis];let y=m[1][axis];let z=m[2][axis];
  if(!terraWorldNormalOrZero(o)||!terraWorldNormalOrZero(t)||
     !terraWorldNormalOrZero(x)||!terraWorldNormalOrZero(y)||!terraWorldNormalOrZero(z)||
     abs(o)>=10000.0||abs(t)>=10000.0||abs(x)>1.0||abs(y)>1.0||abs(z)>1.0){continue;}
  let a=x*p0.x+y*p0.y+z*p0.z+t;
  let b=x*p1.x+y*p1.y+z*p1.z+t;
  let c=x*p2.x+y*p2.y+z*p2.z+t;
  let lo=min(a,min(b,c));let hi=max(a,max(b,c));
  let allowance=max(magnitude,max(abs(o),abs(t)))*0.00006103515625; // 2^-14
  if(o-hi>allowance || lo-o>allowance){return true;}
 }
 return false;
}
// 1 intersects, 0 misses, 2 ambiguous/invalid; tiny outside-parallel rays fail closed.
fn terraWorldBoxHit(node:TerraWorldBvhNode,origin:vec3<f32>,ray:vec3<f32>,maximum:f32)->u32 {
 if(!terraWorldFinite(node.lo)||!terraWorldFinite(node.hi)||any(node.lo>node.hi)){return 2u;}
 var lo=0.0;var hi=maximum;
 for(var axis=0u;axis<3u;axis=axis+1u){
  let o=origin[axis];let d=ray[axis];let a=node.lo[axis];let b=node.hi[axis];
  if(d==0.0){if(o<a||o>b){return 0u;}continue;}
  if(abs(d)<1e-8){if(o<a||o>b){return 2u;}continue;}
  let v0=(a-o)/d;let v1=(b-o)/d;
  if(!(abs(v0)<1e30&&abs(v1)<1e30)){return 2u;}
  lo=max(lo,min(v0,v1));hi=min(hi,max(v0,v1));
  if(lo>hi){return 0u;}
 }
 return 1u;
}
fn terraTraceWorldBvh(origin:vec3<f32>,ray:vec3<f32>,minDistance:f32,maxDistance:f32,tlasRoot:u32)->TerraWorldBvhHit {
 var answer:TerraWorldBvhHit;answer.distance=maxDistance;
 if(!terraWorldFinite(origin)||!terraWorldFinite(ray)||abs(length(ray)-1.0)>0.0001||
    !(minDistance>=0.0&&maxDistance>minDistance&&maxDistance<=10000.0)||
    tlasRoot>=arrayLength(&worldNodes)){answer.status=2u;return answer;}
 var tlasStack:array<u32,48>;var tlasCount=1u;tlasStack[0]=tlasRoot;var operations=0u;
 loop {
  if(tlasCount==0u){break;}
  operations=operations+1u;if(operations>131072u){answer.status=2u;return answer;}
  tlasCount=tlasCount-1u;let nodeId=tlasStack[tlasCount];
  if(nodeId>=arrayLength(&worldNodes)){answer.status=2u;return answer;}
  let node=worldNodes[nodeId];let box=terraWorldBoxHit(node,origin,ray,answer.distance);
  if(box==2u){answer.status=2u;return answer;}if(box==0u){continue;}
  if((node.left & 0x80000000u)==0u){
   if(tlasCount>46u||node.left>=arrayLength(&worldNodes)||node.right>=arrayLength(&worldNodes)){answer.status=2u;return answer;}
   tlasStack[tlasCount]=node.left;tlasStack[tlasCount+1u]=node.right;tlasCount=tlasCount+2u;continue;
  }
  let start=node.left & 0x7fffffffu;let count=node.right;let length=arrayLength(&worldInstanceOrder);
  if(start>length||count>length-start||count>256u){answer.status=2u;return answer;}
  for(var k=0u;k<count;k=k+1u){
   let instanceIndex=worldInstanceOrder[start+k];if(instanceIndex>=arrayLength(&worldInstances)){answer.status=2u;return answer;}
   let instance=worldInstances[instanceIndex];let gi=instance.info.x;
   if(gi>=arrayLength(&worldGeometries)){answer.status=2u;return answer;}
   let geometry=worldGeometries[gi];
   if(geometry.root>=arrayLength(&worldNodes)){answer.status=2u;return answer;}
   let localOrigin=(instance.inverseModel*vec4<f32>(origin,1.0)).xyz;
   // Do not normalize localRay: affine inverse preserves the world ray parameter.
   let localRay=(instance.inverseModel*vec4<f32>(ray,0.0)).xyz;
   if(!terraWorldFinite(localOrigin)||!terraWorldFinite(localRay)||dot(localRay,localRay)<1e-16){answer.status=2u;return answer;}
   var stack:array<u32,48>;var stackCount=1u;stack[0]=geometry.root;
   loop {
    if(stackCount==0u){break;}
    operations=operations+1u;if(operations>131072u){answer.status=2u;return answer;}
    stackCount=stackCount-1u;let id=stack[stackCount];
    if(id>=arrayLength(&worldNodes)){answer.status=2u;return answer;}
    let bnode=worldNodes[id];let btest=terraWorldBoxHit(bnode,localOrigin,localRay,answer.distance);
    if(btest==2u){answer.status=2u;return answer;}if(btest==0u){continue;}
    if((bnode.left & 0x80000000u)==0u){
     if(stackCount>46u||bnode.left>=arrayLength(&worldNodes)||bnode.right>=arrayLength(&worldNodes)){answer.status=2u;return answer;}
     stack[stackCount]=bnode.left;stack[stackCount+1u]=bnode.right;stackCount=stackCount+2u;continue;
    }
    let first=bnode.left & 0x7fffffffu;let n=bnode.right;let orderLength=arrayLength(&worldTriangleOrder);
    if(first>orderLength||n>orderLength-first||n>256u){answer.status=2u;return answer;}
    for(var j=0u;j<n;j=j+1u){
     operations=operations+1u;if(operations>131072u){answer.status=2u;return answer;}
     let triId=worldTriangleOrder[first+j];
     if(triId>=geometry.triangleCount||triId>0x55555554u){answer.status=2u;return answer;}
     let i=geometry.indexBase+triId*3u;
     let indexLength=arrayLength(&worldIndices);
     if(i<geometry.indexBase||i>indexLength||indexLength-i<3u){answer.status=2u;return answer;}
     let indices=vec3<u32>(worldIndices[i],worldIndices[i+1u],worldIndices[i+2u]);
     if(any(indices>=vec3<u32>(geometry.vertexCount))){answer.status=2u;return answer;}
     let p=indices+vec3<u32>(geometry.positionBase);let vertexLength=arrayLength(&worldPositions);
     if(any(p<vec3<u32>(geometry.positionBase))||any(p>=vec3<u32>(vertexLength))){answer.status=2u;return answer;}
     let p0=worldPositions[p.x];let p1=worldPositions[p.y];let p2=worldPositions[p.z];
     if(!terraWorldFinite(p0.xyz)||!terraWorldFinite(p1.xyz)||!terraWorldFinite(p2.xyz)){answer.status=2u;return answer;}
     let determinant=dot(p1.xyz-p0.xyz,cross(localRay,p2.xyz-p0.xyz));
     // Bit-identical vertices define a zero-area surface under every affine
     // transform. Do not use floating equality: FTZ can equate distinct inputs.
     if(determinant!=0.0 && abs(determinant)<1e-8 &&
        (all(bitcast<vec3<u32>>(p0.xyz)==bitcast<vec3<u32>>(p1.xyz)) ||
         all(bitcast<vec3<u32>>(p0.xyz)==bitcast<vec3<u32>>(p2.xyz)) ||
         all(bitcast<vec3<u32>>(p1.xyz)==bitcast<vec3<u32>>(p2.xyz)))){continue;}
     if(determinant!=0.0 && abs(determinant)<1e-8 && (terraWorldTranslationSeparated(instance.model,origin,ray,p0.xyz,p1.xyz,p2.xyz)||terraWorldAffineSeparated(instance.model,origin,ray,p0.xyz,p1.xyz,p2.xyz))){continue;}
     if(determinant!=0.0 && abs(determinant)<1e-8){answer.status=2u;return answer;}
     let tri=TerraWorldTriangle(p0,p1,p2,vec4<u32>(geometry.materialId,geometry.flags & 1u,geometry.primitiveId,0u));
     let hit=terraWorldTriangleHit(localOrigin,localRay,tri,minDistance,answer.distance);
     if(hit.valid!=0u){
      let inverse3=mat3x3<f32>(instance.inverseModel[0].xyz,instance.inverseModel[1].xyz,instance.inverseModel[2].xyz);
      let transformed=transpose(inverse3)*hit.normal;
      if(!terraWorldFinite(transformed)||dot(transformed,transformed)<1e-16){answer.status=2u;return answer;}
      answer.status=1u;answer.instanceId=instance.info.y;answer.geometryId=instance.info.z;answer.primitiveId=hit.primitiveId;
      answer.triangleId=triId;answer.materialId=hit.materialId;answer.distance=hit.distance;answer.barycentric=hit.barycentric;
      answer.normal=normalize(transformed);
     }
    }
   }
  }
 }
 return answer;
}
`;
