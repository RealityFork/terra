// Packed CPU SAH BVH ABI: 32-byte nodes and 112-byte triangles.
// group(0) is dedicated to the static GI tracer; masks are mip-0 samples.
struct GiTraceNode {minimum:vec3f,firstOrLeft:u32,maximum:vec3f,countOrRight:u32}
struct GiTraceTriangle {
 p0:vec4f,p1:vec4f,p2:vec4f,uv01:vec4f,uv2CutoffFactor:vec4f,vertexAlpha:vec4f,ids:vec4u,
}
struct GiTraceHit {distance:f32,barycentric:vec3f,normal:vec3f,status:u32,triangleId:u32,materialId:u32,materialUv:vec2f}
@group(0) @binding(0) var<storage,read> giTraceNodes:array<GiTraceNode>;
@group(0) @binding(1) var<storage,read> giTraceTriangles:array<GiTraceTriangle>;
@group(0) @binding(2) var giAlphaAtlas:texture_2d_array<f32>;
@group(0) @binding(3) var giAlphaSampler:sampler;

fn giBoxHit(node:GiTraceNode,origin:vec3f,direction:vec3f,minDistance:f32,maxDistance:f32)->bool {
 var lo=minDistance;var hi=maxDistance;
 for(var axis=0u;axis<3u;axis++){
  let o=origin[axis];let d=direction[axis];
  if(d==0.0){if(o<node.minimum[axis]||o>node.maximum[axis]){return false;}continue;}
  let a=(node.minimum[axis]-o)/d;let b=(node.maximum[axis]-o)/d;
  lo=max(lo,min(a,b));hi=min(hi,max(a,b));if(lo>hi){return false;}
 }
 return true;
}
fn giTrace(origin:vec3f,direction:vec3f,minDistance:f32,maxDistance:f32,anyHit:bool)->GiTraceHit {
 var hit:GiTraceHit;hit.distance=maxDistance;
 if(!all(abs(origin)<vec3f(1e20))||!all(abs(direction)<vec3f(1e20))||
  abs(length(direction)-1.0)>0.0001||!(minDistance>=0.0&&maxDistance>minDistance)||
  arrayLength(&giTraceNodes)==0u){hit.status=2u;return hit;}
 var stack:array<u32,64>;stack[0]=0u;var count=1u;var visits=0u;
 loop{
  if(count==0u){break;}count--;let index=stack[count];visits++;
  if(index>=arrayLength(&giTraceNodes)||visits>arrayLength(&giTraceNodes)){hit.status=2u;return hit;}
  let node=giTraceNodes[index];
  if(!giBoxHit(node,origin,direction,minDistance,hit.distance)){continue;}
  if((node.firstOrLeft&0x80000000u)==0u){
   if(count>62u){hit.status=2u;return hit;}
   stack[count]=node.firstOrLeft;stack[count+1u]=node.countOrRight;count+=2u;continue;
  }
  let first=node.firstOrLeft&0x7fffffffu;let total=node.countOrRight;
  if(first>arrayLength(&giTraceTriangles)||total>arrayLength(&giTraceTriangles)-first){hit.status=2u;return hit;}
  for(var i=0u;i<total;i++){
   let tri=giTraceTriangles[first+i];let e1=tri.p1.xyz-tri.p0.xyz;let e2=tri.p2.xyz-tri.p0.xyz;
   let p=cross(direction,e2);let det=dot(e1,p);if(abs(det)<1e-12){continue;}
   let inv=1.0/det;let delta=origin-tri.p0.xyz;let u=dot(delta,p)*inv;
   if(u<0.0||u>1.0){continue;}
   let q=cross(delta,e1);let v=dot(direction,q)*inv;if(v<0.0||u+v>1.0){continue;}
   let distance=dot(e2,q)*inv;if(distance<minDistance||distance>hit.distance){continue;}
   let bary=vec3f(1.0-u-v,u,v);
   if(tri.ids.z==1u){
    if(tri.ids.w>=textureNumLayers(giAlphaAtlas)){hit.status=2u;return hit;}
    let uv=tri.uv01.xy*bary.x+tri.uv01.zw*bary.y+tri.uv2CutoffFactor.xy*bary.z;
    let opacity=textureSampleLevel(giAlphaAtlas,giAlphaSampler,uv,i32(tri.ids.w),0.0).a*
     tri.uv2CutoffFactor.w*dot(tri.vertexAlpha.xyz,bary);
    // Barycentric interpolation and texture filtering may round past 1 by an ulp.
    if(!(opacity>=-0.000001&&opacity<=1.000001)){hit.status=2u;return hit;}
    if(clamp(opacity,0.0,1.0)<tri.uv2CutoffFactor.z){continue;}
   }else if(tri.ids.z!=0u){hit.status=2u;return hit;}
   let n=cross(e1,e2);if(dot(n,n)<1e-16){continue;}
   if(hit.status==0u||distance<hit.distance){
    hit.distance=distance;hit.barycentric=bary;hit.normal=normalize(n);
    hit.triangleId=tri.ids.x;hit.materialId=tri.ids.y;hit.materialUv=tri.uv01.xy*bary.x+tri.uv01.zw*bary.y+tri.uv2CutoffFactor.xy*bary.z;hit.status=1u;
    if(anyHit){return hit;}
   }
  }
 }
 return hit;
}
fn giTraceClosest(origin:vec3f,direction:vec3f,minDistance:f32,maxDistance:f32)->GiTraceHit {
 return giTrace(origin,direction,minDistance,maxDistance,false);
}
// status 2 means invalid or unavailable; callers must not call it a clear ray.
fn giTraceAny(origin:vec3f,direction:vec3f,minDistance:f32,maxDistance:f32)->u32 {
 return giTrace(origin,direction,minDistance,maxDistance,true).status;
}
