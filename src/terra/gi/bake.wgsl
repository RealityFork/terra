// GPU bake backend: Lambert materials with optional albedo textures, one directional
// delta light, constant environment and constant-emission triangle lights.
// Include sh.wgsl and trace.wgsl first; group(0) belongs to the BVH.
struct GiBakeMaterial {albedo:vec4f,emission:vec4f,textureInfo:vec4u}
// p0.w is world area; sourceInfo.x=0 environment, 1 emissive triangle;
// sourceInfo.y=triangle ID; sourceInfo.z=two-sided emission.
struct GiBakeSource {p0:vec4f,p1:vec4f,p2:vec4f,emission:vec4f,sourceInfo:vec4u}
struct GiSourceSample {direction:vec3f,pdf:f32,radiance:vec3f,valid:u32}
struct GiBakePoint {position:vec4f,normal:vec4f}
struct GiBakeParams {info:vec4u,environment:vec4f,sunDirection:vec4f,sunIrradiance:vec4f}
struct GiBakeOutput {coefficients:array<vec4f,9>,state:vec4u}
struct GiPathResult {radiance:vec3f,valid:u32}
@group(1) @binding(0) var<storage,read> giBakeMaterials:array<GiBakeMaterial>;
@group(1) @binding(1) var<storage,read> giBakePoints:array<GiBakePoint>;
@group(1) @binding(2) var<storage,read_write> giBakeOutputs:array<GiBakeOutput>;
@group(1) @binding(3) var<uniform> giBakeParams:GiBakeParams;
@group(1) @binding(4) var<storage,read> giBakeSources:array<GiBakeSource>;
@group(1) @binding(5) var giAlbedoAtlas:texture_2d_array<f32>;
@group(1) @binding(6) var giAlbedoSampler:sampler;
var<workgroup> giBakeShared:array<vec4f,576>;
var<workgroup> giBakeInvalid:array<u32,64>;
const GI_PI:f32=3.141592653589793;
const GI_RAY_MAX:f32=100000.0;
fn giHash(x0:u32)->u32 {
 var x=x0;x=(x^(x>>16u))*0x7feb352du;x=(x^(x>>15u))*0x846ca68bu;return x^(x>>16u);
}
fn giRandom(state:ptr<function,u32>)->f32 {
 *state=giHash(*state+0x9e3779b9u);
 return f32(*state>>8u)*(1.0/16777216.0);
}
// Randomly shifted R2 sequence. Fixed-point steps keep sampleOffset stable
// across batches, including offsets beyond f32's exact integer range.
fn giRootPair(index:u32,seed:u32)->vec2f {
 let u=(giHash(seed)+index*3242174887u)>>8u;
 let v=(giHash(seed^0x687e2827u)+index*2447445435u)>>8u;
 return vec2f(f32(u),f32(v))*(1.0/16777216.0);
}
fn giFrame(n:vec3f)->mat3x3f {
 let helper=select(vec3f(0,1,0),vec3f(0,0,1),abs(n.z)<0.9);
 let t=normalize(cross(helper,n));return mat3x3f(t,cross(n,t),n);
}
fn giHemisphere(n:vec3f,r1:f32,r2:f32,cosine:bool)->vec3f {
 let z=select(r1,sqrt(1.0-r1),cosine);
 let r=sqrt(max(0.0,1.0-z*z));let phi=2.0*GI_PI*r2;
 return giFrame(n)*vec3f(r*cos(phi),r*sin(phi),z);
}
fn giSphere(r1:f32,r2:f32)->vec3f {
 let z=1.0-2.0*r1;let r=sqrt(max(0.0,1.0-z*z));let phi=2.0*GI_PI*r2;
 return vec3f(r*cos(phi),r*sin(phi),z);
}
fn giPower(a:f32,b:f32)->f32 {let aa=a*a;let bb=b*b;return select(0.0,aa/(aa+bb),aa+bb>0.0);}
// Each nonzero environment or emissive triangle gets probability 1/N.
fn giSampleSource(position:vec3f,normal:vec3f,selectRandom:f32,uv:vec2f)->GiSourceSample {
 let count=giBakeParams.info.w;
 if(count==0u){return GiSourceSample(vec3f(0),0.0,vec3f(0),1u);}
 if(count>arrayLength(&giBakeSources)){return GiSourceSample(vec3f(0),0.0,vec3f(0),0u);}
 let index=min(u32(selectRandom*f32(count)),count-1u);let source=giBakeSources[index];
 let selectPdf=1.0/f32(count);
 if(source.sourceInfo.x==0u){
  let r1=uv.x;let r2=uv.y;let sky=giBakeParams.sunDirection.w>0.5;
  let direction=select(giSphere(r1,r2),giHemisphere(vec3f(0,1,0),r1,r2,false),sky);
  let pdf=selectPdf/select(4.0*GI_PI,2.0*GI_PI,sky);
  if(dot(normal,direction)<=0.0){return GiSourceSample(direction,pdf,vec3f(0),1u);}
  let visibility=giTraceAny(position,direction,0.0001,GI_RAY_MAX);
  if(visibility==2u){return GiSourceSample(direction,pdf,vec3f(0),0u);}
  return GiSourceSample(direction,pdf,select(vec3f(0),source.emission.xyz,visibility==0u),1u);
 }
 if(source.sourceInfo.x!=1u||source.p0.w<=0.0){return GiSourceSample(vec3f(0),0.0,vec3f(0),0u);}
 let a=sqrt(uv.x);let b=uv.y;
 let sampledPoint=source.p0.xyz*(1.0-a)+source.p1.xyz*(a*(1.0-b))+source.p2.xyz*(a*b);
 let delta=sampledPoint-position;let distance=length(delta);
 if(distance<=0.001){return GiSourceSample(vec3f(0),0.0,vec3f(0),1u);}
 let direction=delta/distance;
 let lightNormal=normalize(cross(source.p1.xyz-source.p0.xyz,source.p2.xyz-source.p0.xyz));
 let facing=dot(lightNormal,-direction);let lightCos=select(max(facing,0.0),abs(facing),source.sourceInfo.z==1u);
 if(lightCos<=0.0||dot(normal,direction)<=0.0){return GiSourceSample(direction,0.0,vec3f(0),1u);}
 let pdf=selectPdf*distance*distance/(source.p0.w*lightCos);
 // Trace to the sampled emitter itself, so its alpha mask is evaluated too.
 let visibility=giTraceClosest(position,direction,0.0001,min(GI_RAY_MAX,distance+max(0.001,distance*0.0001)));
 if(visibility.status==2u){return GiSourceSample(direction,pdf,vec3f(0),0u);}
 let visible=visibility.status==1u&&visibility.triangleId==source.sourceInfo.y;
 return GiSourceSample(direction,pdf,select(vec3f(0),source.emission.xyz,visible),1u);
}
fn giEnvironmentPdf(direction:vec3f)->f32 {
 let count=giBakeParams.info.w;let sky=giBakeParams.sunDirection.w>0.5;
 if(count==0u||(sky&&direction.y<0.0)){return 0.0;}
 for(var i=0u;i<count;i++){if(giBakeSources[i].sourceInfo.x==0u){return 1.0/(f32(count)*select(4.0*GI_PI,2.0*GI_PI,sky));}}
 return 0.0;
}
fn giEmissionAtHit(hit:GiTraceHit,direction:vec3f)->GiSourceSample {
 let count=giBakeParams.info.w;if(count==0u){return GiSourceSample(direction,0.0,vec3f(0),1u);}
 for(var i=0u;i<count;i++){
  let source=giBakeSources[i];if(source.sourceInfo.x!=1u||source.sourceInfo.y!=hit.triangleId){continue;}
  let facing=dot(hit.normal,-direction);let cosine=select(max(facing,0.0),abs(facing),source.sourceInfo.z==1u);
  if(cosine<=0.0){return GiSourceSample(direction,0.0,vec3f(0),1u);}
  let pdf=hit.distance*hit.distance/(f32(count)*source.p0.w*cosine);
  return GiSourceSample(direction,pdf,source.emission.xyz,1u);
 }
 return GiSourceSample(direction,0.0,vec3f(0),1u);
}
// The first hit's own emission belongs to the root source integral and is
// skipped here. Later emissive hits and source NEE use the power heuristic.
fn giLambertPath(first:GiTraceHit,origin:vec3f,incoming:vec3f,rng:ptr<function,u32>)->GiPathResult {
 var radiance=vec3f(0.0);var beta=vec3f(1.0);var hit=first;
 var position=origin+incoming*hit.distance;var ray=incoming;
 let maxBounces=u32(giBakeParams.sunIrradiance.w);
 for(var depth=0u;depth<maxBounces;depth++){
  if(hit.materialId>=arrayLength(&giBakeMaterials)){return GiPathResult(vec3f(0),0u);}
  let material=giBakeMaterials[hit.materialId];var albedo=material.albedo.xyz;
  if(material.textureInfo.x!=0xffffffffu){
   if(material.textureInfo.x>=textureNumLayers(giAlbedoAtlas)){return GiPathResult(vec3f(0),0u);}
   albedo*=textureSampleLevel(giAlbedoAtlas,giAlbedoSampler,hit.materialUv,i32(material.textureInfo.x),0.0).rgb;
  }
  if(!all(albedo>=vec3f(0))||!all(albedo<=vec3f(1))){return GiPathResult(vec3f(0),0u);}
  let n=select(-hit.normal,hit.normal,dot(hit.normal,-ray)>=0.0);
  let start=position+n*0.0005;
  let sunDirection=giBakeParams.sunDirection.xyz;
  if(any(giBakeParams.sunIrradiance.xyz>vec3f(0))){
   let cosine=max(dot(n,sunDirection),0.0);
   if(cosine>0.0){
    let visible=giTraceAny(start,sunDirection,0.0001,GI_RAY_MAX);
    if(visible==2u){return GiPathResult(vec3f(0),0u);}
    if(visible==0u){radiance+=beta*albedo*(cosine/GI_PI)*giBakeParams.sunIrradiance.xyz;}
   }
  }
  var source=GiSourceSample(vec3f(0),0.0,vec3f(0),1u);
  if(giBakeParams.info.w>0u){
   let pick=giRandom(rng);
   source=giSampleSource(start,n,pick,vec2f(giRandom(rng),giRandom(rng)));
  }
  if(source.valid==0u){return GiPathResult(vec3f(0),0u);}
  if(source.pdf>0.0&&any(source.radiance>vec3f(0))){
   let cosine=max(dot(n,source.direction),0.0);let pBsdf=cosine/GI_PI;
   radiance+=beta*albedo*(cosine/GI_PI)*source.radiance*giPower(source.pdf,pBsdf)/source.pdf;
  }
  let nextDirection=giHemisphere(n,giRandom(rng),giRandom(rng),true);
  let cosine=max(dot(n,nextDirection),0.0);let pBsdf=cosine/GI_PI;
  if(pBsdf<=0.0){break;}
  beta*=albedo;
  if(depth>=2u){
   let survival=clamp(max(beta.x,max(beta.y,beta.z)),0.05,0.95);
   if(giRandom(rng)>survival){break;}beta/=survival;
  }
  let next=giTraceClosest(start,nextDirection,0.0001,GI_RAY_MAX);
  if(next.status==2u){return GiPathResult(vec3f(0),0u);}
  if(next.status==0u){
   let envPdf=giEnvironmentPdf(nextDirection);
   if(envPdf>0.0){radiance+=beta*giBakeParams.environment.xyz*giPower(pBsdf,envPdf);}
   break;
  }
  let emission=giEmissionAtHit(next,nextDirection);
  if(any(emission.radiance>vec3f(0))){radiance+=beta*emission.radiance*giPower(pBsdf,emission.pdf);}
  position=start+nextDirection*next.distance;hit=next;ray=nextDirection;
 }
 return GiPathResult(radiance,1u);
}
@compute @workgroup_size(64) fn giBake(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
 let pointIndex=group.x;if(pointIndex>=arrayLength(&giBakePoints)||pointIndex>=arrayLength(&giBakeOutputs)){return;}
 let point=giBakePoints[pointIndex];let n=normalize(point.normal.xyz);var sum:array<vec3f,9>;var invalid=0u;
 let spatialSeed=giHash(bitcast<u32>(point.position.x))^giHash(bitcast<u32>(point.position.y)^0x91e10da5u)
  ^giHash(bitcast<u32>(point.position.z)^0xd1b54a35u);
 let seed=giHash(spatialSeed^(giBakeParams.info.z*0x85ebca6bu)^0xa511e9b3u);
 for(var i=lane;i<giBakeParams.info.y;i+=64u){
  let sequence=giBakeParams.info.x+i;
  var rng=giHash(sequence^seed^0x9e3779b9u);
  let uv=giRootPair(sequence,seed);
  let direction=giHemisphere(n,uv.x,uv.y,false);
  let origin=point.position.xyz+n*0.0005;
  let component=u32(giBakeParams.environment.w);
  var reflected=vec3f(0.0);
  if(component!=2u){
   let hit=giTraceClosest(origin,direction,0.0001,GI_RAY_MAX);
   if(hit.status==2u){invalid=1u;}else if(hit.status==1u){
    let path=giLambertPath(hit,origin,direction,&rng);
    if(path.valid==0u){invalid=1u;}else{reflected=path.radiance;}
   }
  }
  let reflectedBasis=giSh9(direction);
  var source=GiSourceSample(vec3f(0),0.0,vec3f(0),1u);
  if(component!=1u){
   let uv=giRootPair(sequence,seed^0xc2b2ae35u);
   source=giSampleSource(origin,n,giRandom(&rng),uv);
  }
  if(source.valid==0u){invalid=1u;}
  var sourceBasis:array<f32,9>;
  if(source.pdf>0.0){sourceBasis=giSh9(source.direction);}
  for(var k=0u;k<9u;k++){
   sum[k]+=reflected*(2.0*GI_PI)*reflectedBasis[k];
   if(source.pdf>0.0){sum[k]+=source.radiance*sourceBasis[k]/source.pdf;}
  }
 }
 for(var k=0u;k<9u;k++){giBakeShared[lane*9u+k]=vec4f(sum[k],0);}
 giBakeInvalid[lane]=invalid;workgroupBarrier();
 for(var stride=32u;stride>0u;stride>>=1u){
  if(lane<stride){
   for(var k=0u;k<9u;k++){giBakeShared[lane*9u+k]+=giBakeShared[(lane+stride)*9u+k];}
   giBakeInvalid[lane]|=giBakeInvalid[lane+stride];
  }
  workgroupBarrier();
 }
 if(lane==0u){
  for(var k=0u;k<9u;k++){
   let convolution=select(select(GI_PI/4.0,2.0*GI_PI/3.0,k<4u),GI_PI,k==0u);
   giBakeOutputs[pointIndex].coefficients[k]=vec4f(giBakeShared[k].xyz*(convolution/f32(giBakeParams.info.y)),0.0);
  }
  giBakeOutputs[pointIndex].state=vec4u(giBakeInvalid[0],giBakeParams.info.y,giBakeParams.info.x,giBakeParams.info.z);
 }
}
