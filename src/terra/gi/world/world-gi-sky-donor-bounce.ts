/** One additional cosine-weighted sky visibility ray from an actual world
 * donor hit. The sampled sky radiance is multiplied by the donor's diffuse
 * reflectance. Unknown traversal results never become unoccluded light.
 * Keep separate from cached multi-bounce to avoid counting sky twice. */
export const WORLD_GI_SKY_DONOR_BOUNCE_WGSL=/* wgsl */ `
struct Record {position:vec4f,normal:vec4f,receiverUv:vec4f,direction:vec4f,output:vec4f,
 hitIds:vec4u,baryCos:vec4f,receiverColor:vec4f,sourceDirect:vec4f}
struct State {progress:vec4u,ids:vec4u,material:vec4u,distanceBary:vec4f,normal:vec4f,origin:vec4f,direction:vec4f}
struct Params {upper:vec4f,lower:vec4f,info:vec4u}
@group(0) @binding(0) var<storage,read_write> records:array<Record>;
@group(0) @binding(1) var<storage,read> primary:array<State>;
@group(0) @binding(2) var<storage,read_write> secondary:array<State>;
@group(0) @binding(3) var<uniform> params:Params;
fn hash(x0:u32)->u32 {var x=x0;x=(x^(x>>16u))*0x7feb352du;x=(x^(x>>15u))*0x846ca68bu;return x^(x>>16u);}
fn random(x:u32)->f32{return f32(hash(x)>>8u)*(1.0/16777216.0);}
fn donorValid(r:Record,h:State)->bool {
 return r.output.w==1.0&&r.hitIds.z==1u&&r.hitIds.w==2u&&r.receiverUv.w==1.0&&
  all(r.receiverUv.rgb>=vec3f(0))&&all(r.receiverUv.rgb<=vec3f(1))&&
  h.progress.w==1u&&h.progress.z==1u&&h.distanceBary.x>0.0&&h.distanceBary.x<10000.0&&
  all(abs(h.normal.xyz)<vec3f(1e20))&&dot(h.normal.xyz,h.normal.xyz)>.9;
}
@compute @workgroup_size(64) fn prepare(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if(i>=params.info.x||i>=arrayLength(&records)||i>=arrayLength(&secondary)||i>=arrayLength(&primary)){return;}
 secondary[i].progress=vec4u(0);
 secondary[i].origin=vec4f(0,0,0,.001);
 secondary[i].direction=vec4f(0,1,0,10000);
 let r=records[i];let h=primary[i];if(!donorValid(r,h)){return;}
 let n=normalize(h.normal.xyz);
 let seed=hash(i^(params.info.z*0x9e3779b9u)^0x2a352d97u);
 let a=random(seed);let b=random(seed^0xa511e9b3u);
 let phi=6.28318530718*b;let radius=sqrt(a);let z=sqrt(1.0-a);
 let helper=select(vec3f(0,1,0),vec3f(0,0,1),abs(n.z)<.9);
 let tangent=normalize(cross(helper,n));let bitangent=cross(n,tangent);
 let direction=normalize(tangent*(radius*cos(phi))+bitangent*(radius*sin(phi))+n*z);
 let position=h.origin.xyz+h.direction.xyz*h.distanceBary.x;
 secondary[i].origin=vec4f(position+n*.001,.001);
 secondary[i].direction=vec4f(direction,10000);
}
@compute @workgroup_size(64) fn resolve(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if(i>=params.info.x||i>=arrayLength(&records)||i>=arrayLength(&secondary)||i>=arrayLength(&primary)){return;}
 let r=records[i];let h=primary[i];let s=secondary[i];
 if(!donorValid(r,h)||s.progress.w!=1u||s.progress.z!=0u){return;}
 let sky=select(params.lower.rgb,params.upper.rgb,s.direction.y>=0.0);
 let contribution=r.receiverUv.rgb*sky;
 if(all(contribution>=vec3f(0))&&all(abs(contribution)<vec3f(1e20))){
  records[i].output=vec4f(min(r.output.rgb+contribution,vec3f(65504)),1);
 }
}
`;
