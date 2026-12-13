import {SCREEN_DIFFUSE_TRACE_WGSL} from './screen-diffuse-trace.ts';

/**
 * One, two or four cosine-weighted screen-space rays per visible receiver.
 * Source is linear outgoing diffuse plus emission with known source visibility;
 * receiver albedo is linear diffuse reflectance. No ambient or temporal history.
 * Alpha is the fraction of rays that hit; 0 means unavailable/background.
 * Misses are not evidence of darkness. Host binds matching same-frame source attachments,
 * validates matrices/limits and composites only RGB before transparency/tone map.
 */
export const SCREEN_DIFFUSE_FULLSCREEN_BOUNCE_WGSL=SCREEN_DIFFUSE_TRACE_WGSL+/* wgsl */ `
struct BounceParams {
 trace: TerraScreenTraceParams,
 sampleIndex: u32, sampleCount: u32, _pad1: u32, _pad2: u32,
}
@group(0) @binding(0) var bounceDepth: texture_depth_2d;
@group(0) @binding(1) var bounceNormals: texture_2d<f32>;
@group(0) @binding(2) var bounceSource: texture_2d<f32>;
@group(0) @binding(3) var bounceAlbedo: texture_2d<f32>;
@group(0) @binding(4) var bounceOutput: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var<uniform> bounce: BounceParams;

fn hash32(x0:u32)->u32 {
 var x=x0; x=(x^(x>>16u))*0x7feb352du;
 x=(x^(x>>15u))*0x846ca68bu; return x^(x>>16u);
}
fn random01(x:u32)->f32 { return f32(hash32(x)>>8u)*(1.0/16777216.0); }

@compute @workgroup_size(8,8)
fn terraScreenDiffuseBounce(@builtin(global_invocation_id) id:vec3<u32>) {
 let dims=textureDimensions(bounceDepth);
 if (any(id.xy>=dims)) { return; }
 let pixel=vec2<i32>(id.xy);
 if (any(dims!=textureDimensions(bounceNormals)) ||
     any(dims!=textureDimensions(bounceSource)) ||
     any(dims!=textureDimensions(bounceAlbedo)) ||
     any(dims!=textureDimensions(bounceOutput))) {
  textureStore(bounceOutput,pixel,vec4<f32>(0.0)); return;
 }
 let z=textureLoad(bounceDepth,pixel,0);
 let n4=textureLoad(bounceNormals,pixel,0);
 let a=textureLoad(bounceAlbedo,pixel,0);
 if (!(z>=0.0 && z<1.0) || !(n4.w>=0.5 && n4.w<1e20) ||
     !(a.w>=0.5 && a.w<1e20) || !terraScreenFinite3(n4.xyz) ||
     dot(n4.xyz,n4.xyz)<1e-16 || !terraScreenFinite3(a.rgb) ||
     any(a.rgb<vec3<f32>(0.0)) || any(a.rgb>vec3<f32>(1.0))) {
  textureStore(bounceOutput,pixel,vec4<f32>(0.0)); return;
 }
 let ndc=vec2<f32>((f32(id.x)+0.5)/f32(dims.x)*2.0-1.0,
                    1.0-(f32(id.y)+0.5)/f32(dims.y)*2.0);
 let p4=bounce.trace.inverseProjection*vec4<f32>(ndc,z,1.0);
 if (!terraScreenFinite3(p4.xyz) || !(abs(p4.w)>1e-8 && abs(p4.w)<1e20)) {
  textureStore(bounceOutput,pixel,vec4<f32>(0.0)); return;
 }
 let position=p4.xyz/p4.w;
 let n=normalize(n4.xyz);
 if (bounce.sampleCount!=1u && bounce.sampleCount!=2u && bounce.sampleCount!=4u) {
  textureStore(bounceOutput,pixel,vec4<f32>(0.0)); return;
 }
 let axis=select(vec3<f32>(0.0,0.0,1.0),vec3<f32>(0.0,1.0,0.0),abs(n.z)>0.999);
 let tangent=normalize(cross(axis,n)); let bitangent=cross(n,tangent);
 var total=vec3<f32>(0.0); var hits=0u;
 for(var i=0u;i<bounce.sampleCount;i++){
  let seed=id.x+id.y*dims.x+hash32(bounce.sampleIndex+i);
  let u=random01(seed); let v=random01(seed^0x9e3779b9u);
  let r=sqrt(u); let phi=6.28318530718*v;
  let direction=normalize(tangent*(r*cos(phi))+bitangent*(r*sin(phi))+n*sqrt(1.0-u));
  let hit=terraTraceScreenDiffuse(bounceDepth,bounceNormals,bounceSource,bounce.trace,
                                   position+n*max(0.001,bounce.trace.stepLength*0.05),direction);
  if(hit.w>=0.5){total+=a.rgb*hit.rgb;hits++;}
 }
 // Divide by every launched ray, never only hits: missing visibility stays
 // unknown and cannot be turned into an artificially amplified contribution.
 let invCount=1.0/f32(bounce.sampleCount);
 textureStore(bounceOutput,pixel,vec4<f32>(min(total*invCount,vec3<f32>(65504.0)),f32(hits)*invCount));
}
`;
