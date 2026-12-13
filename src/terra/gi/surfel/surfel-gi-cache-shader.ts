/**
 * Experimental world-space irradiance cache. Samples are real cosine-weighted
 * BVH ray results; no ambient term is invented. One hashed cell stores one
 * surface orientation. Hash collisions discard samples rather than blend keys.
 * The cache has no segment visibility test: thin geometry may still leak.
 */
export const SURFEL_GI_CACHE_WGSL=/* wgsl */ `
struct Record {
 position:vec4f, normal:vec4f, receiverUv:vec4f, direction:vec4f, output:vec4f,
 hitIds:vec4u, baryCos:vec4f, receiverColor:vec4f, sourceDirect:vec4f,
}
struct Sample {
 key:atomic<u32>, count:atomic<u32>, r:atomic<u32>, g:atomic<u32>, b:atomic<u32>,
 nx:atomic<u32>, ny:atomic<u32>, nz:atomic<u32>,
 px:atomic<u32>, py:atomic<u32>, pz:atomic<u32>, pad:atomic<u32>,
}
struct Cached {
 position:vec4f, normalCount:vec4f, irradiance:vec4f, identity:vec4u,
}
struct Params {
 inverseProjection:mat4x4f, inverseView:mat4x4f, info:vec4u, settings:vec4f,
}
@group(0) @binding(0) var<storage,read> records:array<Record>;
@group(0) @binding(1) var<storage,read_write> samples:array<Sample>;
@group(0) @binding(2) var<storage,read_write> cache:array<Cached>;
@group(0) @binding(3) var<uniform> params:Params;
@group(1) @binding(0) var depth:texture_depth_2d;
@group(1) @binding(1) var normals:texture_2d<f32>;
@group(1) @binding(2) var albedo:texture_2d<f32>;
@group(1) @binding(3) var fallback:texture_2d<f32>;
@group(1) @binding(4) var output:texture_storage_2d<rgba16float,write>;

fn finite3(x:vec3f)->bool{return all(abs(x)<vec3f(1e20));}
fn face(n:vec3f)->u32{
 let a=abs(n);
 if(a.x>=a.y && a.x>=a.z){return select(1u,0u,n.x>=0.0);}
 if(a.y>=a.z){return select(3u,2u,n.y>=0.0);}
 return select(5u,4u,n.z>=0.0);
}
fn keyFor(cell:vec3i, orientation:u32)->u32{
 if(any(cell<vec3i(-256))||any(cell>vec3i(255))||orientation>5u){return 0u;}
 let p=vec3u(cell+vec3i(256));
 return 1u+(p.x|(p.y<<9u)|(p.z<<18u)|(orientation<<27u));
}
fn hashKey(k:u32)->u32{
 var x=k;x=(x^(x>>16u))*0x7feb352du;x=(x^(x>>15u))*0x846ca68bu;return x^(x>>16u);
}
@compute @workgroup_size(64) fn cacheAccumulate(@builtin(global_invocation_id) id:vec3u){
 let index=id.x;
 if(index>=params.info.x||index>=arrayLength(&records)){return;}
 let r=records[index];
 if(r.output.w!=1.0||r.position.w!=1.0||!finite3(r.output.xyz)||!finite3(r.position.xyz)||
    !finite3(r.normal.xyz)||any(r.output.xyz<vec3f(0))||dot(r.normal.xyz,r.normal.xyz)<.9){return;}
 // The fixed-point accumulator permits at most 65535 records and radiance <=255.
 // Out-of-range values are ignored, not silently clamped into the estimate.
 if(any(r.output.xyz>vec3f(255.0))){return;}
 let n=normalize(r.normal.xyz);
 let pos=r.position.xyz/params.settings.x;
 let cell=vec3i(floor(pos));
 let k=keyFor(cell,face(n));if(k==0u){return;}
 let slot=hashKey(k)&(params.info.y-1u);
 let claimed=atomicCompareExchangeWeak(&samples[slot].key,0u,k);
 if(!claimed.exchanged && claimed.old_value!=k){return;}
 atomicAdd(&samples[slot].count,1u);
 let irradiance=vec3u(round(r.output.xyz*256.0));
 let nn=vec3u(round(clamp(n*.5+vec3f(.5),vec3f(0),vec3f(1))*2048.0));
 let pp=vec3u(round(clamp(pos-vec3f(cell),vec3f(0),vec3f(1))*2048.0));
 atomicAdd(&samples[slot].r,irradiance.x);atomicAdd(&samples[slot].g,irradiance.y);atomicAdd(&samples[slot].b,irradiance.z);
 atomicAdd(&samples[slot].nx,nn.x);atomicAdd(&samples[slot].ny,nn.y);atomicAdd(&samples[slot].nz,nn.z);
 atomicAdd(&samples[slot].px,pp.x);atomicAdd(&samples[slot].py,pp.y);atomicAdd(&samples[slot].pz,pp.z);
}
@compute @workgroup_size(64) fn cacheIntegrate(@builtin(global_invocation_id) id:vec3u){
 let slot=id.x;if(slot>=params.info.y){return;}
 let k=atomicLoad(&samples[slot].key);let count=atomicLoad(&samples[slot].count);
 if(k==0u||count==0u){return;}
 let code=k-1u;
 let cell=vec3i(i32(code&511u)-256,i32((code>>9u)&511u)-256,i32((code>>18u)&511u)-256);
 let divisor=f32(count);
 let n0=(vec3f(f32(atomicLoad(&samples[slot].nx)),f32(atomicLoad(&samples[slot].ny)),f32(atomicLoad(&samples[slot].nz)))/(divisor*2048.0)-vec3f(.5))*2.0;
 if(dot(n0,n0)<.1){return;}
 let n=normalize(n0);
 let local=vec3f(f32(atomicLoad(&samples[slot].px)),f32(atomicLoad(&samples[slot].py)),f32(atomicLoad(&samples[slot].pz)))/(divisor*2048.0);
 let position=(vec3f(cell)+local)*params.settings.x;
 let incoming=vec3f(f32(atomicLoad(&samples[slot].r)),f32(atomicLoad(&samples[slot].g)),f32(atomicLoad(&samples[slot].b)))/(divisor*256.0);
 let old=cache[slot];let age=params.info.z-old.identity.y;
 let compatible=old.identity.x==k && age<=u32(params.settings.z) &&
   dot(old.normalCount.xyz,n)>.9 && abs(dot(old.position.xyz-position,n))<params.settings.x*.12;
 var result:Cached;
 if(compatible){
  let oldCount=min(old.normalCount.w,params.settings.y);
  let weight=divisor/(oldCount+divisor);
  let blendedNormal=mix(old.normalCount.xyz,n,weight);
  result.position=vec4f(mix(old.position.xyz,position,weight),1);
  result.normalCount=vec4f(normalize(blendedNormal),min(oldCount+divisor,params.settings.y));
  result.irradiance=vec4f(mix(old.irradiance.xyz,incoming,weight),1);
 }else{
  result.position=vec4f(position,1);result.normalCount=vec4f(n,min(divisor,params.settings.y));result.irradiance=vec4f(incoming,1);
 }
 result.identity=vec4u(k,params.info.z,0u,0u);cache[slot]=result;
}
@compute @workgroup_size(8,8) fn cacheResolve(@builtin(global_invocation_id) id:vec3u){
 let size=textureDimensions(output);if(any(id.xy>=size)){return;}
 let pixel=vec2i(id.xy);let base=textureLoad(fallback,pixel,0);
 let z=textureLoad(depth,pixel,0);let vn=textureLoad(normals,pixel,0);let a=textureLoad(albedo,pixel,0);
 if(!(z>=0.0&&z<1.0)||vn.w<.5||a.w<.5||!finite3(vn.xyz)||dot(vn.xyz,vn.xyz)<1e-10){textureStore(output,pixel,base);return;}
 let ndc=vec2f((f32(id.x)+.5)/f32(size.x)*2.0-1.0,1.0-(f32(id.y)+.5)/f32(size.y)*2.0);
 let v=params.inverseProjection*vec4f(ndc,z,1);
 if(!(abs(v.w)>1e-8&&abs(v.w)<1e20)){textureStore(output,pixel,base);return;}
 let world=(params.inverseView*vec4f(v.xyz/v.w,1)).xyz;
 let n=normalize((params.inverseView*vec4f(vn.xyz,0)).xyz);
 if(!finite3(world)||!finite3(n)||!finite3(a.rgb)||any(a.rgb<vec3f(0))||any(a.rgb>vec3f(1))){textureStore(output,pixel,base);return;}
 let pos=world/params.settings.x;
 let center=vec3i(floor(pos));let orientation=face(n);
 var total=vec3f(0);var weight=0.0;
 for(var dz=-1;dz<=1;dz++){for(var dy=-1;dy<=1;dy++){for(var dx=-1;dx<=1;dx++){
  let cell=center+vec3i(dx,dy,dz);let k=keyFor(cell,orientation);if(k==0u){continue;}
  let entry=cache[hashKey(k)&(params.info.y-1u)];
  if(entry.identity.x!=k||params.info.z-entry.identity.y>u32(params.settings.z)||entry.position.w!=1.0){continue;}
  let delta=world-entry.position.xyz;let distance=length(delta);let alignment=dot(n,entry.normalCount.xyz);
  // A plane/normal gate limits, but cannot fully prevent, crossing nearby surfaces.
  let plane=abs(dot(delta,n));
  if(distance>params.settings.x*2.25||alignment<.9||plane>params.settings.x*.12){continue;}
  let t=clamp(1.0-distance/(params.settings.x*2.25),0.0,1.0);
  let w=pow(max(alignment,0.0),8.0)*t*t*(3.0-2.0*t);
  total+=entry.irradiance.xyz*w;weight+=w;
 }}}
 if(weight>1e-6){textureStore(output,pixel,vec4f(min(a.rgb*total/weight,vec3f(65504)),1));}
 else{textureStore(output,pixel,base);}
}
`;
