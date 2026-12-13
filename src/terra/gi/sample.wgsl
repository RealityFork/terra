// Include sh.wgsl before this module. mip metadata uses global domain cells.
struct GiPatchInfo {firstMip:u32,mipCount:u32,baseLevel:u32,padding:u32}
struct GiMipInfo {bank:u32,originX:u32,originY:u32,width:u32,height:u32,gridMinX:u32,gridMinY:u32,globalLevel:u32}

// Call from a fragment shader before any non-uniform control flow.
fn giLod(domainUV:vec2f,patchInfo:GiPatchInfo)->f32 {
 let r=f32(1u<<patchInfo.baseLevel);
 let dx=dpdx(domainUV)*r;let dy=dpdy(domainUV)*r;
 let footprint=max(1.0,max(length(dx),length(dy)));
 return clamp(log2(footprint),0.0,f32(patchInfo.mipCount-1u));
}
fn giSampleMip(atlas:texture_2d_array<f32>,s:sampler,domainUV:vec2f,info:GiMipInfo)->array<vec4f,9> {
 let resolution=f32(1u<<info.globalLevel);
 let atlasUV=(vec2f(f32(info.originX),f32(info.originY))+domainUV*resolution-
  vec2f(f32(info.gridMinX),f32(info.gridMinY)))/vec2f(textureDimensions(atlas));
 var layers:array<vec4f,7>;
 for(var layer=0u;layer<7u;layer++){
  layers[layer]=textureSampleLevel(atlas,s,atlasUV,i32(info.bank*7u+layer),0.0);
 }
 var result:array<vec4f,9>;
 for(var k=0u;k<9u;k++){
  let i=k*3u;
  result[k]=vec4f(layers[i/4u][i%4u],layers[(i+1u)/4u][(i+1u)%4u],layers[(i+2u)/4u][(i+2u)%4u],0.0);
 }
 return result;
}
// The caller selects m0/m1 metadata after giLod.  A base-level sample reads
// only seven layers; derivatives are evaluated in giLod before branching.
fn giDiffuseFromAtlas(atlas:texture_2d_array<f32>,s:sampler,domainUV:vec2f,
 normalWorld:vec3f,diffuseReflectance:vec3f,coefficientScale:f32,
 mip0:GiMipInfo,mip1:GiMipInfo,lod:f32,m0:u32,m1:u32)->vec3f {
 var coefficients=giSampleMip(atlas,s,domainUV,mip0);
 let t=fract(lod);
 if(m1!=m0&&t>0.0){
  let next=giSampleMip(atlas,s,domainUV,mip1);
  for(var k=0u;k<9u;k++){coefficients[k]=mix(coefficients[k],next[k],t);}
 }
 return diffuseReflectance*giEvaluateIrradiance(coefficients,normalWorld)*coefficientScale/3.141592653589793;
}
