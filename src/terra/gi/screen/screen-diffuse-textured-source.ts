/**
 * Production material/model layout source prepass for the experimental
 * full-screen Lambert bounce. It is not a complete GI renderer.
 *
 * Group 0: camera uniform(144 B), light uniform(112 B), shadow depth,
 * comparison sampler. Group 1: existing 160 B glTF material + texture
 * bindings. Group 2: existing 144 B model uniform. Vertex stride 64 B.
 * Caller must admit only static OPAQUE/MASK, verify actual material bindings,
 * UV0/transform capability, complete alpha-tested shadow casters, same scene,
 * camera, shadow/light generation, and fence all borrowed resources.
 *
 * Outputs are view-space normal, source radiance, and diffuse reflectance.
 * A source W=0 is unknown (including outside the shadow map/PCF footprint),
 * never an unoccluded sample. Emission is not shadowed. Lambert diffuse and
 * normal-map basis use the renderer's texture semantics, not full PBR BRDF.
 */
export const SCREEN_DIFFUSE_TEXTURED_SOURCE_WGSL=/* wgsl */ `
struct ScreenCamera { viewProjection:mat4x4<f32>, view:mat4x4<f32>, cameraPosition:vec4<f32> }
struct ScreenLight { lightViewProjection:mat4x4<f32>, directionToLight:vec4<f32>, irradiance:vec4<f32>, params:vec4<f32> }
struct ScreenMaterial {
 baseColorFactor:vec4<f32>, emissiveFactor:vec4<f32>, factors:vec4<f32>, alpha:vec4<f32>,
 baseRow0:vec4<f32>,baseRow1:vec4<f32>,mrRow0:vec4<f32>,mrRow1:vec4<f32>,emissiveRow0:vec4<f32>,emissiveRow1:vec4<f32>,
}
struct ScreenModel {model:mat4x4<f32>,normalMatrix:mat4x4<f32>,orientation:vec4<f32>}
@group(0) @binding(0) var<uniform> camera:ScreenCamera;
@group(0) @binding(1) var<uniform> light:ScreenLight;
@group(0) @binding(2) var shadowDepth:texture_depth_2d;
@group(0) @binding(3) var shadowSampler:sampler_comparison;
@group(1) @binding(0) var<uniform> material:ScreenMaterial;
@group(1) @binding(1) var baseTexture:texture_2d<f32>;
@group(1) @binding(2) var baseSampler:sampler;
@group(1) @binding(3) var mrTexture:texture_2d<f32>;
@group(1) @binding(4) var mrSampler:sampler;
@group(1) @binding(5) var emissiveTexture:texture_2d<f32>;
@group(1) @binding(6) var emissiveSampler:sampler;
@group(1) @binding(7) var normalTexture:texture_2d<f32>;
@group(1) @binding(8) var normalSampler:sampler;
@group(2) @binding(0) var<uniform> model:ScreenModel;
struct ScreenVertex {
 @location(0) position:vec3<f32>,@location(1) normal:vec3<f32>,@location(2) uv:vec2<f32>,
 @location(3) tangent:vec4<f32>,@location(4) color:vec4<f32>,
}
struct ScreenVarying {
 @builtin(position) clip:vec4<f32>,@location(0) worldPosition:vec3<f32>,@location(1) worldNormal:vec3<f32>,
 @location(2) uv:vec2<f32>,@location(3) tangent:vec3<f32>,@location(4) tangentSign:f32,@location(5) color:vec4<f32>,
}
struct ScreenOutput {@location(0) normal:vec4<f32>,@location(1) source:vec4<f32>,@location(2) albedo:vec4<f32>}
fn screenSafeNormalize(v:vec3<f32>,fallback:vec3<f32>)->vec3<f32>{
 let len=dot(v,v);if(!(len>1e-20)){return fallback;}return v*inverseSqrt(len);
}
fn screenUv(uv:vec2<f32>,a:vec4<f32>,b:vec4<f32>)->vec2<f32>{
 let h=vec3<f32>(uv,1.0);return vec2<f32>(dot(a.xyz,h),dot(b.xyz,h));
}
@vertex fn terraTexturedScreenSourceVertex(v:ScreenVertex)->ScreenVarying{
 var o:ScreenVarying;let world=model.model*vec4<f32>(v.position,1.0);
 o.clip=camera.viewProjection*world;o.worldPosition=world.xyz;
 o.worldNormal=screenSafeNormalize((model.normalMatrix*vec4<f32>(v.normal,0.0)).xyz,vec3<f32>(0,0,1));
 o.uv=v.uv;o.tangent=(model.model*vec4<f32>(v.tangent.xyz,0.0)).xyz;o.tangentSign=v.tangent.w*model.orientation.x;o.color=v.color;return o;
}
@fragment fn terraTexturedScreenSourceFragment(v:ScreenVarying,@builtin(front_facing) front:bool)->ScreenOutput{
 let baseSample=textureSample(baseTexture,baseSampler,screenUv(v.uv,material.baseRow0,material.baseRow1));
 let mrSample=textureSample(mrTexture,mrSampler,screenUv(v.uv,material.mrRow0,material.mrRow1));
 let emissiveSample=textureSample(emissiveTexture,emissiveSampler,screenUv(v.uv,material.emissiveRow0,material.emissiveRow1));
 let normalSample=textureSample(normalTexture,normalSampler,v.uv).xyz*2.0-vec3<f32>(1.0);
 let alpha=material.baseColorFactor.a*baseSample.a*v.color.a;
 if(material.alpha.x>=1.5 || (material.alpha.x>0.5 && alpha<material.alpha.y)){discard;}
 var normal=screenSafeNormalize(v.worldNormal,vec3<f32>(0,0,1));
 if(material.factors.z>0.5 && !front){normal= -normal;}
 let tangentNormal=screenSafeNormalize(vec3<f32>(normalSample.xy*material.factors.w,normalSample.z),vec3<f32>(0,0,1));
 let projected=v.tangent-normal*dot(normal,v.tangent);
 let fallback=screenSafeNormalize(cross(normal,vec3<f32>(0,0,1)),screenSafeNormalize(cross(normal,vec3<f32>(0,1,0)),vec3<f32>(1,0,0)));
 let tangent=screenSafeNormalize(projected,fallback);let bitangent=v.tangentSign*cross(normal,tangent);
 normal=screenSafeNormalize(tangent*tangentNormal.x+bitangent*tangentNormal.y+normal*tangentNormal.z,normal);
 let viewNormal=screenSafeNormalize((camera.view*vec4<f32>(normal,0)).xyz,vec3<f32>(0,0,1));
 let albedo=max(material.baseColorFactor.rgb*baseSample.rgb*v.color.rgb,vec3<f32>(0))*(1.0-clamp(material.factors.x*mrSample.b,0.0,1.0));
 let emission=max(material.emissiveFactor.rgb*emissiveSample.rgb*material.emissiveFactor.a,vec3<f32>(0));
 let cosine=max(dot(normal,light.directionToLight.xyz),0.0);
 var valid=true;var visibility=1.0;
 if(cosine>0.0 && any(light.irradiance.xyz>vec3<f32>(0))){
  let clip=light.lightViewProjection*vec4<f32>(v.worldPosition,1.0);
  if(!(clip.w>1e-8 && clip.w<1e20)){valid=false;}
  else{
   let ndc=clip.xyz/clip.w;let uv=vec2<f32>(ndc.x*.5+.5,.5-ndc.y*.5);
   let size=vec2<f32>(textureDimensions(shadowDepth));let border=1.5/size;
   if(any(uv<border)||any(uv>vec2<f32>(1)-border)||!(ndc.z>=0.0 && ndc.z<=1.0)){valid=false;}
   else{
    visibility=0.0;
    for(var y:i32=-1;y<=1;y++){for(var x:i32=-1;x<=1;x++){
     visibility+=textureSampleCompareLevel(shadowDepth,shadowSampler,uv+vec2<f32>(f32(x),f32(y))/size,ndc.z-light.params.x);
    }}visibility/=9.0;
   }
  }
 }
 let radiance=emission+albedo*light.irradiance.xyz*(cosine*visibility/3.141592653589793);
 return ScreenOutput(vec4<f32>(viewNormal,1.0),select(vec4<f32>(0.0),vec4<f32>(min(radiance,vec3<f32>(65504)),1.0),valid),vec4<f32>(albedo,1.0));
}
`;
