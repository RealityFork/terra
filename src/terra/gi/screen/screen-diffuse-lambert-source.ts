/**
 * Factor-only Lambertian direct diffuse for the experimental hybrid GI path.
 * The same baseColor / pi * irradiance * max(N dot L, 0) convention is used
 * by world GI. It is an approximation to the renderer's full PBR lighting.
 * Source-to-light visibility must still be applied before tracing this source.
 * The admission and resource contract is identical to screen-diffuse-source.ts.
 */
export const SCREEN_DIFFUSE_LAMBERT_SOURCE_WGSL=/* wgsl */ `
struct ScreenSourceCamera { viewProjection:mat4x4<f32>, view:mat4x4<f32>, cameraPosition:vec4<f32> }
struct ScreenSourceMaterial { baseColorFactor:vec4<f32> }
struct ScreenSourceModel { model:mat4x4<f32>, normalMatrix:mat4x4<f32>, orientation:vec4<f32> }
struct ScreenSourceLight { directionToLight:vec4<f32>, irradiance:vec4<f32> }
@group(0) @binding(0) var<uniform> sourceCamera:ScreenSourceCamera;
@group(1) @binding(0) var<uniform> sourceMaterial:ScreenSourceMaterial;
@group(2) @binding(0) var<uniform> sourceModel:ScreenSourceModel;
@group(3) @binding(0) var<uniform> sourceLight:ScreenSourceLight;
struct ScreenSourceVertex { @location(0) position:vec3<f32>, @location(1) normal:vec3<f32> }
struct ScreenSourceVarying { @builtin(position) clip:vec4<f32>, @location(0) worldNormal:vec3<f32> }
struct ScreenSourceOutput { @location(0) normal:vec4<f32>, @location(1) radiance:vec4<f32> }
@vertex fn terraScreenSourceVertex(input:ScreenSourceVertex)->ScreenSourceVarying {
 var out:ScreenSourceVarying;
 out.clip=sourceCamera.viewProjection*sourceModel.model*vec4<f32>(input.position,1.0);
 out.worldNormal=(sourceModel.normalMatrix*vec4<f32>(input.normal,0.0)).xyz;
 return out;
}
@fragment fn terraScreenSourceFragment(input:ScreenSourceVarying)->ScreenSourceOutput {
 let worldNormal=normalize(input.worldNormal);
 let viewNormal=normalize((sourceCamera.view*vec4<f32>(worldNormal,0.0)).xyz);
 let cosine=max(dot(worldNormal,sourceLight.directionToLight.xyz),0.0);
 let diffuse=sourceMaterial.baseColorFactor.rgb*sourceLight.irradiance.rgb*(cosine/3.141592653589793);
 return ScreenSourceOutput(vec4<f32>(viewNormal,1.0),vec4<f32>(min(diffuse,vec3<f32>(65504.0)),1.0));
}
`;
