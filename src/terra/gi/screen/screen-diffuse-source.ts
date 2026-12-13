import type {StaticMaterial,StaticPrimitive} from '../../gltf/gltf-static-mesh.ts';
import {composeTerraPbrLightingShader} from '../../lighting/pbr-lighting.ts';

/**
 * Narrow source prepass admission. unoccludedDiagnostic is a deliberate
 * contract: this shader does not trace source-to-light visibility and must not
 * be treated as a shadow-aware source for an arbitrary scene.
 * Caller owns scene/pose/view revision, transforms, attachment lifetime and
 * all unsupported extension checks. No final HDR color is used.
 */
export function screenDiffuseSourceEligibility(material:StaticMaterial|undefined,primitive:StaticPrimitive,
 options:{readonly staticScene:boolean;readonly extensionsSupported:boolean;readonly unoccludedDiagnostic:boolean}):
 {readonly state:'ready'}|{readonly state:'unavailable';readonly reason:string} {
 const no=(reason:string)=>({state:'unavailable' as const,reason});
 if(!options||options.staticScene!==true||options.extensionsSupported!==true||options.unoccludedDiagnostic!==true)
  return no('static unoccluded diagnostic and verified extensions required');
 if(!material||material.alphaMode!=='OPAQUE'||material.doubleSided||material.metallicFactor!==0||
    material.emissiveFactor.some(v=>v!==0)||material.iorSpecular||
    (material.textureInfos&&Object.values(material.textureInfos).some(v=>v!==null)))
  return no('unsupported source material');
 if(!primitive||primitive.mode!==4||!(primitive.positions instanceof Float32Array)||
    !primitive.positions.length||primitive.positions.length%3||!(primitive.normals instanceof Float32Array)||
    primitive.normals.length!==primitive.positions.length||!(primitive.indices instanceof Uint32Array)||
    !primitive.indices.length||primitive.indices.length%3||!primitive.attributes||primitive.attributes.COLOR_0!==undefined)
  return no('unsupported source geometry or normal');
 return {state:'ready'};
}

/**
 * Unshadowed factor-only PBR diffuse source prepass, not GI. Explicit directional
 * irradiance uses the renderer's dielectric Fresnel diffuse weight and N dot L. MRT0 is view-space
 * normal with W=1; MRT1 is linear outgoing direct diffuse with W=1. Clear both
 * attachments to zero and depth32float to one. No ambient, SH, specular,
 * emissive, tone mapping, alpha masking or source-light occlusion.
 *
 * group0/binding0: camera {viewProjection,view,cameraPosition}; group1/binding0: existing
 * material baseColorFactor at offset zero; group2/binding0: existing model
 * {model,normalMatrix,orientation}; group3/binding0: {directionToLight,irradiance}.
 * Host supplies finite unit direction, linear bounded RGB, matching viewport,
 * projection and pose, rigid view, and correct CW/CCW pipeline for determinant.
 */
export const SCREEN_DIFFUSE_SOURCE_WGSL=composeTerraPbrLightingShader(/* wgsl */ `
struct ScreenSourceCamera { viewProjection:mat4x4<f32>, view:mat4x4<f32>, cameraPosition:vec4<f32> }
struct ScreenSourceMaterial { baseColorFactor:vec4<f32> }
struct ScreenSourceModel { model:mat4x4<f32>, normalMatrix:mat4x4<f32>, orientation:vec4<f32> }
struct ScreenSourceLight { directionToLight:vec4<f32>, irradiance:vec4<f32> }
@group(0) @binding(0) var<uniform> sourceCamera:ScreenSourceCamera;
@group(1) @binding(0) var<uniform> sourceMaterial:ScreenSourceMaterial;
@group(2) @binding(0) var<uniform> sourceModel:ScreenSourceModel;
@group(3) @binding(0) var<uniform> sourceLight:ScreenSourceLight;
struct ScreenSourceVertex { @location(0) position:vec3<f32>, @location(1) normal:vec3<f32> }
struct ScreenSourceVarying { @builtin(position) clip:vec4<f32>, @location(0) worldNormal:vec3<f32>, @location(1) worldPosition:vec3<f32> }
struct ScreenSourceOutput { @location(0) normal:vec4<f32>, @location(1) radiance:vec4<f32> }
@vertex fn terraScreenSourceVertex(input:ScreenSourceVertex)->ScreenSourceVarying {
 var out:ScreenSourceVarying;
 let position=sourceModel.model*vec4<f32>(input.position,1.0);
 out.clip=sourceCamera.viewProjection*position;out.worldPosition=position.xyz;
 out.worldNormal=(sourceModel.normalMatrix*vec4<f32>(input.normal,0.0)).xyz;
 return out;
}
@fragment fn terraScreenSourceFragment(input:ScreenSourceVarying)->ScreenSourceOutput {
 let worldNormal=normalize(input.worldNormal);
 let viewNormal=normalize((sourceCamera.view*vec4<f32>(worldNormal,0.0)).xyz);
 let light=sourceLight.directionToLight.xyz;
 let view=terraPbrSafeNormalize(sourceCamera.cameraPosition.xyz-input.worldPosition);
 let halfVector=terraPbrSafeNormalize(view+light);
 let noV=max(dot(worldNormal,view),0.0);let cosine=max(dot(worldNormal,light),0.0);
 var diffuse=vec3<f32>(0.0);
 if(noV>TERRA_PBR_EPSILON&&cosine>TERRA_PBR_EPSILON&&dot(halfVector,halfVector)>0.5){
  let fresnel=terraPbrFresnelSchlick(vec3<f32>(0.04),clamp(dot(view,halfVector),0.0,1.0));
  diffuse=(vec3<f32>(1.0)-fresnel)*sourceMaterial.baseColorFactor.rgb*sourceLight.irradiance.rgb*(cosine/TERRA_PBR_PI);
 }
 return ScreenSourceOutput(vec4<f32>(viewNormal,1.0),vec4<f32>(min(diffuse,vec3<f32>(65504.0)),1.0));
}
`);
