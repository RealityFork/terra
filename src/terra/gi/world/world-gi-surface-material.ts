import type { GltfMaterialDescriptor, GltfTextureInfoDescriptor } from '../../gltf/materials/gltf-materials.ts';

/**
 * Internal material sampling seam, not GI: caller owns the validated material,
 * sRGB texture views and their glTF samplers until GPU completion. The two
 * textures are mandatory in this narrow slice; no white fallback is implied.
 * Other PBR channels, normal mapping, lighting and visibility are not evaluated.
 */
export type WorldGiSurfaceMaterialPlan =
  | { readonly state:'ready'; readonly uniforms:Float32Array; readonly textureIndices:readonly [number,number] }
  | { readonly state:'unavailable'; readonly reason:string };

export function prepareWorldGiSurfaceMaterial(material:GltfMaterialDescriptor, options:{
 readonly uv0:boolean; readonly uv1:boolean; readonly emissiveStrength:number;
 readonly baseMip:number; readonly emissiveMip:number;
}):WorldGiSurfaceMaterialPlan {
 const no=(reason:string):WorldGiSurfaceMaterialPlan=>({state:'unavailable',reason});
 if(!material || !options || material.parameters.alphaMode!=='OPAQUE')return no('only OPAQUE is supported');
 const base=material.textures.baseColor,emissive=material.textures.emissive;
 if(!base||!emissive)return no('baseColor and emissive textures are required');
 const validTex=(t:GltfTextureInfoDescriptor)=>Number.isSafeInteger(t.index)&&t.index>=0&&
   t.colorSpace==='srgb'&&(t.texCoord===0?options.uv0:t.texCoord===1?options.uv1:false);
 if(!validTex(base)||!validTex(emissive))return no('unsupported texture, color space, or missing UV set');
 const baseFactor=material.parameters.pbrMetallicRoughness.baseColorFactor,emission=material.parameters.emissiveFactor;
 if(baseFactor.length!==4||emission.length!==3||[...baseFactor,...emission].some(x=>!Number.isFinite(x)||x<0||x>1)||
   !Number.isFinite(options.emissiveStrength)||options.emissiveStrength<0||
   !Number.isFinite(options.baseMip)||options.baseMip<0||!Number.isFinite(options.emissiveMip)||options.emissiveMip<0)
   return no('invalid factors or mip');
 const row=(t:GltfTextureInfoDescriptor):number[]|null=>{
  const x=t.textureTransform;
  if(!x)return [1,0,0,0,0,1,0,0];
  if(x.texCoord!==t.texCoord||!Number.isFinite(x.rotation)||x.offset.length!==2||x.scale.length!==2||
     ![...x.offset,...x.scale].every(Number.isFinite))return null;
  const c=Math.cos(x.rotation),s=Math.sin(x.rotation);
  return [c*x.scale[0],-s*x.scale[1],x.offset[0],0,s*x.scale[0],c*x.scale[1],x.offset[1],0];
 };
 const a=row(base),b=row(emissive);if(!a||!b)return no('invalid texture transform');
 // Seven vec4s: base factor, emission+strength, four affine rows, selectors+mips.
 const values=[...baseFactor,...emission,options.emissiveStrength,...a,...b,base.texCoord,emissive.texCoord,options.baseMip,options.emissiveMip];
 const uniforms=new Float32Array(values);if(!Array.from(uniforms).every(Number.isFinite))return no('values exceed float32');
 return {state:'ready',uniforms,textureIndices:[base.index,emissive.index]};
}

/** Bindings are internal WGSL module ABI; UVs and vertex color are caller-evaluated.
 * Both texture views MUST be sRGB views so textureSampleLevel decodes to linear.
 * GPU output contains base RGBA and emissive RGB, never light or GI.
 */
export const WORLD_GI_SURFACE_MATERIAL_WGSL=/* wgsl */ `
struct TerraSurfaceMaterial {
 baseFactor:vec4<f32>, emissionStrength:vec4<f32>,
 baseRow0:vec4<f32>, baseRow1:vec4<f32>, emissiveRow0:vec4<f32>, emissiveRow1:vec4<f32>,
 selectorsMips:vec4<f32>,
}
struct TerraSurfaceValue { base:vec4<f32>, emissive:vec3<f32> }
@group(0) @binding(0) var<uniform> surfaceMaterial:TerraSurfaceMaterial;
@group(0) @binding(1) var baseTexture:texture_2d<f32>;
@group(0) @binding(2) var baseSampler:sampler;
@group(0) @binding(3) var emissiveTexture:texture_2d<f32>;
@group(0) @binding(4) var emissiveSampler:sampler;
fn terraSurfaceUv(uv0:vec2<f32>,uv1:vec2<f32>,selector:f32,r0:vec4<f32>,r1:vec4<f32>)->vec2<f32> {
 let uv=select(uv0,uv1,selector>0.5);
 return vec2<f32>(dot(r0.xy,uv)+r0.z,dot(r1.xy,uv)+r1.z);
}
fn terraSampleSurface(uv0:vec2<f32>,uv1:vec2<f32>,vertexColor:vec4<f32>)->TerraSurfaceValue {
 let a=terraSurfaceUv(uv0,uv1,surfaceMaterial.selectorsMips.x,surfaceMaterial.baseRow0,surfaceMaterial.baseRow1);
 let b=terraSurfaceUv(uv0,uv1,surfaceMaterial.selectorsMips.y,surfaceMaterial.emissiveRow0,surfaceMaterial.emissiveRow1);
 let base=textureSampleLevel(baseTexture,baseSampler,a,surfaceMaterial.selectorsMips.z)*surfaceMaterial.baseFactor*vertexColor;
 let e=textureSampleLevel(emissiveTexture,emissiveSampler,b,surfaceMaterial.selectorsMips.w).rgb*
       surfaceMaterial.emissionStrength.rgb*surfaceMaterial.emissionStrength.a;
 return TerraSurfaceValue(base,e);
}
`;
