import type {GltfMaterialDescriptor,GltfTextureInfoDescriptor} from '../../gltf/materials/gltf-materials.ts';
import {prepareWorldGiSurfaceMaterial} from './world-gi-surface-material.ts';

/** Views/samplers are borrowed from the active scene and must remain alive until
 * all work using this group completes. Color views must decode sRGB in sampling. */
export interface WorldGiSurfaceTextureBinding {readonly view:GPUTextureView; readonly sampler:GPUSampler; readonly colorSpace:'srgb'}
export type WorldGiSurfaceBindings =
 | {readonly state:'ready';readonly layout:GPUBindGroupLayout;readonly group:GPUBindGroup;readonly uniform:GPUBuffer;
    /** Caller must fence outstanding uses before destroy. Scene textures are never destroyed here. */
    destroy():void}
 | {readonly state:'unavailable';readonly reason:string};

/**
 * Internal bridge to scene-owned texture views. Missing texture slots use a
 * caller-supplied, opaque white fallback view + sampler (unorm or sRGB), as a glTF
 * factor-only texture sample requires. The caller guarantees that fallback's
 * contents and source-view color spaces are valid and that the scene remains
 * alive; WebGPUTextureView does not expose its format or lifetime.
 *
 * The result describes base color/emission only, not visibility or GI. GPU
 * validation errors and device loss remain the enclosing renderer's responsibility.
 */
export function createWorldGiSurfaceBindings(device:GPUDevice,material:GltfMaterialDescriptor,
 options:{readonly uv0:boolean;readonly uv1:boolean;readonly emissiveStrength:number;readonly baseMip:number;readonly emissiveMip:number;
          readonly textures:ReadonlyMap<number,WorldGiSurfaceTextureBinding>;
          readonly whiteFallback:Pick<WorldGiSurfaceTextureBinding,'view'|'sampler'>; readonly layout?:GPUBindGroupLayout}):WorldGiSurfaceBindings {
 const no=(reason:string):WorldGiSurfaceBindings=>({state:'unavailable',reason});
 if(!device||!material||!options||!options.textures||!options.whiteFallback?.view||!options.whiteFallback?.sampler)return no('missing scene-owned bindings or white fallback');
 const missingBase=material.textures.baseColor===null,missingEmissive=material.textures.emissive===null;
 if(!options.uv0&&((!missingBase&&material.textures.baseColor?.texCoord===0)||(!missingEmissive&&material.textures.emissive?.texCoord===0)))return no('missing UV set');
 const fallbackDescriptor:GltfTextureInfoDescriptor={index:0,texCoord:0,colorSpace:'srgb'};
 const adapted:GltfMaterialDescriptor={...material,textures:{...material.textures,
  baseColor:material.textures.baseColor??fallbackDescriptor,emissive:material.textures.emissive??fallbackDescriptor}};
 const plan=prepareWorldGiSurfaceMaterial(adapted,{...options,uv0:options.uv0||missingBase||missingEmissive});
 if(plan.state!=='ready')return plan;
 const base=missingBase?options.whiteFallback:options.textures.get(plan.textureIndices[0]);
 const emissive=missingEmissive?options.whiteFallback:options.textures.get(plan.textureIndices[1]);
 if(!base||!emissive||(!missingBase&&options.textures.get(plan.textureIndices[0])?.colorSpace!=='srgb')||(!missingEmissive&&options.textures.get(plan.textureIndices[1])?.colorSpace!=='srgb'))return no('missing sRGB texture binding');
 let uniform:GPUBuffer|undefined;
 try{
  const layout=options.layout??device.createBindGroupLayout({label:'Terra surface material compute',entries:[
   {binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform',minBindingSize:112}},
   {binding:1,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'float'}},
   {binding:2,visibility:GPUShaderStage.COMPUTE,sampler:{type:'filtering'}},
   {binding:3,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'float'}},
   {binding:4,visibility:GPUShaderStage.COMPUTE,sampler:{type:'filtering'}},
  ]});
  uniform=device.createBuffer({label:'Terra surface material factors',size:112,usage:GPUBufferUsage.UNIFORM,mappedAtCreation:true});
  new Float32Array(uniform.getMappedRange()).set(plan.uniforms);uniform.unmap();
  const group=device.createBindGroup({label:'Terra surface material scene bindings',layout,entries:[
   {binding:0,resource:{buffer:uniform}},{binding:1,resource:base.view},{binding:2,resource:base.sampler},
   {binding:3,resource:emissive.view},{binding:4,resource:emissive.sampler}]});
  const owned=uniform;let destroyed=false;
  return {state:'ready',layout,group,uniform:owned,destroy(){if(!destroyed){destroyed=true;owned.destroy();}}};
 }catch(error){uniform?.destroy();return no(error instanceof Error?error.message:String(error));}
}
