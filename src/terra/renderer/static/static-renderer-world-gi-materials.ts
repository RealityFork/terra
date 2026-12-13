import { worldGiBatchMaterialEligibility } from '../../gi/world/world-gi-textured-bounce.ts';
import type { GltfMaterialDescriptor } from '../../gltf/materials/gltf-materials.ts';
import type { WorldGiSurfaceTextureBinding } from '../../gi/world/world-gi-surface-material-bindings.ts';
import type { GltfPbrMaterialTextureSet } from '../../gltf/materials/gltf-pbr-texture-gpu.ts';
import { prepareWorldGiSurfaceMaterial } from '../../gi/world/world-gi-surface-material.ts';
import { prepareWorldGiMetallicMaterial, type WorldGiLinearMrBinding } from '../../gi/world/world-gi-metallic-material.ts';

/** Resolve a complete, generation-owned material manifest. Views/samplers are
 * borrowed from the scene and must outlive all submitted work. */
export function prepareWorldGiMaterialBatches(
 ids: readonly number[], materials: readonly GltfMaterialDescriptor[], rawDocument: unknown,
 textures: ReadonlyMap<number, { readonly view:GPUTextureView; readonly sampler:GPUSampler }>,
 options?:{readonly diagnosticMetallic:true;readonly pbrTextureSets:readonly GltfPbrMaterialTextureSet[];readonly normalTransformSupported?:true;readonly allowDoubleSidedDonors?:true;readonly allowColorEmission?:true},
): readonly { readonly id:number; readonly material:GltfMaterialDescriptor; readonly texture:WorldGiSurfaceTextureBinding|null;readonly emissiveTexture?:WorldGiSurfaceTextureBinding|null;
 /** null means no MR image: caller uses scene-owned white linear fallback. */
 readonly metallicTexture?:WorldGiLinearMrBinding|null;readonly normalMapIgnored?:boolean }[] {
 if(!Array.isArray(ids)||ids.length<1||ids.length>32||!Array.isArray(materials)||!rawDocument||
    typeof rawDocument!=='object'||Array.isArray(rawDocument))throw Error('Invalid world GI material manifest');
 const rawMaterials=(rawDocument as {materials?:unknown}).materials;
 if(!Array.isArray(rawMaterials))throw Error('World GI material metadata missing');
 const seen=new Set<number>(),pbrByMaterial=new Map<number,GltfPbrMaterialTextureSet>();
 if(options){
  if(options.diagnosticMetallic!==true||!Array.isArray(options.pbrTextureSets))throw Error('Invalid diagnostic metallic bindings');
  for(const set of options.pbrTextureSets){const id=set?.sourceMaterialIndex;if(!Number.isSafeInteger(id)||id===null||id<0||pbrByMaterial.has(id))throw Error('Invalid duplicate PBR material identity');pbrByMaterial.set(id,set);}
 }
 return Object.freeze(ids.map(id=>{
  if(!Number.isSafeInteger(id)||id<0||id>4095||seen.has(id))throw Error('Invalid or duplicate world GI material ID');
  seen.add(id);
  const material=materials[id],raw=rawMaterials[id];
  if(!material||material.sourceIndex!==id||!raw||typeof raw!=='object'||Array.isArray(raw))throw Error('World GI material identity mismatch');
  const r=raw as {extensions?:unknown;emissiveTexture?:{extensions?:unknown};normalTexture?:{extensions?:unknown};pbrMetallicRoughness?:{baseColorTexture?:{extensions?:unknown};metallicRoughnessTexture?:{extensions?:unknown}}};
  const extension=r.extensions,textureExtension=r.pbrMetallicRoughness?.baseColorTexture?.extensions,mrExtension=r.pbrMetallicRoughness?.metallicRoughnessTexture?.extensions,normalExtension=r.normalTexture?.extensions,emissiveExtension=r.emissiveTexture?.extensions;
  const allowed=extension===undefined||(!!extension&&typeof extension==='object'&&!Array.isArray(extension)&&Object.keys(extension).length===0);
  const allowedTexture=textureExtension===undefined||(!!textureExtension&&typeof textureExtension==='object'&&!Array.isArray(textureExtension)&&
    Object.keys(textureExtension).every(key=>key==='KHR_texture_transform'));
  const allowedMr=mrExtension===undefined||(!!mrExtension&&typeof mrExtension==='object'&&!Array.isArray(mrExtension)&&
    Object.keys(mrExtension).every(key=>key==='KHR_texture_transform'));
  const allowedNormal=normalExtension===undefined||(!!normalExtension&&typeof normalExtension==='object'&&!Array.isArray(normalExtension)&&
    Object.keys(normalExtension).every(key=>key==='KHR_texture_transform'));
  const allowedEmissive=emissiveExtension===undefined||(!!emissiveExtension&&typeof emissiveExtension==='object'&&!Array.isArray(emissiveExtension)&&
    Object.keys(emissiveExtension).every(key=>key==='KHR_texture_transform'));
  const extended=options?.allowColorEmission===true;
  if(extended&&(material.textures.baseColor===undefined||material.textures.emissive===undefined))throw Error('World GI surface descriptor unavailable');
  const fallback={index:0,texCoord:0,colorSpace:'srgb' as const};
  if(extended){const surface=prepareWorldGiSurfaceMaterial({...material,textures:{...material.textures,baseColor:material.textures.baseColor??fallback,emissive:material.textures.emissive??fallback}},
    {uv0:true,uv1:false,emissiveStrength:1,baseMip:0,emissiveMip:0});
   if(surface.state!=='ready'||!allowedEmissive)throw Error('World GI emission or texture unavailable');}
  // Reuse the existing strict gate for every feature other than MR and the
  // explicitly diagnosed geometric-normal approximation. The original
  // descriptor remains intact and is returned for actual MR sampling.
  // Only the explicitly admitted donor path may use double-sided OPAQUE;
  // retain the original alpha mode and return the original descriptor.
  const checked=options?{...material,parameters:{...material.parameters,...(extended?{emissiveFactor:[0,0,0] as [number,number,number]}:{}),...(options.allowDoubleSidedDonors===true&&material.parameters.alphaMode==='OPAQUE'?{doubleSided:false}:{}),pbrMetallicRoughness:{...material.parameters.pbrMetallicRoughness,metallicFactor:0}},
   textures:{...material.textures,...(extended?{baseColor:material.textures.baseColor??fallback,emissive:null}:{}),metallicRoughness:null,normal:null}}:material;
  const eligible=worldGiBatchMaterialEligibility(checked,{uv0:true,noVertexColors:true,extensionsSupported:allowed&&allowedTexture&&(!options||(allowedMr&&allowedNormal))});
  if(eligible.state!=='ready')throw Error('World GI material '+id+': '+eligible.reason);
  const base=material.textures.baseColor,binding=base?textures.get(base.index):undefined;
  if((!binding?.view||!binding.sampler)&&(!extended||base!==null))throw Error('World GI base-color texture binding unavailable for material '+id);
  const emission=material.textures.emissive,emissiveBinding=extended&&emission?textures.get(emission.index):undefined;
  if(extended&&emission&&(!emissiveBinding?.view||!emissiveBinding.sampler))throw Error('World GI emissive texture binding unavailable for material '+id);
  if(!options)return Object.freeze({id,material,texture:Object.freeze({...binding!,colorSpace:'srgb' as const})});
  const plan=prepareWorldGiMetallicMaterial(material,{uv0:true,mip:0});
  if(plan.state!=='ready')throw Error('World GI metallic material '+id+': '+plan.reason);
  let metallicTexture:WorldGiLinearMrBinding|null=null;
  if(plan.textureIndex!==null){
   const set=pbrByMaterial.get(id),mr=set?.metallicRoughness;
   if(!mr||mr.metallicChannel!=='b'||mr.binding.textureIndex!==plan.textureIndex||
      mr.binding.colorSpace!=='linear'||mr.binding.texCoord!==0||!mr.binding.texture?.view||!mr.binding.texture?.sampler)
    throw Error('World GI linear metallic texture binding unavailable for material '+id);
   metallicTexture=Object.freeze({view:mr.binding.texture.view,sampler:mr.binding.texture.sampler,colorSpace:'linear' as const});
  }
  const normal=material.textures.normal;let normalMapIgnored=false;
  if(normal){
   const transform=normal.textureTransform;
   if(!Number.isSafeInteger(normal.index)||normal.index<0||normal.colorSpace!=='linear'||normal.texCoord!==0||
      (transform&&options.normalTransformSupported!==true)||
      (transform&&(transform.texCoord!==0||!Number.isFinite(transform.rotation)||transform.offset.length!==2||transform.scale.length!==2||
       ![...transform.offset,...transform.scale].every(Number.isFinite))))
    throw Error('World GI normal texture requires supported linear UV0');
   const set=pbrByMaterial.get(id),mapped=set?.normal;
   if(!mapped||mapped.channels!=='rgb'||mapped.coordinateSpace!=='tangent'||mapped.binding.textureIndex!==normal.index||
      mapped.binding.colorSpace!=='linear'||mapped.binding.texCoord!==0||!mapped.binding.texture?.view||!mapped.binding.texture?.sampler)
    throw Error('World GI normal texture binding unavailable for material '+id);
   // The map is retained for the normal direct PBR path, never sampled by GI.
   normalMapIgnored=true;
  }
  return Object.freeze({id,material,texture:binding?Object.freeze({...binding,colorSpace:'srgb' as const}):null,
   ...(extended?{emissiveTexture:emissiveBinding?Object.freeze({...emissiveBinding,colorSpace:'srgb' as const}):null}:{}),metallicTexture,normalMapIgnored});
 }));
}
