import type {StaticSceneGLB} from '../../gltf/gltf-static-scene.ts';
import type {TerraTexture} from '../../materials/texture.ts';
import type {GltfPbrMaterialTextureSet} from '../../gltf/materials/gltf-pbr-texture-gpu.ts';
import {collectWorldGiStaticTypedInventory} from './world-gi-static-typed-inventory.ts';
import {measureWorldGiSceneResourceInventory} from './world-gi-scene-resource-inventory.ts';

/** Known retained payload only, under a caller-held immutable scene lease.
 * This inventory is NOT admission evidence: the caller must separately bound
 * retained input/document/descriptor and JS payload, decoded and transient
 * allocations, renderer-global and optional owners, and overlapping scenes.
 * GPU object identity, destruction and lifetime are caller responsibilities. */
export function inspectWorldGiStaticSceneInventory(input:{
 readonly parsed:StaticSceneGLB;
 readonly buffers:readonly GPUBuffer[];
 readonly textures:readonly TerraTexture[];
 readonly pbrTextureSets:readonly GltfPbrMaterialTextureSet[];
 readonly gpuEstimateBytes:number;
 readonly maxEntries:number;
 readonly typedLimits:{readonly maxPrimitives:number;readonly maxNodes:number;readonly maxMaterials:number;readonly maxAttributes:number;readonly maxBytes:number};
 readonly isCurrent:()=>boolean;
}){
 const safe=(n:number)=>Number.isSafeInteger(n)&&n>=0;
 if(!input||!Array.isArray(input.buffers)||!Array.isArray(input.textures)||!Array.isArray(input.pbrTextureSets)||
    !safe(input.gpuEstimateBytes)||!safe(input.maxEntries)||input.maxEntries<1||input.maxEntries>100000||
    input.buffers.length+input.textures.length+input.pbrTextureSets.length*3>input.maxEntries||typeof input.isCurrent!=='function')
  throw Error('invalid static scene inventory');
 const typed=collectWorldGiStaticTypedInventory(input.parsed,{...input.typedLimits,isCurrent:input.isCurrent});
 const textures:GPUTexture[]=[];
 const add=(wrapper:TerraTexture)=>{
  if(!wrapper||!wrapper.texture||!wrapper.view||!wrapper.sampler||
     wrapper.format!==wrapper.texture.format||wrapper.mipLevelCount!==wrapper.texture.mipLevelCount)
   throw Error('invalid scene texture wrapper');
  textures.push(wrapper.texture);
 };
 for(const texture of input.textures)add(texture);
 for(const set of input.pbrTextureSets){
  if(!set||!safe(set.byteSize))throw Error('invalid PBR texture set');
  for(const slot of [set.metallicRoughness,set.normal,set.occlusion])if(slot!==null){if(!slot?.binding)throw Error('invalid PBR texture slot');add(slot.binding.texture);}
 }
 if(!input.isCurrent())throw new DOMException('Scene changed','AbortError');
 const charge=measureWorldGiSceneResourceInventory({inventoryComplete:true,cpuBuffers:typed.buffers,gpuBuffers:input.buffers,gpuTextures:textures,
  cpuOtherUpperBytes:typed.nodeMatrixBytes,decodedImageUpperBytes:0,transientUpperBytes:0,maxEntries:input.maxEntries});
 const knownGpuBytes=charge.gpuBufferBytes+charge.gpuTextureBytes;
 if(!safe(knownGpuBytes))throw Error('static scene GPU inventory overflow');
 return Object.freeze({sourceIdentity:input.parsed,charge,knownGpuBytes,gpuEstimateBytes:input.gpuEstimateBytes,
  missing:Object.freeze(['retained input and document','descriptor and JS payload','decoded images and transient allocations','renderer-global and optional owners','candidate and retired overlap'] as const)});
}
