import {WORLD_GI_MULTI_TRAVERSAL_WGSL} from './geometry/world-gi-bvh-multi-traversal.ts';
import {WORLD_GI_MASK_ALPHA_INTERVAL_WGSL} from './world-gi-mask-alpha.ts';

/** Experimental bounded seam for a single-material range. The caller must
 * bind a validated immutable 32-byte uniform for every range, prove complete
 * geometry/material/scene identity, and provide an inclusive certified alpha
 * interval covering every relevant point/mip/texture/filter/vertex alpha for
 * this range. Mode 0=OPAQUE, 1=MASK, anything else=unavailable.
 *
 * Global per-range intervals are intentionally coarse: Khronos Sponza's
 * mixed-alpha textures produce [0,1] and remain unavailable. A future
 * per-candidate interval producer is required before enabling textured MASK.
 * Bind group 0 binding 7 is a UNIFORM (seven BVH storage bindings remain);
 * group 1 retains the eighth storage binding and its existing params.
 * Do not use in production until owner admission and real source provenance
 * are wired; never interpret unsupported ranges as transparent. */
const marker='@group(0) @binding(6) var<storage,read> worldInstances:array<TerraWorldInstance>;';
const hit='     if(hit.valid!=0u){';
function once(source:string,needle:string,replacement:string){
 if(source.split(needle).length!==2)throw Error('world GI MASK shader ABI changed');
 return source.replace(needle,replacement);
}
let shader=once(WORLD_GI_MULTI_TRAVERSAL_WGSL,marker,marker+`
struct TerraMaskRange { identity:vec4<u32>, alpha:vec4<f32> }
@group(0) @binding(7) var<uniform> worldMaskRange:TerraMaskRange;
`);
shader=once(shader,hit,`     if(hit.valid!=0u){
      // Complete range provenance, mode and finite bounds are host-validated.
      if(instance.info.z!=worldMaskRange.identity.x||geometry.materialId!=worldMaskRange.identity.y||
         worldMaskRange.identity.w!=1u||worldMaskRange.identity.z>1u){answer.status=2u;return answer;}
      if(worldMaskRange.identity.z==1u){
       let mask=terraWorldGiMaskClassify(worldMaskRange.alpha.xy,worldMaskRange.alpha.z);
       if(mask==0u){continue;}if(mask!=1u){answer.status=2u;return answer;}
      }`);
export const WORLD_GI_MASK_MULTI_TRAVERSAL_WGSL=WORLD_GI_MASK_ALPHA_INTERVAL_WGSL+'\n'+shader;
