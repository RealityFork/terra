import {WORLD_GI_BVH_TRAVERSAL_WGSL} from './geometry/world-gi-bvh-traversal.ts';
import {WORLD_GI_SURFACE_MATERIAL_WGSL} from './world-gi-surface-material.ts';
import type {GltfMaterialDescriptor} from '../../gltf/materials/gltf-materials.ts';

/** Fail closed before dispatch: caller must inspect original extension metadata,
 * provide one shared material and reject vertex colors across selected draws. */
export function worldGiTexturedMaterialEligibility(material:GltfMaterialDescriptor,options:{
 readonly uv0:boolean;readonly noVertexColors:boolean;readonly extensionsSupported:boolean;readonly oneMaterial:boolean;
}):{readonly state:'ready'}|{readonly state:'unavailable';readonly reason:string} {
 const no=(reason:string)=>({state:'unavailable' as const,reason});
 if(!material||!options||options.oneMaterial!==true||options.noVertexColors!==true||options.extensionsSupported!==true)
  return no('unverified material, vertex colors or extension');
 const p=material.parameters,t=material.textures;
 if(p.alphaMode!=='OPAQUE'||p.doubleSided||p.pbrMetallicRoughness.metallicFactor!==0||
    p.emissiveFactor.some(v=>v!==0)||t.emissive||t.metallicRoughness||t.normal||t.occlusion)
  return no('unsupported non-diffuse, non-opaque, emissive or additional texture');
 if(!t.baseColor||t.baseColor.texCoord!==0||t.baseColor.colorSpace!=='srgb'||options.uv0!==true)
  return no('missing or unsupported UV0 baseColor texture');
 return {state:'ready'};
}

/** Validate one entry of a separately admitted multi-material manifest. */
export function worldGiBatchMaterialEligibility(material:GltfMaterialDescriptor,options:{
 readonly uv0:boolean;readonly noVertexColors:boolean;readonly extensionsSupported:boolean;
}):{readonly state:'ready'}|{readonly state:'unavailable';readonly reason:string} {
 return worldGiTexturedMaterialEligibility(material,{...options,oneMaterial:true});
}

/**
 * Two-pass single-material UV0 proposal, no public renderer integration yet.
 * Record: position, normal, receiverUV0.xy, direction, output, hitIds(u32),
 * baryCos; seven vec4s / 112 bytes. output.w: 0 miss/blocked, 1 valid,
 * 2 invalid or pending. Input receiverUV0 is barycentric at its source patch.
 * This is one cosine-weighted sample, no history, normal maps, alpha mask,
 * metallic, emissive or specular. Caller enforces scene eligibility, immutable
 * revisions, budget, exact UV0 provenance, sampled mip and visibility extent.
 */
export const WORLD_GI_TEXTURED_BOUNCE_RECORD_BYTES=112;
const RECORDS=/* wgsl */ `
struct TerraTexturedBounceRecord {
 position:vec4<f32>, normal:vec4<f32>, receiverUv:vec4<f32>, direction:vec4<f32>,
 output:vec4<f32>, hitIds:vec4<u32>, baryCos:vec4<f32>,
}
`;
/** Group 0: seven BVH buffers. Group 1: records + 64-byte light/root params. */
export const WORLD_GI_TEXTURED_BOUNCE_TRACE_WGSL=WORLD_GI_BVH_TRAVERSAL_WGSL+'\n'+RECORDS+/* wgsl */ `
struct TerraTexturedTraceParams { info:vec4<u32>, light:vec4<f32>, power:vec4<f32>, bounds:vec4<f32> }
@group(1) @binding(0) var<storage,read_write> texturedRecords:array<TerraTexturedBounceRecord>;
@group(1) @binding(1) var<uniform> texturedParams:TerraTexturedTraceParams;
@compute @workgroup_size(64) fn terraTexturedBounceTrace(@builtin(global_invocation_id) id:vec3<u32>){
 if(id.x>=texturedParams.info.y||id.x>=arrayLength(&texturedRecords)){return;}
 let r=texturedRecords[id.x];texturedRecords[id.x].output=vec4<f32>(0.0,0.0,0.0,2.0);
 texturedRecords[id.x].hitIds=vec4<u32>(0u);let n=r.normal.xyz;let ray=r.direction.xyz;let l=texturedParams.light.xyz;
 let eps=texturedParams.bounds.x;let maximum=texturedParams.bounds.y;
 if(!terraWorldFinite(r.position.xyz)||!terraWorldFinite(n)||!terraWorldFinite(ray)||!terraWorldFinite(l)||
    abs(length(n)-1.0)>0.0001||abs(length(ray)-1.0)>0.0001||abs(length(l)-1.0)>0.0001||
    !(eps>0.0&&maximum>eps&&maximum<=10000.0)||dot(n,ray)<=0.0){return;}
 let origin=r.position.xyz+n*eps;
 let hit=terraTraceWorldBvh(origin,ray,eps,maximum,texturedParams.info.x);
 if(hit.status==2u){return;}if(hit.status==0u){texturedRecords[id.x].output=vec4<f32>(0.0);return;}
 let cosine=max(dot(hit.normal,l),0.0);
 if(cosine<=0.0){texturedRecords[id.x].output=vec4<f32>(0.0,0.0,0.0,1.0);return;}
 let shadow=terraTraceWorldBvh(origin+ray*hit.distance+hit.normal*eps,l,eps,maximum,texturedParams.info.x);
 if(shadow.status==2u){return;}if(shadow.status==1u){texturedRecords[id.x].output=vec4<f32>(0.0);return;}
 texturedRecords[id.x].hitIds=vec4<u32>(hit.geometryId,hit.triangleId,1u,0u);
 texturedRecords[id.x].baryCos=vec4<f32>(hit.barycentric,cosine);
}
`;
/**
 * Group 0: material group from createWorldGiSurfaceBindings.
 * Group 1: records, UV vec2 array, geometry records (8 u32), packed BVH
 * indices, 32-byte params {count, geometryCount, 0, 0, irradiance.xyz, 0}.
 * Output remains invalid unless both passes complete successfully.
 */
export const WORLD_GI_TEXTURED_BOUNCE_SHADE_WGSL=WORLD_GI_SURFACE_MATERIAL_WGSL+'\n'+RECORDS+/* wgsl */ `
struct TerraUvGeometry { id:u32, indexBase:u32, uvBase:u32, triangles:u32, vertices:u32, p0:u32, p1:u32, p2:u32 }
struct TerraTexturedShadeParams { info:vec4<u32>, power:vec4<f32> }
@group(1) @binding(0) var<storage,read_write> shadeRecords:array<TerraTexturedBounceRecord>;
@group(1) @binding(1) var<storage,read> surfaceUvs:array<vec2<f32>>;
@group(1) @binding(2) var<storage,read> uvGeometries:array<TerraUvGeometry>;
@group(1) @binding(3) var<storage,read> uvIndices:array<u32>;
@group(1) @binding(4) var<uniform> shadeParams:TerraTexturedShadeParams;
@compute @workgroup_size(64) fn terraTexturedBounceShade(@builtin(global_invocation_id) id:vec3<u32>){
 if(id.x>=shadeParams.info.x||id.x>=arrayLength(&shadeRecords)){return;}
 let r=shadeRecords[id.x];if(r.hitIds.z==0u){return;}
 shadeRecords[id.x].output=vec4<f32>(0.0,0.0,0.0,2.0);
 let rgb=shadeParams.power.rgb;
 if(any(!(abs(rgb)<vec3<f32>(1e20)))||any(rgb<vec3<f32>(0.0))||
    any(!(abs(r.receiverUv.xy)<vec2<f32>(1e20)))||shadeParams.info.y>arrayLength(&uvGeometries)||shadeParams.info.y>4096u){return;}
 var found=false;var geometry:TerraUvGeometry;
 for(var i=0u;i<shadeParams.info.y;i=i+1u){let g=uvGeometries[i];if(g.id==r.hitIds.x){if(found){return;}geometry=g;found=true;}}
 if(!found||r.hitIds.y>=geometry.triangles||r.hitIds.y>0x55555554u){return;}
 let base=geometry.indexBase+r.hitIds.y*3u;let count=arrayLength(&uvIndices);
 if(base<geometry.indexBase||base>count||count-base<3u){return;}
 let idx=vec3<u32>(uvIndices[base],uvIndices[base+1u],uvIndices[base+2u]);
 if(any(idx>=vec3<u32>(geometry.vertices))){return;}
 let p=idx+vec3<u32>(geometry.uvBase);
 if(any(p<vec3<u32>(geometry.uvBase))||any(p>=vec3<u32>(arrayLength(&surfaceUvs)))){return;}
 let bary=r.baryCos.xyz;let cosine=r.baryCos.w;
 if(any(!(abs(bary)<vec3<f32>(1e20)))||any(bary<vec3<f32>(0.0))||abs(bary.x+bary.y+bary.z-1.0)>0.0001||
    !(cosine>0.0&&cosine<=1.0)){return;}
 let donorUv=surfaceUvs[p.x]*bary.x+surfaceUvs[p.y]*bary.y+surfaceUvs[p.z]*bary.z;
 if(any(!(abs(donorUv)<vec2<f32>(1e20)))){return;}
 let receiver=terraSampleSurface(r.receiverUv.xy,vec2<f32>(0.0),vec4<f32>(1.0)).base.rgb;
 let donor=terraSampleSurface(donorUv,vec2<f32>(0.0),vec4<f32>(1.0)).base.rgb;
 let bounce=receiver*donor*rgb*(cosine/3.141592653589793);
 if(any(!(abs(bounce)<vec3<f32>(1e20)))){return;}
 shadeRecords[id.x].output=vec4<f32>(bounce,1.0);
}
`;
