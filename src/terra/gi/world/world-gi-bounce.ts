import {WORLD_GI_BVH_TRAVERSAL_WGSL} from './geometry/world-gi-bvh-traversal.ts';
import {WORLD_GI_SURFACE_MATERIAL_WGSL} from './world-gi-surface-material.ts';

/**
 * One cosine-weighted diffuse sample per receiver, for the deliberately narrow
 * single-material factor-only, non-metallic, non-emissive OPAQUE subset.
 * Group 0: existing seven world BVH storage bindings.
 * Group 1: existing material sampler bindings, with white texture fallbacks.
 * Group 2: binding 0 read/write records (five vec4s), binding 1 uniform.
 * Only eight storage buffers are used. This shader alone is not a renderer,
 * temporal filter, general texture solution, or a cache. Caller must choose a
 * ray distance covering relevant scene bounds; epsilon intentionally excludes
 * near-origin occluders and is not exact visibility at that scale.
 */
export const WORLD_GI_BOUNCE_RECORD_FLOATS=20;
export const WORLD_GI_BOUNCE_PARAMS_BYTES=64;
export const WORLD_GI_BOUNCE_WGSL = WORLD_GI_BVH_TRAVERSAL_WGSL+'\n'+
 WORLD_GI_SURFACE_MATERIAL_WGSL.replaceAll('@group(0)', '@group(1)')+'\n'+/* wgsl */ `
struct TerraBounceRecord {
 position:vec4<f32>, normal:vec4<f32>, albedo:vec4<f32>,
 direction:vec4<f32>, output:vec4<f32>,
}
struct TerraBounceParams {
 info:vec4<u32>, directionToLight:vec4<f32>, irradiance:vec4<f32>, bounds:vec4<f32>,
}
@group(2) @binding(0) var<storage,read_write> bounceRecords:array<TerraBounceRecord>;
@group(2) @binding(1) var<uniform> bounceParams:TerraBounceParams;
@compute @workgroup_size(64) fn terraWorldBounce(@builtin(global_invocation_id) id:vec3<u32>) {
 if(id.x>=bounceParams.info.y || id.x>=arrayLength(&bounceRecords)){return;}
 let record=bounceRecords[id.x];bounceRecords[id.x].output=vec4<f32>(0.0,0.0,0.0,2.0);
 let n=record.normal.xyz;let ray=record.direction.xyz;let l=bounceParams.directionToLight.xyz;
 let albedo=record.albedo.rgb;let power=bounceParams.irradiance.rgb;
 let epsilon=bounceParams.bounds.x;let maxDistance=bounceParams.bounds.y;
 if(!terraWorldFinite(record.position.xyz)||!terraWorldFinite(n)||!terraWorldFinite(ray)||
    !terraWorldFinite(l)||!terraWorldFinite(albedo)||!terraWorldFinite(power)||
    abs(length(n)-1.0)>0.0001||abs(length(ray)-1.0)>0.0001||abs(length(l)-1.0)>0.0001||
    any(albedo<vec3<f32>(0.0))||any(albedo>vec3<f32>(1.0))||any(power<vec3<f32>(0.0))||
    !(epsilon>0.0&&maxDistance>epsilon&&maxDistance<=10000.0)||dot(n,ray)<=0.0){return;}
 let origin=record.position.xyz+n*epsilon;
 let first=terraTraceWorldBvh(origin,ray,epsilon,maxDistance,bounceParams.info.x);
 if(first.status==2u){return;}
 if(first.status==0u){bounceRecords[id.x].output=vec4<f32>(0.0);return;}
 let cosine=max(dot(first.normal,l),0.0);
 if(cosine<=0.0){bounceRecords[id.x].output=vec4<f32>(0.0,0.0,0.0,1.0);return;}
 let hitPoint=origin+ray*first.distance;
 let visibility=terraTraceWorldBvh(hitPoint+first.normal*epsilon,l,epsilon,maxDistance,bounceParams.info.x);
 if(visibility.status==2u){return;}
 if(visibility.status==1u){bounceRecords[id.x].output=vec4<f32>(0.0);return;}
 let surface=terraSampleSurface(vec2<f32>(0.0),vec2<f32>(0.0),vec4<f32>(1.0));
 let donor=surface.base.rgb*power*(cosine/3.141592653589793);
 let indirect=albedo*donor;
 if(!terraWorldFinite(indirect)){return;}
 bounceRecords[id.x].output=vec4<f32>(indirect,1.0);
}
`;
