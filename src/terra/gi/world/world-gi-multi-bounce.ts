import {WORLD_GI_SURFACE_MATERIAL_WGSL} from './world-gi-surface-material.ts';

/**
 * Internal two-trace orchestration over batched multi-range traversal.
 * Group 0: existing factor-only white-fallback material group.
 * Group 1: records (20 f32), primary and shadow states (112 bytes each),
 * and 64-byte params {count, light direction, irradiance, epsilon/maxDistance}.
 *
 * Encoder order: preparePrimary; complete multi-range primary traversal;
 * prepareShadow; complete multi-range shadow traversal; finish. All passes use
 * one scene generation, one validated complete manifest, immutable params and
 * an owned resource lifetime. w=0 miss/blocked, 1 valid, 2 unavailable,
 * 3 pending (never render before finish). This is not general textured GI.
 */
export const WORLD_GI_MULTI_BOUNCE_RECORD_BYTES=80;
export const WORLD_GI_MULTI_BOUNCE_PARAMS_BYTES=64;
export const WORLD_GI_MULTI_BOUNCE_WGSL=WORLD_GI_SURFACE_MATERIAL_WGSL+'\n'+/* wgsl */ `
struct TerraMultiBounceRecord {
 position:vec4<f32>, normal:vec4<f32>, albedo:vec4<f32>, direction:vec4<f32>, output:vec4<f32>,
}
struct TerraMultiBounceState {
 progress:vec4<u32>, ids:vec4<u32>, material:vec4<u32>, distanceBary:vec4<f32>, normal:vec4<f32>,
 origin:vec4<f32>, direction:vec4<f32>,
}
struct TerraMultiBounceParams {
 info:vec4<u32>, light:vec4<f32>, irradiance:vec4<f32>, bounds:vec4<f32>,
}
@group(1) @binding(0) var<storage,read_write> multiBounceRecords:array<TerraMultiBounceRecord>;
@group(1) @binding(1) var<storage,read_write> multiBouncePrimary:array<TerraMultiBounceState>;
@group(1) @binding(2) var<storage,read_write> multiBounceShadow:array<TerraMultiBounceState>;
@group(1) @binding(3) var<uniform> multiBounceParams:TerraMultiBounceParams;
fn terraMultiBounceFinite(v:vec3<f32>)->bool{return all(abs(v)<vec3<f32>(1e20));}
@compute @workgroup_size(64) fn terraMultiBouncePreparePrimary(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;if(i>=multiBounceParams.info.x||i>=arrayLength(&multiBounceRecords)){return;}
 multiBounceRecords[i].output=vec4<f32>(0.0,0.0,0.0,2.0);
 if(i>=arrayLength(&multiBouncePrimary)||i>=arrayLength(&multiBounceShadow)){return;}
 // A skipped traversal must never reuse the preceding frame's completion.
 multiBouncePrimary[i].progress=vec4<u32>(0u);
 multiBounceShadow[i].progress=vec4<u32>(0u);
 let r=multiBounceRecords[i];let n=r.normal.xyz;let ray=r.direction.xyz;
 let l=multiBounceParams.light.xyz;let power=multiBounceParams.irradiance.xyz;
 let eps=multiBounceParams.bounds.x;let maximum=multiBounceParams.bounds.y;
 if(!terraMultiBounceFinite(r.position.xyz)||!terraMultiBounceFinite(n)||!terraMultiBounceFinite(ray)||
    !terraMultiBounceFinite(l)||!terraMultiBounceFinite(power)||!terraMultiBounceFinite(r.albedo.rgb)||
    abs(length(n)-1.0)>0.0001||abs(length(ray)-1.0)>0.0001||abs(length(l)-1.0)>0.0001||
    any(r.albedo.rgb<vec3<f32>(0.0))||any(r.albedo.rgb>vec3<f32>(1.0))||any(power<vec3<f32>(0.0))||
    !(eps>0.0&&maximum>eps&&maximum<=10000.0)||dot(n,ray)<=0.0){return;}
 multiBouncePrimary[i].origin=vec4<f32>(r.position.xyz+n*eps,eps);
 multiBouncePrimary[i].direction=vec4<f32>(ray,maximum);
 multiBounceRecords[i].output.w=3.0;
}
@compute @workgroup_size(64) fn terraMultiBouncePrepareShadow(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;if(i>=multiBounceParams.info.x||i>=arrayLength(&multiBounceRecords)){return;}
 if(i>=arrayLength(&multiBouncePrimary)||i>=arrayLength(&multiBounceShadow)){multiBounceRecords[i].output=vec4<f32>(0.0,0.0,0.0,2.0);return;}
 // Inactive records get a valid dummy ray; finish ignores its traversal result.
 // Reset even when no shadow traversal follows, so stale visibility cannot pass.
 multiBounceShadow[i].progress=vec4<u32>(0u);
 let eps=multiBounceParams.bounds.x;let maximum=multiBounceParams.bounds.y;
 multiBounceShadow[i].origin=vec4<f32>(0.0,0.0,0.0,eps);
 multiBounceShadow[i].direction=vec4<f32>(0.0,0.0,1.0,maximum);
 if(multiBounceRecords[i].output.w!=3.0){return;}
 let primary=multiBouncePrimary[i];
 if(primary.progress.w!=1u||primary.progress.z==2u){multiBounceRecords[i].output=vec4<f32>(0.0,0.0,0.0,2.0);return;}
 if(primary.progress.z==0u){multiBounceRecords[i].output=vec4<f32>(0.0);return;}
 if(primary.progress.z!=1u||!terraMultiBounceFinite(primary.normal.xyz)||
    abs(length(primary.normal.xyz)-1.0)>0.0001||!(primary.distanceBary.x>=eps&&primary.distanceBary.x<=maximum)){
  multiBounceRecords[i].output=vec4<f32>(0.0,0.0,0.0,2.0);return;
 }
 let cosine=max(dot(primary.normal.xyz,multiBounceParams.light.xyz),0.0);
 if(cosine<=0.0){multiBounceRecords[i].output=vec4<f32>(0.0,0.0,0.0,1.0);return;}
 let hit=primary.origin.xyz+primary.direction.xyz*primary.distanceBary.x;
 if(!terraMultiBounceFinite(hit)){multiBounceRecords[i].output=vec4<f32>(0.0,0.0,0.0,2.0);return;}
 multiBounceShadow[i].origin=vec4<f32>(hit+primary.normal.xyz*eps,eps);
 multiBounceShadow[i].direction=vec4<f32>(multiBounceParams.light.xyz,maximum);
}
@compute @workgroup_size(64) fn terraMultiBounceFinish(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;if(i>=multiBounceParams.info.x||i>=arrayLength(&multiBounceRecords)){return;}
 if(multiBounceRecords[i].output.w!=3.0){return;}
 if(i>=arrayLength(&multiBouncePrimary)||i>=arrayLength(&multiBounceShadow)){multiBounceRecords[i].output=vec4<f32>(0.0,0.0,0.0,2.0);return;}
 let primary=multiBouncePrimary[i];let shadow=multiBounceShadow[i];
 if(primary.progress.w!=1u||primary.progress.z!=1u||shadow.progress.w!=1u||shadow.progress.z==2u){
  multiBounceRecords[i].output=vec4<f32>(0.0,0.0,0.0,2.0);return;
 }
 if(shadow.progress.z==1u){multiBounceRecords[i].output=vec4<f32>(0.0);return;}
 if(shadow.progress.z!=0u){multiBounceRecords[i].output=vec4<f32>(0.0,0.0,0.0,2.0);return;}
 let cosine=max(dot(primary.normal.xyz,multiBounceParams.light.xyz),0.0);
 let surface=terraSampleSurface(vec2<f32>(0.0),vec2<f32>(0.0),vec4<f32>(1.0));
 let donor=surface.base.rgb*multiBounceParams.irradiance.rgb*(cosine/3.141592653589793);
 let bounce=multiBounceRecords[i].albedo.rgb*donor;
 if(!terraMultiBounceFinite(bounce)){multiBounceRecords[i].output=vec4<f32>(0.0,0.0,0.0,2.0);return;}
 multiBounceRecords[i].output=vec4<f32>(bounce,1.0);
}
`;
