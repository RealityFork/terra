import {WORLD_GI_MULTI_BOUNCE_WGSL} from './world-gi-multi-bounce.ts';

const oldRecord=`struct TerraMultiBounceRecord {
 position:vec4<f32>, normal:vec4<f32>, albedo:vec4<f32>, direction:vec4<f32>, output:vec4<f32>,
}`;
const newRecord=`struct TerraMultiBounceRecord {
 position:vec4<f32>, normal:vec4<f32>, albedo:vec4<f32>, direction:vec4<f32>, output:vec4<f32>,
 hitIds:vec4<u32>, baryCos:vec4<f32>,
}`;
const reset='multiBounceRecords[i].output=vec4<f32>(0.0,0.0,0.0,2.0);';
const invalidColor='!terraMultiBounceFinite(r.albedo.rgb)';
const colorBounds='any(r.albedo.rgb<vec3<f32>(0.0))||any(r.albedo.rgb>vec3<f32>(1.0))||';
const finish='@compute @workgroup_size(64) fn terraMultiBounceFinish(';
if(!WORLD_GI_MULTI_BOUNCE_WGSL.includes(oldRecord)||!WORLD_GI_MULTI_BOUNCE_WGSL.includes(reset)||
   !WORLD_GI_MULTI_BOUNCE_WGSL.includes(invalidColor)||!WORLD_GI_MULTI_BOUNCE_WGSL.includes(colorBounds)||
   !WORLD_GI_MULTI_BOUNCE_WGSL.includes(finish))throw Error('world GI multi-bounce shader ABI changed');
const prefix=WORLD_GI_MULTI_BOUNCE_WGSL
 .replace(oldRecord,newRecord)
 .replace(reset,reset+'\n multiBounceRecords[i].hitIds=vec4<u32>(0u);multiBounceRecords[i].baryCos=vec4<f32>(0.0);')
 .replace(invalidColor,'any(!(abs(r.albedo.xy)<vec2<f32>(1e20)))||!(r.albedo.z>=0.0&&r.albedo.z<=4095.0&&r.albedo.z==floor(r.albedo.z))')
 .replace(colorBounds,'');
/**
 * Same two full-coverage traversals as the factor-only producer. Record layout
 * is the textured 28-float ABI: albedo.xy is receiver UV0, albedo.z material ID.
 * finish emits pending hit ID/original triangle/barycentric/cosine only after
 * complete primary and complete unoccluded shadow, keeping RGB zero/status2;
 * existing material batches must finish before output may be presented.
 * Same-generation range manifest, distance coverage and resource lifetime are
 * caller obligations. No textures, radiance or cache are invented here.
 */
export const WORLD_GI_MULTI_TEXTURED_BOUNCE_WGSL=prefix.slice(0,prefix.indexOf(finish))+/* wgsl */ `
@compute @workgroup_size(64) fn terraMultiTexturedBounceFinish(@builtin(global_invocation_id) id:vec3<u32>){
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
 let bary=primary.distanceBary.yzw;
 if(!(cosine>0.0&&cosine<=1.0)||any(!(abs(bary)<vec3<f32>(1e20)))||any(bary<vec3<f32>(0.0))||
    abs(bary.x+bary.y+bary.z-1.0)>0.0001){multiBounceRecords[i].output=vec4<f32>(0.0,0.0,0.0,2.0);return;}
 multiBounceRecords[i].hitIds=vec4<u32>(primary.ids.y,primary.ids.w,1u,0u);
 multiBounceRecords[i].baryCos=vec4<f32>(bary,cosine);
 multiBounceRecords[i].output=vec4<f32>(0.0,0.0,0.0,2.0);
}
`;
