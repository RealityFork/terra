import {WORLD_GI_SURFACE_MATERIAL_WGSL} from './world-gi-surface-material.ts';

/**
 * Admission for a bounded, complete material dispatch manifest. Geometry and
 * receiver records must come from the same immutable scene generation. This
 * checks IDs/coverage; it cannot verify GPU buffer identity or sampler format.
 */
export function validateWorldGiMaterialBatches(geometry:Uint32Array,records:Float32Array,materialIds:readonly number[],stride:28|36=28):void {
 if((stride!==28&&stride!==36)||!(geometry instanceof Uint32Array)||geometry.length<8||geometry.length%8||geometry.length/8>4096||
    !(records instanceof Float32Array)||records.length<stride||records.length%stride||records.length/stride>128||
    !Array.isArray(materialIds)||materialIds.length<1||materialIds.length>32)
  throw Error('invalid world GI material manifest');
 const expected=new Set<number>(),actual=new Set<number>(),geometryIds=new Set<number>();
 const valid=(x:number)=>Number.isSafeInteger(x)&&x>=0&&x<=4095;
 for(let i=0;i<geometry.length;i+=8){
  const id=geometry[i]!,material=geometry[i+5]!;
  if(geometryIds.has(id)||!valid(material))throw Error('invalid geometry/material identity');
  geometryIds.add(id);expected.add(material);
 }
 for(let i=0;i<records.length;i+=stride){const material=records[i+10]!;if(!valid(material))throw Error('invalid receiver material');expected.add(material);}
 for(const id of materialIds){if(!valid(id)||actual.has(id))throw Error('invalid or duplicate material batch');actual.add(id);}
 if(expected.size!==actual.size||[...expected].some(id=>!actual.has(id)))throw Error('incomplete material batch coverage');
}

/**
 * The existing textured trace pass writes pending hitIds.z=1 and output=(0,0,0,2).
 * Dispatch donor entrypoint once per validated material, then receiver entrypoint
 * once per material. Group0 is the scene-owned material binding, group1 uses
 * records, UV, geometry, indices and a per-dispatch immutable 32-byte params:
 * info=(recordCount,geometryCount,materialId,0), power=(irradiance,0).
 *
 * output RGB remains zero until both matching phases complete. Missing or
 * duplicated phases leave status2 with zero RGB. Host must validate manifest,
 * ordering, same scene/light revisions, and every material's supported subset.
 */
export const WORLD_GI_MULTI_MATERIAL_SHADE_WGSL=WORLD_GI_SURFACE_MATERIAL_WGSL+'\n'+/* wgsl */ `
struct TerraTexturedBounceRecord {
 position:vec4<f32>, normal:vec4<f32>, receiverUv:vec4<f32>, direction:vec4<f32>,
 output:vec4<f32>, hitIds:vec4<u32>, baryCos:vec4<f32>,
}
struct TerraUvGeometry { id:u32, indexBase:u32, uvBase:u32, triangles:u32, vertices:u32, materialId:u32, p1:u32, p2:u32 }
struct TerraMaterialBatchParams { info:vec4<u32>, power:vec4<f32> }
@group(1) @binding(0) var<storage,read_write> batchRecords:array<TerraTexturedBounceRecord>;
@group(1) @binding(1) var<storage,read> batchUvs:array<vec2<f32>>;
@group(1) @binding(2) var<storage,read> batchGeometry:array<TerraUvGeometry>;
@group(1) @binding(3) var<storage,read> batchIndices:array<u32>;
@group(1) @binding(4) var<uniform> batchParams:TerraMaterialBatchParams;
fn terraMaterialInvalid(index:u32){batchRecords[index].output=vec4<f32>(0.0,0.0,0.0,2.0);batchRecords[index].hitIds.w=3u;}
@compute @workgroup_size(64) fn terraWorldDonorMaterial(@builtin(global_invocation_id) id:vec3<u32>){
 let index=id.x;if(index>=batchParams.info.x||index>=arrayLength(&batchRecords)){return;}
 let r=batchRecords[index];if(r.hitIds.z==0u||r.hitIds.w==3u){return;}
 if(batchParams.info.y>arrayLength(&batchGeometry)||batchParams.info.y>4096u||batchParams.info.z>4095u){terraMaterialInvalid(index);return;}
 var found=false;var geometry:TerraUvGeometry;
 for(var i=0u;i<batchParams.info.y;i=i+1u){let g=batchGeometry[i];if(g.id==r.hitIds.x){if(found){terraMaterialInvalid(index);return;}geometry=g;found=true;}}
 if(!found){terraMaterialInvalid(index);return;}
 if(geometry.materialId!=batchParams.info.z){return;}
 if(r.hitIds.w!=0u||r.hitIds.y>=geometry.triangles||r.hitIds.y>0x55555554u){terraMaterialInvalid(index);return;}
 let at=geometry.indexBase+r.hitIds.y*3u;let count=arrayLength(&batchIndices);
 if(at<geometry.indexBase||at>count||count-at<3u){terraMaterialInvalid(index);return;}
 let indices=vec3<u32>(batchIndices[at],batchIndices[at+1u],batchIndices[at+2u]);
 if(any(indices>=vec3<u32>(geometry.vertices))){terraMaterialInvalid(index);return;}
 let p=indices+vec3<u32>(geometry.uvBase);
 if(any(p<vec3<u32>(geometry.uvBase))||any(p>=vec3<u32>(arrayLength(&batchUvs)))){terraMaterialInvalid(index);return;}
 let bary=r.baryCos.xyz;let cosine=r.baryCos.w;let power=batchParams.power.rgb;
 if(any(!(abs(bary)<vec3<f32>(1e20)))||any(bary<vec3<f32>(0.0))||abs(bary.x+bary.y+bary.z-1.0)>0.0001||
    !(cosine>0.0&&cosine<=1.0)||any(!(abs(power)<vec3<f32>(1e20)))||any(power<vec3<f32>(0.0))){terraMaterialInvalid(index);return;}
 let uv=batchUvs[p.x]*bary.x+batchUvs[p.y]*bary.y+batchUvs[p.z]*bary.z;
 if(any(!(abs(uv)<vec2<f32>(1e20)))){terraMaterialInvalid(index);return;}
 let material=terraSampleSurface(uv,vec2<f32>(0.0),vec4<f32>(1.0));
 let donor=material.base.rgb*power*(cosine/3.141592653589793);
 if(any(!(abs(donor)<vec3<f32>(1e20)))){terraMaterialInvalid(index);return;}
 batchRecords[index].baryCos=vec4<f32>(donor,cosine);batchRecords[index].hitIds.w=1u;
}
@compute @workgroup_size(64) fn terraWorldReceiverMaterial(@builtin(global_invocation_id) id:vec3<u32>){
 let index=id.x;if(index>=batchParams.info.x||index>=arrayLength(&batchRecords)){return;}
 let r=batchRecords[index];if(r.hitIds.z==0u||r.hitIds.w==3u){return;}
 let receiverId=r.receiverUv.z;
 if(!(receiverId>=0.0&&receiverId<=4095.0&&receiverId==floor(receiverId))||
    any(!(abs(r.receiverUv.xy)<vec2<f32>(1e20)))||batchParams.info.z>4095u){terraMaterialInvalid(index);return;}
 if(u32(receiverId)!=batchParams.info.z){return;}
 if(r.hitIds.w!=1u){terraMaterialInvalid(index);return;}
 let receiver=terraSampleSurface(r.receiverUv.xy,vec2<f32>(0.0),vec4<f32>(1.0));
 let result=receiver.base.rgb*r.baryCos.xyz;
 if(any(!(abs(result)<vec3<f32>(1e20)))){terraMaterialInvalid(index);return;}
 batchRecords[index].output=vec4<f32>(result,1.0);batchRecords[index].hitIds.w=2u;
}
`;
