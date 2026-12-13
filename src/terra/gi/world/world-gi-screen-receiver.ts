import {WORLD_GI_COLOR_EMISSIVE_SHADE_WGSL} from './world-gi-color-emissive-bounce.ts';

/**
 * Screen-grid receiver resolve for the 36-float world GI records.
 *
 * The screen source has already sampled the receiver's base color, vertex color
 * and metallic diffuse fraction. Sampling a donor material at receiver UV (0,0)
 * a second time would tint the result incorrectly. Donor batches must execute
 * first, against the same immutable scene, light and visibility revision.
 * Unknown or pending rays stay unavailable; no ambient term is introduced.
 */
const receiverEntry='@compute @workgroup_size(64) fn terraWorldReceiverMaterial(';
const offset=WORLD_GI_COLOR_EMISSIVE_SHADE_WGSL.indexOf(receiverEntry);
if(offset<0||WORLD_GI_COLOR_EMISSIVE_SHADE_WGSL.indexOf(receiverEntry,offset+1)>=0)
 throw Error('world GI screen receiver shader seam changed');

export const WORLD_GI_SCREEN_RECEIVER_WGSL=WORLD_GI_COLOR_EMISSIVE_SHADE_WGSL.slice(0,offset)+`
@compute @workgroup_size(64) fn terraWorldScreenReceiver(@builtin(global_invocation_id) id:vec3<u32>){
 let index=id.x;
 if(index>=batchParams.info.x||index>=arrayLength(&batchRecords)){return;}
 let r=batchRecords[index];
 // Only a completed donor material phase can make the receiver available.
 if(r.hitIds.z==0u||r.hitIds.w!=1u){return;}
 if(any(!(r.receiverColor>=vec4<f32>(0.0)))||any(!(r.receiverColor<=vec4<f32>(1.0)))||
    r.receiverColor.w!=1.0||any(!(abs(r.baryCos.xyz)<vec3<f32>(1e20)))||
    any(r.baryCos.xyz<vec3<f32>(0.0))){
  terraMaterialInvalid(index);return;
 }
 let result=r.receiverColor.rgb*r.baryCos.xyz;
 if(any(!(abs(result)<vec3<f32>(1e20)))||any(result<vec3<f32>(0.0))){
  terraMaterialInvalid(index);return;
 }
 batchRecords[index].output=vec4<f32>(result,1.0);
 batchRecords[index].hitIds.w=2u;
}
`;
