import {WORLD_GI_MULTI_TEXTURED_BOUNCE_WGSL} from './world-gi-multi-textured-bounce.ts';

/** Diagnostic 36-float record trace. A valid donor hit remains pending when
 * direct illumination is blocked or has a zero cosine: emission is evaluated
 * later by the material pass. The complete primary and shadow manifests must
 * be the same immutable scene generation. No unknown visibility is accepted. */
function replaceOnce(source:string,needle:string,replacement:string):string {
 if(source.split(needle).length!==2)throw Error('world GI color trace seam changed');
 return source.replace(needle,replacement);
}
let source=replaceOnce(WORLD_GI_MULTI_TEXTURED_BOUNCE_WGSL,
 ' hitIds:vec4<u32>, baryCos:vec4<f32>,\n}',
 ' hitIds:vec4<u32>, baryCos:vec4<f32>, receiverColor:vec4<f32>, sourceDirect:vec4<f32>,\n}');
source=replaceOnce(source,
 'multiBounceRecords[i].hitIds=vec4<u32>(0u);multiBounceRecords[i].baryCos=vec4<f32>(0.0);',
 'multiBounceRecords[i].hitIds=vec4<u32>(0u);multiBounceRecords[i].baryCos=vec4<f32>(0.0);multiBounceRecords[i].sourceDirect=vec4<f32>(0.0);');
source=replaceOnce(source,
 ' if(cosine<=0.0){multiBounceRecords[i].output=vec4<f32>(0.0,0.0,0.0,1.0);return;}',
 ' // The shadow traversal still executes; zero cosine only suppresses direct light.');
const start=source.indexOf('@compute @workgroup_size(64) fn terraMultiTexturedBounceFinish(');
if(start<0)throw Error('world GI color trace finish seam changed');
export const WORLD_GI_COLOR_EMISSIVE_TRACE_WGSL=source.slice(0,start)+`
@compute @workgroup_size(64) fn terraMultiTexturedBounceFinish(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;if(i>=multiBounceParams.info.x||i>=arrayLength(&multiBounceRecords)){return;}
 if(multiBounceRecords[i].output.w!=3.0){return;}
 if(i>=arrayLength(&multiBouncePrimary)||i>=arrayLength(&multiBounceShadow)){multiBounceRecords[i].output=vec4<f32>(0.0,0.0,0.0,2.0);return;}
 let primary=multiBouncePrimary[i];let shadow=multiBounceShadow[i];
 if(primary.progress.w!=1u||primary.progress.z!=1u||shadow.progress.w!=1u||shadow.progress.z>1u){
  multiBounceRecords[i].output=vec4<f32>(0.0,0.0,0.0,2.0);return;
 }
 let cosine=max(dot(primary.normal.xyz,multiBounceParams.light.xyz),0.0);
 let bary=primary.distanceBary.yzw;
 if(!(cosine>=0.0&&cosine<=1.0)||any(!(abs(bary)<vec3<f32>(1e20)))||any(bary<vec3<f32>(0.0))||
    abs(bary.x+bary.y+bary.z-1.0)>0.0001){multiBounceRecords[i].output=vec4<f32>(0.0,0.0,0.0,2.0);return;}
 multiBounceRecords[i].hitIds=vec4<u32>(primary.ids.y,primary.ids.w,1u,0u);
 multiBounceRecords[i].baryCos=vec4<f32>(bary,cosine);
 multiBounceRecords[i].sourceDirect=vec4<f32>(cosine,select(1.0,0.0,shadow.progress.z==1u),0.0,0.0);
 multiBounceRecords[i].output=vec4<f32>(0.0,0.0,0.0,2.0);
}
`;
