import {WORLD_GI_METALLIC_MULTI_MATERIAL_SHADE_WGSL} from './world-gi-metallic-material.ts';

/**
 * Diagnostic diffuse material pass. Records are 36 f32 (144 B): the original
 * 28-float textured record, followed by receiverColor and sourceDirect.
 * SourceDirect is (cosine, visibility, 0, 0); visibility must be established
 * over the complete admitted scene, or explicitly zero for a verified no-light
 * state. A donor hit remains pending even when direct light is blocked/off.
 *
 * Group 1 binding 5 contains linear glTF COLOR_0 vec4 per source vertex in
 * the same original-geometry order as the UV buffer. The snapshot producer
 * fills white only for a validated absent COLOR_0. Receiver color is the
 * selected triangle centroid, supplied in receiverColor. All metadata,
 * original indices, colors and material views share one fenced scene lease.
 * Caller must validate complete donor/receiver manifests and opaque alpha.
 * A missing or invalid attribute sets sticky status 2 with RGB zero.
 */
function replaceOnce(source:string,needle:string,replacement:string):string{
 if(source.split(needle).length!==2)throw Error('world GI material shader seam changed');
 return source.replace(needle,replacement);
}
let shader=WORLD_GI_METALLIC_MULTI_MATERIAL_SHADE_WGSL;
shader=replaceOnce(shader,
 ' output:vec4<f32>, hitIds:vec4<u32>, baryCos:vec4<f32>,',
 ' output:vec4<f32>, hitIds:vec4<u32>, baryCos:vec4<f32>, receiverColor:vec4<f32>, sourceDirect:vec4<f32>,');
shader=replaceOnce(shader,
 '@group(1) @binding(4) var<uniform> batchParams:TerraMaterialBatchParams;',
 '@group(1) @binding(4) var<uniform> batchParams:TerraMaterialBatchParams;\n@group(1) @binding(5) var<storage,read> batchColors:array<vec4<f32>>;');
shader=replaceOnce(shader,
 'let bary=r.baryCos.xyz;let cosine=r.baryCos.w;let power=batchParams.power.rgb;',
 'let bary=r.baryCos.xyz;let cosine=r.sourceDirect.x;let visibility=r.sourceDirect.y;let power=batchParams.power.rgb;');
shader=replaceOnce(shader,
 '!(cosine>0.0&&cosine<=1.0)||any(!(abs(power)<vec3<f32>(1e20)))',
 '!(cosine>=0.0&&cosine<=1.0)||!(visibility==0.0||visibility==1.0)||any(!(abs(power)<vec3<f32>(1e20)))');
shader=replaceOnce(shader,
 'let material=terraSampleSurface(uv,vec2<f32>(0.0),vec4<f32>(1.0));\n let donor=material.base.rgb*power*(cosine/3.141592653589793)*terraDiffuseFraction(uv);',
 `if(any(p>=vec3<u32>(arrayLength(&batchColors)))){terraMaterialInvalid(index);return;}
 let c0=batchColors[p.x];let c1=batchColors[p.y];let c2=batchColors[p.z];
 if(any(!(c0>=vec4<f32>(0.0)))||any(!(c0<=vec4<f32>(1.0)))||any(!(c1>=vec4<f32>(0.0)))||any(!(c1<=vec4<f32>(1.0)))||any(!(c2>=vec4<f32>(0.0)))||any(!(c2<=vec4<f32>(1.0)))){terraMaterialInvalid(index);return;}
 let color=c0*bary.x+c1*bary.y+c2*bary.z;
 let material=terraSampleSurface(uv,vec2<f32>(0.0),color);
 let donor=material.base.rgb*power*(cosine*visibility/3.141592653589793)*terraDiffuseFraction(uv)+material.emissive;`);
shader=replaceOnce(shader,
 'let receiver=terraSampleSurface(r.receiverUv.xy,vec2<f32>(0.0),vec4<f32>(1.0));',
 `if(any(!(r.receiverColor>=vec4<f32>(0.0)))||any(!(r.receiverColor<=vec4<f32>(1.0)))){terraMaterialInvalid(index);return;}
 let receiver=terraSampleSurface(r.receiverUv.xy,vec2<f32>(0.0),r.receiverColor);`);
export const WORLD_GI_COLOR_EMISSIVE_SHADE_WGSL=shader;
