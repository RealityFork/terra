/**
 * Bounded nearest-surfel propagation for the existing multi-range BVH.
 *
 * This is an experimental spatial approximation: the input radiance already
 * contains the source receiver's material response, so transferring it between
 * UVs is not physically exact. Restrict inputs to identical immutable
 * instance/geometry/material identities, static OPAQUE geometry, and matching
 * scene, pose, material and light revisions. No unsupported or MASK geometry
 * may be omitted from the complete occluder manifest.
 *
 * Host sequence in ONE ordered encoder:
 *   terraPropagationPrepare -> complete multi-range init/trace ->
 *   terraPropagationResolve -> raster consumer.
 * States are exactly 112 bytes per target and must be bound with exact sizes.
 * A visibility ray excludes epsilon at both ends: sub-epsilon occluders and
 * endpoint self-intersection are not resolved, so this is not a proof of full
 * visibility. No CPU readback is needed for results. Retain all scene/source,
 * geometry, radiance, state and output buffers until the submitted GPU fence.
 */
export const WORLD_GI_SURFACE_PROPAGATION_WGSL = /* wgsl */ `
struct TerraPropagationSurface {
 position:vec4<f32>, normal:vec4<f32>,
 // Original immutable instance, geometry, material, reserved.
 identity:vec4<u32>,
}
struct TerraPropagationState {
 progress:vec4<u32>, ids:vec4<u32>, material:vec4<u32>,
 distanceBary:vec4<f32>, normal:vec4<f32>, origin:vec4<f32>, direction:vec4<f32>,
}
struct TerraPropagationParams {
 // source count, target count, reserved, reserved
 counts:vec4<u32>,
 // radius, minimum normal dot, maximum plane distance, endpoint epsilon
 limits:vec4<f32>,
}
@group(0) @binding(0) var<storage,read> propagationSources:array<TerraPropagationSurface>;
@group(0) @binding(1) var<storage,read> propagationTargets:array<TerraPropagationSurface>;
@group(0) @binding(2) var<storage,read> propagationRadiance:array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> propagationStates:array<TerraPropagationState>;
@group(0) @binding(4) var<storage,read_write> propagationChoices:array<vec4<u32>>;
@group(0) @binding(5) var<storage,read_write> propagationOutput:array<vec4<f32>>;
@group(0) @binding(6) var<uniform> propagationParams:TerraPropagationParams;
fn terraPropagationFinite(v:vec3<f32>)->bool{return all(abs(v)<vec3<f32>(1e20));}
fn terraPropagationNormal(v:vec3<f32>)->bool{
 return terraPropagationFinite(v)&&abs(dot(v,v)-1.0)<0.001;
}
@compute @workgroup_size(64) fn terraPropagationPrepare(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;
 if(i>=propagationParams.counts.y||i>=arrayLength(&propagationTargets)||
    i>=arrayLength(&propagationStates)||i>=arrayLength(&propagationChoices)||
    i>=arrayLength(&propagationOutput)){return;}
 propagationOutput[i]=vec4<f32>(0.0,0.0,0.0,2.0);
 propagationChoices[i]=vec4<u32>(0xffffffffu,0u,0u,0u);
 // Initialising unused ray states also keeps traversal fail-closed.
 propagationStates[i].origin=vec4<f32>(0.0);
 propagationStates[i].direction=vec4<f32>(0.0);
 let receiver=propagationTargets[i];
 if(!terraPropagationFinite(receiver.position.xyz)||!terraPropagationNormal(receiver.normal.xyz)){return;}
 let radius=propagationParams.limits.x;let threshold=propagationParams.limits.y;
 let plane=propagationParams.limits.z;let eps=propagationParams.limits.w;
 if(!(radius>0.0&&radius<=10000.0&&threshold>=0.0&&threshold<=1.0&&
      plane>=0.0&&plane<=radius&&eps>0.0&&eps<radius*0.5)){return;}
 let count=propagationParams.counts.x;
 if(count==0u||count>128u||count>arrayLength(&propagationSources)||count>arrayLength(&propagationRadiance)){return;}
 var best=radius*radius;var selected=0xffffffffu;
 for(var j=0u;j<count;j=j+1u){
  let s=propagationSources[j];
  if(any(s.identity.xyz!=receiver.identity.xyz)||!terraPropagationFinite(s.position.xyz)||!terraPropagationNormal(s.normal.xyz)){continue;}
  let delta=s.position.xyz-receiver.position.xyz;let d2=dot(delta,delta);
  if(!(d2>4.0*eps*eps&&d2<=best)||dot(s.normal.xyz,receiver.normal.xyz)<threshold||
     abs(dot(delta,receiver.normal.xyz))>plane||abs(dot(delta,s.normal.xyz))>plane){continue;}
  // Do not skip an invalid nearest source in favour of a farther valid one.
  best=d2;selected=j;
 }
 if(selected==0xffffffffu){return;}
 let delta=propagationSources[selected].position.xyz-receiver.position.xyz;
 let distance=sqrt(best);
 if(!(distance>2.0*eps&&distance<=10000.0)){return;}
 propagationChoices[i]=vec4<u32>(selected,1u,0u,0u);
 propagationStates[i].origin=vec4<f32>(receiver.position.xyz,eps);
 propagationStates[i].direction=vec4<f32>(delta/distance,distance-eps);
}
@compute @workgroup_size(64) fn terraPropagationResolve(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;
 if(i>=propagationParams.counts.y||i>=arrayLength(&propagationStates)||
    i>=arrayLength(&propagationChoices)||i>=arrayLength(&propagationOutput)){return;}
 propagationOutput[i]=vec4<f32>(0.0,0.0,0.0,2.0);
 let choice=propagationChoices[i];let state=propagationStates[i];
 if(choice.y!=1u||choice.x>=propagationParams.counts.x||choice.x>=arrayLength(&propagationRadiance)||
    state.progress.w!=1u||state.progress.z!=0u){return;}
 let radiance=propagationRadiance[choice.x];
 if(!terraPropagationFinite(radiance.rgb)||any(radiance.rgb<vec3<f32>(0.0))||
    !(radiance.w==0.0||radiance.w==1.0)){return;}
 propagationOutput[i]=vec4<f32>(radiance.rgb,1.0);
}
`;

/** Admission is logical; caller includes active/candidate/retired overlap. */
export function validateWorldGiSurfacePropagation(o:{
 readonly sourceCount:number;readonly targetCount:number;readonly rangeCount:number;
 readonly radius:number;readonly minNormalDot:number;readonly maxPlaneDistance:number;readonly endpointEpsilon:number;
 readonly maxBytes:number;readonly maxWork:number;readonly maxDispatches:number;
}):Readonly<{bytes:number;work:number;dispatches:number}>{
 const integer=(v:number,min:number,max:number)=>Number.isSafeInteger(v)&&v>=min&&v<=max;
 if(!o||!integer(o.sourceCount,1,128)||!integer(o.targetCount,1,4096)||!integer(o.rangeCount,1,4096)||
    !integer(o.maxBytes,1,0x7fffffff)||!integer(o.maxWork,1,Number.MAX_SAFE_INTEGER)||!integer(o.maxDispatches,1,0x7fffffff)||
    !Number.isFinite(o.radius)||o.radius<=0||o.radius>10000||
    !Number.isFinite(o.minNormalDot)||o.minNormalDot<0||o.minNormalDot>1||
    !Number.isFinite(o.maxPlaneDistance)||o.maxPlaneDistance<0||o.maxPlaneDistance>o.radius||
    !Number.isFinite(o.endpointEpsilon)||o.endpointEpsilon<=0||o.endpointEpsilon>=o.radius/2||
    !(Math.fround(o.endpointEpsilon)>0)||
    !(Math.fround(o.radius)>0&&Math.fround(o.radius)<=10000)||
    !(Math.fround(o.endpointEpsilon)<Math.fround(o.radius)*0.5)||
    !(Math.fround(o.maxPlaneDistance)<=Math.fround(o.radius)))throw Error('invalid world GI propagation configuration');
 // 48-byte source/target, borrowed 16-byte source radiance, 112-byte states,
 // 16-byte choices and results. Retained manifests/BVH are caller reservations.
 const bytes=o.sourceCount*(48+16)+o.targetCount*(48+112+16+16)+32;
 // Traversal enforces at most 131072 node/primitive operations per range.
 const work=o.targetCount*(o.sourceCount+o.rangeCount*131072);
 const dispatches=o.rangeCount+3; // prepare, init, every range, resolve
 if(!Number.isSafeInteger(bytes)||!Number.isSafeInteger(work)||!Number.isSafeInteger(dispatches)||
    bytes>o.maxBytes||work>o.maxWork||dispatches>o.maxDispatches)throw Error('world GI propagation budget exceeded');
 return Object.freeze({bytes,work,dispatches});
}
