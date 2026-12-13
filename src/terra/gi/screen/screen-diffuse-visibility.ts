import { WORLD_GI_BVH_TRAVERSAL_WGSL } from '../world/geometry/world-gi-bvh-traversal.ts';

/**
 * Experimental single-BVH visibility stage for the opaque screen source.
 * The caller must prove complete occluder coverage, matching scene/pose/light
 * revisions, valid inverse matrices and a distance covering scene bounds.
 * Bias excludes nearby surfaces; traversal is a finite-precision approximation.
 * Output alpha 0 means unknown; alpha 1 means visibility was evaluated.
 * This module does not allocate resources or connect the public renderer.
 */
export const SCREEN_DIFFUSE_VISIBILITY_WGSL = WORLD_GI_BVH_TRAVERSAL_WGSL + /* wgsl */ `
struct TerraScreenVisibilityParams {
 inverseViewProjection:mat4x4<f32>, inverseView:mat4x4<f32>,
 directionToLight:vec4<f32>, bounds:vec4<f32>, info:vec4<u32>,
}
@group(1) @binding(0) var visibilityDepth:texture_depth_2d;
@group(1) @binding(1) var visibilityNormal:texture_2d<f32>;
@group(1) @binding(2) var visibilitySource:texture_2d<f32>;
@group(1) @binding(3) var visibilityOutput:texture_storage_2d<rgba16float,write>;
@group(1) @binding(4) var<uniform> visibilityParams:TerraScreenVisibilityParams;
@compute @workgroup_size(8,8)
fn terraScreenVisibility(@builtin(global_invocation_id) id:vec3<u32>) {
 let size=textureDimensions(visibilityOutput);
 if(any(id.xy>=size)){return;}
 let pixel=vec2<i32>(id.xy);
 textureStore(visibilityOutput,pixel,vec4<f32>(0.0));
 if(any(size!=textureDimensions(visibilityDepth)) ||
    any(size!=textureDimensions(visibilityNormal)) ||
    any(size!=textureDimensions(visibilitySource))){return;}
 let z=textureLoad(visibilityDepth,pixel,0);
 let normal=textureLoad(visibilityNormal,pixel,0);
 let source=textureLoad(visibilitySource,pixel,0);
 let light=visibilityParams.directionToLight.xyz;
 let epsilon=visibilityParams.bounds.x;
 let maxDistance=visibilityParams.bounds.y;
 if(!(z>=0.0 && z<1.0) || !(normal.w>=0.5 && normal.w<1e20) || !(source.w>=0.5 && source.w<1e20) ||
    !terraWorldFinite(normal.xyz) || !terraWorldFinite(source.xyz) ||
    any(source.xyz<vec3<f32>(0.0)) || any(source.xyz>vec3<f32>(65504.0)) ||
    !terraWorldFinite(light) || !(dot(light,light)>1e-16) ||
    !(epsilon>0.0 && epsilon<1e4) || !(maxDistance>epsilon && maxDistance<=1e4)){return;}
 let xy=vec2<f32>((f32(id.x)+0.5)/f32(size.x)*2.0-1.0,1.0-(f32(id.y)+0.5)/f32(size.y)*2.0);
 let homogeneous=visibilityParams.inverseViewProjection*vec4<f32>(xy,z,1.0);
 if(!terraWorldFinite(homogeneous.xyz) || !(abs(homogeneous.w)>1e-8 && abs(homogeneous.w)<1e20)){return;}
 let position=homogeneous.xyz/homogeneous.w;
 let worldNormal=(visibilityParams.inverseView*vec4<f32>(normal.xyz,0.0)).xyz;
 if(!terraWorldFinite(position) || !terraWorldFinite(worldNormal) || !(dot(worldNormal,worldNormal)>1e-16)){return;}
 let origin=position+normalize(worldNormal)*epsilon;
 let result=terraTraceWorldBvh(origin,normalize(light),epsilon,maxDistance,visibilityParams.info.x);
 if(result.status==0u){textureStore(visibilityOutput,pixel,vec4<f32>(source.xyz,1.0));}
 else if(result.status==1u){textureStore(visibilityOutput,pixel,vec4<f32>(0.0,0.0,0.0,1.0));}
}
`;

export interface ScreenDiffuseVisibilityAdmission {
 readonly width:number; readonly height:number;
 readonly sceneRevision:object; readonly sourceRevision:object; readonly bvhRevision:object;
 readonly completeOpaqueCoverage:boolean;
 readonly sceneMin:readonly [number,number,number]; readonly sceneMax:readonly [number,number,number];
 readonly epsilon:number; readonly maxDistance:number;
}
/** Metadata preflight. The caller must separately validate matrix inverses and rigid view. */
export function validateScreenDiffuseVisibilityAdmission(input:ScreenDiffuseVisibilityAdmission):void {
 const {width,height,sceneRevision,sourceRevision,bvhRevision,completeOpaqueCoverage,sceneMin,sceneMax,epsilon,maxDistance}=input;
 if(!Number.isSafeInteger(width)||!Number.isSafeInteger(height)||width<1||height<1||width*height>4_194_304||
    !sceneRevision||sceneRevision!==sourceRevision||sceneRevision!==bvhRevision||completeOpaqueCoverage!==true||
    !Array.isArray(sceneMin)||!Array.isArray(sceneMax)||sceneMin.length!==3||sceneMax.length!==3||
    !sceneMin.every(Number.isFinite)||!sceneMax.every(Number.isFinite)||
    sceneMin.some((v,i)=>v>sceneMax[i]!)||
    !Number.isFinite(epsilon)||epsilon<=0||epsilon>=1e4||
    !Number.isFinite(maxDistance)||maxDistance>1e4||
    maxDistance<=Math.hypot(...sceneMin.map((v,i)=>sceneMax[i]!-v))+2*epsilon)
  throw new RangeError('screen visibility unavailable: invalid bounds, coverage or revision');
}

/** Mirrors the status/alpha contract; not a geometric visibility oracle. */
export function screenDiffuseVisibilityResult(source:readonly [number,number,number,number], status:0|1|2):readonly [number,number,number,number] {
 if(!source.every(Number.isFinite)||source[3]<.5||source.slice(0,3).some(v=>v<0||v>65504)||(status!==0&&status!==1))return [0,0,0,0];
 return status===0?[source[0],source[1],source[2],1]:[0,0,0,1];
}
