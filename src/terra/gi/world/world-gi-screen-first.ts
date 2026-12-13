import {WORLD_GI_BOUNCE_WGSL} from './world-gi-bounce.ts';
import {SCREEN_DIFFUSE_TRACE_WGSL} from '../screen/screen-diffuse-trace.ts';

/**
 * Experimental factor-only single-BVH hybrid kernel. A valid, visible screen
 * source contributes Lambertian bounce; all screen misses and unknown sources
 * fall back to the existing full world-ray path. Screen tracing is approximate
 * and cannot establish offscreen or depth-hidden geometry. The host must own
 * matching attachments and BVH, validate all matrices/revisions/opaque coverage,
 * and apply source-to-light visibility before this kernel is dispatched.
 * Group 3: depth, normal, visibility-filtered source, view/trace uniform.
 * This is a kernel seam; it is not yet exposed by the public renderer.
 */
const anchor=' let first=terraTraceWorldBvh(origin,ray,epsilon,maxDistance,bounceParams.info.x);';
const injection=` let viewOrigin=hybridParams.view*vec4<f32>(origin,1.0);
 let viewDirection=(hybridParams.view*vec4<f32>(ray,0.0)).xyz;
 let screen=terraTraceScreenDiffuse(hybridDepth,hybridNormal,hybridSource,hybridParams.trace,viewOrigin.xyz,viewDirection);
 if(screen.w>=0.5){
  let indirect=albedo*screen.rgb;
  if(terraWorldFinite(indirect)){bounceRecords[id.x].output=vec4<f32>(indirect,3.0);}
  return;
 }
`;
if(!WORLD_GI_BOUNCE_WGSL.includes(anchor))throw Error('World GI shader contract changed');
export const WORLD_GI_SCREEN_FIRST_WGSL = SCREEN_DIFFUSE_TRACE_WGSL + `
struct TerraHybridParams { view:mat4x4<f32>, trace:TerraScreenTraceParams }
@group(3) @binding(0) var hybridDepth:texture_depth_2d;
@group(3) @binding(1) var hybridNormal:texture_2d<f32>;
@group(3) @binding(2) var hybridSource:texture_2d<f32>;
@group(3) @binding(3) var<uniform> hybridParams:TerraHybridParams;
` + WORLD_GI_BOUNCE_WGSL.replace(anchor,injection+anchor);
