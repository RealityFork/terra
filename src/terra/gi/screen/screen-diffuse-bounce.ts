/**
 * Bounded estimator for one diffuse bounce from independently traced screen rays.
 * Inputs are radiance from the first opaque hit only, excluding indirect/history;
 * an unobserved, occluded, rejected or off-screen ray must be represented as null.
 * This module does not perform ray tracing or establish visibility.
 */
export type ScreenBounceRgb = readonly [number,number,number];
export interface ScreenBounceRay {
 readonly direction:ScreenBounceRgb;
 readonly pdf:number;
 /** First-hit outgoing diffuse/emissive radiance in linear units. */
 readonly sourceRadiance:ScreenBounceRgb;
}
export const SCREEN_BOUNCE_MAX_RAYS=64;
export const SCREEN_BOUNCE_MIN_PDF=1e-4;
const MAX_F16=65504;
const finite3=(v:readonly number[],name:string,max:number)=>{
 if(!Array.isArray(v)||v.length!==3||!v.every(value=>Number.isFinite(value)&&value>=0&&value<=max))
  throw new RangeError(name+' must contain three bounded nonnegative finite components');
};

/** CPU reference; output is linear receiver diffuse radiance, never an environment fallback. */
export function estimateScreenDiffuseBounce(
 albedo:ScreenBounceRgb, normal:ScreenBounceRgb, rays:readonly (ScreenBounceRay|null)[],
):ScreenBounceRgb {
 finite3(albedo,'albedo',1);
 if(!Array.isArray(normal)||normal.length!==3||!normal.every(Number.isFinite))throw new RangeError('normal must be finite');
 const normalLength=Math.hypot(...normal);if(!Number.isFinite(normalLength)||normalLength<1e-8)throw new RangeError('normal must be nonzero');
 if(!Array.isArray(rays)||rays.length<1||rays.length>SCREEN_BOUNCE_MAX_RAYS)throw new RangeError('ray count must be in [1,64]');
 const n=normal.map(value=>value/normalLength),sum=[0,0,0];
 for(const ray of rays){
  if(ray===null)continue;
  if(!ray||!Array.isArray(ray.direction)||ray.direction.length!==3||!ray.direction.every(Number.isFinite))throw new RangeError('ray direction must be finite');
  const length=Math.hypot(...ray.direction);if(!Number.isFinite(length)||length<1e-8)throw new RangeError('ray direction must be nonzero');
  if(!Number.isFinite(ray.pdf)||ray.pdf<SCREEN_BOUNCE_MIN_PDF)throw new RangeError('ray PDF is out of bounds');
  finite3(ray.sourceRadiance,'source radiance',MAX_F16);
  const cosine=Math.max(0,(n[0]!*ray.direction[0]+n[1]!*ray.direction[1]+n[2]!*ray.direction[2])/length);
  for(let channel=0;channel<3;channel++)sum[channel]!+=ray.sourceRadiance[channel]!*cosine/ray.pdf;
 }
 return [0,1,2].map(channel=>Math.min(MAX_F16,albedo[channel]!*sum[channel]!/(Math.PI*rays.length))) as [number,number,number];
}

/**
 * Shader-side contribution and resolve to be embedded by the eventual traced
 * opaque-G-buffer pass. Callers supply finite, unit-length receiverNormal and
 * rayDirection, validate albedo/radiance/PDF bounds, and include all attempted
 * rays (including misses) in sampleCount. HDR clamp matches the renderer's f16 cap.
 */
export const SCREEN_DIFFUSE_BOUNCE_WGSL = /* wgsl */ `
fn terraScreenBounceContribution(sourceRadiance: vec3<f32>, receiverNormal: vec3<f32>,
    rayDirection: vec3<f32>, pdf: f32) -> vec3<f32> {
  let cosine = max(dot(receiverNormal, rayDirection), 0.0);
  return sourceRadiance * (cosine / max(pdf, 0.0001));
}
fn terraResolveScreenBounce(sum: vec3<f32>, albedo: vec3<f32>, sampleCount: u32) -> vec3<f32> {
  if (sampleCount == 0u) { return vec3<f32>(0.0); }
  return min(albedo * sum / (3.141592653589793 * f32(sampleCount)), vec3<f32>(65504.0));
}
`;
