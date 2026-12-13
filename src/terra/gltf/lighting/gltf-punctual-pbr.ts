/**
 * Standalone direct metallic-roughness PBR evaluation over imported KHR_lights_punctual.
 * Uses the same Cook-Torrance GGX D, correlated Smith visibility, and Schlick Fresnel
 * functions as ../../lighting/pbr-lighting.ts, but applies the shared glTF punctual attenuation exactly
 * once. It has no ambient term, IBL, emissive term, shadow visibility, or viewer integration.
 */
import { evaluatePunctualLighting, PunctualLightingError, type PunctualLighting, type LightingVec3 } from '../../lighting/punctual-lighting.ts';
import { TERRA_GLTF_PUNCTUAL_LIGHT_GPU_WGSL } from './gltf-punctual-light-gpu.ts';
import { PUNCTUAL_LIGHTING_WGSL } from '../../lighting/punctual-lighting.ts';
import { TERRA_PBR_LIGHTING_WGSL } from '../../lighting/pbr-lighting.ts';

export const TERRA_GLTF_PUNCTUAL_PBR_MAX_LIGHTS = 256;
const PI=Math.PI;
const EPSILON=1e-6;
const MIN_ALPHA=0.0025;
const MAX_DIRECTION_LENGTH_SQUARED=1e30;

export interface TerraGltfPunctualPbrMaterial {
  /** Linear-light base color, before metallic-roughness BRDF. */
  readonly baseColor: LightingVec3;
  readonly metallic: number;
  readonly roughness: number;
}
export type TerraGltfPunctualPbrRgb = readonly [number,number,number];
export class TerraGltfPunctualPbrError extends Error {
  constructor(message:string){super(message);this.name='TerraGltfPunctualPbrError';}
}
function fail(message:string):never{throw new TerraGltfPunctualPbrError(message);}
function finiteF32(value:number,label:string):number {
  const result=Math.fround(value);
  if(!Number.isFinite(value)||!Number.isFinite(result)) fail(label+' must be finite and Float32-representable');
  return result;
}
function checkedColor(value:LightingVec3,label:string):LightingVec3 {
  if(!Array.isArray(value)||value.length!==3) fail(label+' must be a three-component tuple');
  const out=value.map((component,i)=>finiteF32(component,label+'['+i+']')) as [number,number,number];
  if(out.some(component=>component<0||component>1)) fail(label+' components must be in [0,1]');
  return out;
}
function checkedUnit(value:number,label:string):number {
  const result=finiteF32(value,label);
  if(result<0||result>1) fail(label+' must be in [0,1]');
  return result;
}
function normalizeDirection(value:LightingVec3,label:string):LightingVec3|null {
  const x=finiteF32(value[0],label+'[0]'),y=finiteF32(value[1],label+'[1]'),z=finiteF32(value[2],label+'[2]');
  const lengthSquared=x*x+y*y+z*z;
  if(!Number.isFinite(lengthSquared)||lengthSquared>MAX_DIRECTION_LENGTH_SQUARED||lengthSquared<=EPSILON*EPSILON) return null;
  const inverse=1/Math.sqrt(lengthSquared);
  const result:[number,number,number]=[Math.fround(x*inverse),Math.fround(y*inverse),Math.fround(z*inverse)];
  if(!result.every(Number.isFinite)) return null;
  return result;
}
function addF32(a:number,b:number):number {
  const result=Math.fround(Math.fround(a)+Math.fround(b));
  if(!Number.isFinite(result)) fail('summed direct radiance exceeds finite Float32 range');
  return result;
}
function fresnelSchlick(f0:number,voH:number):number {
  const oneMinus=1-Math.max(0,Math.min(1,voH));
  const power=oneMinus*oneMinus*oneMinus*oneMinus*oneMinus;
  return f0+(1-f0)*power;
}
function evaluateBrdf(
  material:TerraGltfPunctualPbrMaterial,
  normal:LightingVec3,
  view:LightingVec3,
  light:LightingVec3,
  radiance:LightingVec3,
):[number,number,number] {
  const n=normalizeDirection(normal,'normal'),v=normalizeDirection(view,'viewDirection'),l=normalizeDirection(light,'lightDirection');
  if(!n||!v||!l) return [0,0,0];
  const halfSum:[number,number,number]=[v[0]+l[0],v[1]+l[1],v[2]+l[2]];
  const h=normalizeDirection(halfSum,'halfVector');
  if(!h) return [0,0,0];
  const dot=(a:LightingVec3,b:LightingVec3)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  const noV=Math.max(dot(n,v),0), noL=Math.max(dot(n,l),0);
  if(noV<=EPSILON||noL<=EPSILON) return [0,0,0];
  const noH=Math.max(0,Math.min(1,dot(n,h))), voH=Math.max(0,Math.min(1,dot(v,h)));
  const alpha=Math.max(material.roughness*material.roughness,MIN_ALPHA);
  const alphaSquared=alpha*alpha;
  const noHSquared=noH*noH;
  const denominatorBase=(1-noH)*(1+noH)+noHSquared*alphaSquared;
  const distribution=alphaSquared/(PI*denominatorBase*denominatorBase);
  const rootView=Math.sqrt(Math.max(noV*noV*(1-alphaSquared)+alphaSquared,0));
  const rootLight=Math.sqrt(Math.max(noL*noL*(1-alphaSquared)+alphaSquared,0));
  const visibility=0.5/Math.max(noL*rootView+noV*rootLight,EPSILON);
  const metalness=material.metallic;
  const output:[number,number,number]=[0,0,0];
  for(let channel=0;channel<3;channel++){
    const albedo=material.baseColor[channel]!;
    const f0=0.04*(1-metalness)+albedo*metalness;
    const fresnel=fresnelSchlick(f0,voH);
    const diffuseWeight=(1-fresnel)*(1-metalness);
    const diffuse=diffuseWeight*albedo/PI;
    const specular=distribution*visibility*fresnel;
    output[channel]=Math.fround((diffuse+specular)*radiance[channel]!*noL);
    if(!Number.isFinite(output[channel]!)) fail('direct-light BRDF result exceeds finite Float32 range');
  }
  return output;
}

/**
 * CPU reference for the standalone GPU sum. Each light's directional/point/spot
 * transform, range and cone are resolved by evaluatePunctualLighting; this layer
 * applies the viewer's GGX metallic-roughness BRDF and sums at most 256 bindings.
 */
export function evaluateGltfPunctualPbrDirectSum(
  lights:readonly PunctualLighting[],
  point:LightingVec3,
  normal:LightingVec3,
  viewDirection:LightingVec3,
  material:TerraGltfPunctualPbrMaterial,
):TerraGltfPunctualPbrRgb {
  if(!Array.isArray(lights)) fail('lights must be an array');
  if(lights.length>TERRA_GLTF_PUNCTUAL_PBR_MAX_LIGHTS) fail('light count exceeds bounded maximum of '+TERRA_GLTF_PUNCTUAL_PBR_MAX_LIGHTS);
  const baseColor=checkedColor(material.baseColor,'baseColor');
  const metallic=checkedUnit(material.metallic,'metallic');
  const roughness=checkedUnit(material.roughness,'roughness');
  const checkedMaterial={baseColor,metallic,roughness};
  const result:[number,number,number]=[0,0,0];
  for(const light of lights){
    let evaluated;
    try{evaluated=evaluatePunctualLighting(light,point);}
    catch(error){
      if(error instanceof PunctualLightingError) throw new TerraGltfPunctualPbrError(error.message);
      throw error;
    }
    const rgb=evaluateBrdf(checkedMaterial,normal,viewDirection,evaluated.directionToLight,evaluated.incidentRgb);
    for(let c=0;c<3;c++) result[c]=addF32(result[c]!,rgb[c]!);
  }
  return result;
}

/**
 * Compose after PUNCTUAL_LIGHTING_WGSL, TERRA_GLTF_PUNCTUAL_LIGHT_GPU_WGSL,
 * and TERRA_PBR_LIGHTING_WGSL. Uses the existing storage record ABI and sums
 * at most min(header.count, header.capacity, bound runtime array length, 256).
 * It deliberately bypasses terraPbrDirectLighting's own range/inverse-square
 * attenuation because punctualIncidentFactor already includes those factors.
 */
export const TERRA_GLTF_PUNCTUAL_PBR_WGSL = String.raw`
const TERRA_GLTF_PUNCTUAL_PBR_MAX_LIGHTS: u32 = 256u;
fn terraGltfPunctualPbrOneLight(
  light: TerraGltfPunctualLightData,
  point: vec3<f32>,
  normal: vec3<f32>,
  viewDirection: vec3<f32>,
  baseColor: vec3<f32>,
  metallic: f32,
  roughness: f32
) -> vec3<f32> {
  if (!terraPbrFinite3(point) || !terraPbrFinite3(normal) ||
      !terraPbrFinite3(viewDirection) || !terraPbrFinite3(baseColor) ||
      !terraPbrFinite(metallic) || !terraPbrFinite(roughness) ||
      !terraPbrFinite3(light.colorIntensity.rgb) || !terraPbrFinite(light.colorIntensity.w)) {
    return vec3<f32>(0.0);
  }
  let incident = terraGltfPunctualLightIncidentFactor(light, point);
  if (!terraPbrFinite3(incident.xyz) || !terraPbrFinite(incident.w) || incident.w <= 0.0) {
    return vec3<f32>(0.0);
  }
  let n = terraPbrSafeNormalize(normal);
  let v = terraPbrSafeNormalize(viewDirection);
  let l = terraPbrSafeNormalize(incident.xyz);
  let h = terraPbrSafeNormalize(v + l);
  if (dot(n,n) < 0.5 || dot(v,v) < 0.5 || dot(l,l) < 0.5 || dot(h,h) < 0.5) {
    return vec3<f32>(0.0);
  }
  let noV = max(dot(n,v),0.0);
  let noL = max(dot(n,l),0.0);
  if (noV <= 1.0e-6 || noL <= 1.0e-6 || incident.w <= 0.0) { return vec3<f32>(0.0); }
  let noH = clamp(dot(n,h),0.0,1.0);
  let voH = clamp(dot(v,h),0.0,1.0);
  let albedo = clamp(baseColor,vec3<f32>(0.0),vec3<f32>(1.0));
  let metalness = clamp(metallic,0.0,1.0);
  let perceptualRoughness = clamp(roughness,0.0,1.0);
  let alpha = max(perceptualRoughness*perceptualRoughness,0.0025);
  let distribution = terraPbrDistributionGgx(noH,alpha);
  let visibility = terraPbrVisibilitySmithCorrelated(noV,noL,alpha);
  let f0 = mix(vec3<f32>(0.04),albedo,metalness);
  let fresnel = terraPbrFresnelSchlick(f0,voH);
  let diffuse = (vec3<f32>(1.0)-fresnel)*(1.0-metalness)*albedo/3.14159265358979323846;
  let specular = distribution*visibility*fresnel;
  let radiance = light.colorIntensity.rgb*light.colorIntensity.w*incident.w;
  return (diffuse+specular)*radiance*noL;
}
fn terraGltfPunctualPbrDirectSum(
  lightBuffer: ptr<storage, TerraGltfPunctualLightBufferData, read>,
  point: vec3<f32>,
  normal: vec3<f32>,
  viewDirection: vec3<f32>,
  baseColor: vec3<f32>,
  metallic: f32,
  roughness: f32
) -> vec3<f32> {
  var sum = vec3<f32>(0.0);
  let bound = min(min((*lightBuffer).header.x,(*lightBuffer).header.y),
    min(arrayLength(&(*lightBuffer).lights),TERRA_GLTF_PUNCTUAL_PBR_MAX_LIGHTS));
  for (var lightIndex=0u; lightIndex<bound; lightIndex+=1u) {
    sum += terraGltfPunctualPbrOneLight((*lightBuffer).lights[lightIndex],point,normal,
      viewDirection,baseColor,metallic,roughness);
  }
  return sum;
}
`;

export const TERRA_GLTF_PUNCTUAL_PBR_SHADER_PREFIX =
  PUNCTUAL_LIGHTING_WGSL + TERRA_GLTF_PUNCTUAL_LIGHT_GPU_WGSL + TERRA_PBR_LIGHTING_WGSL + TERRA_GLTF_PUNCTUAL_PBR_WGSL;
