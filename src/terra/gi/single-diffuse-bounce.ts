import { evaluatePunctualLighting, type LightingVec3, type PunctualLighting } from '../lighting/punctual-lighting.ts';

const MAX_PATCH_COORDINATE = 1e6;
const MAX_PATCH_AREA = 1e6;
const MAX_BOUNCE_SOURCE_INTENSITY = 1e12;
const MIN_SEGMENT_DISTANCE = 1e-3;
const PI = Math.PI;

export interface DiffuseSurfacePatch {
  readonly center: LightingVec3;
  readonly normal: LightingVec3;
  readonly albedo: LightingVec3;
}
export interface BounceSurfacePatch extends DiffuseSurfacePatch {
  /** Area of the diffuse patch that emits the one-bounce contribution. */
  readonly area: number;
}
export interface VisibilitySegment {
  readonly kind: 'source-to-bounce' | 'bounce-to-receiver';
  /** Ray origin on the receiving surface for source visibility, or on the bounce patch. */
  readonly origin: LightingVec3;
  /** Unit ray direction toward the source or receiver. */
  readonly direction: LightingVec3;
  /** Finite for point/spot source and patch segments; Infinity for directional sources. */
  readonly maxDistance: number;
}
export type BounceVisibility = (segment: VisibilitySegment) => boolean;
export interface SingleDiffuseBounceResult {
  /** Direct source irradiance on the bounce patch after source-facing cosine and visibility. */
  readonly directIrradianceAtBounceRgb: LightingVec3;
  /** Lambertian outgoing radiance from the bounce patch: albedo * irradiance / PI. */
  readonly bounceRadianceRgb: LightingVec3;
  /** Clamped diffuse view factor from the receiver patch to the bounce patch. */
  readonly geometricFormFactor: number;
  /** Indirect irradiance at the receiver after the second cosine, area, distance and visibility. */
  readonly indirectIrradianceRgb: LightingVec3;
  readonly sourceVisible: boolean;
  readonly patchVisible: boolean;
}

export class SingleDiffuseBounceError extends Error {
  constructor(message: string) { super(message); this.name = 'SingleDiffuseBounceError'; }
}
function fail(message: string): never { throw new SingleDiffuseBounceError(message); }
function validateVec3(value: unknown, label: string, min = -MAX_PATCH_COORDINATE, max = MAX_PATCH_COORDINATE): LightingVec3 {
  if (!Array.isArray(value) || value.length !== 3) fail(`${label} must be a 3-component tuple`);
  const v = value as number[];
  for (let i=0;i<3;i++) if (!Number.isFinite(v[i]) || v[i]! < min || v[i]! > max) {
    fail(`${label} component ${i} must be finite and within [${min}, ${max}]`);
  }
  return [v[0]!,v[1]!,v[2]!];
}
function unit(v: LightingVec3, label: string): LightingVec3 {
  const length=Math.hypot(v[0],v[1],v[2]);
  if (!(length>0) || !Number.isFinite(length)) fail(`${label} must have finite non-zero length`);
  return [v[0]/length,v[1]/length,v[2]/length];
}
function validatePatch(patch: DiffuseSurfacePatch, label: string): {center:LightingVec3;normal:LightingVec3;albedo:LightingVec3} {
  const center=validateVec3(patch.center,`${label}.center`);
  const normal=unit(validateVec3(patch.normal,`${label}.normal`,-1e6,1e6),`${label}.normal`);
  const albedo=validateVec3(patch.albedo,`${label}.albedo`,0,1);
  return {center,normal,albedo};
}
function distanceAndDirection(from:LightingVec3,to:LightingVec3,label:string):{distance:number;direction:LightingVec3} {
  const dx=to[0]-from[0],dy=to[1]-from[1],dz=to[2]-from[2];
  const distance=Math.hypot(dx,dy,dz);
  if (!Number.isFinite(distance) || distance<MIN_SEGMENT_DISTANCE) fail(`${label} must be at least ${MIN_SEGMENT_DISTANCE} units`);
  return {distance,direction:[dx/distance,dy/distance,dz/distance]};
}
function dot(a:LightingVec3,b:LightingVec3):number{return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
function isVisible(callback:BounceVisibility,segment:VisibilitySegment):boolean {
  const result=callback(segment);
  if(typeof result!=='boolean') fail('visibility callback must return a boolean');
  return result;
}
function zero():LightingVec3{return[0,0,0];}

/**
 * Estimate one diffuse indirect bounce from a direct punctual source at a finite patch.
 * Caller must provide visibility for both finite segments (and directional-source rays).
 * The geometric term is a center-to-center approximation for oriented planar patches,
 * not an exact area integral; it is clamped to 1 to keep the approximate view factor
 * physically bounded. This model supports only one Lambertian bounce, bounded inputs,
 * and no ambient fill, recursive transport, or general BRDF.
 * Formula: E_b = E_source(b) * max(n_b·L,0);
 * L_b = albedo_b * E_b / PI;
 * F_r<-b = min(1, A_b * max(n_r·d,0) * max(n_b·-d,0) / (PI*r^2));
 * E_r = visible * PI * F_r<-b * L_b.
 * Visibility is queried for source→bounce and bounce→receiver segments. There is
 * no ambient term, recursive bounce, BRDF beyond Lambert, or scene-graph work.
 */
export function estimateSingleDiffuseBounce(
  directSource:PunctualLighting,
  bouncePatch:BounceSurfacePatch,
  receiverPatch:DiffuseSurfacePatch,
  visibility:BounceVisibility,
):SingleDiffuseBounceResult {
  const bounce=validatePatch(bouncePatch,'bouncePatch');
  const receiver=validatePatch(receiverPatch,'receiverPatch');
  if(!Number.isFinite(bouncePatch.area)||bouncePatch.area<=0||bouncePatch.area>MAX_PATCH_AREA) {
    fail(`bouncePatch.area must be finite and in (0, ${MAX_PATCH_AREA}]`);
  }
  if(!Number.isFinite(directSource.intensity)||directSource.intensity<0||directSource.intensity>MAX_BOUNCE_SOURCE_INTENSITY) {
    fail(`directSource.intensity must be finite and in [0, ${MAX_BOUNCE_SOURCE_INTENSITY}]`);
  }
  if(directSource.type!=='directional') {
    validateVec3(directSource.position,'directSource.position');
    if(directSource.range!==undefined&&(!Number.isFinite(directSource.range)||directSource.range<=0||directSource.range>MAX_PATCH_COORDINATE)) {
      fail(`directSource.range must be finite and in (0, ${MAX_PATCH_COORDINATE}]`);
    }
  }

  const sourceAtBounce=evaluatePunctualLighting(directSource,bounce.center);
  const sourceCosine=Math.max(0,dot(bounce.normal,sourceAtBounce.directionToLight));
  if(sourceCosine===0||directSource.intensity===0) {
    return {directIrradianceAtBounceRgb:zero(),bounceRadianceRgb:zero(),geometricFormFactor:0,indirectIrradianceRgb:zero(),sourceVisible:false,patchVisible:false};
  }

  let sourceDistance=Number.POSITIVE_INFINITY;
  if(directSource.type!=='directional') {
    sourceDistance=Math.hypot(
      directSource.position[0]-bounce.center[0],
      directSource.position[1]-bounce.center[1],
      directSource.position[2]-bounce.center[2],
    );
    if(sourceDistance<MIN_SEGMENT_DISTANCE) fail(`source-to-bounce distance must be at least ${MIN_SEGMENT_DISTANCE} units`);
  }
  const sourceVisible=isVisible(visibility,{
    kind:'source-to-bounce',origin:bounce.center,direction:sourceAtBounce.directionToLight,maxDistance:sourceDistance,
  });
  if(!sourceVisible) {
    return {directIrradianceAtBounceRgb:zero(),bounceRadianceRgb:zero(),geometricFormFactor:0,indirectIrradianceRgb:zero(),sourceVisible:false,patchVisible:false};
  }
  const directIrradianceAtBounceRgb:LightingVec3=[
    sourceAtBounce.incidentRgb[0]*sourceCosine,
    sourceAtBounce.incidentRgb[1]*sourceCosine,
    sourceAtBounce.incidentRgb[2]*sourceCosine,
  ];
  const bounceRadianceRgb:LightingVec3=[
    bounce.albedo[0]*directIrradianceAtBounceRgb[0]/PI,
    bounce.albedo[1]*directIrradianceAtBounceRgb[1]/PI,
    bounce.albedo[2]*directIrradianceAtBounceRgb[2]/PI,
  ];

  const separation=distanceAndDirection(bounce.center,receiver.center,'bounce-to-receiver distance');
  const bounceCosine=Math.max(0,dot(bounce.normal,separation.direction));
  const receiverCosine=Math.max(0,dot(receiver.normal,[-separation.direction[0],-separation.direction[1],-separation.direction[2]]));
  const rawFormFactor=bouncePatch.area*bounceCosine*receiverCosine/(PI*separation.distance*separation.distance);
  const geometricFormFactor=Math.max(0,Math.min(1,rawFormFactor));
  if(bounceCosine===0||receiverCosine===0||geometricFormFactor===0) {
    return {directIrradianceAtBounceRgb,bounceRadianceRgb,geometricFormFactor,indirectIrradianceRgb:zero(),sourceVisible:true,patchVisible:false};
  }
  const patchVisible=isVisible(visibility,{
    kind:'bounce-to-receiver',origin:bounce.center,direction:separation.direction,maxDistance:separation.distance,
  });
  const visibilityScale=patchVisible?1:0;
  const indirectIrradianceRgb:LightingVec3=[
    bounceRadianceRgb[0]*PI*geometricFormFactor*visibilityScale,
    bounceRadianceRgb[1]*PI*geometricFormFactor*visibilityScale,
    bounceRadianceRgb[2]*PI*geometricFormFactor*visibilityScale,
  ];
  if(!indirectIrradianceRgb.every(Number.isFinite)) fail('computed bounce irradiance is not finite');
  return {directIrradianceAtBounceRgb,bounceRadianceRgb,geometricFormFactor,indirectIrradianceRgb,sourceVisible:true,patchVisible};
}
