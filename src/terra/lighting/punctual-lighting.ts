/**
 * CPU reference and matching WGSL helper for punctual-light incident factors.
 * Khronos basis: https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_lights_punctual/README.md
 *
 * Caller supplies world-space positions and an emission direction in world space
 * (the node's transformed local -Z for directional/spot lights). CPU and WGSL normalize it.
 * Output RGB is linear light color * intensity * attenuation; it is an incident
 * factor only, without normal cosine, BRDF, exposure, shadows, or PBR integration.
 * Spot angles are Float32-quantized like WGSL and must remain distinct after
 * quantization. Cone widths <= 0.01 radians use angle-space interpolation via
 * atan2(cross,dot); wider cones use cosine interpolation. This shared angle-width
 * threshold avoids CPU/GPU branch drift from different cos() precision.
 */
export type LightingVec3 = readonly [number, number, number];
export interface PunctualLightingBase {
  readonly color: LightingVec3;
  readonly intensity: number;
}
export interface DirectionalLighting extends PunctualLightingBase {
  readonly type: 'directional';
  /** World-space direction rays travel, normally node-transformed local -Z. */
  readonly emissionDirection: LightingVec3;
}
export interface PointLighting extends PunctualLightingBase {
  readonly type: 'point';
  readonly position: LightingVec3;
  readonly range?: number;
}
export interface SpotLighting extends PunctualLightingBase {
  readonly type: 'spot';
  readonly position: LightingVec3;
  /** World-space direction rays travel, normally node-transformed local -Z. */
  readonly emissionDirection: LightingVec3;
  readonly range?: number;
  readonly innerConeAngle: number;
  readonly outerConeAngle: number;
}
export type PunctualLighting = DirectionalLighting | PointLighting | SpotLighting;
export interface PunctualLightingResult {
  /** Unit vector from the shaded point toward the light. Zero at a coincident point light. */
  readonly directionToLight: LightingVec3;
  /** Scalar attenuation excluding color and intensity. */
  readonly attenuation: number;
  /** Linear color multiplied by intensity and attenuation. */
  readonly incidentRgb: LightingVec3;
}

const MAX_COORDINATE = 1e18;
const MAX_INTENSITY = 1e18;
// WGSL permits flushing subnormal f32 values, so ranges must stay positive-normal.
const MIN_FLOAT32_NORMAL = 1.1754943508222875e-38;
const MIN_DISTANCE_SQUARED = 1e-12;
const ANGLE_SPACE_CONE_MAX_WIDTH = Math.fround(1e-2);

export class PunctualLightingError extends Error {
  constructor(message: string) { super(message); this.name = 'PunctualLightingError'; }
}

function fail(message: string): never { throw new PunctualLightingError(message); }
function vec3(value: unknown, label: string): LightingVec3 {
  if (!Array.isArray(value) || value.length !== 3) fail(`${label} must be a 3-component tuple`);
  const v = value as number[];
  for (let i = 0; i < 3; i++) {
    const component = v[i]!;
    if (!Number.isFinite(component) || Math.abs(component) > MAX_COORDINATE || !Number.isFinite(Math.fround(component))) {
      fail(`${label} component ${i} is outside the finite Float32-safe range`);
    }
  }
  return [v[0]!, v[1]!, v[2]!];
}
function magnitude(v: LightingVec3): number {
  const m = Math.hypot(v[0], v[1], v[2]);
  if (!(m > 0) || !Number.isFinite(m)) fail('direction vectors must have finite non-zero length');
  return m;
}
function normalized(v: LightingVec3, label: string): LightingVec3 {
  const m = magnitude(v);
  const out: LightingVec3 = [v[0] / m, v[1] / m, v[2] / m];
  if (![...out].every((x) => Number.isFinite(Math.fround(x)))) fail(`${label} cannot be represented as Float32`);
  return out;
}
function validateCommon(light: PunctualLighting): { color: LightingVec3; intensity: number } {
  const color = vec3(light.color, 'color');
  if (color.some((c) => c < 0 || c > 1)) fail('color components must be in [0, 1]');
  if (!Number.isFinite(light.intensity) || light.intensity < 0 || light.intensity > MAX_INTENSITY ||
      !Number.isFinite(Math.fround(light.intensity))) fail(`intensity must be finite and in [0, ${MAX_INTENSITY}]`);
  return { color, intensity: Math.fround(light.intensity) };
}
function validateRange(range: number | undefined): number | undefined {
  if (range === undefined) return undefined;
  const floatRange = Math.fround(range);
  if (!Number.isFinite(range) || range <= 0 || range > MAX_COORDINATE ||
      !Number.isFinite(floatRange) || floatRange < MIN_FLOAT32_NORMAL) {
    fail('range must remain positive-normal and finite in Float32');
  }
  return floatRange;
}

function validateSpotAngles(innerValue: number, outerValue: number): { inner: number; outer: number } {
  if (!Number.isFinite(innerValue) || !Number.isFinite(outerValue) || innerValue < 0 || outerValue > Math.PI / 2 || innerValue >= outerValue) {
    fail('spot cone angles must satisfy 0 <= innerConeAngle < outerConeAngle <= PI/2');
  }
  const inner = Math.fround(innerValue), outer = Math.fround(outerValue);
  if (!(outer > inner)) fail('spot cone angles must remain distinct after Float32 quantization');
  return { inner, outer };
}

function smoothSpotFactor(cosTheta: number, theta: number, inner: number, outer: number): number {
  const cosInner = Math.cos(inner), cosOuter = Math.cos(outer);
  const cosineWidth = cosInner - cosOuter;
  const t = outer - inner > ANGLE_SPACE_CONE_MAX_WIDTH
    ? Math.max(0, Math.min(1, (cosTheta - cosOuter) / cosineWidth))
    : Math.max(0, Math.min(1, (outer - theta) / (outer - inner)));
  return t * t;
}

/** Shared glTF inverse-square response with optional smooth finite cutoff. */
export function punctualRangeAttenuation(distance: number, range?: number): number {
  if (!Number.isFinite(distance) || distance < 0) fail('distance must be finite and nonnegative');
  const checkedRange = validateRange(range);
  const inverseSquare = 1 / Math.max(distance * distance, MIN_DISTANCE_SQUARED);
  if (checkedRange === undefined) return inverseSquare;
  const ratio = distance / checkedRange;
  const ratioSquared = ratio * ratio;
  return inverseSquare * Math.max(0, Math.min(1, 1 - ratioSquared * ratioSquared));
}

/** Evaluate one light at one world-space point. Coincident point/spot distance clamps to 1e-6 units. */
export function evaluatePunctualLighting(light: PunctualLighting, pointInput: LightingVec3): PunctualLightingResult {
  const point = vec3(pointInput, 'shaded point');
  const { color, intensity } = validateCommon(light);
  let directionToLight: LightingVec3;
  let attenuation = 1;

  if (light.type === 'directional') {
    const emission = normalized(vec3(light.emissionDirection, 'emissionDirection'), 'emissionDirection');
    directionToLight = [emission[0] === 0 ? 0 : -emission[0], emission[1] === 0 ? 0 : -emission[1], emission[2] === 0 ? 0 : -emission[2]];
  } else {
    const position = vec3(light.position, 'position');
    const delta: LightingVec3 = [position[0] - point[0], position[1] - point[1], position[2] - point[2]];
    const distance = Math.hypot(delta[0], delta[1], delta[2]);
    if (!Number.isFinite(distance)) fail('light-to-point distance overflowed');
    directionToLight = distance === 0 ? [0, 0, 0] : [delta[0] / distance, delta[1] / distance, delta[2] / distance];
    attenuation = punctualRangeAttenuation(distance, light.range);

    if (light.type === 'spot') {
      const { inner, outer } = validateSpotAngles(light.innerConeAngle, light.outerConeAngle);
      const emission = normalized(vec3(light.emissionDirection, 'emissionDirection'), 'emissionDirection');
      // Compare transformed local -Z against the source-to-point ray. atan2(cross,dot)
      // retains angular precision when dot rounds to 1 for a narrow cone.
      const ray: LightingVec3 = [-directionToLight[0], -directionToLight[1], -directionToLight[2]];
      const cosTheta = distance === 0 ? 1 : Math.max(-1, Math.min(1,
        emission[0] * ray[0] + emission[1] * ray[1] + emission[2] * ray[2]));
      const crossX = emission[1] * ray[2] - emission[2] * ray[1];
      const crossY = emission[2] * ray[0] - emission[0] * ray[2];
      const crossZ = emission[0] * ray[1] - emission[1] * ray[0];
      const theta = distance === 0 ? 0 : Math.atan2(Math.hypot(crossX, crossY, crossZ), cosTheta);
      attenuation *= smoothSpotFactor(cosTheta, theta, inner, outer);
    }
  }

  if (!Number.isFinite(attenuation) || attenuation < 0) fail('computed attenuation is invalid');
  const incidentRgb: LightingVec3 = [
    color[0] * intensity * attenuation,
    color[1] * intensity * attenuation,
    color[2] * intensity * attenuation,
  ];
  if (!incidentRgb.every((c) => Number.isFinite(c) && Number.isFinite(Math.fround(c)))) {
    fail('computed incident RGB exceeds finite Float32 range');
  }
  return { directionToLight, attenuation, incidentRgb };
}

/** WGSL functions equivalent to the CPU attenuation helpers; directions are normalized inside this helper. A range of zero denotes an omitted glTF range. */
export const PUNCTUAL_LIGHTING_WGSL = `
fn punctualRangeAttenuation(distance: f32, range: f32) -> f32 {
  if (range == 0.0) { return 1.0 / max(distance * distance, 1.0e-12); }
  if (range < 0.0 || distance >= range) { return 0.0; }
  let ratio = distance / range;
  let ratioSquared = ratio * ratio;
  let envelope = clamp(1.0 - ratioSquared * ratioSquared, 0.0, 1.0);
  return envelope / max(distance * distance, 1.0e-12);
}
fn punctualSpotCone(cosTheta: f32, theta: f32, innerConeAngle: f32, outerConeAngle: f32) -> f32 {
  if (innerConeAngle < 0.0 || outerConeAngle > 1.5707964 || outerConeAngle <= innerConeAngle) { return 0.0; }
  let cosInner = cos(innerConeAngle);
  let cosOuter = cos(outerConeAngle);
  let cosineWidth = cosInner - cosOuter;
  var t: f32;
  if (outerConeAngle - innerConeAngle > 1.0e-2) {
    t = clamp((cosTheta - cosOuter) / cosineWidth, 0.0, 1.0);
  } else {
    t = clamp((outerConeAngle - theta) / (outerConeAngle - innerConeAngle), 0.0, 1.0);
  }
  return t * t;
}
fn punctualIncidentFactor(
  kind: u32,
  point: vec3<f32>,
  lightPosition: vec3<f32>,
  emissionDirection: vec3<f32>,
  range: f32,
  innerConeAngle: f32,
  outerConeAngle: f32
) -> vec4<f32> {
  if (kind == 0u) {
    let emissionLength = length(emissionDirection);
    if (emissionLength <= 0.0) { return vec4<f32>(0.0); }
    return vec4<f32>(-emissionDirection / emissionLength, 1.0);
  }
  let delta = lightPosition - point;
  let distance = length(delta);
  var toLight = vec3<f32>(0.0);
  if (distance > 0.0) { toLight = delta / distance; }
  var factor = punctualRangeAttenuation(distance, range);
  if (kind == 2u) {
    var cosTheta = 1.0;
    var theta = 0.0;
    if (distance > 0.0) {
      let ray = -toLight;
      let emissionLength = length(emissionDirection);
      if (emissionLength > 0.0) {
        let unitEmission = emissionDirection / emissionLength;
        cosTheta = clamp(dot(unitEmission, ray), -1.0, 1.0);
        theta = atan2(length(cross(unitEmission, ray)), cosTheta);
      } else {
        factor = 0.0;
      }
    }
    factor *= punctualSpotCone(cosTheta, theta, innerConeAngle, outerConeAngle);
  }
  return vec4<f32>(toLight, factor);
}
`;
