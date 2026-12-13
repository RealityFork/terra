/**
 * CPU reference and standalone WGSL helper for the direct-light clearcoat
 * layering rule in glTF KHR_materials_clearcoat.
 *
 * Source: https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_materials_clearcoat
 *
 * This is a bounded math helper, not extension parsing or complete PBR support.
 * The caller supplies already evaluated base-layer direct radiance, linear
 * emissive radiance, incident light radiance, and the clearcoat normal after
 * any application-owned normal mapping. Texture channel samples can be passed
 * as clearcoatTextureR / clearcoatRoughnessTextureG; missing samples default
 * to 1 as specified. It does not sample textures, evaluate shadows/IBL, handle
 * other extension layering, alpha, or integrate with a renderer.
 */
export type TerraClearcoatVec3 = readonly [number, number, number];

export interface TerraGltfClearcoatInput {
  /** Already evaluated base-layer outgoing direct radiance, linear RGB. */
  readonly baseLayerRadiance: TerraClearcoatVec3;
  /** Linear emissive radiance; the clearcoat layer attenuates it per the extension. */
  readonly emissiveRadiance: TerraClearcoatVec3;
  /** Incident linear RGB radiance before multiplying by clearcoat N·L. */
  readonly incidentRadiance: TerraClearcoatVec3;
  /** glTF clearcoatFactor; defaults to 0. */
  readonly clearcoatFactor?: number;
  /** Sampled clearcoatTexture.r; defaults to 1 when absent. */
  readonly clearcoatTextureR?: number;
  /** glTF clearcoatRoughnessFactor; defaults to 0. */
  readonly clearcoatRoughnessFactor?: number;
  /** Sampled clearcoatRoughnessTexture.g; defaults to 1 when absent. */
  readonly clearcoatRoughnessTextureG?: number;
  /** Clearcoat shading normal, already transformed into the caller's shading space. */
  readonly clearcoatNormal: TerraClearcoatVec3;
  /** Direction from the surface toward the viewer. */
  readonly viewDirection: TerraClearcoatVec3;
  /** Direction from the surface toward the light. */
  readonly lightDirection: TerraClearcoatVec3;
}

export interface TerraGltfClearcoatResult {
  readonly radiance: TerraClearcoatVec3;
  readonly effectiveFactor: number;
  readonly effectiveRoughness: number;
  readonly fresnel: number;
  readonly layerWeight: number;
  readonly alpha: number;
  /** Clearcoat specular BRDF D·Vis before multiplication by incident radiance and N·L. */
  readonly clearcoatBrdf: number;
}

export class TerraGltfClearcoatError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TerraGltfClearcoatError';
  }
}

const PI = Math.PI;
const EPSILON = 1e-6;
const MIN_ALPHA = 0.0025;
const MAX_COLOR = 1e20;
const MIN_DIRECTION_SCALE = 1e-20;
const MAX_DIRECTION_SCALE = 1e20;

/** Standalone WGSL library. Compose it once before shader code that calls terraGltfClearcoatDirect. */
export const TERRA_GLTF_CLEARCOAT_WGSL = String.raw`
const TERRA_GLTF_CLEARCOAT_PI: f32 = 3.14159265358979323846;
const TERRA_GLTF_CLEARCOAT_EPSILON: f32 = 1.0e-6;
const TERRA_GLTF_CLEARCOAT_MIN_ALPHA: f32 = 0.0025;

fn terraGltfClearcoatFinite(value: f32) -> bool {
  return value == value && abs(value) <= 3.0e38;
}

fn terraGltfClearcoatFinite3(value: vec3<f32>) -> bool {
  return all(value == value) && all(abs(value) <= vec3<f32>(3.0e38));
}

fn terraGltfClearcoatValidColor(value: vec3<f32>) -> bool {
  return terraGltfClearcoatFinite3(value) &&
    all(value >= vec3<f32>(0.0)) &&
    all(value <= vec3<f32>(1.0e20));
}

fn terraGltfClearcoatSafeNormalize(value: vec3<f32>) -> vec3<f32> {
  if (!terraGltfClearcoatFinite3(value)) { return vec3<f32>(0.0); }
  let scale = max(max(abs(value.x), abs(value.y)), abs(value.z));
  if (scale < 1.0e-20 || scale > 1.0e20) { return vec3<f32>(0.0); }
  let scaled = value / scale;
  let scaledLength = sqrt(dot(scaled, scaled));
  if (!terraGltfClearcoatFinite(scaledLength) || scaledLength <= 0.0) {
    return vec3<f32>(0.0);
  }
  return scaled / scaledLength;
}

fn terraGltfClearcoatFresnel(noVAbs: f32) -> f32 {
  let oneMinusNoV = 1.0 - clamp(noVAbs, 0.0, 1.0);
  let x2 = oneMinusNoV * oneMinusNoV;
  return 0.04 + 0.96 * x2 * x2 * oneMinusNoV;
}

fn terraGltfClearcoatDirect(
  baseLayerRadiance: vec3<f32>,
  emissiveRadiance: vec3<f32>,
  incidentRadiance: vec3<f32>,
  clearcoatFactor: f32,
  clearcoatTextureR: f32,
  clearcoatRoughnessFactor: f32,
  clearcoatRoughnessTextureG: f32,
  clearcoatNormalInput: vec3<f32>,
  viewDirectionInput: vec3<f32>,
  lightDirectionInput: vec3<f32>
) -> vec3<f32> {
  if (!terraGltfClearcoatValidColor(baseLayerRadiance) ||
      !terraGltfClearcoatValidColor(emissiveRadiance) ||
      !terraGltfClearcoatValidColor(incidentRadiance) ||
      !terraGltfClearcoatFinite(clearcoatFactor) ||
      !terraGltfClearcoatFinite(clearcoatTextureR) ||
      !terraGltfClearcoatFinite(clearcoatRoughnessFactor) ||
      !terraGltfClearcoatFinite(clearcoatRoughnessTextureG) ||
      clearcoatFactor < 0.0 || clearcoatFactor > 1.0 ||
      clearcoatTextureR < 0.0 || clearcoatTextureR > 1.0 ||
      clearcoatRoughnessFactor < 0.0 || clearcoatRoughnessFactor > 1.0 ||
      clearcoatRoughnessTextureG < 0.0 || clearcoatRoughnessTextureG > 1.0) {
    return vec3<f32>(0.0);
  }

  let n = terraGltfClearcoatSafeNormalize(clearcoatNormalInput);
  let v = terraGltfClearcoatSafeNormalize(viewDirectionInput);
  let l = terraGltfClearcoatSafeNormalize(lightDirectionInput);
  if (dot(n, n) < 0.5 || dot(v, v) < 0.5 || dot(l, l) < 0.5) {
    return vec3<f32>(0.0);
  }

  let coat = clearcoatFactor * clearcoatTextureR;
  let roughness = clearcoatRoughnessFactor * clearcoatRoughnessTextureG;
  let fresnel = terraGltfClearcoatFresnel(abs(dot(v, n)));
  let layerWeight = coat * fresnel;
  let baseWeight = 1.0 - layerWeight;
  if (coat <= 0.0) {
    return (baseLayerRadiance + emissiveRadiance) * baseWeight;
  }

  let noV = max(dot(n, v), 0.0);
  let noL = max(dot(n, l), 0.0);
  var coatBrdf = 0.0;
  if (noV > TERRA_GLTF_CLEARCOAT_EPSILON && noL > TERRA_GLTF_CLEARCOAT_EPSILON) {
    let h = terraGltfClearcoatSafeNormalize(v + l);
    if (dot(h, h) >= 0.5 && dot(h, v) > 0.0 && dot(h, l) > 0.0) {
      let noH = clamp(dot(n, h), 0.0, 1.0);
      let alpha = max(roughness * roughness, TERRA_GLTF_CLEARCOAT_MIN_ALPHA);
      let alphaSquared = alpha * alpha;
      let denominatorBase = (1.0 - noH) * (1.0 + noH) + noH * noH * alphaSquared;
      let distributionDenominator = TERRA_GLTF_CLEARCOAT_PI *
        denominatorBase * denominatorBase;
      let distribution = alphaSquared / distributionDenominator;
      let viewTerm = noL * sqrt(max(noV * noV * (1.0 - alphaSquared) + alphaSquared, 0.0));
      let lightTerm = noV * sqrt(max(noL * noL * (1.0 - alphaSquared) + alphaSquared, 0.0));
      let visibility = 0.5 / max(viewTerm + lightTerm, TERRA_GLTF_CLEARCOAT_EPSILON);
      coatBrdf = distribution * visibility;
    }
  }
  let coatRadiance = incidentRadiance * (coatBrdf * noL);
  let result = (baseLayerRadiance + emissiveRadiance) * baseWeight +
    coatRadiance * layerWeight;
  if (!terraGltfClearcoatFinite3(result)) { return vec3<f32>(0.0); }
  return result;
}
`;

function readUnitFactor(value: unknown, label: string, fallback: number): number {
  const resolved = value === undefined ? fallback : value;
  if (typeof resolved !== 'number' || !Number.isFinite(resolved)) {
    throw new TerraGltfClearcoatError(label + ' must be finite');
  }
  if (resolved < 0 || resolved > 1) {
    throw new TerraGltfClearcoatError(label + ' must be in [0, 1]');
  }
  return resolved;
}

function readColor(value: unknown, label: string): TerraClearcoatVec3 {
  if (!Array.isArray(value) || value.length !== 3) {
    throw new TerraGltfClearcoatError(label + ' must be an RGB tuple');
  }
  const channels = value as number[];
  for (let i = 0; i < 3; i += 1) {
    const channel = channels[i];
    if (typeof channel !== 'number' || !Number.isFinite(channel) || channel < 0 || channel > MAX_COLOR) {
      throw new TerraGltfClearcoatError(label + ' channels must be finite and in [0, 1e20]');
    }
  }
  return [channels[0]!, channels[1]!, channels[2]!];
}

function readDirection(value: unknown, label: string): TerraClearcoatVec3 | null {
  if (!Array.isArray(value) || value.length !== 3) {
    throw new TerraGltfClearcoatError(label + ' must be a vec3 tuple');
  }
  const vector = value as number[];
  let scale = 0;
  for (let i = 0; i < 3; i += 1) {
    const component = vector[i];
    if (typeof component !== 'number' || !Number.isFinite(component) ||
        Math.abs(component) > MAX_DIRECTION_SCALE) {
      throw new TerraGltfClearcoatError(label + ' components must be finite with magnitude at most 1e20');
    }
    scale = Math.max(scale, Math.abs(component));
  }
  if (scale < MIN_DIRECTION_SCALE) return null;
  return [vector[0]!, vector[1]!, vector[2]!];
}

function normalizeDirection(value: TerraClearcoatVec3): TerraClearcoatVec3 {
  const scale = Math.max(Math.abs(value[0]), Math.abs(value[1]), Math.abs(value[2]));
  const scaled: TerraClearcoatVec3 = [value[0] / scale, value[1] / scale, value[2] / scale];
  const length = Math.hypot(scaled[0], scaled[1], scaled[2]);
  return [scaled[0] / length, scaled[1] / length, scaled[2] / length];
}

function dot(a: TerraClearcoatVec3, b: TerraClearcoatVec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function fresnelSchlick(noVAbs: number): number {
  const oneMinusNoV = 1 - Math.min(Math.max(noVAbs, 0), 1);
  return 0.04 + 0.96 * oneMinusNoV ** 5;
}

function zeroResult(): TerraGltfClearcoatResult {
  return Object.freeze({
    radiance: [0, 0, 0] as const,
    effectiveFactor: 0,
    effectiveRoughness: 0,
    fresnel: 0.04,
    layerWeight: 0,
    alpha: MIN_ALPHA,
    clearcoatBrdf: 0,
  });
}

/** Evaluate the Khronos clearcoat direct-light layer and its Fresnel layering weight. */
export function evaluateTerraGltfClearcoatDirect(input: TerraGltfClearcoatInput): TerraGltfClearcoatResult {
  if (input === null || typeof input !== 'object') throw new TerraGltfClearcoatError('input must be an object');
  const base = readColor(input.baseLayerRadiance, 'baseLayerRadiance');
  const emission = readColor(input.emissiveRadiance, 'emissiveRadiance');
  const incident = readColor(input.incidentRadiance, 'incidentRadiance');
  const factor = readUnitFactor(input.clearcoatFactor, 'clearcoatFactor', 0);
  const textureR = readUnitFactor(input.clearcoatTextureR, 'clearcoatTextureR', 1);
  const roughnessFactor = readUnitFactor(input.clearcoatRoughnessFactor, 'clearcoatRoughnessFactor', 0);
  const roughnessG = readUnitFactor(input.clearcoatRoughnessTextureG, 'clearcoatRoughnessTextureG', 1);
  const normalInput = readDirection(input.clearcoatNormal, 'clearcoatNormal');
  const viewInput = readDirection(input.viewDirection, 'viewDirection');
  const lightInput = readDirection(input.lightDirection, 'lightDirection');
  if (normalInput === null || viewInput === null || lightInput === null) return zeroResult();

  const normal = normalizeDirection(normalInput);
  const view = normalizeDirection(viewInput);
  const light = normalizeDirection(lightInput);
  const effectiveFactor = factor * textureR;
  const effectiveRoughness = roughnessFactor * roughnessG;
  const noVAbs = Math.abs(dot(normal, view));
  const fresnel = fresnelSchlick(noVAbs);
  const layerWeight = effectiveFactor * fresnel;
  const baseWeight = 1 - layerWeight;
  const alpha = Math.max(effectiveRoughness * effectiveRoughness, MIN_ALPHA);
  if (effectiveFactor === 0) {
    return Object.freeze({
      radiance: [
        (base[0] + emission[0]) * baseWeight,
        (base[1] + emission[1]) * baseWeight,
        (base[2] + emission[2]) * baseWeight,
      ] as const,
      effectiveFactor,
      effectiveRoughness,
      fresnel,
      layerWeight,
      alpha,
      clearcoatBrdf: 0,
    });
  }

  const noV = Math.max(dot(normal, view), 0);
  const noL = Math.max(dot(normal, light), 0);
  let clearcoatBrdf = 0;
  if (noV > EPSILON && noL > EPSILON) {
    const half = normalizeDirection([
      view[0] + light[0],
      view[1] + light[1],
      view[2] + light[2],
    ]);
    const noH = Math.min(Math.max(dot(normal, half), 0), 1);
    if (dot(half, view) > 0 && dot(half, light) > 0) {
      const alphaSquared = alpha * alpha;
      const denominatorBase = (1 - noH) * (1 + noH) + noH * noH * alphaSquared;
      const distribution = alphaSquared / (PI * denominatorBase * denominatorBase);
      const viewTerm = noL * Math.sqrt(Math.max(noV * noV * (1 - alphaSquared) + alphaSquared, 0));
      const lightTerm = noV * Math.sqrt(Math.max(noL * noL * (1 - alphaSquared) + alphaSquared, 0));
      const visibility = 0.5 / Math.max(viewTerm + lightTerm, EPSILON);
      clearcoatBrdf = distribution * visibility;
    }
  }

  const coatScale = clearcoatBrdf * noL;
  const radiance = [
    (base[0] + emission[0]) * baseWeight + incident[0] * coatScale * layerWeight,
    (base[1] + emission[1]) * baseWeight + incident[1] * coatScale * layerWeight,
    (base[2] + emission[2]) * baseWeight + incident[2] * coatScale * layerWeight,
  ] as const;
  if (!radiance.every(Number.isFinite) || radiance.some((value) => value < 0 || value > Number.MAX_VALUE)) {
    throw new TerraGltfClearcoatError('clearcoat output exceeded finite numeric range');
  }
  return Object.freeze({
    radiance,
    effectiveFactor,
    effectiveRoughness,
    fresnel,
    layerWeight,
    alpha,
    clearcoatBrdf,
  });
}

/** Prepends the standalone clearcoat helpers to caller-owned WGSL. */
export function composeTerraGltfClearcoatShader(shaderBody: string): string {
  if (typeof shaderBody !== 'string' || shaderBody.trim().length === 0) {
    throw new TerraGltfClearcoatError('shader body must be a non-empty WGSL string');
  }
  return TERRA_GLTF_CLEARCOAT_WGSL + '\n\n' + shaderBody;
}
