/**
 * CPU reference and WGSL helpers for a bounded direct-light subset of
 * glTF KHR_materials_sheen.
 *
 * Published source: https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_materials_sheen
 *
 * Uses the Charlie distribution, the published fitted Charlie visibility
 * function, and the extension's two-directional-albedo base scaling. The CPU
 * reference estimates directional albedo with fixed hemisphere quadrature.
 * The WGSL helper accepts precomputed E(N·V, roughness) and E(N·L, roughness)
 * values, which a caller should obtain from an appropriate lookup table or
 * precomputation; it does not run a costly integration per shaded sample.
 *
 * Inputs are already-resolved effective sheen values: sheenColor must be
 * linear RGB after any sheenColorFactor × linearized texture RGB, and
 * sheenRoughness must be sheenRoughnessFactor × sampled alpha. This module
 * does not parse materials, decode textures, evaluate base PBR/shadows/IBL,
 * handle clearcoat layered above sheen, or integrate with a viewer.
 */
export type TerraGltfSheenVec3 = readonly [number, number, number];

export interface TerraGltfSheenInput {
  /** Already evaluated base-layer direct outgoing radiance in linear RGB. */
  readonly baseLayerRadiance: TerraGltfSheenVec3;
  /** Incident linear RGB radiance before multiplying by N·L. */
  readonly incidentRadiance: TerraGltfSheenVec3;
  /** Effective linear sheen color in [0,1], after factor and texture multiplication. */
  readonly sheenColor: TerraGltfSheenVec3;
  /** Effective sheen roughness in [0,1], after factor and texture-alpha multiplication. */
  readonly sheenRoughness: number;
  readonly normal: TerraGltfSheenVec3;
  /** Direction from surface to viewer. */
  readonly viewDirection: TerraGltfSheenVec3;
  /** Direction from surface to light. */
  readonly lightDirection: TerraGltfSheenVec3;
}

export interface TerraGltfSheenResult {
  readonly radiance: TerraGltfSheenVec3;
  readonly alphaG: number;
  readonly distribution: number;
  readonly visibility: number;
  readonly sheenBrdf: number;
  readonly directionalAlbedoView: number;
  readonly directionalAlbedoLight: number;
  readonly baseAlbedoScale: number;
}

export class TerraGltfSheenError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TerraGltfSheenError';
  }
}

const PI = Math.PI;
const EPSILON = 1e-6;
const MIN_ALPHA_G = 0.01;
const MAX_RADIANCE = 1e20;
const MIN_DIRECTION_SCALE = 1e-20;
const MAX_DIRECTION_SCALE = 1e20;
const ALBEDO_MU_STEPS = 48;
const ALBEDO_PHI_STEPS = 96;

export const TERRA_GLTF_SHEEN_NUMERIC_POLICY = Object.freeze({
  /** The published alpha_g = roughness² is floored only to keep roughness=0 finite. */
  minimumAlphaG: MIN_ALPHA_G,
  /** Uniform midpoint quadrature used by the CPU reference for directional albedo E. */
  albedoMuSteps: ALBEDO_MU_STEPS,
  albedoPhiSteps: ALBEDO_PHI_STEPS,
  /** Degenerate/out-of-envelope vectors return black; radiance inputs are bounded to 1e20. */
  maximumRadianceChannel: MAX_RADIANCE,
});

/** Standalone WGSL helpers; E view/light values are caller-supplied table samples. */
export const TERRA_GLTF_SHEEN_WGSL = String.raw`
const TERRA_GLTF_SHEEN_PI: f32 = 3.14159265358979323846;
const TERRA_GLTF_SHEEN_EPSILON: f32 = 1.0e-6;
const TERRA_GLTF_SHEEN_MIN_ALPHA_G: f32 = 0.01;

fn terraGltfSheenFinite(value: f32) -> bool {
  return value == value && abs(value) <= 3.0e38;
}

fn terraGltfSheenFinite3(value: vec3<f32>) -> bool {
  return all(value == value) && all(abs(value) <= vec3<f32>(3.0e38));
}

fn terraGltfSheenValidRadiance(value: vec3<f32>) -> bool {
  return terraGltfSheenFinite3(value) &&
    all(value >= vec3<f32>(0.0)) &&
    all(value <= vec3<f32>(1.0e20));
}

fn terraGltfSheenSafeNormalize(value: vec3<f32>) -> vec3<f32> {
  if (!terraGltfSheenFinite3(value)) { return vec3<f32>(0.0); }
  let scale = max(max(abs(value.x), abs(value.y)), abs(value.z));
  if (scale < 1.0e-20 || scale > 1.0e20) { return vec3<f32>(0.0); }
  let scaled = value / scale;
  let scaledLength = sqrt(dot(scaled, scaled));
  if (!terraGltfSheenFinite(scaledLength) || scaledLength <= 0.0) {
    return vec3<f32>(0.0);
  }
  return scaled / scaledLength;
}

fn terraGltfSheenCharlieDistribution(noHInput: f32, alphaGInput: f32) -> f32 {
  if (!terraGltfSheenFinite(noHInput) || !terraGltfSheenFinite(alphaGInput)) { return 0.0; }
  let noH = clamp(noHInput, 0.0, 1.0);
  let alphaG = max(alphaGInput, TERRA_GLTF_SHEEN_MIN_ALPHA_G);
  let inverseRoughness = 1.0 / alphaG;
  let sinSquared = max(1.0 - noH * noH, 0.0);
  return (2.0 + inverseRoughness) *
    pow(sinSquared, 0.5 * inverseRoughness) /
    (2.0 * TERRA_GLTF_SHEEN_PI);
}

fn terraGltfSheenL(xInput: f32, alphaG: f32) -> f32 {
  let x = clamp(abs(xInput), 0.0, 1.0);
  let oneMinusAlphaSquared = (1.0 - alphaG) * (1.0 - alphaG);
  let a = mix(21.5473, 25.3245, oneMinusAlphaSquared);
  let b = mix(3.82987, 3.32435, oneMinusAlphaSquared);
  let c = mix(0.19823, 0.16801, oneMinusAlphaSquared);
  let d = mix(-1.97760, -1.27393, oneMinusAlphaSquared);
  let e = mix(-4.32054, -4.85967, oneMinusAlphaSquared);
  return a / (1.0 + b * pow(x, c)) + d * x + e;
}

fn terraGltfSheenLambda(xInput: f32, alphaG: f32) -> f32 {
  let x = clamp(abs(xInput), 0.0, 1.0);
  if (x < 0.5) {
    return exp(terraGltfSheenL(x, alphaG));
  }
  return exp(2.0 * terraGltfSheenL(0.5, alphaG) -
    terraGltfSheenL(1.0 - x, alphaG));
}

fn terraGltfSheenVisibility(noVInput: f32, noLInput: f32, alphaGInput: f32) -> f32 {
  if (!terraGltfSheenFinite(noVInput) || !terraGltfSheenFinite(noLInput) ||
      !terraGltfSheenFinite(alphaGInput)) { return 0.0; }
  let noV = clamp(noVInput, 0.0, 1.0);
  let noL = clamp(noLInput, 0.0, 1.0);
  let alphaG = max(alphaGInput, TERRA_GLTF_SHEEN_MIN_ALPHA_G);
  if (noV <= TERRA_GLTF_SHEEN_EPSILON || noL <= TERRA_GLTF_SHEEN_EPSILON) { return 0.0; }
  let lambdaV = terraGltfSheenLambda(noV, alphaG);
  let lambdaL = terraGltfSheenLambda(noL, alphaG);
  return 1.0 / max((1.0 + lambdaV + lambdaL) * (4.0 * noV * noL), TERRA_GLTF_SHEEN_EPSILON);
}

fn terraGltfSheenBaseAlbedoScale(
  sheenColor: vec3<f32>,
  directionalAlbedoView: f32,
  directionalAlbedoLight: f32
) -> f32 {
  if (!terraGltfSheenFinite3(sheenColor) ||
      !terraGltfSheenFinite(directionalAlbedoView) ||
      !terraGltfSheenFinite(directionalAlbedoLight)) { return 0.0; }
  let maximumColor = max(max(sheenColor.r, sheenColor.g), sheenColor.b);
  let viewScale = 1.0 - maximumColor * clamp(directionalAlbedoView, 0.0, 1.0);
  let lightScale = 1.0 - maximumColor * clamp(directionalAlbedoLight, 0.0, 1.0);
  return clamp(min(viewScale, lightScale), 0.0, 1.0);
}

// E(N·V) and E(N·L) are precomputed/table values for the effective sheen roughness.
// This is the direct layer only; caller owns base-light evaluation and energy-table sampling.
fn terraGltfSheenDirect(
  baseLayerRadiance: vec3<f32>,
  incidentRadiance: vec3<f32>,
  sheenColor: vec3<f32>,
  roughnessInput: f32,
  normalInput: vec3<f32>,
  viewDirectionInput: vec3<f32>,
  lightDirectionInput: vec3<f32>,
  directionalAlbedoView: f32,
  directionalAlbedoLight: f32
) -> vec3<f32> {
  if (!terraGltfSheenValidRadiance(baseLayerRadiance) ||
      !terraGltfSheenValidRadiance(incidentRadiance) ||
      !terraGltfSheenFinite3(sheenColor) ||
      any(sheenColor < vec3<f32>(0.0)) || any(sheenColor > vec3<f32>(1.0)) ||
      !terraGltfSheenFinite(roughnessInput) || roughnessInput < 0.0 || roughnessInput > 1.0 ||
      !terraGltfSheenFinite(directionalAlbedoView) ||
      !terraGltfSheenFinite(directionalAlbedoLight)) {
    return vec3<f32>(0.0);
  }
  let n = terraGltfSheenSafeNormalize(normalInput);
  let v = terraGltfSheenSafeNormalize(viewDirectionInput);
  let l = terraGltfSheenSafeNormalize(lightDirectionInput);
  if (dot(n, n) < 0.5 || dot(v, v) < 0.5 || dot(l, l) < 0.5) {
    return vec3<f32>(0.0);
  }

  let noV = max(dot(n, v), 0.0);
  let noL = max(dot(n, l), 0.0);
  var sheenBrdf = 0.0;
  if (noV > TERRA_GLTF_SHEEN_EPSILON && noL > TERRA_GLTF_SHEEN_EPSILON) {
    let h = terraGltfSheenSafeNormalize(v + l);
    if (dot(h, h) >= 0.5 && dot(h, v) > 0.0 && dot(h, l) > 0.0) {
      let noH = clamp(dot(n, h), 0.0, 1.0);
      let alphaG = max(roughnessInput * roughnessInput, TERRA_GLTF_SHEEN_MIN_ALPHA_G);
      let distribution = terraGltfSheenCharlieDistribution(noH, alphaG);
      let visibility = terraGltfSheenVisibility(noV, noL, alphaG);
      sheenBrdf = distribution * visibility;
    }
  }

  let baseScale = terraGltfSheenBaseAlbedoScale(
    sheenColor, directionalAlbedoView, directionalAlbedoLight);
  let sheenCosine = sheenBrdf * noL;
  let result = baseLayerRadiance * baseScale +
    sheenColor * incidentRadiance * sheenCosine;
  if (!terraGltfSheenFinite3(result)) { return vec3<f32>(0.0); }
  return result;
}
`;

function readColor(value: unknown, label: string, maxValue: number): TerraGltfSheenVec3 {
  if (!Array.isArray(value) || value.length !== 3) {
    throw new TerraGltfSheenError(label + ' must be an RGB tuple');
  }
  const tuple = value as number[];
  for (let index = 0; index < 3; index += 1) {
    const component = tuple[index];
    if (typeof component !== 'number' || !Number.isFinite(component) ||
        component < 0 || component > maxValue) {
      throw new TerraGltfSheenError(label + ' must contain finite values in [0, ' + maxValue + ']');
    }
  }
  return [tuple[0]!, tuple[1]!, tuple[2]!];
}

function readDirection(value: unknown, label: string): TerraGltfSheenVec3 | null {
  if (!Array.isArray(value) || value.length !== 3) {
    throw new TerraGltfSheenError(label + ' must be a vec3 tuple');
  }
  const tuple = value as number[];
  let scale = 0;
  for (let index = 0; index < 3; index += 1) {
    const component = tuple[index];
    if (typeof component !== 'number' || !Number.isFinite(component) ||
        Math.abs(component) > MAX_DIRECTION_SCALE) {
      throw new TerraGltfSheenError(label + ' components must be finite with magnitude at most 1e20');
    }
    scale = Math.max(scale, Math.abs(component));
  }
  return scale < MIN_DIRECTION_SCALE ? null : [tuple[0]!, tuple[1]!, tuple[2]!];
}

function normalizeDirection(value: TerraGltfSheenVec3): TerraGltfSheenVec3 {
  const scale = Math.max(Math.abs(value[0]), Math.abs(value[1]), Math.abs(value[2]));
  const x = value[0] / scale;
  const y = value[1] / scale;
  const z = value[2] / scale;
  const length = Math.hypot(x, y, z);
  return [x / length, y / length, z / length];
}

function dot(a: TerraGltfSheenVec3, b: TerraGltfSheenVec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function alphaG(roughness: number): number {
  return Math.max(roughness * roughness, MIN_ALPHA_G);
}

/** Charlie sheen distribution D_s. N·H is clamped to the visible hemisphere. */
export function terraGltfSheenCharlieDistribution(noHInput: number, alphaGInput: number): number {
  if (!Number.isFinite(noHInput) || !Number.isFinite(alphaGInput)) return 0;
  const noH = Math.min(Math.max(noHInput, 0), 1);
  const a = Math.max(alphaGInput, MIN_ALPHA_G);
  const inverseRoughness = 1 / a;
  const sinSquared = Math.max(1 - noH * noH, 0);
  return (2 + inverseRoughness) * Math.pow(sinSquared, 0.5 * inverseRoughness) / (2 * PI);
}

function sheenL(xInput: number, alpha: number): number {
  const x = Math.min(Math.max(Math.abs(xInput), 0), 1);
  const oneMinusAlphaSquared = (1 - alpha) * (1 - alpha);
  const a = 21.5473 + (25.3245 - 21.5473) * oneMinusAlphaSquared;
  const b = 3.82987 + (3.32435 - 3.82987) * oneMinusAlphaSquared;
  const c = 0.19823 + (0.16801 - 0.19823) * oneMinusAlphaSquared;
  const d = -1.9776 + (-1.27393 + 1.9776) * oneMinusAlphaSquared;
  const e = -4.32054 + (-4.85967 + 4.32054) * oneMinusAlphaSquared;
  return a / (1 + b * Math.pow(x, c)) + d * x + e;
}

function sheenLambda(xInput: number, alpha: number): number {
  const x = Math.min(Math.max(Math.abs(xInput), 0), 1);
  if (x < 0.5) return Math.exp(sheenL(x, alpha));
  return Math.exp(2 * sheenL(0.5, alpha) - sheenL(1 - x, alpha));
}

export function terraGltfSheenVisibility(noVInput: number, noLInput: number, alphaGInput: number): number {
  if (![noVInput, noLInput, alphaGInput].every(Number.isFinite)) return 0;
  const noV = Math.min(Math.max(noVInput, 0), 1);
  const noL = Math.min(Math.max(noLInput, 0), 1);
  const alpha = Math.max(alphaGInput, MIN_ALPHA_G);
  if (noV <= EPSILON || noL <= EPSILON) return 0;
  const lambdaV = sheenLambda(noV, alpha);
  const lambdaL = sheenLambda(noL, alpha);
  return 1 / Math.max((1 + lambdaV + lambdaL) * (4 * noV * noL), EPSILON);
}

function integrateDirectionalAlbedo(noVInput: number, effectiveRoughness: number): number {
  const noV = Math.min(Math.max(noVInput, 2 * EPSILON), 1);
  // The fitted visibility has an explicit numeric floor at grazing endpoints.
  // Use the same small positive endpoint for E(0) so base energy is not left unattenuated.
  const alpha = alphaG(effectiveRoughness);
  const view = normalizeDirection([Math.sqrt(Math.max(1 - noV * noV, 0)), 0, noV]);
  const dMu = 1 / ALBEDO_MU_STEPS;
  const dPhi = 2 * PI / ALBEDO_PHI_STEPS;
  let sum = 0;
  for (let muIndex = 0; muIndex < ALBEDO_MU_STEPS; muIndex += 1) {
    const noL = (muIndex + 0.5) * dMu;
    const sinL = Math.sqrt(Math.max(1 - noL * noL, 0));
    for (let phiIndex = 0; phiIndex < ALBEDO_PHI_STEPS; phiIndex += 1) {
      const phi = (phiIndex + 0.5) * dPhi;
      const light = [sinL * Math.cos(phi), sinL * Math.sin(phi), noL] as const;
      const half = normalizeDirection([
        view[0] + light[0],
        view[1] + light[1],
        view[2] + light[2],
      ]);
      const noH = Math.min(Math.max(half[2], 0), 1);
      if (dot(half, view) <= 0 || dot(half, light) <= 0) continue;
      const distribution = terraGltfSheenCharlieDistribution(noH, alpha);
      const visibility = terraGltfSheenVisibility(noV, noL, alpha);
      sum += distribution * visibility * noL * dMu * dPhi;
    }
  }
  if (!Number.isFinite(sum)) return 0;
  return Math.min(Math.max(sum, 0), 1);
}

/** Numerical directional albedo E(N·V, roughness) used by the published sheen albedo scaling. */
export function estimateTerraGltfSheenDirectionalAlbedo(noV: number, effectiveRoughness: number): number {
  if (!Number.isFinite(noV) || noV < 0 || noV > 1) {
    throw new TerraGltfSheenError('NdotV must be finite and in [0, 1]');
  }
  if (!Number.isFinite(effectiveRoughness) || effectiveRoughness < 0 || effectiveRoughness > 1) {
    throw new TerraGltfSheenError('sheen roughness must be finite and in [0, 1]');
  }
  return integrateDirectionalAlbedo(noV, effectiveRoughness);
}

interface ParsedTerraGltfSheenInput {
  readonly base: TerraGltfSheenVec3;
  readonly incident: TerraGltfSheenVec3;
  readonly color: TerraGltfSheenVec3;
  readonly roughness: number;
  readonly normal: TerraGltfSheenVec3 | null;
  readonly view: TerraGltfSheenVec3 | null;
  readonly light: TerraGltfSheenVec3 | null;
}

function parseTerraGltfSheenInput(input: TerraGltfSheenInput): ParsedTerraGltfSheenInput {
  if (input === null || typeof input !== 'object') throw new TerraGltfSheenError('input must be an object');
  const base = readColor(input.baseLayerRadiance, 'baseLayerRadiance', MAX_RADIANCE);
  const incident = readColor(input.incidentRadiance, 'incidentRadiance', MAX_RADIANCE);
  const color = readColor(input.sheenColor, 'sheenColor', 1);
  if (typeof input.sheenRoughness !== 'number' ||
      !Number.isFinite(input.sheenRoughness) ||
      input.sheenRoughness < 0 || input.sheenRoughness > 1) {
    throw new TerraGltfSheenError('sheenRoughness must be finite and in [0, 1]');
  }
  return {
    base,
    incident,
    color,
    roughness: input.sheenRoughness,
    normal: readDirection(input.normal, 'normal'),
    view: readDirection(input.viewDirection, 'viewDirection'),
    light: readDirection(input.lightDirection, 'lightDirection'),
  };
}

function evaluateTerraGltfSheenPrepared(
  input: ParsedTerraGltfSheenInput,
  directionalAlbedoView: number,
  directionalAlbedoLight: number,
): TerraGltfSheenResult {
  const a = alphaG(input.roughness);
  if (input.normal === null || input.view === null || input.light === null) {
    return Object.freeze({
      radiance: [0, 0, 0] as const,
      alphaG: a,
      distribution: 0,
      visibility: 0,
      sheenBrdf: 0,
      directionalAlbedoView: 0,
      directionalAlbedoLight: 0,
      baseAlbedoScale: 0,
    });
  }
  const normal = normalizeDirection(input.normal);
  const view = normalizeDirection(input.view);
  const light = normalizeDirection(input.light);
  const noV = Math.max(dot(normal, view), 0);
  const noL = Math.max(dot(normal, light), 0);
  const maximumColor = Math.max(input.color[0], input.color[1], input.color[2]);
  const baseAlbedoScale = Math.min(
    1 - maximumColor * directionalAlbedoView,
    1 - maximumColor * directionalAlbedoLight,
  );
  const safeBaseScale = Math.min(Math.max(baseAlbedoScale, 0), 1);

  let distribution = 0;
  let visibility = 0;
  if (noV > EPSILON && noL > EPSILON) {
    const half = normalizeDirection([
      view[0] + light[0],
      view[1] + light[1],
      view[2] + light[2],
    ]);
    const noH = Math.min(Math.max(dot(normal, half), 0), 1);
    if (dot(half, view) > 0 && dot(half, light) > 0) {
      distribution = terraGltfSheenCharlieDistribution(noH, a);
      visibility = terraGltfSheenVisibility(noV, noL, a);
    }
  }
  const sheenBrdf = distribution * visibility;
  const coat = sheenBrdf * noL;
  const radiance = [
    input.base[0] * safeBaseScale + input.color[0] * input.incident[0] * coat,
    input.base[1] * safeBaseScale + input.color[1] * input.incident[1] * coat,
    input.base[2] * safeBaseScale + input.color[2] * input.incident[2] * coat,
  ] as const;
  if (!radiance.every(Number.isFinite)) {
    throw new TerraGltfSheenError('sheen output exceeded finite numeric range');
  }
  return Object.freeze({
    radiance,
    alphaG: a,
    distribution,
    visibility,
    sheenBrdf,
    directionalAlbedoView,
    directionalAlbedoLight,
    baseAlbedoScale: safeBaseScale,
  });
}

/**
 * Evaluate a direct sheen layer using caller-supplied directional-albedo samples.
 * Use when E(N·V) and E(N·L) come from a LUT; values must be finite in [0,1].
 */
export function evaluateTerraGltfSheenDirectWithDirectionalAlbedos(
  input: TerraGltfSheenInput,
  directionalAlbedoView: number,
  directionalAlbedoLight: number,
): TerraGltfSheenResult {
  if (!Number.isFinite(directionalAlbedoView) || directionalAlbedoView < 0 || directionalAlbedoView > 1 ||
      !Number.isFinite(directionalAlbedoLight) || directionalAlbedoLight < 0 || directionalAlbedoLight > 1) {
    throw new TerraGltfSheenError('directional albedo samples must be finite and in [0, 1]');
  }
  const parsed = parseTerraGltfSheenInput(input);
  const effectiveSheen = Math.max(parsed.color[0], parsed.color[1], parsed.color[2]) > 0;
  return evaluateTerraGltfSheenPrepared(
    parsed,
    effectiveSheen ? directionalAlbedoView : 0,
    effectiveSheen ? directionalAlbedoLight : 0,
  );
}

/** Evaluate one direct sheen layer and albedo-scale the caller's base radiance using CPU quadrature. */
export function evaluateTerraGltfSheenDirect(input: TerraGltfSheenInput): TerraGltfSheenResult {
  const parsed = parseTerraGltfSheenInput(input);
  if (parsed.normal === null || parsed.view === null || parsed.light === null) {
    return evaluateTerraGltfSheenPrepared(parsed, 0, 0);
  }
  const normal = normalizeDirection(parsed.normal);
  const view = normalizeDirection(parsed.view);
  const light = normalizeDirection(parsed.light);
  const noV = Math.max(dot(normal, view), 0);
  const noL = Math.max(dot(normal, light), 0);
  const effectiveSheen = Math.max(parsed.color[0], parsed.color[1], parsed.color[2]) > 0;
  const directionalAlbedoView = effectiveSheen
    ? estimateTerraGltfSheenDirectionalAlbedo(noV, parsed.roughness)
    : 0;
  const directionalAlbedoLight = effectiveSheen
    ? estimateTerraGltfSheenDirectionalAlbedo(noL, parsed.roughness)
    : 0;
  return evaluateTerraGltfSheenPrepared(parsed, directionalAlbedoView, directionalAlbedoLight);
}

/** Prepends the standalone sheen helpers to caller-owned WGSL. */
export function composeTerraGltfSheenShader(shaderBody: string): string {
  if (typeof shaderBody !== 'string' || shaderBody.trim().length === 0) {
    throw new TerraGltfSheenError('shader body must be a non-empty WGSL string');
  }
  return TERRA_GLTF_SHEEN_WGSL + '\n\n' + shaderBody;
}
