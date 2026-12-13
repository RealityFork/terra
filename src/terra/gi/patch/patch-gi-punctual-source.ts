import {
  evaluatePunctualLighting,
  type SpotLighting,
} from '../../lighting/punctual-lighting.ts';
import {
  isTerraGiSegmentBlocked,
  TERRA_PATCH_GI_MAX_RADIANCE,
  type TerraDiffusePatch,
  type TerraGiTriangle,
} from './patch-diffuse-gi.ts';

export const TERRA_PATCH_GI_SPOT_MAX_COORDINATE = 1e4;
export const TERRA_PATCH_GI_SPOT_MAX_INTENSITY = 1e4;

/** Canonical Float32 snapshot of the punctual light fields used by GI, PBR, and history. */
export type TerraPatchGiSpotLight = SpotLighting;

export class TerraPatchGiSpotSourceError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'TerraPatchGiSpotSourceError';
  }
}

function vec3(value: unknown, label: string, min: number, max: number): [number, number, number] {
  if (!Array.isArray(value) || value.length !== 3) {
    throw new TerraPatchGiSpotSourceError(label + ' must be a three-number tuple');
  }
  const result: [number, number, number] = [0, 0, 0];
  for (let i = 0; i < 3; i += 1) {
    const part: unknown = value[i];
    if (typeof part !== 'number' || !Number.isFinite(part) || part < min || part > max ||
        !Number.isFinite(Math.fround(part))) {
      throw new TerraPatchGiSpotSourceError(label + ' is outside its finite Float32 range');
    }
    result[i] = Math.fround(part);
  }
  return result;
}

/** Validate bounded inputs and freeze one normalized, Float32-stable spot snapshot. */
export function snapshotTerraPatchGiSpotLight(value: unknown): TerraPatchGiSpotLight {
  if (!value || typeof value !== 'object') throw new TerraPatchGiSpotSourceError('spot light must be an object');
  const light = value as Partial<SpotLighting>;
  if (light.type !== 'spot') throw new TerraPatchGiSpotSourceError('spot light type must be spot');
  const position = vec3(light.position, 'spot position', -TERRA_PATCH_GI_SPOT_MAX_COORDINATE, TERRA_PATCH_GI_SPOT_MAX_COORDINATE);
  // Direction is normalized below; accept any finite bounded nonzero vector.
  const emission = vec3(light.emissionDirection, 'spot emissionDirection', -TERRA_PATCH_GI_SPOT_MAX_COORDINATE, TERRA_PATCH_GI_SPOT_MAX_COORDINATE);
  const emissionLength = Math.hypot(...emission);
  if (!(emissionLength > 1e-8) || !Number.isFinite(emissionLength)) {
    throw new TerraPatchGiSpotSourceError('spot emissionDirection must be finite and nonzero');
  }
  const emissionDirection = emission.map((component) => Math.fround(component / emissionLength)) as [number, number, number];
  const color = vec3(light.color, 'spot color', 0, TERRA_PATCH_GI_SPOT_MAX_INTENSITY);
  const intensityValue = light.intensity;
  if (typeof intensityValue !== 'number' || !Number.isFinite(intensityValue) ||
      intensityValue < 0 || intensityValue > TERRA_PATCH_GI_SPOT_MAX_INTENSITY ||
      !Number.isFinite(Math.fround(intensityValue))) {
    throw new TerraPatchGiSpotSourceError('spot intensity must be finite and in [0, 10000]');
  }
  let range: number | undefined;
  if (light.range !== undefined) {
    const candidate = light.range;
    if (typeof candidate !== 'number' || !Number.isFinite(candidate) ||
        candidate <= 0 || candidate > TERRA_PATCH_GI_SPOT_MAX_COORDINATE ||
        !Number.isFinite(Math.fround(candidate)) || Math.fround(candidate) <= Math.fround(1e-4)) {
      throw new TerraPatchGiSpotSourceError('spot range must be finite and in (0.0001, 10000] after Float32 rounding');
    }
    range = Math.fround(candidate);
  }
  const inner = light.innerConeAngle;
  const outer = light.outerConeAngle;
  if (typeof inner !== 'number' || typeof outer !== 'number' ||
      !Number.isFinite(inner) || !Number.isFinite(outer) ||
      inner < 0 || outer > Math.PI / 2 || inner >= outer) {
    throw new TerraPatchGiSpotSourceError('spot angles must satisfy 0 <= inner < outer <= PI/2');
  }
  const innerConeAngle = Math.fround(inner);
  const outerConeAngle = Math.fround(outer);
  if (!(outerConeAngle > innerConeAngle)) {
    throw new TerraPatchGiSpotSourceError('spot cone angles must remain distinct after Float32 quantization');
  }
  const result: SpotLighting = {
    type: 'spot',
    position: Object.freeze(position),
    emissionDirection: Object.freeze(emissionDirection),
    color: Object.freeze(color),
    intensity: Math.fround(intensityValue),
    innerConeAngle,
    outerConeAngle,
  };
  if (range !== undefined) Object.assign(result, { range });
  // Exercise the shared punctual validator at a finite point along the axis.
  try {
    evaluatePunctualLighting(result, [
      Math.fround(position[0] + emissionDirection[0]),
      Math.fround(position[1] + emissionDirection[1]),
      Math.fround(position[2] + emissionDirection[2]),
    ]);
  } catch (error) {
    throw new TerraPatchGiSpotSourceError(
      'spot light is rejected by the punctual-light evaluator: ' + (error instanceof Error ? error.message : String(error)),
      { cause: error },
    );
  }
  return Object.freeze(result);
}

/** Punctual inverse-square/range/cone response times Lambert cosine for one GI patch. */
export function evaluateTerraPatchGiSpotLightAtPatch(
  patch: TerraDiffusePatch,
  lightInput: TerraPatchGiSpotLight,
  blockers: readonly TerraGiTriangle[] = [],
): readonly [number, number, number] {
  const light = snapshotTerraPatchGiSpotLight(lightInput);
  const delta = [
    light.position[0] - patch.center[0],
    light.position[1] - patch.center[1],
    light.position[2] - patch.center[2],
  ];
  const distance = Math.hypot(delta[0]!, delta[1]!, delta[2]!);
  if (!Number.isFinite(distance) || distance < 1e-4) return [0, 0, 0];
  const directionToLight = [delta[0]! / distance, delta[1]! / distance, delta[2]! / distance];
  const cosine = Math.max(
    patch.normal[0] * directionToLight[0]! +
    patch.normal[1] * directionToLight[1]! +
    patch.normal[2] * directionToLight[2]!,
    0,
  );
  if (cosine <= 0) return [0, 0, 0];
  const origin: [number, number, number] = [
    Math.fround(patch.center[0] + patch.normal[0] * 1e-4),
    Math.fround(patch.center[1] + patch.normal[1] * 1e-4),
    Math.fround(patch.center[2] + patch.normal[2] * 1e-4),
  ];
  if (isTerraGiSegmentBlocked(origin, light.position, blockers)) return [0, 0, 0];
  const result = evaluatePunctualLighting(light, patch.center);
  const radiance = [0, 1, 2].map((channel) => Math.fround(
    patch.albedo[channel]! * result.incidentRgb[channel]! * cosine / Math.PI,
  )) as [number, number, number];
  if (!radiance.every((component) => Number.isFinite(component) && component >= 0 && component <= TERRA_PATCH_GI_MAX_RADIANCE)) {
    throw new TerraPatchGiSpotSourceError('spot outgoing patch radiance exceeds the GI limit');
  }
  return Object.freeze(radiance) as readonly [number, number, number];
}
