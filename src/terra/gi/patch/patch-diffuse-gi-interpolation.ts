import {
  TERRA_PATCH_GI_MAX_PATCHES,
  TERRA_PATCH_GI_MAX_TRIANGLES,
  validateTerraPatchGiInput,
  type TerraDiffusePatch,
  type TerraGiTriangle,
} from './patch-diffuse-gi.ts';
import { TERRA_PATCH_GI_SPATIAL_MAX_RADIANCE } from './patch-diffuse-gi-spatial-filter.ts';

export const TERRA_PATCH_GI_MAX_SURFACE_SAMPLES = 128;
export const TERRA_PATCH_GI_INTERPOLATION_MAX_PAIR_TESTS =
  TERRA_PATCH_GI_MAX_SURFACE_SAMPLES * TERRA_PATCH_GI_MAX_PATCHES * TERRA_PATCH_GI_MAX_TRIANGLES;

export interface TerraPatchGiSurfaceSample {
  readonly position: readonly [number, number, number];
  readonly normal: readonly [number, number, number];
}

export interface TerraPatchGiInterpolationOptions {
  /** Compact support radius in world units. Quantized to Float32 for CPU/GPU parity. */
  readonly radius: number;
  /** Minimum unit-normal dot product; candidates at or below this are rejected. */
  readonly minNormalDot?: number;
}

export class TerraPatchGiInterpolationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TerraPatchGiInterpolationError';
  }
}

function readVec3(value: unknown, label: string, min: number, max: number): [number, number, number] {
  if (!Array.isArray(value) || value.length !== 3 ||
      ![0, 1, 2].every((index) => Object.prototype.hasOwnProperty.call(value, index))) {
    throw new TerraPatchGiInterpolationError(label + ' must be a dense three-number vector');
  }
  const result = [value[0], value[1], value[2]];
  if (!result.every((component) =>
    typeof component === 'number' && Number.isFinite(component) && component >= min && component <= max)) {
    throw new TerraPatchGiInterpolationError(label + ' components are outside the supported finite range');
  }
  return result.map((component) => Math.fround(component)) as [number, number, number];
}

function normalize(vector: readonly [number, number, number], label: string): [number, number, number] {
  const length = Math.hypot(vector[0], vector[1], vector[2]);
  if (!Number.isFinite(length) || length < 1e-8) {
    throw new TerraPatchGiInterpolationError(label + ' must have nonzero length');
  }
  return [Math.fround(vector[0] / length), Math.fround(vector[1] / length), Math.fround(vector[2] / length)];
}

function blocksSegment(
  origin: readonly [number, number, number],
  endpoint: readonly [number, number, number],
  triangle: TerraGiTriangle,
  epsilon: number,
): boolean {
  const direction = [
    endpoint[0] - origin[0],
    endpoint[1] - origin[1],
    endpoint[2] - origin[2],
  ] as const;
  const edge1 = [
    triangle.b[0] - triangle.a[0],
    triangle.b[1] - triangle.a[1],
    triangle.b[2] - triangle.a[2],
  ] as const;
  const edge2 = [
    triangle.c[0] - triangle.a[0],
    triangle.c[1] - triangle.a[1],
    triangle.c[2] - triangle.a[2],
  ] as const;
  const p = [
    direction[1] * edge2[2] - direction[2] * edge2[1],
    direction[2] * edge2[0] - direction[0] * edge2[2],
    direction[0] * edge2[1] - direction[1] * edge2[0],
  ] as const;
  const determinant = edge1[0] * p[0] + edge1[1] * p[1] + edge1[2] * p[2];
  if (Math.abs(determinant) < 1e-10) return false;
  const inverse = 1 / determinant;
  const offset = [
    origin[0] - triangle.a[0],
    origin[1] - triangle.a[1],
    origin[2] - triangle.a[2],
  ] as const;
  const u = (offset[0] * p[0] + offset[1] * p[1] + offset[2] * p[2]) * inverse;
  if (u < 0 || u > 1) return false;
  const q = [
    offset[1] * edge1[2] - offset[2] * edge1[1],
    offset[2] * edge1[0] - offset[0] * edge1[2],
    offset[0] * edge1[1] - offset[1] * edge1[0],
  ] as const;
  const v = (direction[0] * q[0] + direction[1] * q[1] + direction[2] * q[2]) * inverse;
  if (v < 0 || u + v > 1) return false;
  const t = (edge2[0] * q[0] + edge2[1] * q[1] + edge2[2] * q[2]) * inverse;
  const segmentLength = Math.hypot(direction[0], direction[1], direction[2]);
  if (segmentLength <= 1e-12) return false;
  const endpointFraction = epsilon / segmentLength;
  return t > endpointFraction && t < 1 - endpointFraction;
}

function visible(
  sample: TerraPatchGiSurfaceSample,
  patch: TerraDiffusePatch,
  triangles: readonly TerraGiTriangle[],
  centerDistance: number,
): boolean {
  const epsilon = Math.fround(Math.min(1e-4, centerDistance * 0.01));
  const origin: [number, number, number] = [
    Math.fround(sample.position[0] + Math.fround(sample.normal[0] * epsilon)),
    Math.fround(sample.position[1] + Math.fround(sample.normal[1] * epsilon)),
    Math.fround(sample.position[2] + Math.fround(sample.normal[2] * epsilon)),
  ];
  const endpoint: [number, number, number] = [
    Math.fround(patch.center[0] + Math.fround(patch.normal[0] * epsilon)),
    Math.fround(patch.center[1] + Math.fround(patch.normal[1] * epsilon)),
    Math.fround(patch.center[2] + Math.fround(patch.normal[2] * epsilon)),
  ];
  return !triangles.some((triangle) => blocksSegment(origin, endpoint, triangle, epsilon));
}

export interface TerraPatchGiValidatedInterpolationInput {
  readonly samples: readonly TerraPatchGiSurfaceSample[];
  readonly patches: readonly TerraDiffusePatch[];
  readonly radiance: Float32Array;
  readonly triangles: readonly TerraGiTriangle[];
  readonly validity?: Uint8Array;
  readonly radius: number;
  readonly minNormalDot: number;
}

export function validateTerraPatchGiSurfaceInterpolationInput(
  samplesInput: readonly TerraPatchGiSurfaceSample[],
  patchesInput: readonly TerraDiffusePatch[],
  radianceInput: Float32Array,
  options: TerraPatchGiInterpolationOptions,
  trianglesInput: readonly TerraGiTriangle[],
  validityInput?: Uint8Array,
): TerraPatchGiValidatedInterpolationInput {
  if (!Array.isArray(samplesInput) || samplesInput.length < 1 ||
      samplesInput.length > TERRA_PATCH_GI_MAX_SURFACE_SAMPLES) {
    throw new TerraPatchGiInterpolationError(
      'surface sample count must be in [1, ' + TERRA_PATCH_GI_MAX_SURFACE_SAMPLES + ']',
    );
  }
  for (let index = 0; index < samplesInput.length; index += 1) {
    if (!Object.prototype.hasOwnProperty.call(samplesInput, index)) {
      throw new TerraPatchGiInterpolationError('surface sample arrays must be dense');
    }
  }
  const samples = samplesInput.map((sample, index) => {
    if (!sample || typeof sample !== 'object') {
      throw new TerraPatchGiInterpolationError('surfaceSamples[' + index + '] must be an object');
    }
    const position = readVec3(sample.position, 'surfaceSamples[' + index + '].position', -1e4, 1e4);
    const normal = normalize(
      readVec3(sample.normal, 'surfaceSamples[' + index + '].normal', -1, 1),
      'surfaceSamples[' + index + '].normal',
    );
    return { position, normal };
  });
  const checked = validateTerraPatchGiInput(patchesInput, trianglesInput);
  if (!(radianceInput instanceof Float32Array) || radianceInput.length !== checked.patches.length * 3) {
    throw new TerraPatchGiInterpolationError('patchRadiance must be a Float32 RGB triple for each patch');
  }
  if (validityInput !== undefined &&
      (!(validityInput instanceof Uint8Array) || validityInput.length !== checked.patches.length)) {
    throw new TerraPatchGiInterpolationError('patchValidity must be a Uint8Array with one entry per patch');
  }
  for (let patchIndex = 0; patchIndex < checked.patches.length; patchIndex += 1) {
    const validity = validityInput?.[patchIndex] ?? 1;
    if (validity !== 0 && validity !== 1) {
      throw new TerraPatchGiInterpolationError('patchValidity[' + patchIndex + '] must be 0 or 1');
    }
    if (validity === 0) continue;
    for (let channel = 0; channel < 3; channel += 1) {
      const value = radianceInput[patchIndex * 3 + channel]!;
      if (!Number.isFinite(value) || value < 0 || value > TERRA_PATCH_GI_SPATIAL_MAX_RADIANCE) {
        throw new TerraPatchGiInterpolationError(
          'valid patch radiance must be finite and in [0, ' + TERRA_PATCH_GI_SPATIAL_MAX_RADIANCE + ']',
        );
      }
    }
  }
  if (!Number.isFinite(options?.radius) || options.radius <= 0 || options.radius > 1e4) {
    throw new TerraPatchGiInterpolationError('radius must be finite and in (0, 10000]');
  }
  const radius = Math.fround(options.radius);
  if (!Number.isFinite(radius) || radius <= 0) {
    throw new TerraPatchGiInterpolationError('radius must remain finite and positive after Float32 rounding');
  }
  const requestedNormalDot = options.minNormalDot ?? 0.85;
  if (!Number.isFinite(requestedNormalDot) || requestedNormalDot < -1 || requestedNormalDot >= 1) {
    throw new TerraPatchGiInterpolationError('minNormalDot must be finite and in [-1, 1)');
  }
  const minNormalDot = Math.fround(requestedNormalDot);
  if (!Number.isFinite(minNormalDot) || minNormalDot < -1 || minNormalDot >= 1) {
    throw new TerraPatchGiInterpolationError('minNormalDot must remain in [-1, 1) after Float32 rounding');
  }
  return {
    samples,
    patches: checked.patches,
    radiance: radianceInput,
    triangles: checked.triangles,
    validity: validityInput,
    radius,
    minNormalDot,
  };
}

/**
 * Interpolate one bounded diffuse one-bounce patch solve onto world-space
 * surface queries. This returns only interpolated patch GI RGB; callers decide
 * how/where to add it to surface shading. It never synthesizes ambient light.
 *
 * Weights combine compact center-distance falloff, normal agreement and a
 * segment visibility test against the supplied triangles. Sample coordinates,
 * distance/normal tests and weights follow Float32 arithmetic to match the GPU
 * path at boundaries. Unsupported or malformed inputs throw; missing patch
 * donors are skipped, and no eligible positive-weight donor yields exact black.
 * A query within 1e-6 world units of a patch center is skipped because there
 * is no stable visibility segment.
 * Limits: 128 samples, 128 patches and 256 blocker triangles.
 */
export function interpolateTerraPatchGiSurfaceSamplesCpu(
  samplesInput: readonly TerraPatchGiSurfaceSample[],
  patchesInput: readonly TerraDiffusePatch[],
  patchRadianceInput: Float32Array,
  options: TerraPatchGiInterpolationOptions,
  trianglesInput: readonly TerraGiTriangle[] = [],
  patchValidityInput?: Uint8Array,
): Float32Array {
  const checked = validateTerraPatchGiSurfaceInterpolationInput(
    samplesInput, patchesInput, patchRadianceInput, options, trianglesInput, patchValidityInput,
  );
  const output = new Float32Array(checked.samples.length * 3);
  const radiusSquared = Math.fround(checked.radius * checked.radius);
  for (let sampleIndex = 0; sampleIndex < checked.samples.length; sampleIndex += 1) {
    const sample = checked.samples[sampleIndex]!;
    let red = 0;
    let green = 0;
    let blue = 0;
    let weightSum = 0;
    for (let patchIndex = 0; patchIndex < checked.patches.length; patchIndex += 1) {
      if (checked.validity?.[patchIndex] === 0) continue;
      const patch = checked.patches[patchIndex]!;
      const dx = Math.fround(patch.center[0] - sample.position[0]);
      const dy = Math.fround(patch.center[1] - sample.position[1]);
      const dz = Math.fround(patch.center[2] - sample.position[2]);
      let distanceSquared = Math.fround(dx * dx);
      distanceSquared = Math.fround(distanceSquared + Math.fround(dy * dy));
      distanceSquared = Math.fround(distanceSquared + Math.fround(dz * dz));
      if (distanceSquared <= 1e-12 || distanceSquared > radiusSquared) continue;
      let normalDot = Math.fround(sample.normal[0] * patch.normal[0]);
      normalDot = Math.fround(normalDot + Math.fround(sample.normal[1] * patch.normal[1]));
      normalDot = Math.fround(normalDot + Math.fround(sample.normal[2] * patch.normal[2]));
      if (normalDot <= checked.minNormalDot) continue;
      const distance = Math.fround(Math.sqrt(distanceSquared));
      if (!visible(sample, patch, checked.triangles, distance)) continue;
      const spatial = Math.max(0, Math.fround(1 - Math.fround(distanceSquared / radiusSquared)));
      const normalWeight = Math.fround(
        Math.fround(normalDot - checked.minNormalDot) / Math.fround(1 - checked.minNormalDot),
      );
      const weight = Math.fround(spatial * normalWeight);
      if (weight <= 0) continue;
      const offset = patchIndex * 3;
      red = Math.fround(red + Math.fround(checked.radiance[offset]! * weight));
      green = Math.fround(green + Math.fround(checked.radiance[offset + 1]! * weight));
      blue = Math.fround(blue + Math.fround(checked.radiance[offset + 2]! * weight));
      weightSum = Math.fround(weightSum + weight);
    }
    if (weightSum > 0) {
      output[sampleIndex * 3] = Math.fround(red / weightSum);
      output[sampleIndex * 3 + 1] = Math.fround(green / weightSum);
      output[sampleIndex * 3 + 2] = Math.fround(blue / weightSum);
    }
  }
  return output;
}
