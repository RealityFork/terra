import {
  TERRA_PATCH_GI_MAX_PATCHES,
  TERRA_PATCH_GI_MAX_RADIANCE,
  TERRA_PATCH_GI_MAX_TRIANGLES,
  validateTerraPatchGiInput,
  type TerraDiffusePatch,
  type TerraGiTriangle,
} from './patch-diffuse-gi.ts';

export const TERRA_PATCH_GI_SPATIAL_MAX_PAIR_TESTS =
  TERRA_PATCH_GI_MAX_PATCHES * TERRA_PATCH_GI_MAX_PATCHES * TERRA_PATCH_GI_MAX_TRIANGLES;
/** Bounds one-bounce aggregate outputs with at most one contribution from each other patch. */
export const TERRA_PATCH_GI_SPATIAL_MAX_RADIANCE =
  TERRA_PATCH_GI_MAX_RADIANCE * (TERRA_PATCH_GI_MAX_PATCHES - 1);

export interface TerraPatchGiSpatialFilterOptions {
  /** Maximum center-to-center radius in world units, finite and in (0, 1e4]. */
  readonly radius: number;
  /** Minimum unit-normal dot product; values at or below this are rejected. */
  readonly minNormalDot?: number;
}

export class TerraPatchGiSpatialFilterError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TerraPatchGiSpatialFilterError';
  }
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
  a: TerraDiffusePatch,
  b: TerraDiffusePatch,
  triangles: readonly TerraGiTriangle[],
): boolean {
  const delta = [
    b.center[0] - a.center[0],
    b.center[1] - a.center[1],
    b.center[2] - a.center[2],
  ];
  const centerDistance = Math.hypot(delta[0]!, delta[1]!, delta[2]!);
  if (centerDistance <= 1e-6) return false;
  const epsilon = Math.min(1e-4, centerDistance * 0.01);
  const origin: [number, number, number] = [
    a.center[0] + a.normal[0] * epsilon,
    a.center[1] + a.normal[1] * epsilon,
    a.center[2] + a.normal[2] * epsilon,
  ];
  const endpoint: [number, number, number] = [
    b.center[0] + b.normal[0] * epsilon,
    b.center[1] + b.normal[1] * epsilon,
    b.center[2] + b.normal[2] * epsilon,
  ];
  return !triangles.some((triangle) => blocksSegment(origin, endpoint, triangle, epsilon));
}

function pairWeight(
  a: TerraDiffusePatch,
  b: TerraDiffusePatch,
  radiusSquared: number,
  minNormalDot: number,
  triangles: readonly TerraGiTriangle[],
  isSelf: boolean,
): number {
  const dx = a.center[0] - b.center[0];
  const dy = a.center[1] - b.center[1];
  const dz = a.center[2] - b.center[2];
  const distanceSquared = dx * dx + dy * dy + dz * dz;
  if (distanceSquared > radiusSquared) return 0;
  // Co-located non-self patches have no stable segment direction, so fail closed.
  if (!isSelf && distanceSquared <= 1e-12) return 0;
  const normalDot =
    a.normal[0] * b.normal[0] +
    a.normal[1] * b.normal[1] +
    a.normal[2] * b.normal[2];
  if (normalDot <= minNormalDot) return 0;
  if (distanceSquared > 1e-12 && !visible(a, b, triangles)) return 0;
  const spatial = Math.max(0, 1 - distanceSquared / radiusSquared);
  const normal = (normalDot - minNormalDot) / (1 - minNormalDot);
  return spatial * normal;
}

function validateInputs(
  patchesInput: readonly TerraDiffusePatch[],
  radianceInput: Float32Array,
  options: TerraPatchGiSpatialFilterOptions,
  trianglesInput: readonly TerraGiTriangle[],
  validityInput?: Uint8Array,
): {
  patches: readonly TerraDiffusePatch[];
  triangles: readonly TerraGiTriangle[];
  radiance: Float32Array;
  validity: Uint8Array | undefined;
  radius: number;
  minNormalDot: number;
} {
  const checked = validateTerraPatchGiInput(patchesInput, trianglesInput);
  if (!(radianceInput instanceof Float32Array) || radianceInput.length !== checked.patches.length * 3) {
    throw new TerraPatchGiSpatialFilterError('radiance must be a Float32 RGB triple for each patch');
  }
  if (validityInput !== undefined &&
      (!(validityInput instanceof Uint8Array) || validityInput.length !== checked.patches.length)) {
    throw new TerraPatchGiSpatialFilterError('validity must be a Uint8Array with one entry per patch');
  }
  const requestedRadius = options?.radius;
  if (!Number.isFinite(requestedRadius) || requestedRadius <= 0 || requestedRadius > 1e4) {
    throw new TerraPatchGiSpatialFilterError('radius must be finite and in (0, 10000]');
  }
  const radius = Math.fround(requestedRadius);
  if (!Number.isFinite(radius) || radius <= 0) {
    throw new TerraPatchGiSpatialFilterError('radius must remain finite and positive after Float32 rounding');
  }
  const requestedNormalDot = options.minNormalDot ?? 0.85;
  if (!Number.isFinite(requestedNormalDot) || requestedNormalDot < -1 || requestedNormalDot >= 1) {
    throw new TerraPatchGiSpatialFilterError('minNormalDot must be finite and in [-1, 1)');
  }
  const minNormalDot = Math.fround(requestedNormalDot);
  if (!Number.isFinite(minNormalDot) || minNormalDot < -1 || minNormalDot >= 1) {
    throw new TerraPatchGiSpatialFilterError('minNormalDot must remain in [-1, 1) after Float32 rounding');
  }
  for (let patchIndex = 0; patchIndex < checked.patches.length; patchIndex += 1) {
    const validity = validityInput?.[patchIndex] ?? 1;
    if (validity !== 0 && validity !== 1) {
      throw new TerraPatchGiSpatialFilterError('validity[' + patchIndex + '] must be 0 or 1');
    }
    if (validity === 0) continue;
    for (let channel = 0; channel < 3; channel += 1) {
      const value = radianceInput[patchIndex * 3 + channel]!;
      if (!Number.isFinite(value) || value < 0 || value > TERRA_PATCH_GI_SPATIAL_MAX_RADIANCE) {
        throw new TerraPatchGiSpatialFilterError(
          'valid radiance entries must be finite and in [0, ' + TERRA_PATCH_GI_SPATIAL_MAX_RADIANCE + ']',
        );
      }
    }
  }
  if (checked.patches.length * checked.patches.length * Math.max(1, checked.triangles.length) >
      TERRA_PATCH_GI_SPATIAL_MAX_PAIR_TESTS) {
    throw new TerraPatchGiSpatialFilterError('spatial filter work exceeds its fixed pair-test budget');
  }
  return {
    patches: checked.patches,
    triangles: checked.triangles,
    radiance: radianceInput,
    validity: validityInput,
    radius,
    minNormalDot,
  };
}

/**
 * Bounded spatial smoothing for sampled patch radiance. Invalid/missing patches
 * remain zero and are excluded as donors. A channel that is exactly zero at a
 * valid receiver stays zero; positive values are averaged only from positive
 * neighbors inside the Float32-quantized world-space radius, normal threshold and
 * visible blocker segment. Distinct patch centers at or below 1e-6 world units
 * are not mixed because their segment direction is numerically unreliable;
 * blocker endpoint offsets are min(1e-4, 1% of center distance). This avoids
 * filling sampled zero regions, but it can bias positive estimates and does
 * not conserve total radiance. At most 128 patches and 256 blocker triangles
 * are accepted.
 */
export function filterTerraPatchGiSpatialCpu(
  patchesInput: readonly TerraDiffusePatch[],
  radianceInput: Float32Array,
  options: TerraPatchGiSpatialFilterOptions,
  trianglesInput: readonly TerraGiTriangle[] = [],
  validityInput?: Uint8Array,
): Float32Array {
  const checked = validateInputs(patchesInput, radianceInput, options, trianglesInput, validityInput);
  const output = new Float32Array(checked.radiance.length);
  const radiusSquared = checked.radius * checked.radius;
  for (let receiverIndex = 0; receiverIndex < checked.patches.length; receiverIndex += 1) {
    if (checked.validity?.[receiverIndex] === 0) continue;
    const receiver = checked.patches[receiverIndex]!;
    for (let channel = 0; channel < 3; channel += 1) {
      const target = checked.radiance[receiverIndex * 3 + channel]!;
      if (target === 0) continue;
      let weighted = 0;
      let weightSum = 0;
      for (let sourceIndex = 0; sourceIndex < checked.patches.length; sourceIndex += 1) {
        if (checked.validity?.[sourceIndex] === 0) continue;
        const sourceValue = checked.radiance[sourceIndex * 3 + channel]!;
        if (sourceValue <= 0) continue;
        const weight = pairWeight(
          receiver,
          checked.patches[sourceIndex]!,
          radiusSquared,
          checked.minNormalDot,
          checked.triangles,
          sourceIndex === receiverIndex,
        );
        if (weight <= 0) continue;
        weighted += sourceValue * weight;
        weightSum += weight;
      }
      output[receiverIndex * 3 + channel] = weightSum > 0 ? Math.fround(weighted / weightSum) : target;
    }
  }
  return output;
}
