import {
  TERRA_PATCH_GI_MAX_PATCHES,
  TERRA_PATCH_GI_MAX_RADIANCE,
  TERRA_PATCH_GI_MAX_TRIANGLES,
  type TerraDiffusePatch,
  type TerraGiTriangle,
} from './patch-diffuse-gi.ts';

export const TERRA_PATCH_GI_TEMPORAL_MAX_PATCHES = TERRA_PATCH_GI_MAX_PATCHES;
export const TERRA_PATCH_GI_TEMPORAL_MAX_BLOCKERS = TERRA_PATCH_GI_MAX_TRIANGLES;
/** Enough Float32 scalars for eight tagged point/directional source records. */
export const TERRA_PATCH_GI_TEMPORAL_MAX_SOURCE_VALUES = 64;
export const TERRA_PATCH_GI_TEMPORAL_MAX_RADIANCE = TERRA_PATCH_GI_MAX_RADIANCE * (TERRA_PATCH_GI_MAX_PATCHES - 1);

export interface TerraPatchGiTemporalSignatureInput {
  readonly patches: readonly TerraDiffusePatch[];
  readonly blockers: readonly TerraGiTriangle[];
  /** Explicit source controls (for example point-light position and intensity). */
  readonly sourceValues: readonly number[];
}

/**
 * Bounded, exact Float32 snapshot used to decide whether patch history is valid.
 * No hash collisions: scene/source/light changes are detected by exact snapshot
 * comparison after Float32 quantization. Max storage is under 20 KiB at hard caps.
 */
export function createTerraPatchGiTemporalSignature(
  input: TerraPatchGiTemporalSignatureInput,
): Float32Array {
  const { patches, blockers, sourceValues } = input;
  if (!Array.isArray(patches) || patches.length < 1 || patches.length > TERRA_PATCH_GI_TEMPORAL_MAX_PATCHES) {
    throw new Error('temporal patch count must be in [1, ' + TERRA_PATCH_GI_TEMPORAL_MAX_PATCHES + ']');
  }
  if (!Array.isArray(blockers) || blockers.length > TERRA_PATCH_GI_TEMPORAL_MAX_BLOCKERS) {
    throw new Error('temporal blocker count must be in [0, ' + TERRA_PATCH_GI_TEMPORAL_MAX_BLOCKERS + ']');
  }
  if (!Array.isArray(sourceValues) || sourceValues.length > TERRA_PATCH_GI_TEMPORAL_MAX_SOURCE_VALUES) {
    throw new Error('temporal source signature must contain at most ' + TERRA_PATCH_GI_TEMPORAL_MAX_SOURCE_VALUES + ' finite values');
  }
  const values: number[] = [patches.length, blockers.length, sourceValues.length];
  const append3 = (triple: readonly number[], label: string): void => {
    if (!Array.isArray(triple) || triple.length !== 3 || !triple.every(Number.isFinite)) {
      throw new Error(label + ' must be a finite vec3');
    }
    values.push(triple[0]!, triple[1]!, triple[2]!);
  };
  for (let index = 0; index < sourceValues.length; index += 1) {
    const value = sourceValues[index];
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      throw new Error('temporal source signature contains a non-finite value');
    }
    values.push(value);
  }
  for (let index = 0; index < patches.length; index += 1) {
    const patch = patches[index];
    if (!patch || !Number.isFinite(patch.area) || patch.area <= 0 || patch.area > 1e4) {
      throw new Error('temporal patch ' + index + ' has invalid area');
    }
    append3(patch.center, 'temporal patch center');
    values.push(patch.area);
    append3(patch.normal, 'temporal patch normal');
    append3(patch.albedo, 'temporal patch albedo');
    append3(patch.radiance, 'temporal patch radiance');
  }
  for (let index = 0; index < blockers.length; index += 1) {
    const triangle = blockers[index];
    if (!triangle) throw new Error('temporal blocker ' + index + ' is missing');
    append3(triangle.a, 'temporal blocker vertex');
    append3(triangle.b, 'temporal blocker vertex');
    append3(triangle.c, 'temporal blocker vertex');
  }
  if (values.length > 5000) throw new Error('temporal signature exceeds its fixed scalar budget');
  const snapshot = new Float32Array(values.length);
  for (let index = 0; index < values.length; index += 1) {
    const value = Math.fround(values[index]!);
    if (!Number.isFinite(value)) throw new Error('temporal signature is outside finite Float32 range');
    snapshot[index] = value;
  }
  return snapshot;
}

export function areTerraPatchGiTemporalSignaturesEqual(a: Float32Array | undefined, b: Float32Array): boolean {
  return a !== undefined && a.length === b.length && a.every((value, index) => value === b[index]);
}

export interface TerraPatchGiCpuTemporalResult {
  readonly radiance: Float32Array;
  readonly usedHistory: boolean;
}

/**
 * CPU reference for patch-wise temporal blending. A signature mismatch rejects
 * all old values for the frame, so moving a wall/light cannot leave a ghost.
 * This is a diagnostic oracle, not the demo's per-frame GPU implementation.
 */
export function createTerraPatchGiCpuTemporalAccumulator(options: {
  readonly historyWeight?: number;
  readonly maxPatches?: number;
} = {}): {
  accumulate(currentRadiance: Float32Array, signature: Float32Array): TerraPatchGiCpuTemporalResult;
  invalidate(): void;
} {
  const historyWeight = options.historyWeight ?? 0.6;
  const maxPatches = options.maxPatches ?? TERRA_PATCH_GI_TEMPORAL_MAX_PATCHES;
  if (!Number.isFinite(historyWeight) || historyWeight < 0 || historyWeight > 0.98) {
    throw new Error('historyWeight must be finite and in [0, 0.98]');
  }
  if (!Number.isSafeInteger(maxPatches) || maxPatches < 1 || maxPatches > TERRA_PATCH_GI_TEMPORAL_MAX_PATCHES) {
    throw new Error('maxPatches must be in [1, ' + TERRA_PATCH_GI_TEMPORAL_MAX_PATCHES + ']');
  }
  const maxRadiance = TERRA_PATCH_GI_MAX_RADIANCE * Math.max(0, maxPatches - 1);
  let previousRadiance: Float32Array | undefined;
  let previousSignature: Float32Array | undefined;
  const invalidate = (): void => {
    previousRadiance = undefined;
    previousSignature = undefined;
  };
  return {
    accumulate(currentRadiance, signature): TerraPatchGiCpuTemporalResult {
      if (!(currentRadiance instanceof Float32Array) || currentRadiance.length < 3 ||
          currentRadiance.length % 3 !== 0 || currentRadiance.length / 3 > maxPatches) {
        throw new Error('current radiance must contain 1..maxPatches RGB triples');
      }
      if (!(signature instanceof Float32Array) || signature.length < 3 || signature.length > 5000) {
        throw new Error('signature must be a bounded Float32 snapshot');
      }
      if (![...currentRadiance].every(value => Number.isFinite(value) && value >= 0 && value <= maxRadiance) ||
          ![...signature].every(Number.isFinite)) {
        throw new Error('radiance and signature values must be finite and within supported ranges');
      }
      const sameSignature = previousSignature !== undefined &&
        previousSignature.length === signature.length &&
        previousRadiance?.length === currentRadiance.length &&
        previousSignature.every((value, index) => value === signature[index]);
      const usedHistory = sameSignature && historyWeight > 0;
      const result = new Float32Array(currentRadiance.length);
      for (let index = 0; index < currentRadiance.length; index += 1) {
        const current = currentRadiance[index]!;
        const previous = previousRadiance?.[index] ?? current;
        result[index] = Math.fround(usedHistory
          ? current * (1 - historyWeight) + previous * historyWeight
          : current);
      }
      previousRadiance = result.slice();
      previousSignature = signature.slice();
      return { radiance: result, usedHistory };
    },
    invalidate,
  };
}
