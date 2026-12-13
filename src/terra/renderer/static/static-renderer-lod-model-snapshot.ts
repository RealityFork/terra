import type { TerraStaticGpuLodSourceDraw } from './static-renderer-gpu-lod-scene.ts';

/**
 * Narrow format admission for a future selected-depth color pipeline. Matching
 * formats are necessary but do not establish vertex/raster parity or conservative culling.
 */
export function assertTerraLodSelectedDepthFormat(prepass: GPUTextureFormat, colorDepth: GPUTextureFormat): void {
  if (prepass !== 'depth32float' || colorDepth !== 'depth32float') {
    throw new Error('selected-depth compact color and prepass require depth32float');
  }
}

/** Immutable CPU source for compact model storage and its selected-depth certificate. */
export interface TerraLodModelSnapshot {
  readonly byteLength: number;
  /** Reserved logical typed-array workspace, excluding caller callback allocations. */
  readonly workspaceBytes: number;
  readonly groupCount: number;
  /** Copies the exact bytes for one group's 144-byte model records. */
  copyGroupBytes(groupIndex: number): ArrayBuffer;
  /** Copies model matrices in group/instance order from those same records. */
  copyWorldMatrices(): readonly Float32Array[];
}

/** Logical typed-array peak for preparation plus one group upload copy. */
export function terraLodModelSnapshotWorkspaceBytes(instanceCount: number): number {
  if (!Number.isSafeInteger(instanceCount) || instanceCount < 1 || instanceCount > 4096) {
    throw new Error('invalid LOD model snapshot instance count');
  }
  return instanceCount * 416 + 144;
}

/**
 * The callback is renderer-owned and packs the full model/normal/orientation ABI.
 * All draw transforms are snapshotted before callbacks run; returned copies cannot
 * mutate the retained snapshot. This is CPU preparation and does not claim raster parity.
 */
export function createTerraLodModelSnapshot(
  groups: readonly (readonly TerraStaticGpuLodSourceDraw[])[],
  pack: (draw: TerraStaticGpuLodSourceDraw) => Float32Array,
  maxBytes: number,
): TerraLodModelSnapshot {
  if (!Array.isArray(groups) || !groups.length || typeof pack !== 'function' ||
      !Number.isSafeInteger(maxBytes) || maxBytes <= 0) throw new Error('invalid LOD model snapshot input');
  let count = 0;
  for (const group of groups) {
    if (!Array.isArray(group) || group.length === 0) throw new Error('LOD model group must be nonempty');
    count += group.length;
  }
  const byteLength = count * 144;
  const workspaceBytes = terraLodModelSnapshotWorkspaceBytes(count);
  if (workspaceBytes > maxBytes) throw new Error('LOD model snapshot exceeds budget');
  const matrices = groups.map((group: readonly TerraStaticGpuLodSourceDraw[]) => group.map((draw: TerraStaticGpuLodSourceDraw) => {
    const source = draw?.effectiveWorldMatrix ?? draw?.node?.worldMatrix;
    if (!source || source.length !== 16) throw new Error('LOD model matrix must have 16 components');
    const matrix = new Float32Array(16);
    for (let i = 0; i < 16; i++) {
      matrix[i] = Number(source[i]);
      if (!Number.isFinite(matrix[i])) throw new Error('LOD model matrix must be finite Float32');
    }
    if (matrix[3] !== 0 || matrix[7] !== 0 || matrix[11] !== 0 || matrix[15] !== 1) {
      throw new Error('LOD model matrix must be affine');
    }
    const d = matrix[0]! * (matrix[5]! * matrix[10]! - matrix[9]! * matrix[6]!) -
      matrix[4]! * (matrix[1]! * matrix[10]! - matrix[9]! * matrix[2]!) +
      matrix[8]! * (matrix[1]! * matrix[6]! - matrix[5]! * matrix[2]!);
    if (!Number.isFinite(d) || d === 0) throw new Error('LOD model matrix must be invertible');
    return { matrix, orientation: d < 0 ? -1 : 1 };
  }));
  const records = groups.map((group: readonly TerraStaticGpuLodSourceDraw[], groupIndex: number) => {
    const packed = new Float32Array(group.length * 36);
    group.forEach((draw, index) => {
      const value = pack(draw), expected = matrices[groupIndex]![index]!;
      if (!(value instanceof Float32Array) || value.length !== 36 || value.some(component => !Number.isFinite(component))) {
        throw new Error('LOD model record must contain 36 finite Float32 components');
      }
      for (let component = 0; component < 16; component++) {
        if (!Object.is(value[component], expected.matrix[component])) throw new Error('LOD model record matrix differs from snapshot');
      }
      if (value[32] !== expected.orientation) throw new Error('LOD model record winding differs from snapshot');
      packed.set(value, index * 36);
    });
    return packed;
  });
  return Object.freeze({
    byteLength, workspaceBytes, groupCount: records.length,
    copyGroupBytes(groupIndex: number): ArrayBuffer {
      if (!Number.isSafeInteger(groupIndex) || groupIndex < 0 || groupIndex >= records.length) throw new RangeError('invalid LOD model group index');
      return records[groupIndex]!.slice().buffer;
    },
    copyWorldMatrices(): readonly Float32Array[] {
      return Object.freeze(records.flatMap(record => Array.from({ length: record.length / 36 },
        (_, index) => record.slice(index * 36, index * 36 + 16))));
    },
  });
}
