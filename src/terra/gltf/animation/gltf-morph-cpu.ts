import { AccessorError, readAccessor, type AccessorData } from '../gltf-accessor.ts';

export class GltfMorphCpuError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfMorphCpuError';
  }
}

export interface GltfMorphTargetAccessors {
  /** Optional FLOAT VEC3 accessor containing per-vertex POSITION deltas. */
  readonly position?: number;
  /** Optional FLOAT VEC3 accessor containing per-vertex NORMAL deltas. */
  readonly normal?: number;
}

export interface GltfMorphAttributeAccessors {
  /** Base mesh POSITION accessor. */
  readonly position: number;
  /** Optional base mesh NORMAL accessor. */
  readonly normal?: number;
  /** Morph targets in the same order as the supplied weights. */
  readonly targets: readonly GltfMorphTargetAccessors[];
}

export interface CpuMorphedVertexData {
  /** Fresh positions after adding each target delta multiplied by its weight. */
  readonly positions: Float32Array;
  /** Fresh normalized normals, or undefined when the base mesh has no NORMAL. */
  readonly normals: Float32Array | undefined;
}

/**
 * Apply glTF-style POSITION and optional NORMAL morph deltas on the CPU.
 *
 * Present accessors must be unnormalized FLOAT VEC3 with the same vertex
 * count as the base POSITION. POSITION and NORMAL are independently optional
 * per target; an empty target contributes nothing (for example, a TANGENT-only
 * glTF target, whose TANGENT data is outside this prototype). Each target
 * contributes delta * weight; finite negative and
 * zero weights are allowed. The input buffers and accessors are never mutated.
 * Result normals are normalized after summing the base normal and weighted
 * normal deltas. A zero/non-finite resulting normal is rejected.
 *
 * This is a small CPU data prototype. It does not parse primitive target
 * declarations or node weights, import target TANGENT deltas, update a scene,
 * upload GPU buffers, or integrate with the viewer/renderer. Callers must pass
 * target accessors and weights in matching glTF target order.
 */
export function morphVertexAttributesCpu(
  document: unknown,
  buffers: readonly Uint8Array[],
  accessors: GltfMorphAttributeAccessors,
  weights: ArrayLike<number>,
): CpuMorphedVertexData {
  if (accessors === null || typeof accessors !== 'object' || !Array.isArray(accessors.targets)) {
    throw new GltfMorphCpuError('accessors.targets must be an array');
  }
  if (weights === null || typeof weights !== 'object' || !Number.isSafeInteger(weights.length)) {
    throw new GltfMorphCpuError('weights must be an array-like value with an integer length');
  }
  if (weights.length !== accessors.targets.length) {
    throw new GltfMorphCpuError('weights length must match the morph target count');
  }
  for (let i = 0; i < weights.length; i += 1) {
    const weight = weights[i];
    if (!Number.isFinite(weight) || !Number.isFinite(Math.fround(weight!))) {
      throw new GltfMorphCpuError(`weight ${i} must be a finite Float32 value`);
    }
  }

  const basePosition = read(document, buffers, accessors.position, 'base POSITION');
  validateFloatVec3(basePosition, 'base POSITION');
  const baseNormal = accessors.normal === undefined
    ? undefined
    : read(document, buffers, accessors.normal, 'base NORMAL');
  if (baseNormal !== undefined) {
    validateFloatVec3(baseNormal, 'base NORMAL');
    if (baseNormal.count !== basePosition.count) {
      throw new GltfMorphCpuError('base NORMAL count must match base POSITION count');
    }
  }

  const targets = accessors.targets.map((target, index) => {
    if (target === null || typeof target !== 'object') {
      throw new GltfMorphCpuError(`target ${index} must be an object`);
    }
    const position = target.position === undefined
      ? undefined
      : read(document, buffers, target.position, `target ${index} POSITION`);
    if (position !== undefined) {
      validateFloatVec3(position, `target ${index} POSITION delta`);
      if (position.count !== basePosition.count) {
        throw new GltfMorphCpuError(`target ${index} POSITION count must match base POSITION count`);
      }
    }

    const normal = target.normal === undefined
      ? undefined
      : read(document, buffers, target.normal, `target ${index} NORMAL`);
    if (normal !== undefined) {
      if (baseNormal === undefined) {
        throw new GltfMorphCpuError(`target ${index} has NORMAL deltas but base NORMAL is absent`);
      }
      validateFloatVec3(normal, `target ${index} NORMAL delta`);
      if (normal.count !== basePosition.count) {
        throw new GltfMorphCpuError(`target ${index} NORMAL count must match base POSITION count`);
      }
    }
    return { position, normal };
  });

  const positions = new Float32Array(basePosition.values.length);
  const normals = baseNormal === undefined ? undefined : new Float32Array(baseNormal.values.length);
  for (let component = 0; component < basePosition.values.length; component += 1) {
    let value = basePosition.values[component]!;
    for (let targetIndex = 0; targetIndex < targets.length; targetIndex += 1) {
      const delta = targets[targetIndex]!.position;
      if (delta !== undefined) value += delta.values[component]! * weights[targetIndex]!;
    }
    positions[component] = finiteFloat32(value, `morphed POSITION component ${component}`);
  }

  if (normals !== undefined && baseNormal !== undefined) {
    for (let vertex = 0; vertex < basePosition.count; vertex += 1) {
      const offset = vertex * 3;
      let x = baseNormal.values[offset]!;
      let y = baseNormal.values[offset + 1]!;
      let z = baseNormal.values[offset + 2]!;
      for (let targetIndex = 0; targetIndex < targets.length; targetIndex += 1) {
        const delta = targets[targetIndex]!.normal;
        if (delta === undefined) continue;
        const weight = weights[targetIndex]!;
        x += delta.values[offset]! * weight;
        y += delta.values[offset + 1]! * weight;
        z += delta.values[offset + 2]! * weight;
      }
      const length = Math.hypot(x, y, z);
      if (!(length > 0) || !Number.isFinite(length)) {
        throw new GltfMorphCpuError(`morphed NORMAL vertex ${vertex} is zero or non-finite`);
      }
      normals[offset] = finiteFloat32(x / length, `morphed NORMAL vertex ${vertex}`);
      normals[offset + 1] = finiteFloat32(y / length, `morphed NORMAL vertex ${vertex}`);
      normals[offset + 2] = finiteFloat32(z / length, `morphed NORMAL vertex ${vertex}`);
    }
  }

  return { positions, normals };
}

function read(
  document: unknown,
  buffers: readonly Uint8Array[],
  accessorIndex: number,
  label: string,
): AccessorData {
  if (!Number.isSafeInteger(accessorIndex) || accessorIndex < 0) {
    throw new GltfMorphCpuError(`${label} accessor index must be a non-negative safe integer`);
  }
  try {
    return readAccessor(document, buffers, accessorIndex);
  } catch (error) {
    if (error instanceof GltfMorphCpuError) throw error;
    if (error instanceof AccessorError) throw new GltfMorphCpuError(`${label}: ${error.message}`);
    throw error;
  }
}

function validateFloatVec3(data: AccessorData, label: string): void {
  if (data.type !== 'VEC3' || data.componentType !== 5126 || data.normalized) {
    throw new GltfMorphCpuError(`${label} must be an unnormalized FLOAT VEC3 accessor`);
  }
  for (let i = 0; i < data.values.length; i += 1) {
    if (!Number.isFinite(data.values[i]) || !Number.isFinite(Math.fround(data.values[i]!))) {
      throw new GltfMorphCpuError(`${label} component ${i} is not a finite Float32 value`);
    }
  }
}

function finiteFloat32(value: number, label: string): number {
  const result = Math.fround(value);
  if (!Number.isFinite(value) || !Number.isFinite(result)) {
    throw new GltfMorphCpuError(`${label} exceeds finite Float32 range`);
  }
  return result;
}
