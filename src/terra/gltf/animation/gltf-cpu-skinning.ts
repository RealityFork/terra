import { AccessorError, readAccessor, type AccessorData } from '../gltf-accessor.ts';

export class GltfCpuSkinningError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfCpuSkinningError';
  }
}

export interface GltfSkinAttributeAccessors {
  readonly position: number;
  readonly normal?: number;
  readonly joints0: number;
  readonly weights0: number;
  readonly color0?: number;
  readonly tangent?: number;
}

export interface CpuSkinnedVertexData {
  readonly positions: Float32Array;
  readonly normals: Float32Array | undefined;
}

function read(document: unknown, buffers: readonly Uint8Array[], accessorIndex: number, label: string): AccessorData {
  if (!Number.isSafeInteger(accessorIndex) || accessorIndex < 0) {
    throw new GltfCpuSkinningError(`${label} accessor index must be a non-negative safe integer`);
  }
  try {
    return readAccessor(document, buffers, accessorIndex);
  } catch (error) {
    if (error instanceof GltfCpuSkinningError) throw error;
    if (error instanceof AccessorError) throw new GltfCpuSkinningError(`${label}: ${error.message}`);
    throw error;
  }
}

function validateFloatVEC3(data: AccessorData, label: string): void {
  if (data.type !== 'VEC3' || data.componentType !== 5126 || data.normalized) {
    throw new GltfCpuSkinningError(`${label} must be an unnormalized FLOAT VEC3 accessor`);
  }
  for (let i = 0; i < data.values.length; i += 1) {
    const value = data.values[i]!;
    if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
      throw new GltfCpuSkinningError(`${label} contains a non-finite float value`);
    }
  }
}

function validateJointMatrices(matrices: ArrayLike<number>): number {
  if (matrices.length === 0 || matrices.length % 16 !== 0) {
    throw new GltfCpuSkinningError('jointMatrices must contain one or more packed 4x4 matrices');
  }
  const jointCount = matrices.length / 16;
  for (let joint = 0; joint < jointCount; joint += 1) {
    const offset = joint * 16;
    for (let component = 0; component < 16; component += 1) {
      if (!Number.isFinite(matrices[offset + component]) || !Number.isFinite(Math.fround(matrices[offset + component]!))) {
        throw new GltfCpuSkinningError(`joint matrix ${joint} contains a non-finite float value`);
      }
    }
    if (matrices[offset + 3] !== 0 || matrices[offset + 7] !== 0 || matrices[offset + 11] !== 0 || matrices[offset + 15] !== 1) {
      throw new GltfCpuSkinningError(`joint matrix ${joint} must be affine`);
    }
  }
  return jointCount;
}

function validateAttributes(
  position: AccessorData,
  normal: AccessorData | undefined,
  joints: AccessorData,
  weights: AccessorData,
): void {
  validateFloatVEC3(position, 'POSITION');
  if (normal !== undefined) validateFloatVEC3(normal, 'NORMAL');
  if (joints.type !== 'VEC4' || (joints.componentType !== 5121 && joints.componentType !== 5123) || joints.normalized) {
    throw new GltfCpuSkinningError('JOINTS_0 must be an unnormalized UNSIGNED_BYTE or UNSIGNED_SHORT VEC4 accessor');
  }
  const floatWeights = weights.componentType === 5126 && !weights.normalized;
  const normalizedBytes = (weights.componentType === 5121 || weights.componentType === 5123) && weights.normalized;
  if (weights.type !== 'VEC4' || (!floatWeights && !normalizedBytes)) {
    throw new GltfCpuSkinningError('WEIGHTS_0 must be FLOAT VEC4 or normalized UNSIGNED_BYTE/UNSIGNED_SHORT VEC4');
  }
  if (position.count !== joints.count || position.count !== weights.count || (normal !== undefined && position.count !== normal.count)) {
    throw new GltfCpuSkinningError('POSITION, NORMAL, JOINTS_0, and WEIGHTS_0 accessor counts must match');
  }
  for (let i = 0; i < weights.values.length; i += 1) {
    const value = weights.values[i]!;
    if (!Number.isFinite(value) || value < 0 || !Number.isFinite(Math.fround(value))) {
      throw new GltfCpuSkinningError(`WEIGHTS_0 component ${i} must be a finite non-negative Float32 value`);
    }
  }
}

/**
 * CPU linear-blend skinning reference for one set of attributes.
 *
 * The weighted sum of column-major joint matrices transforms positions. For
 * normals, this implementation applies the inverse-transpose of that same
 * per-vertex blended 3x3 linear transform and normalizes the result. This
 * preserves orthogonality under the effective affine transform, including
 * nonuniform scales. It is a local approximation for spatially varying skin
 * weights; it does not include derivatives of the weight field.
 *
 * Attribute constraints follow glTF 2.0 for POSITION/NORMAL FLOAT VEC3,
 * JOINTS_0 unnormalized UBYTE/USHORT VEC4, and WEIGHTS_0 FLOAT or normalized
 * UBYTE/USHORT VEC4. Only set 0 is handled. The caller supplies the packed
 * mesh-local joint matrices, for example from computeSkinJointMatrices().
 */
export function skinVertexAttributesCpu(
  document: unknown,
  buffers: readonly Uint8Array[],
  accessors: GltfSkinAttributeAccessors,
  jointMatrices: ArrayLike<number>,
): CpuSkinnedVertexData {
  const position = read(document, buffers, accessors.position, 'POSITION');
  const normal = accessors.normal === undefined ? undefined : read(document, buffers, accessors.normal, 'NORMAL');
  const joints = read(document, buffers, accessors.joints0, 'JOINTS_0');
  const weights = read(document, buffers, accessors.weights0, 'WEIGHTS_0');
  validateAttributes(position, normal, joints, weights);
  const jointCount = validateJointMatrices(jointMatrices);

  const positions = new Float32Array(position.values.length);
  const normals = normal === undefined ? undefined : new Float32Array(normal.values.length);
  const weightsAreFloat = weights.componentType === 5126;
  const weightSumTolerance = 2e-7;

  for (let vertex = 0; vertex < position.count; vertex += 1) {
    const attributeOffset = vertex * 4;
    const positionOffset = vertex * 3;
    const blend = new Float64Array(16);
    let sum = 0;
    let nonZeroWeights = 0;
    const nonZeroJointIndices = new Set<number>();

    for (let influence = 0; influence < 4; influence += 1) {
      const jointValue = joints.values[attributeOffset + influence]!;
      if (!Number.isInteger(jointValue) || jointValue < 0 || jointValue >= jointCount) {
        throw new GltfCpuSkinningError(`JOINTS_0 vertex ${vertex} references joint ${jointValue} outside [0, ${jointCount})`);
      }
      const weight = weights.values[attributeOffset + influence]!;
      if (weight === 0) continue;
      if (nonZeroJointIndices.has(jointValue)) {
        throw new GltfCpuSkinningError(`JOINTS_0 vertex ${vertex} repeats joint ${jointValue} with non-zero weights`);
      }
      nonZeroJointIndices.add(jointValue);
      sum += weight;
      nonZeroWeights += 1;
      const matrixOffset = jointValue * 16;
      for (let component = 0; component < 16; component += 1) {
        blend[component] += weight * jointMatrices[matrixOffset + component]!;
      }
    }

    if (!(sum > 0) || !Number.isFinite(sum)) {
      throw new GltfCpuSkinningError(`WEIGHTS_0 vertex ${vertex} has zero or invalid total weight`);
    }
    const tolerance = weightsAreFloat ? weightSumTolerance * nonZeroWeights : weightSumTolerance;
    if (Math.abs(sum - 1) > tolerance) {
      throw new GltfCpuSkinningError(`WEIGHTS_0 vertex ${vertex} weights must sum to 1 (got ${sum})`);
    }
    // Correct only sub-tolerance accumulation drift and avoid propagating it.
    for (let component = 0; component < 16; component += 1) blend[component] /= sum;

    const x = position.values[positionOffset]!;
    const y = position.values[positionOffset + 1]!;
    const z = position.values[positionOffset + 2]!;
    const px = blend[0]! * x + blend[4]! * y + blend[8]! * z + blend[12]!;
    const py = blend[1]! * x + blend[5]! * y + blend[9]! * z + blend[13]!;
    const pz = blend[2]! * x + blend[6]! * y + blend[10]! * z + blend[14]!;
    const positionResult = [px, py, pz];
    for (let component = 0; component < 3; component += 1) {
      const value = positionResult[component]!;
      if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
        throw new GltfCpuSkinningError(`skinned POSITION vertex ${vertex} exceeds finite Float32 range`);
      }
      positions[positionOffset + component] = value;
    }

    if (normals !== undefined && normal !== undefined) {
      const nx = normal.values[positionOffset]!;
      const ny = normal.values[positionOffset + 1]!;
      const nz = normal.values[positionOffset + 2]!;
      const transformed = transformNormalInverseTranspose(blend, nx, ny, nz, vertex);
      normals[positionOffset] = transformed[0];
      normals[positionOffset + 1] = transformed[1];
      normals[positionOffset + 2] = transformed[2];
    }
  }

  return { positions, normals };
}

function transformNormalInverseTranspose(
  matrix: ArrayLike<number>,
  nx: number,
  ny: number,
  nz: number,
  vertex: number,
): [number, number, number] {
  const a00 = matrix[0]!, a01 = matrix[4]!, a02 = matrix[8]!;
  const a10 = matrix[1]!, a11 = matrix[5]!, a12 = matrix[9]!;
  const a20 = matrix[2]!, a21 = matrix[6]!, a22 = matrix[10]!;
  const c00 = a11 * a22 - a12 * a21;
  const c01 = a12 * a20 - a10 * a22;
  const c02 = a10 * a21 - a11 * a20;
  const c10 = a02 * a21 - a01 * a22;
  const c11 = a00 * a22 - a02 * a20;
  const c12 = a01 * a20 - a00 * a21;
  const c20 = a01 * a12 - a02 * a11;
  const c21 = a02 * a10 - a00 * a12;
  const c22 = a00 * a11 - a01 * a10;
  const determinant = a00 * c00 + a01 * c01 + a02 * c02;
  const scale = Math.max(Math.abs(a00), Math.abs(a01), Math.abs(a02), Math.abs(a10), Math.abs(a11), Math.abs(a12), Math.abs(a20), Math.abs(a21), Math.abs(a22));
  if (scale === 0 || !Number.isFinite(determinant) || Math.abs(determinant) <= 1e-12 * scale * scale * scale) {
    throw new GltfCpuSkinningError(`blended transform for vertex ${vertex} is singular; its normal cannot be transformed`);
  }
  const inverseDeterminant = 1 / determinant;
  const x = (c00 * nx + c01 * ny + c02 * nz) * inverseDeterminant;
  const y = (c10 * nx + c11 * ny + c12 * nz) * inverseDeterminant;
  const z = (c20 * nx + c21 * ny + c22 * nz) * inverseDeterminant;
  const length = Math.hypot(x, y, z);
  if (!(length > 0) || !Number.isFinite(length)) {
    throw new GltfCpuSkinningError(`transformed NORMAL vertex ${vertex} is zero or non-finite`);
  }
  const result: [number, number, number] = [x / length, y / length, z / length];
  if (result.some((value) => !Number.isFinite(value) || !Number.isFinite(Math.fround(value)))) {
    throw new GltfCpuSkinningError(`transformed NORMAL vertex ${vertex} exceeds finite Float32 range`);
  }
  return result;
}
