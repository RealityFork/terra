import { GltfSkinError, computeSkinJointMatrices, type GltfSkin } from '../../gltf/animation/gltf-skinning.ts';
import { Node } from '../../scene/scene-graph.ts';

const DEFAULT_MAX_JOINT_COUNT = 1024;
const MATRIX_BYTES = 16 * Float32Array.BYTES_PER_ELEMENT;

export interface ViewerSkinPoseSource {
  readonly skin: GltfSkin;
  readonly meshNode: Node;
}

const poseSources = new WeakMap<object, ViewerSkinPoseSource>();

/** Returns construction identity for poses made by createViewerSkinPose(). */
export function getViewerSkinPoseSource(pose: ViewerSkinPose): ViewerSkinPoseSource | undefined {
  return pose !== null && typeof pose === 'object' ? poseSources.get(pose as object) : undefined;
}

export class ViewerSkinPoseError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerSkinPoseError';
  }
}

export interface ViewerSkinPoseOptions {
  /** Maximum number of matrices in this viewer pose. Defaults to 1024. */
  readonly maxJointCount?: number;
  /**
   * Maximum bytes for each packed Float32 palette buffer. Defaults to 64 KiB.
   * The helper retains a second same-sized CPU staging palette for atomic updates.
   */
  readonly maxMatrixBytes?: number;
}

export interface ViewerSkinPose {
  readonly skinIndex: number;
  readonly jointCount: number;
  /** Bytes in the public GPU-ready palette buffer. */
  readonly byteLength: number;
  /**
   * Persistent CPU bytes in the committed and staging Float32 palettes combined.
   * Excludes transient per-update matrix arithmetic allocations.
   */
  readonly persistentCpuBytes: number;
  /**
   * Reusable packed column-major mesh-local skin matrices.
   * Treat as borrowed output and do not mutate it; update() overwrites it.
   */
  readonly matrices: Float32Array;
  /** Refresh from the current Node world transforms and return the same array. */
  update(): Float32Array;
}

function validateLimit(value: number | undefined, fallback: number, label: string): number {
  const limit = value ?? fallback;
  if (!Number.isSafeInteger(limit) || limit <= 0) {
    throw new ViewerSkinPoseError(`${label} must be a positive safe integer`);
  }
  return limit;
}

/**
 * Create a bounded, reusable viewer pose for one skinned mesh instance.
 * The scene hierarchy must already reflect the desired animation pose before
 * update() is called. Matrices are mesh-local:
 * inverse(meshWorld) * jointWorld * inverseBindMatrix.
 *
 * This prepares only the joint palette. It does not deform vertices, allocate
 * GPU resources, or make a GPU buffer/storage-limit decision; callers should
 * pass the device-specific maxStorageBufferBindingSize as maxMatrixBytes.
 */
export function createViewerSkinPose(
  skin: GltfSkin,
  meshNode: Node,
  options: ViewerSkinPoseOptions = {},
): ViewerSkinPose {
  if (!(meshNode instanceof Node)) throw new ViewerSkinPoseError('meshNode must be a Terra Node');
  if (skin === null || typeof skin !== 'object') throw new ViewerSkinPoseError('skin must be an object');
  if (!Number.isSafeInteger(skin.skinIndex) || skin.skinIndex < 0) {
    throw new ViewerSkinPoseError('skin.skinIndex must be a non-negative safe integer');
  }
  if (!Array.isArray(skin.joints) || skin.joints.length === 0) {
    throw new ViewerSkinPoseError('skin.joints must contain at least one Node');
  }
  const jointCount = skin.joints.length;
  const byteLength = jointCount * MATRIX_BYTES;
  const maxJointCount = validateLimit(options.maxJointCount, DEFAULT_MAX_JOINT_COUNT, 'maxJointCount');
  const maxMatrixBytes = validateLimit(options.maxMatrixBytes, 64 * 1024, 'maxMatrixBytes');
  if (jointCount > maxJointCount) {
    throw new ViewerSkinPoseError(`skin joint count ${jointCount} exceeds viewer limit ${maxJointCount}`);
  }
  if (!Number.isSafeInteger(byteLength) || byteLength > maxMatrixBytes) {
    throw new ViewerSkinPoseError(`skin matrix palette ${byteLength} bytes exceeds viewer limit ${maxMatrixBytes}`);
  }
  const persistentCpuBytes = byteLength * 2;
  if (!Number.isSafeInteger(persistentCpuBytes)) {
    throw new ViewerSkinPoseError('persistent CPU palette byte count exceeds safe integer range');
  }
  if (!Array.isArray(skin.jointNodeIndices) || skin.jointNodeIndices.length !== jointCount) {
    throw new ViewerSkinPoseError('skin.jointNodeIndices must match skin.joints');
  }
  const uniqueNodeIndices = new Set<number>();
  const uniqueJointNodes = new Set<Node>();
  for (let index = 0; index < jointCount; index += 1) {
    const nodeIndex = skin.jointNodeIndices[index];
    if (!Number.isSafeInteger(nodeIndex) || nodeIndex! < 0 || uniqueNodeIndices.has(nodeIndex!)) {
      throw new ViewerSkinPoseError(`skin.jointNodeIndices[${index}] must be a unique non-negative safe integer`);
    }
    uniqueNodeIndices.add(nodeIndex!);
    const joint = skin.joints[index];
    if (!(joint instanceof Node) || uniqueJointNodes.has(joint)) {
      throw new ViewerSkinPoseError(`skin.joints[${index}] must be a unique Terra Node`);
    }
    uniqueJointNodes.add(joint);
  }
  if (!Array.isArray(skin.inverseBindMatrices) || skin.inverseBindMatrices.length !== jointCount) {
    throw new ViewerSkinPoseError('skin must provide exactly one inverse bind matrix per joint');
  }
  for (let index = 0; index < jointCount; index += 1) {
    if (!(skin.joints[index] instanceof Node)) {
      throw new ViewerSkinPoseError(`skin.joints[${index}] must be a Terra Node`);
    }
    const matrix = skin.inverseBindMatrices[index];
    if (matrix === undefined || matrix.length !== 16) {
      throw new ViewerSkinPoseError(`skin.inverseBindMatrices[${index}] must contain 16 values`);
    }
    for (let component = 0; component < 16; component += 1) {
      const value = matrix[component];
      if (value === undefined || !Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
        throw new ViewerSkinPoseError(`skin.inverseBindMatrices[${index}] must contain finite Float32 values`);
      }
    }
    if (matrix[3] !== 0 || matrix[7] !== 0 || matrix[11] !== 0 || matrix[15] !== 1) {
      throw new ViewerSkinPoseError(`skin.inverseBindMatrices[${index}] must be affine`);
    }
  }

  // Inverse binds and palette order are static glTF skin data. Snapshot them so
  // callers cannot silently alter a live pose through mutable typed arrays.
  const poseSkin: GltfSkin = Object.freeze({
    ...skin,
    jointNodeIndices: Object.freeze(skin.jointNodeIndices.slice()),
    joints: Object.freeze(skin.joints.slice()),
    inverseBindMatrices: Object.freeze(skin.inverseBindMatrices.map((matrix) => matrix.slice())),
  });
  const skinIndex = skin.skinIndex;
  const matrices = new Float32Array(jointCount * 16);
  // Stage updates separately so a bad later joint cannot expose a mixed pose.
  const workingMatrices = new Float32Array(jointCount * 16);
  const update = (): Float32Array => {
    try {
      computeSkinJointMatrices(poseSkin, meshNode, workingMatrices);
      matrices.set(workingMatrices);
      return matrices;
    } catch (error) {
      if (error instanceof GltfSkinError) {
        throw new ViewerSkinPoseError(error.message);
      }
      throw error;
    }
  };
  update();

  const pose: ViewerSkinPose = Object.freeze({
    skinIndex,
    jointCount,
    byteLength,
    persistentCpuBytes,
    matrices,
    update,
  });
  poseSources.set(pose as object, Object.freeze({ skin, meshNode }));
  return pose;
}
