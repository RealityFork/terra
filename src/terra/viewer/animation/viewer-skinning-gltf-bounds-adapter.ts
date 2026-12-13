import type { GltfSkinnedMeshInstance, GltfSkinnedPrimitive } from '../../gltf/animation/gltf-skinned-scene.ts';
import {
  createViewerSkinningBoundsUpdater,
  type ViewerSkinningBoundsOptions,
  type ViewerSkinningBoundsUpdater,
} from './viewer-skinning-bounds.ts';

export class ViewerSkinningGltfBoundsAdapterError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerSkinningGltfBoundsAdapterError';
  }
}

/**
 * Prepare bounded source joint boxes from one parsed skinned mesh instance and
 * one of its parsed shared primitives. No vertex, weight, or joint-index stream
 * is cloned: the bounds updater scans those arrays and retains only per-joint
 * extrema/workspace summaries. Keep the prepared POSITION/JOINTS_0/WEIGHTS_0
 * arrays unchanged for the updater's lifetime; recreate the updater after any
 * source mutation because its summaries intentionally do not track later edits.
 *
 * The resulting updater is geometry/joint-count specific but not tied to one
 * pose or world transform. It can be reused for additional instances sharing
 * this primitive when each update supplies palette matrices in that instance's
 * own skin-joint order. Each adapter call builds its own small summary storage.
 */
export function createViewerSkinningBoundsUpdaterFromGltfInstance(
  instance: GltfSkinnedMeshInstance,
  primitive: GltfSkinnedPrimitive,
  options: ViewerSkinningBoundsOptions = {},
): ViewerSkinningBoundsUpdater {
  if (instance === null || typeof instance !== 'object') {
    throw new ViewerSkinningGltfBoundsAdapterError('skinned mesh instance must be an object');
  }
  if (primitive === null || typeof primitive !== 'object') {
    throw new ViewerSkinningGltfBoundsAdapterError('skinned primitive must be an object');
  }
  if (options === null || typeof options !== 'object') {
    throw new ViewerSkinningGltfBoundsAdapterError('bounds options must be an object');
  }

  const skin = instance.skin;
  if (skin === null || typeof skin !== 'object' ||
      !Number.isSafeInteger(instance.skinIndex) || instance.skinIndex < 0 ||
      !Number.isSafeInteger(skin.skinIndex) || skin.skinIndex !== instance.skinIndex) {
    throw new ViewerSkinningGltfBoundsAdapterError('instance skin index does not match its skin definition');
  }
  if (!Array.isArray(instance.primitives) || !instance.primitives.includes(primitive) ||
      !Number.isSafeInteger(instance.meshIndex) || instance.meshIndex < 0 ||
      primitive.meshIndex !== instance.meshIndex ||
      !Number.isSafeInteger(primitive.primitiveIndex) || primitive.primitiveIndex < 0) {
    throw new ViewerSkinningGltfBoundsAdapterError('primitive is not owned by the selected mesh instance');
  }
  if (!Array.isArray(skin.joints) || skin.joints.length < 1 ||
      !Array.isArray(skin.jointNodeIndices) || skin.jointNodeIndices.length !== skin.joints.length) {
    throw new ViewerSkinningGltfBoundsAdapterError('skin joint arrays are missing or have mismatched counts');
  }
  const jointNodeIndices = new Set<number>();
  const jointNodes = new Set<object>();
  for (let index = 0; index < skin.joints.length; index += 1) {
    const nodeIndex = skin.jointNodeIndices[index];
    const joint = skin.joints[index];
    if (!Number.isSafeInteger(nodeIndex) || nodeIndex! < 0 || joint === null || typeof joint !== 'object' ||
        jointNodeIndices.has(nodeIndex!) || jointNodes.has(joint)) {
      throw new ViewerSkinningGltfBoundsAdapterError('skin joint ownership contains an invalid or duplicate joint');
    }
    jointNodeIndices.add(nodeIndex!);
    jointNodes.add(joint);
  }

  const vertexCount = primitive.positions instanceof Float32Array ? primitive.positions.length / 3 : NaN;
  if (!Number.isSafeInteger(primitive.vertexCount) || primitive.vertexCount < 1 ||
      !Number.isSafeInteger(vertexCount) || vertexCount !== primitive.vertexCount ||
      !(primitive.normals instanceof Float32Array) || primitive.normals.length !== vertexCount * 3 ||
      !(primitive.indices instanceof Uint32Array) || primitive.indices.length === 0 ||
      primitive.indices.length % 3 !== 0 ||
      primitive.triangleCount !== primitive.indices.length / 3 ||
      !(primitive.jointIndices0 instanceof Uint32Array) || primitive.jointIndices0.length !== vertexCount * 4 ||
      !(primitive.weights0 instanceof Float32Array) || primitive.weights0.length !== vertexCount * 4) {
    throw new ViewerSkinningGltfBoundsAdapterError('parsed primitive vertex, triangle, or skin-attribute counts are inconsistent');
  }

  try {
    return createViewerSkinningBoundsUpdater({
      positions: primitive.positions,
      jointIndices0: primitive.jointIndices0,
      weights0: primitive.weights0,
      jointCount: skin.joints.length,
    }, options);
  } catch (error) {
    if (error instanceof Error && error.name === 'ViewerSkinningBoundsError') {
      throw new ViewerSkinningGltfBoundsAdapterError(error.message);
    }
    throw error;
  }
}
