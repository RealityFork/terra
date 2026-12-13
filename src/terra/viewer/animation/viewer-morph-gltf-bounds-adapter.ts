import type { PreparedGltfGpuMorphPrimitive } from '../../gltf/animation/gltf-morph-gltf-adapter.ts';
import {
  createViewerMorphBoundsUpdater,
  type ViewerMorphBoundsOptions,
  type ViewerMorphBoundsUpdater,
} from './viewer-morph-bounds.ts';

export class ViewerMorphGltfBoundsAdapterError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerMorphGltfBoundsAdapterError';
  }
}

/**
 * Build a morph-only bounds summary directly from prepared glTF POSITION and
 * target POSITION arrays. The adapter creates only a small target-reference
 * list; it does not clone vertex or delta data. Targets without POSITION deltas
 * remain aligned as undefined zero-delta slots, so weights retain glTF indices.
 *
 * The updater stores extrema summaries rather than source arrays. Recreate it
 * after prepared positions/target data change. This covers morph-only bounds;
 * it does not combine morphing with skinning.
 */
export function createViewerMorphBoundsUpdaterFromPreparedGltfPrimitive(
  prepared: PreparedGltfGpuMorphPrimitive,
  options: ViewerMorphBoundsOptions = {},
): ViewerMorphBoundsUpdater {
  if (prepared === null || typeof prepared !== 'object') {
    throw new ViewerMorphGltfBoundsAdapterError('prepared primitive must be an object');
  }
  if (options === null || typeof options !== 'object') {
    throw new ViewerMorphGltfBoundsAdapterError('bounds options must be an object');
  }
  if (prepared.source === null || typeof prepared.source !== 'object' ||
      !(prepared.source.positions instanceof Float32Array) ||
      !Array.isArray(prepared.source.targets)) {
    throw new ViewerMorphGltfBoundsAdapterError('prepared primitive must contain dense morph source arrays');
  }
  const vertexCount = prepared.source.positions.length / 3;
  if (!Number.isSafeInteger(vertexCount) || vertexCount < 1 ||
      prepared.vertexCount !== vertexCount ||
      prepared.targetCount !== prepared.source.targets.length) {
    throw new ViewerMorphGltfBoundsAdapterError('prepared primitive counts do not match its source arrays');
  }

  const positionTargets = prepared.source.targets.map((target, index) => {
    if (target === null || typeof target !== 'object') {
      throw new ViewerMorphGltfBoundsAdapterError('prepared target ' + index + ' must be an object');
    }
    const deltas = target.positionDeltas;
    if (deltas !== undefined &&
        (!(deltas instanceof Float32Array) || deltas.length !== prepared.source.positions.length)) {
      throw new ViewerMorphGltfBoundsAdapterError('prepared target ' + index + ' POSITION delta has invalid shape');
    }
    return deltas;
  });

  try {
    return createViewerMorphBoundsUpdater({
      positions: prepared.source.positions,
      targets: positionTargets,
    }, options);
  } catch (error) {
    if (error instanceof Error && error.name === 'ViewerMorphBoundsError') {
      throw new ViewerMorphGltfBoundsAdapterError(error.message);
    }
    throw error;
  }
}
