import { Node } from '../../scene/scene-graph.ts';
import type { PreparedGltfGpuMorphPrimitive } from '../../gltf/animation/gltf-morph-gltf-adapter.ts';
import type { PreparedGltfMorphWeightsChannel } from '../../gltf/animation/gltf-morph-weights-animation.ts';
import { sampleLoopedGltfMorphWeightsChannel } from '../../gltf/animation/gltf-morph-weights-animation.ts';
import type { GltfSkinnedMeshInstance, GltfSkinnedPrimitive } from '../../gltf/animation/gltf-skinned-scene.ts';
import { getViewerSkinPoseSource, type ViewerSkinPose } from './viewer-skinning-pose.ts';
import type { ViewerSkinningAabb, ViewerSkinningBoundsOptions } from './viewer-skinning-bounds.ts';
import type { ViewerMorphAabb, ViewerMorphBoundsOptions } from './viewer-morph-bounds.ts';
import {
  createViewerSkinningBoundsController,
  type ViewerSkinningBoundsFrameInput,
} from './viewer-skinning-bounds-controller.ts';
import { createViewerSkinningBoundsUpdaterFromGltfInstance } from './viewer-skinning-gltf-bounds-adapter.ts';
import {
  createViewerSkinningAutoFitController,
  type ViewerSkinningAutoFitOptions,
  type ViewerSkinningAutoFitRequest,
  type ViewerSkinningAutoFitSnapshot,
  type ViewerSkinningAutoFitFrameState,
} from './viewer-skinning-auto-fit.ts';
import {
  createViewerMorphBoundsController,
  type ViewerMorphBoundsFrameInput,
} from './viewer-morph-bounds-controller.ts';
import { createViewerMorphBoundsUpdaterFromPreparedGltfPrimitive } from './viewer-morph-gltf-bounds-adapter.ts';
import {
  createViewerMorphAutoFitController,
  type ViewerMorphAutoFitOptions,
  type ViewerMorphAutoFitRequest,
  type ViewerMorphAutoFitSnapshot,
  type ViewerMorphAutoFitFrameState,
} from './viewer-morph-auto-fit.ts';

export interface ViewerSkinningAutoFitSceneEntry {
  readonly id: string | number;
  readonly instance: GltfSkinnedMeshInstance;
  readonly primitive: GltfSkinnedPrimitive;
  /** Pose created for this exact instance; update() refreshes the current scene hierarchy. */
  readonly pose: ViewerSkinPose;
}

export interface ViewerMorphAutoFitSceneEntry {
  readonly id: string | number;
  readonly node: Node;
  readonly prepared: PreparedGltfGpuMorphPrimitive;
  readonly initialWeights: Float32Array;
  /** Optional animated weights channel, sampled at the requested elapsed viewer time. */
  readonly weightsChannel?: PreparedGltfMorphWeightsChannel;
}

export interface ViewerDeformationAutoFitFrame<I, F> {
  readonly frame: F;
  updateCurrentFrame(elapsedSeconds?: number): F;
  /** Refreshes current scene data first, then applies one explicit fit request. */
  requestFit(elapsedSeconds?: number): I;
  /** Alias for reset UI actions; never runs automatically from animation updates. */
  resetFit(elapsedSeconds?: number): I;
}

type MutableSkinInput = {
  jointMatrices: ArrayLike<number>;
  meshWorldMatrix: ArrayLike<number>;
};
type MutableMorphInput = {
  weights: Float32Array;
  meshWorldMatrix: ArrayLike<number>;
};

const invalidMatrices = undefined as unknown as ArrayLike<number>;
const invalidWeights = undefined as unknown as Float32Array;
const invalidWorldMatrix = undefined as unknown as ArrayLike<number>;

/**
 * Build a scene auto-fit adapter from prepared skinned GLB instances.
 * Each update calls each pose.update() and reads that instance's current world
 * matrix into retained scratch storage. No pose or transform is captured as a
 * per-frame snapshot. requestFit/resetFit refresh the current pose again before
 * applying the camera fit; failures remain fail-open.
 */
export function createViewerSkinningAutoFitSceneAdapter(
  entries: readonly ViewerSkinningAutoFitSceneEntry[],
  initialBounds: ViewerSkinningAabb,
  options: {
    readonly bounds?: ViewerSkinningBoundsOptions;
    readonly autoFit?: ViewerSkinningAutoFitOptions;
  } = {},
): ViewerDeformationAutoFitFrame<ViewerSkinningAutoFitRequest, ViewerSkinningAutoFitFrameState> & {
  readonly fit: ViewerSkinningAutoFitSnapshot;
} {
  if (!Array.isArray(entries) || entries.length === 0) {
    throw new Error('skinned scene entries must not be empty');
  }
  // Snapshot the mapping once so later caller-side array edits cannot pair an
  // updater with a different pose/node or extend the frame-input arrays.
  const preparedEntries = entries.map((entry) => ({
    id: entry.id,
    instance: entry.instance,
    primitive: entry.primitive,
    pose: entry.pose,
  }));
  const controllerEntries = preparedEntries.map((entry) => {
    if (!(entry.instance?.node instanceof Node)) throw new Error('skinned entry instance must contain a Terra node');
    if (entry.pose.skinIndex !== entry.instance.skinIndex ||
        entry.pose.jointCount !== entry.instance.skin.joints.length) {
      throw new Error('skinned entry pose does not match its instance skin');
    }
    const poseSource = getViewerSkinPoseSource(entry.pose);
    if (poseSource && (poseSource.skin !== entry.instance.skin || poseSource.meshNode !== entry.instance.node)) {
      throw new Error('skinned entry pose was created for another skin or mesh node');
    }
    const updater = createViewerSkinningBoundsUpdaterFromGltfInstance(
      entry.instance, entry.primitive, options.bounds,
    );
    return { id: entry.id, updater };
  });
  const boundsController = createViewerSkinningBoundsController(controllerEntries);
  const autoFit = createViewerSkinningAutoFitController(boundsController, initialBounds, options.autoFit);
  const worldMatrices = preparedEntries.map(() => new Float32Array(16));
  const frameInputs: MutableSkinInput[] = preparedEntries.map(() => ({
    jointMatrices: invalidMatrices,
    meshWorldMatrix: invalidWorldMatrix,
  }));

  const updateCurrentFrame = (): ViewerSkinningAutoFitFrameState => {
    for (let index = 0; index < preparedEntries.length; index += 1) {
      const entry = preparedEntries[index]!;
      const input = frameInputs[index]!;
      input.jointMatrices = invalidMatrices;
      input.meshWorldMatrix = invalidWorldMatrix;
      try {
        input.jointMatrices = entry.pose.update();
        entry.instance.node.getWorldMatrix(worldMatrices[index]!);
        input.meshWorldMatrix = worldMatrices[index]!;
      } catch {
        // Keep this instance's inputs invalid; the bounds controller reports an
        // unbounded current frame rather than reusing the previous palette.
      }
    }
    return autoFit.update(frameInputs as readonly ViewerSkinningBoundsFrameInput[]);
  };

  const requestFit = (): ViewerSkinningAutoFitRequest => {
    updateCurrentFrame();
    return autoFit.requestFit();
  };

  return {
    get frame() { return autoFit.frame; },
    get fit() { return autoFit.fit; },
    updateCurrentFrame,
    requestFit,
    resetFit: requestFit,
  };
}

/**
 * Build a scene auto-fit adapter from prepared morph GLB primitives.
 * Every frame samples current animated weights (or uses a construction-time
 * copy of static weights) and reads Node.getWorldMatrix(out) into retained
 * storage. requestFit/resetFit refresh first and only then apply a fit.
 */
export function createViewerMorphAutoFitSceneAdapter(
  entries: readonly ViewerMorphAutoFitSceneEntry[],
  initialBounds: ViewerMorphAabb,
  options: {
    readonly bounds?: ViewerMorphBoundsOptions;
    readonly autoFit?: ViewerMorphAutoFitOptions;
  } = {},
): ViewerDeformationAutoFitFrame<ViewerMorphAutoFitRequest, ViewerMorphAutoFitFrameState> & {
  readonly fit: ViewerMorphAutoFitSnapshot;
} {
  if (!Array.isArray(entries) || entries.length === 0) {
    throw new Error('morph scene entries must not be empty');
  }
  const preparedEntries = entries.map((entry) => {
    if (!(entry.node instanceof Node)) throw new Error('morph entry node must be a Terra Node');
    const updater = createViewerMorphBoundsUpdaterFromPreparedGltfPrimitive(entry.prepared, options.bounds);
    if (!(entry.initialWeights instanceof Float32Array) ||
        entry.initialWeights.length !== updater.targetCount) {
      throw new Error('morph entry initial weights must match the prepared target count');
    }
    if (entry.weightsChannel && entry.weightsChannel.targetCount !== updater.targetCount) {
      throw new Error('morph weights channel target count does not match prepared primitive');
    }
    return {
      id: entry.id,
      node: entry.node,
      updater,
      initialWeights: new Float32Array(entry.initialWeights),
      weightsChannel: entry.weightsChannel,
    };
  });
  const boundsController = createViewerMorphBoundsController(
    preparedEntries.map((entry) => ({ id: entry.id, updater: entry.updater })),
  );
  const autoFit = createViewerMorphAutoFitController(boundsController, initialBounds, options.autoFit);
  const worldMatrices = preparedEntries.map(() => new Float32Array(16));
  const frameInputs: MutableMorphInput[] = preparedEntries.map((entry) => ({
    weights: entry.initialWeights,
    meshWorldMatrix: invalidWorldMatrix,
  }));

  const updateCurrentFrame = (elapsedSeconds = 0): ViewerMorphAutoFitFrameState => {
    for (let index = 0; index < preparedEntries.length; index += 1) {
      const entry = preparedEntries[index]!;
      const input = frameInputs[index]!;
      input.weights = invalidWeights;
      input.meshWorldMatrix = invalidWorldMatrix;
      try {
        input.weights = entry.weightsChannel
          ? sampleLoopedGltfMorphWeightsChannel(entry.weightsChannel, elapsedSeconds)
          : entry.initialWeights;
        entry.node.getWorldMatrix(worldMatrices[index]!);
        input.meshWorldMatrix = worldMatrices[index]!;
      } catch {
        // Any sampling or world-matrix failure forces an unbounded frame.
      }
    }
    return autoFit.update(frameInputs as readonly ViewerMorphBoundsFrameInput[]);
  };

  const requestFit = (elapsedSeconds = 0): ViewerMorphAutoFitRequest => {
    updateCurrentFrame(elapsedSeconds);
    return autoFit.requestFit();
  };

  return {
    get frame() { return autoFit.frame; },
    get fit() { return autoFit.fit; },
    updateCurrentFrame,
    requestFit,
    resetFit: requestFit,
  };
}
