import {
  type GltfGpuMorphSkinPntDrawBuffers,
  type GltfGpuMorphSkinPntFrame,
  type GltfGpuMorphSkinPntInstance,
} from './gltf-morph-skin-pnt.ts';
import {
  type GltfGpuMorphPntPassSetup,
} from './gltf-morph-pnt-fail-closed.ts';
import {
  type GltfMorphSkinPntCrossfadeController,
  type GltfMorphSkinPntCrossfadePose,
} from './gltf-morph-skin-pnt-crossfade.ts';

export class GltfMorphSkinPntCrossfadeInstanceError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfMorphSkinPntCrossfadeInstanceError';
  }
}

export interface GltfMorphSkinPntCrossfadeGpuFrame extends GltfGpuMorphSkinPntFrame {
  readonly pose: GltfMorphSkinPntCrossfadePose;
  statusText(playing: boolean): string;
}

export interface GltfMorphSkinPntCrossfadeGpuInstance {
  readonly clipCount: number;
  readonly activeAnimationIndex: number | undefined;
  selectClip(animationIndex: number, frameTimeSeconds?: number): GltfMorphSkinPntCrossfadePose;
  transitionTo(animationIndex: number, frameTimeSeconds: number, durationSeconds: number): void;
  reset(frameTimeSeconds?: number): GltfMorphSkinPntCrossfadePose;
  /** Begin exactly one paired CPU pose / GPU reservation for this absolute timeline time. */
  beginFrame(frameTimeSeconds: number): GltfMorphSkinPntCrossfadeGpuFrame;
  /** UI-facing numeric clip and blend state; playing is supplied by the caller's transport. */
  statusText(playing: boolean): string;
  /** Dispose the owned controller and GPU instance. Cancel any open frame after discarding its encoder first. */
  dispose(): void;
}

function formatPoseStatus(pose: GltfMorphSkinPntCrossfadePose, playing: boolean): string {
  const playback = playing ? 'playing' : 'paused';
  if (pose.fromAnimationIndex === pose.toAnimationIndex && pose.blendWeight >= 1) {
    return `Clip ${pose.toAnimationIndex + 1} · ${playback}`;
  }
  return `Clip ${pose.fromAnimationIndex + 1} → Clip ${pose.toAnimationIndex + 1} · cross-fade ${Math.round(pose.blendWeight * 100)}% · ${playback}`;
}

/**
 * Bridges an already-created GPU morph→skin instance to the paired core-clip
 * cross-fade controller. It owns and disposes both inputs.
 *
 * Every frame samples weights and joint matrices once at the same absolute
 * timestamp, reserves one P/N/T+indirect transaction, and exposes the underlying
 * shared-encoder protocol. Encode into the caller's command encoder, draw in its
 * render pass, submit once, then commit. If recording fails, discard that
 * encoder before cancel(). Only one frame may be outstanding; clip changes,
 * reset and dispose are rejected until it is committed or cancelled.
 *
 * The bridge performs no readback and does not choose front-face, material,
 * texture, or render mode. The caller must preserve the combined path's
 * supported OPAQUE/UV0/positive-parity restrictions and suppress source geometry
 * whenever the fail-closed indirect command has instanceCount zero.
 */
export function createGltfMorphSkinPntCrossfadeGpuInstance(
  controller: GltfMorphSkinPntCrossfadeController,
  instance: GltfGpuMorphSkinPntInstance,
): GltfMorphSkinPntCrossfadeGpuInstance {
  if (!controller || typeof controller !== 'object' || !instance || typeof instance !== 'object') {
    throw new GltfMorphSkinPntCrossfadeInstanceError('cross-fade controller and morph+skin GPU instance are required');
  }
  if (!Number.isSafeInteger(controller.clipCount) || controller.clipCount < 1) {
    throw new GltfMorphSkinPntCrossfadeInstanceError('cross-fade controller must expose at least one clip');
  }
  let disposed = false;
  let frameOpen = false;
  let lastPose: GltfMorphSkinPntCrossfadePose | undefined;
  const assertIdle = (): void => {
    if (disposed) throw new GltfMorphSkinPntCrossfadeInstanceError('cross-fade GPU instance is disposed');
    if (frameOpen) throw new GltfMorphSkinPntCrossfadeInstanceError('finish or cancel the current frame before changing clips or disposing');
  };
  return Object.freeze({
    get clipCount() { return controller.clipCount; },
    get activeAnimationIndex() { return controller.activeAnimationIndex; },
    selectClip(animationIndex: number, frameTimeSeconds = 0): GltfMorphSkinPntCrossfadePose {
      assertIdle();
      lastPose = controller.selectClip(animationIndex, frameTimeSeconds);
      return lastPose;
    },
    transitionTo(animationIndex: number, frameTimeSeconds: number, durationSeconds: number): void {
      assertIdle();
      controller.transitionTo(animationIndex, frameTimeSeconds, durationSeconds);
      lastPose = controller.sample(frameTimeSeconds);
    },
    reset(frameTimeSeconds = 0): GltfMorphSkinPntCrossfadePose {
      assertIdle();
      lastPose = controller.reset(frameTimeSeconds);
      return lastPose;
    },
    beginFrame(frameTimeSeconds: number): GltfMorphSkinPntCrossfadeGpuFrame {
      if (disposed) throw new GltfMorphSkinPntCrossfadeInstanceError('cross-fade GPU instance is disposed');
      if (frameOpen) throw new GltfMorphSkinPntCrossfadeInstanceError('a frame transaction is already open');
      const pose = controller.sample(frameTimeSeconds);
      lastPose = pose;
      if (pose.frameTimeSeconds !== frameTimeSeconds ||
          pose.weights.length !== instance.targetCount ||
          pose.targetCount !== instance.targetCount) {
        throw new GltfMorphSkinPntCrossfadeInstanceError('sampled pose time or morph target count does not match the GPU instance');
      }
      const frame = instance.beginFrame(pose.weights, pose.jointMatrices);
      frameOpen = true;
      let encoded = false;
      let drawn = false;
      let finished = false;
      let poisoned = false;
      const release = (): void => {
        if (finished) return;
        finished = true;
        frameOpen = false;
      };
      const cancel = (): void => {
        if (finished) return;
        try {
          frame.cancel();
        } finally {
          release();
        }
      };
      return Object.freeze({
        pose,
        statusText(playing: boolean): string { return formatPoseStatus(pose, playing); },
        encode(encoder: GPUCommandEncoder): void {
          if (finished || poisoned || encoded) throw new GltfMorphSkinPntCrossfadeInstanceError('frame is finished, poisoned, or already encoded');
          encoded = true;
          try {
            frame.encode(encoder);
          } catch (error) {
            poisoned = true;
            throw error;
          }
        },
        draw(
          renderPass: GPURenderPassEncoder,
          setupDrawState: (pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphSkinPntDrawBuffers) => void,
        ): void {
          if (finished || poisoned || !encoded || drawn) {
            throw new GltfMorphSkinPntCrossfadeInstanceError('draw requires one prior successful encode and may run once');
          }
          drawn = true;
          try {
            frame.draw(renderPass, setupDrawState);
          } catch (error) {
            poisoned = true;
            throw error;
          }
        },
        commit(): void {
          if (finished || poisoned || !encoded || !drawn) {
            throw new GltfMorphSkinPntCrossfadeInstanceError('commit requires successful encode and draw');
          }
          try {
            frame.commit();
          } finally {
            release();
          }
        },
        cancel,
      });
    },
    statusText(playing: boolean): string {
      if (disposed) return 'Disposed';
      if (lastPose) return formatPoseStatus(lastPose, playing);
      const active = controller.activeAnimationIndex;
      if (active === undefined) return 'Choose an animation clip';
      return `Clip ${active + 1} · ${playing ? 'playing' : 'paused'}`;
    },
    dispose(): void {
      assertIdle();
      disposed = true;
      try {
        instance.dispose();
      } finally {
        controller.dispose();
      }
    },
  });
}
