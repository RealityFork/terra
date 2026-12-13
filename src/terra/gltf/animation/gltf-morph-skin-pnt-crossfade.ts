import { parseGLB } from '../glb.ts';
import { computeSkinJointMatrices, readGltfSkins } from './gltf-skinning.ts';
import {
  createGltfMorphSkinPntSceneController,
  type GltfMorphSkinPntSceneControllerOptions,
  type GltfMorphSkinPntScenePose,
} from './gltf-morph-skin-pnt-animation.ts';
import {
  createGltfGpuMorphSkinPntPoseValidator,
  type GltfGpuMorphSkinPntPoseValidator,
} from './gltf-morph-skin-pnt.ts';
import type { PreparedGltfGpuMorphSkinPntPrimitive } from './gltf-morph-skin-pnt-gltf-adapter.ts';

const DEFAULT_MAX_CROSSFADE_SECONDS = 30;
const DEFAULT_MAX_SNAPSHOT_BYTES = 2 * 1024 * 1024;
const HARD_MAX_SNAPSHOT_BYTES = 16 * 1024 * 1024;
const sharedArrayBufferByteLength = typeof SharedArrayBuffer === 'undefined'
  ? undefined
  : Object.getOwnPropertyDescriptor(SharedArrayBuffer.prototype, 'byteLength')?.get;
const FLOATS_PER_TRS = 10;

export class GltfMorphSkinPntCrossfadeError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfMorphSkinPntCrossfadeError';
  }
}

export interface GltfMorphSkinPntCrossfadeOptions {
  readonly scene?: GltfMorphSkinPntSceneControllerOptions;
  /** Upper bound on snapshot/restoration storage owned by this cross-fade controller. */
  readonly maxSnapshotBytes?: number;
  /** Rejects transitions longer than this value. Defaults to 30 seconds. */
  readonly maxTransitionSeconds?: number;
}

export interface GltfMorphSkinPntCrossfadePose extends GltfMorphSkinPntScenePose {
  readonly fromAnimationIndex: number;
  readonly toAnimationIndex: number;
  readonly blendWeight: number;
  readonly frameTimeSeconds: number;
}

export interface GltfMorphSkinPntCrossfadeController {
  readonly clipCount: number;
  readonly activeAnimationIndex: number | undefined;
  selectClip(animationIndex: number, frameTimeSeconds?: number): GltfMorphSkinPntCrossfadePose;
  transitionTo(animationIndex: number, frameTimeSeconds: number, durationSeconds: number): void;
  sample(frameTimeSeconds: number): GltfMorphSkinPntCrossfadePose;
  reset(frameTimeSeconds?: number): GltfMorphSkinPntCrossfadePose;
  dispose(): void;
}

interface Snapshot {
  readonly weights: Float32Array;
  readonly trs: Float32Array;
  readonly animationIndex: number;
  readonly clipTimeSeconds: number;
}

interface Transition {
  readonly fromAnimationIndex: number;
  readonly toAnimationIndex: number;
  readonly fromClipTimeSeconds: number;
  readonly toClipTimeSeconds: number;
  readonly startFrameTimeSeconds: number;
  readonly durationSeconds: number;
  /** Present only when a transition interrupts another; it freezes the visible blended source pose. */
  readonly frozenSource?: Snapshot;
}

function record(value: unknown, label: string): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new GltfMorphSkinPntCrossfadeError(label + ' must be an object');
  }
  return value as Record<string, unknown>;
}

function array(value: unknown, label: string): unknown[] {
  if (!Array.isArray(value)) throw new GltfMorphSkinPntCrossfadeError(label + ' must be an array');
  return value;
}

function finite(value: number, label: string): number {
  if (!Number.isFinite(value)) throw new GltfMorphSkinPntCrossfadeError(label + ' must be finite');
  return value;
}

function normalizeQuat(q: ArrayLike<number>, label: string): Float64Array {
  if (q.length !== 4) throw new GltfMorphSkinPntCrossfadeError(label + ' must have four components');
  const x = q[0]!, y = q[1]!, z = q[2]!, w = q[3]!;
  const length = Math.hypot(x, y, z, w);
  if (!Number.isFinite(length) || length <= 1e-12) {
    throw new GltfMorphSkinPntCrossfadeError(label + ' is zero or non-finite');
  }
  return new Float64Array([x / length, y / length, z / length, w / length]);
}

/** Shortest-arc quaternion interpolation used by clip blending. */
export function slerpGltfQuaternion(a: ArrayLike<number>, b: ArrayLike<number>, t: number): Float32Array {
  if (!Number.isFinite(t) || t < 0 || t > 1) {
    throw new GltfMorphSkinPntCrossfadeError('quaternion blend weight must be in [0, 1]');
  }
  const qa = normalizeQuat(a, 'source quaternion');
  const qb = normalizeQuat(b, 'target quaternion');
  let dot = qa[0]! * qb[0]! + qa[1]! * qb[1]! + qa[2]! * qb[2]! + qa[3]! * qb[3]!;
  if (dot < 0) {
    dot = -dot;
    for (let i = 0; i < 4; i += 1) qb[i] = -qb[i]!;
  }
  dot = Math.min(1, Math.max(-1, dot));
  let result: Float64Array;
  if (dot > 0.9995) {
    result = new Float64Array(4);
    for (let i = 0; i < 4; i += 1) result[i] = qa[i]! + (qb[i]! - qa[i]!) * t;
  } else {
    const angle = Math.acos(dot);
    const denominator = Math.sin(angle);
    const aScale = Math.sin((1 - t) * angle) / denominator;
    const bScale = Math.sin(t * angle) / denominator;
    result = new Float64Array(4);
    for (let i = 0; i < 4; i += 1) result[i] = qa[i]! * aScale + qb[i]! * bScale;
  }
  return Float32Array.from(normalizeQuat(result, 'interpolated quaternion'));
}

function quaternionFromRotation(m: ArrayLike<number>): Float32Array {
  const m00 = m[0]!, m01 = m[4]!, m02 = m[8]!;
  const m10 = m[1]!, m11 = m[5]!, m12 = m[9]!;
  const m20 = m[2]!, m21 = m[6]!, m22 = m[10]!;
  const trace = m00 + m11 + m22;
  let x: number, y: number, z: number, w: number;
  if (trace > 0) {
    const s = Math.sqrt(trace + 1) * 2;
    w = 0.25 * s;
    x = (m21 - m12) / s;
    y = (m02 - m20) / s;
    z = (m10 - m01) / s;
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(Math.max(0, 1 + m00 - m11 - m22)) * 2;
    w = (m21 - m12) / s;
    x = 0.25 * s;
    y = (m01 + m10) / s;
    z = (m02 + m20) / s;
  } else if (m11 > m22) {
    const s = Math.sqrt(Math.max(0, 1 + m11 - m00 - m22)) * 2;
    w = (m02 - m20) / s;
    x = (m01 + m10) / s;
    y = 0.25 * s;
    z = (m12 + m21) / s;
  } else {
    const s = Math.sqrt(Math.max(0, 1 + m22 - m00 - m11)) * 2;
    w = (m10 - m01) / s;
    x = (m02 + m20) / s;
    y = (m12 + m21) / s;
    z = 0.25 * s;
  }
  if (!(Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z) && Number.isFinite(w))) {
    throw new GltfMorphSkinPntCrossfadeError('local rotation cannot be decomposed');
  }
  return Float32Array.from(normalizeQuat([x, y, z, w], 'decomposed quaternion'));
}
function decomposeTrs(matrix: ArrayLike<number>, nodeIndex: number): Float32Array {
  if (matrix.length !== 16 || matrix[3] !== 0 || matrix[7] !== 0 || matrix[11] !== 0 || matrix[15] !== 1) {
    throw new GltfMorphSkinPntCrossfadeError('animated node ' + nodeIndex + ' is not an affine TRS matrix');
  }
  for (let i = 0; i < 16; i += 1) finite(matrix[i]!, 'animated node matrix component');
  const sx = Math.hypot(matrix[0]!, matrix[1]!, matrix[2]!);
  const sy = Math.hypot(matrix[4]!, matrix[5]!, matrix[6]!);
  const sz = Math.hypot(matrix[8]!, matrix[9]!, matrix[10]!);
  if (sx <= 1e-12 || sy <= 1e-12 || sz <= 1e-12) {
    throw new GltfMorphSkinPntCrossfadeError('animated node ' + nodeIndex + ' has singular scale');
  }
  const c0 = [matrix[0]! / sx, matrix[1]! / sx, matrix[2]! / sx];
  const c1 = [matrix[4]! / sy, matrix[5]! / sy, matrix[6]! / sy];
  const c2 = [matrix[8]! / sz, matrix[9]! / sz, matrix[10]! / sz];
  const dot01 = c0[0]! * c1[0]! + c0[1]! * c1[1]! + c0[2]! * c1[2]!;
  const dot02 = c0[0]! * c2[0]! + c0[1]! * c2[1]! + c0[2]! * c2[2]!;
  const dot12 = c1[0]! * c2[0]! + c1[1]! * c2[1]! + c1[2]! * c2[2]!;
  if (Math.max(Math.abs(dot01), Math.abs(dot02), Math.abs(dot12)) > 2e-4) {
    throw new GltfMorphSkinPntCrossfadeError('animated node ' + nodeIndex + ' contains shear');
  }
  const determinant =
    c0[0]! * (c1[1]! * c2[2]! - c1[2]! * c2[1]!) -
    c0[1]! * (c1[0]! * c2[2]! - c1[2]! * c2[0]!) +
    c0[2]! * (c1[0]! * c2[1]! - c1[1]! * c2[0]!);
  if (determinant <= 0) {
    throw new GltfMorphSkinPntCrossfadeError('negative or singular local parity is unsupported by cross-fade');
  }
  const rotation = new Float32Array(16);
  rotation[0] = c0[0]!; rotation[1] = c0[1]!; rotation[2] = c0[2]!;
  rotation[4] = c1[0]!; rotation[5] = c1[1]!; rotation[6] = c1[2]!;
  rotation[8] = c2[0]!; rotation[9] = c2[1]!; rotation[10] = c2[2]!;
  rotation[15] = 1;
  const q = quaternionFromRotation(rotation);
  const out = new Float32Array(FLOATS_PER_TRS);
  out.set([matrix[12]!, matrix[13]!, matrix[14]!, q[0]!, q[1]!, q[2]!, q[3]!, sx, sy, sz]);
  return out;
}

function composeTrs(value: ArrayLike<number>): Float32Array {
  const x = value[3]!, y = value[4]!, z = value[5]!, w = value[6]!;
  const sx = value[7]!, sy = value[8]!, sz = value[9]!;
  const xx = x * x, yy = y * y, zz = z * z;
  const xy = x * y, xz = x * z, yz = y * z;
  const wx = w * x, wy = w * y, wz = w * z;
  return new Float32Array([
    (1 - 2 * (yy + zz)) * sx, (2 * (xy + wz)) * sx, (2 * (xz - wy)) * sx, 0,
    (2 * (xy - wz)) * sy, (1 - 2 * (xx + zz)) * sy, (2 * (yz + wx)) * sy, 0,
    (2 * (xz + wy)) * sz, (2 * (yz - wx)) * sz, (1 - 2 * (xx + yy)) * sz, 0,
    value[0]!, value[1]!, value[2]!, 1,
  ]);
}

function blendSnapshot(from: Snapshot, to: Snapshot, blend: number): Snapshot {
  if (from.trs.length !== to.trs.length || from.weights.length !== to.weights.length) {
    throw new GltfMorphSkinPntCrossfadeError('clip poses have incompatible node or morph-weight layouts');
  }
  const trs = new Float32Array(from.trs.length);
  for (let offset = 0; offset < trs.length; offset += FLOATS_PER_TRS) {
    for (let c = 0; c < 3; c += 1) trs[offset + c] = from.trs[offset + c]! + (to.trs[offset + c]! - from.trs[offset + c]!) * blend;
    const q = slerpGltfQuaternion(
      from.trs.subarray(offset + 3, offset + 7),
      to.trs.subarray(offset + 3, offset + 7),
      blend,
    );
    trs.set(q, offset + 3);
    for (let c = 7; c < 10; c += 1) trs[offset + c] = from.trs[offset + c]! + (to.trs[offset + c]! - from.trs[offset + c]!) * blend;
  }
  const weights = new Float32Array(from.weights.length);
  for (let i = 0; i < weights.length; i += 1) {
    weights[i] = from.weights[i]! + (to.weights[i]! - from.weights[i]!) * blend;
    if (!Number.isFinite(weights[i])) throw new GltfMorphSkinPntCrossfadeError('blended morph weight is non-finite');
  }
  return { weights, trs, animationIndex: to.animationIndex, clipTimeSeconds: to.clipTimeSeconds };
}

function cloneSnapshot(snapshot: Snapshot): Snapshot {
  return {
    weights: new Float32Array(snapshot.weights),
    trs: new Float32Array(snapshot.trs),
    animationIndex: snapshot.animationIndex,
    clipTimeSeconds: snapshot.clipTimeSeconds,
  };
}

/**
 * Bounded CPU cross-fade controller for this prototype's morph+skin subset.
 * It blends sampled local TRS (quaternions via shortest-arc slerp) and morph
 * weights, then recomputes the skin palette from the blended hierarchy.
 * Interruptions begin from the last visible blended pose. Matrix-animated,
 * sheared, singular, and negative-local-parity transforms fail closed.
 */
export function createGltfMorphSkinPntCrossfadeController(
  glbInput: Uint8Array,
  prepared: PreparedGltfGpuMorphSkinPntPrimitive,
  options: GltfMorphSkinPntCrossfadeOptions = {},
): GltfMorphSkinPntCrossfadeController {
  if (!(glbInput instanceof Uint8Array)) throw new GltfMorphSkinPntCrossfadeError('GLB input must be a Uint8Array');
  const maxGlbBytes = options.scene?.maxGlbBytes ?? 64 * 1024 * 1024;
  if (!Number.isSafeInteger(maxGlbBytes) || glbInput.byteLength === 0 || glbInput.byteLength > maxGlbBytes) {
    throw new GltfMorphSkinPntCrossfadeError('GLB input is empty or exceeds maxGlbBytes');
  }
  if (sharedArrayBufferByteLength) {
    try {
      sharedArrayBufferByteLength.call(glbInput.buffer);
      throw new GltfMorphSkinPntCrossfadeError('SharedArrayBuffer-backed GLB input is unsupported');
    } catch (error) {
      if (error instanceof GltfMorphSkinPntCrossfadeError) throw error;
    }
  }
  const maxTransitionSeconds = options.maxTransitionSeconds ?? DEFAULT_MAX_CROSSFADE_SECONDS;
  if (!Number.isFinite(maxTransitionSeconds) || maxTransitionSeconds <= 0 || maxTransitionSeconds > 600) {
    throw new GltfMorphSkinPntCrossfadeError('maxTransitionSeconds must be in (0, 600]');
  }
  const maxSnapshotBytes = options.maxSnapshotBytes ?? DEFAULT_MAX_SNAPSHOT_BYTES;
  if (!Number.isSafeInteger(maxSnapshotBytes) || maxSnapshotBytes <= 0 || maxSnapshotBytes > HARD_MAX_SNAPSHOT_BYTES) {
    throw new GltfMorphSkinPntCrossfadeError('maxSnapshotBytes must be in (0, 16 MiB]');
  }

  const ownedGlb = new Uint8Array(glbInput.byteLength);
  ownedGlb.set(glbInput);
  const parsed = parseGLB(ownedGlb);
  if (!parsed.bin) throw new GltfMorphSkinPntCrossfadeError('GLB must contain a BIN chunk');
  const document = record(parsed.json, 'GLB JSON');
  const nodes = array(document.nodes, 'nodes');
  const animations = array(document.animations, 'animations');
  if (nodes.length > (options.scene?.maxNodes ?? 4096)) {
    throw new GltfMorphSkinPntCrossfadeError('node count exceeds maxNodes');
  }
  const maxClips = options.scene?.maxClips ?? 64;
  const maxChannels = options.scene?.maxChannelsPerClip ?? 256;
  if (animations.length === 0 || animations.length > maxClips) {
    throw new GltfMorphSkinPntCrossfadeError('clip count is empty or exceeds maxClips');
  }
  const animatedSet = new Set<number>();
  for (let a = 0; a < animations.length; a += 1) {
    const animation = record(animations[a], 'animation');
    const channels = array(animation.channels, 'animation channels');
    if (channels.length === 0 || channels.length > maxChannels) {
      throw new GltfMorphSkinPntCrossfadeError('channel count is empty or exceeds maxChannelsPerClip');
    }
    for (const channelValue of channels) {
      const channel = record(channelValue, 'animation channel');
      const target = record(channel.target, 'animation target');
      if (target.path === 'weights') continue;
      const nodeIndex = target.node;
      if (typeof nodeIndex !== 'number' || !Number.isSafeInteger(nodeIndex) || nodeIndex < 0 || nodeIndex >= nodes.length) {
        throw new GltfMorphSkinPntCrossfadeError('animated node index is invalid');
      }
      animatedSet.add(nodeIndex);
    }
  }
  const animatedNodes = [...animatedSet].sort((a, b) => a - b);
  if (animatedNodes.length === 0) throw new GltfMorphSkinPntCrossfadeError('clips contain no animated TRS nodes');
  // Peak covers the previous visible pose, source, destination, blend result,
  // copied internal result, and one matrix rollback snapshot during sampling.
  const estimatedSnapshotBytes = animatedNodes.length * (FLOATS_PER_TRS * 5 + 16) * 4 + prepared.morph.targetCount * 20;
  if (!Number.isSafeInteger(estimatedSnapshotBytes) || estimatedSnapshotBytes > maxSnapshotBytes) {
    throw new GltfMorphSkinPntCrossfadeError('cross-fade snapshot storage exceeds maxSnapshotBytes');
  }

  const controller = createGltfMorphSkinPntSceneController(ownedGlb, prepared, options.scene);
  let poseValidator: GltfGpuMorphSkinPntPoseValidator | undefined;
  try {
    poseValidator = createGltfGpuMorphSkinPntPoseValidator(prepared);
    const resolveNode = (index: number) => controller.getNode(index);
    const skins = readGltfSkins(document, [parsed.bin], resolveNode);
    const skin = skins.skins[prepared.skinIndex];
    const meshNode = controller.getNode(prepared.nodeIndex);
    if (!skin || !meshNode) throw new GltfMorphSkinPntCrossfadeError('prepared skin or mesh node is missing');

    let disposed = false;
    let activeAnimationIndex: number | undefined;
    let activeFrameStart = 0;
    let activeLocalStart = 0;
    let lastFrameTime = -Infinity;
    let lastSnapshot: Snapshot | undefined;
    let transition: Transition | undefined;
    const assertLive = () => { if (disposed) throw new GltfMorphSkinPntCrossfadeError('cross-fade controller is disposed'); };

    const capture = (pose: GltfMorphSkinPntScenePose): Snapshot => {
      const trs = new Float32Array(animatedNodes.length * FLOATS_PER_TRS);
      for (let i = 0; i < animatedNodes.length; i += 1) {
        const nodeIndex = animatedNodes[i]!;
        const node = controller.getNode(nodeIndex);
        if (!node) throw new GltfMorphSkinPntCrossfadeError('animated node is missing');
        trs.set(decomposeTrs(node.localMatrix, nodeIndex), i * FLOATS_PER_TRS);
      }
      return {
        weights: new Float32Array(pose.weights),
        trs,
        animationIndex: pose.animationIndex,
        clipTimeSeconds: pose.timeSeconds,
      };
    };

    const restoreAndApply = (snapshot: Snapshot): void => {
      for (let i = 0; i < animatedNodes.length; i += 1) {
        controller.getNode(animatedNodes[i]!)!.setLocalMatrix(composeTrs(snapshot.trs.subarray(i * FLOATS_PER_TRS, (i + 1) * FLOATS_PER_TRS)));
      }
    };

    const rollbackMatrices = (): Float32Array[] => animatedNodes.map((nodeIndex) => controller.getNode(nodeIndex)!.localMatrix);
    const rollback = (previous: Float32Array[]): void => {
      for (let i = 0; i < animatedNodes.length; i += 1) controller.getNode(animatedNodes[i]!)!.setLocalMatrix(previous[i]!);
    };

    const blendedPose = (from: Snapshot, to: Snapshot, blend: number, frameTimeSeconds: number): GltfMorphSkinPntCrossfadePose => {
      const mixed = blendSnapshot(from, to, blend);
      restoreAndApply(mixed);
      const palette = computeSkinJointMatrices(skin, meshNode);
      const checked = poseValidator!.validate(mixed.weights, palette);
      return Object.freeze({
        weights: mixed.weights,
        jointMatrices: checked.jointMatrices,
        targetCount: prepared.morph.targetCount,
        animationIndex: to.animationIndex,
        timeSeconds: frameTimeSeconds,
        fromAnimationIndex: from.animationIndex,
        toAnimationIndex: to.animationIndex,
        blendWeight: blend,
        frameTimeSeconds,
      });
    };

    const decorateDirect = (pose: GltfMorphSkinPntScenePose, fromIndex: number, toIndex: number, frameTimeSeconds: number): GltfMorphSkinPntCrossfadePose => Object.freeze({
      ...pose,
      fromAnimationIndex: fromIndex,
      toAnimationIndex: toIndex,
      blendWeight: 1,
      frameTimeSeconds,
    });

    const selectClip = (animationIndex: number, frameTimeSeconds = 0): GltfMorphSkinPntCrossfadePose => {
      assertLive();
      finite(frameTimeSeconds, 'frameTimeSeconds');
      const pose = controller.selectClip(animationIndex);
      activeAnimationIndex = animationIndex;
      activeFrameStart = frameTimeSeconds;
      activeLocalStart = pose.timeSeconds;
      lastFrameTime = frameTimeSeconds;
      lastSnapshot = capture(pose);
      transition = undefined;
      return decorateDirect(pose, animationIndex, animationIndex, frameTimeSeconds);
    };

    const sample = (frameTimeSeconds: number): GltfMorphSkinPntCrossfadePose => {
      assertLive();
      finite(frameTimeSeconds, 'frameTimeSeconds');
      if (activeAnimationIndex === undefined || !lastSnapshot) throw new GltfMorphSkinPntCrossfadeError('select a clip before sampling');
      if (frameTimeSeconds < lastFrameTime) throw new GltfMorphSkinPntCrossfadeError('frameTimeSeconds must be monotonic; call reset to start a new timeline');

      if (!transition) {
        const clipTime = activeLocalStart + (frameTimeSeconds - activeFrameStart);
        const pose = controller.sample(clipTime);
        const snapshot = capture(pose);
        activeLocalStart = clipTime;
        activeFrameStart = frameTimeSeconds;
        lastFrameTime = frameTimeSeconds;
        lastSnapshot = snapshot;
        return decorateDirect(pose, activeAnimationIndex, activeAnimationIndex, frameTimeSeconds);
      }

      const state = transition;
      const elapsed = Math.max(0, frameTimeSeconds - state.startFrameTimeSeconds);
      const blend = Math.min(1, elapsed / state.durationSeconds);
      const previous = rollbackMatrices();
      try {
        let source: Snapshot;
        if (state.frozenSource) {
          source = state.frozenSource;
        } else {
          controller.selectClip(state.fromAnimationIndex);
          source = capture(controller.sample(state.fromClipTimeSeconds + elapsed));
        }
        controller.selectClip(state.toAnimationIndex);
        const targetPose = controller.sample(state.toClipTimeSeconds + elapsed);
        const target = capture(targetPose);
        if (blend >= 1) {
          activeAnimationIndex = state.toAnimationIndex;
          activeFrameStart = frameTimeSeconds;
          activeLocalStart = state.toClipTimeSeconds + elapsed;
          lastFrameTime = frameTimeSeconds;
          lastSnapshot = target;
          transition = undefined;
          return decorateDirect(targetPose, state.fromAnimationIndex, state.toAnimationIndex, frameTimeSeconds);
        }
        const result = blendedPose(source, target, blend, frameTimeSeconds);
        lastFrameTime = frameTimeSeconds;
        lastSnapshot = capture(result);
        return result;
      } catch (error) {
        rollback(previous);
        throw new GltfMorphSkinPntCrossfadeError(error instanceof Error ? error.message : String(error));
      }
    };

    const transitionTo = (animationIndex: number, frameTimeSeconds: number, durationSeconds: number): void => {
      assertLive();
      finite(frameTimeSeconds, 'frameTimeSeconds');
      if (frameTimeSeconds < lastFrameTime) throw new GltfMorphSkinPntCrossfadeError('transition frameTimeSeconds must be monotonic');
      if (activeAnimationIndex === undefined || !lastSnapshot) throw new GltfMorphSkinPntCrossfadeError('select a clip before transitioning');
      if (!Number.isSafeInteger(animationIndex) || animationIndex < 0 || animationIndex >= controller.clipCount) {
        throw new GltfMorphSkinPntCrossfadeError('animationIndex is out of range');
      }
      const currentDestination = transition?.toAnimationIndex ?? activeAnimationIndex;
      if (animationIndex === currentDestination) throw new GltfMorphSkinPntCrossfadeError('target clip must differ from current destination clip');
      if (!Number.isFinite(durationSeconds) || durationSeconds <= 0 || durationSeconds > maxTransitionSeconds) {
        throw new GltfMorphSkinPntCrossfadeError('durationSeconds must be in (0, maxTransitionSeconds]');
      }
      const interrupted = transition !== undefined;
      const fromIndex = interrupted ? transition!.toAnimationIndex : activeAnimationIndex;
      const sourceSnapshot = interrupted ? cloneSnapshot(lastSnapshot) : undefined;
      const sourceTime = interrupted ? lastSnapshot.clipTimeSeconds : activeLocalStart + (frameTimeSeconds - activeFrameStart);
      const destination = controller.selectClip(animationIndex);
      transition = Object.freeze({
        fromAnimationIndex: fromIndex,
        toAnimationIndex: animationIndex,
        fromClipTimeSeconds: sourceTime,
        toClipTimeSeconds: destination.timeSeconds,
        startFrameTimeSeconds: frameTimeSeconds,
        durationSeconds,
        ...(sourceSnapshot ? { frozenSource: sourceSnapshot } : {}),
      });
      lastFrameTime = frameTimeSeconds;
    };

    const reset = (frameTimeSeconds = 0): GltfMorphSkinPntCrossfadePose => {
      assertLive();
      if (activeAnimationIndex === undefined) throw new GltfMorphSkinPntCrossfadeError('select a clip before reset');
      return selectClip(transition?.toAnimationIndex ?? activeAnimationIndex, frameTimeSeconds);
    };

    return Object.freeze({
      clipCount: controller.clipCount,
      get activeAnimationIndex() { return activeAnimationIndex; },
      selectClip,
      transitionTo,
      sample,
      reset,
      dispose(): void {
        if (disposed) return;
        disposed = true;
        transition = undefined;
        lastSnapshot = undefined;
        poseValidator!.dispose();
        controller.dispose();
      },
    });
  } catch (error) {
    poseValidator?.dispose();
    controller.dispose();
    throw error instanceof Error ? error : new GltfMorphSkinPntCrossfadeError(String(error));
  }
}
