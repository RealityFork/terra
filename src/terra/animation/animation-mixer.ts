import { composeTRS, normalizeRotation, readSample, readVector } from './animation-player.ts';
import { slerpAnimationRotation, type AnimationTargetPath, type PreparedAnimationSampler } from './animation.ts';
import { Node } from '../scene/scene-graph.ts';

export interface AnimationMixerTarget {
  readonly node: Node;
  readonly translation?: ArrayLike<number>;
  readonly rotation?: ArrayLike<number>;
  readonly scale?: ArrayLike<number>;
  /** Base glTF weights for this node, required if any clip animates its weights. */
  readonly weights?: ArrayLike<number>;
}

export interface AnimationMixerChannel {
  readonly node: Node;
  readonly targetPath: AnimationTargetPath;
  readonly sampler: PreparedAnimationSampler;
}

export interface AnimationMixerClip {
  readonly clipIndex: number;
  /** First and last source key times, in seconds. */
  readonly startTime: number;
  readonly endTime: number;
  readonly channels: readonly AnimationMixerChannel[];
}

export interface AnimationMixerLayer {
  readonly clipIndex: number;
  /** Time from the first source key, in seconds. */
  readonly elapsedSeconds: number;
  /** Contribution in [0, 1]. Totals above one are normalized. */
  readonly weight: number;
  readonly loop?: boolean;
}

export interface AnimationMixerPose {
  readonly node: Node;
  /** Present when at least one configured clip targets this node's TRS. */
  readonly localMatrix?: Float32Array;
  /** Present when at least one configured clip targets this node's morph weights. */
  readonly weights?: Float32Array;
}

export class AnimationMixerError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'AnimationMixerError';
  }
}

type Sample = PreparedAnimationSampler['sample'];
type TargetChannels = Map<AnimationTargetPath, Sample>;
type NodeChannels = Map<Node, TargetChannels>;

interface BoundTarget {
  readonly node: Node;
  readonly base: Record<AnimationTargetPath, Float64Array>;
  readonly paths: Set<AnimationTargetPath>;
}

interface BoundClip {
  readonly startTime: number;
  readonly endTime: number;
  readonly channels: NodeChannels;
}

interface ActiveLayer {
  readonly clip: BoundClip;
  readonly time: number;
  readonly weight: number;
}

/**
 * Evaluates independently timed clips into reusable scene-graph and morph poses.
 * A layer contributes the base value on any path it leaves unkeyed. Remaining
 * weight below one also comes from the base pose. Rotations are folded in layer
 * order using shortest-arc slerp. Sampling leaves all scene state untouched.
 */
export class AnimationMixer {
  private readonly targets: readonly BoundTarget[];
  private readonly clips = new Map<number, BoundClip>();

  constructor(targets: readonly AnimationMixerTarget[], clips: readonly AnimationMixerClip[]) {
    const bindings = new Map<Node, BoundTarget>();
    for (const target of targets) {
      if (!(target.node instanceof Node) || bindings.has(target.node)) {
        throw new AnimationMixerError('mixer targets require unique scene graph nodes');
      }
      const { weights } = target;
      const weightCount = weights?.length ?? 0;
      if (!Number.isSafeInteger(weightCount) || weightCount < 0) {
        throw new AnimationMixerError('base weights must have a non-negative integer component count');
      }
      bindings.set(target.node, {
        node: target.node,
        base: {
          translation: readVector(target.translation, [0, 0, 0], 'translation'),
          rotation: normalizeRotation(readVector(target.rotation, [0, 0, 0, 1], 'rotation')),
          scale: readVector(target.scale, [1, 1, 1], 'scale'),
          weights: weights === undefined ? new Float64Array(0) : readSample(weights, weightCount, 'weights'),
        },
        paths: new Set(),
      });
    }

    for (const clip of clips) {
      const { clipIndex, startTime, endTime } = clip;
      if (!Number.isSafeInteger(clipIndex) || clipIndex < 0 || this.clips.has(clipIndex)) {
        throw new AnimationMixerError('clip indices must be unique non-negative integers');
      }
      if (!Number.isFinite(startTime) || !Number.isFinite(endTime) || startTime < 0 || endTime < startTime) {
        throw new AnimationMixerError('clip time bounds must be finite, non-negative, and ordered');
      }
      const channels: NodeChannels = new Map();
      for (const { node, targetPath, sampler } of clip.channels) {
        const target = bindings.get(node);
        if (!target || !Object.hasOwn(target.base, targetPath) || target.base[targetPath].length === 0) {
          throw new AnimationMixerError('each channel requires a bound target and base values for its path');
        }
        if (typeof sampler?.sample !== 'function') {
          throw new AnimationMixerError('each mixer channel requires a prepared sampler');
        }
        let nodeChannels = channels.get(node);
        if (!nodeChannels) {
          nodeChannels = new Map();
          channels.set(node, nodeChannels);
        }
        if (nodeChannels.has(targetPath)) {
          throw new AnimationMixerError('a clip can drive each node path only once');
        }
        nodeChannels.set(targetPath, sampler.sample.bind(sampler));
        target.paths.add(targetPath);
      }
      this.clips.set(clipIndex, { startTime, endTime, channels });
    }

    this.targets = [...bindings.values()].filter(target => target.paths.size > 0);
  }

  /** Samples a weighted clip mix and returns fresh matrices and weights. */
  sample(layers: readonly AnimationMixerLayer[]): readonly AnimationMixerPose[] {
    const active = this.bindLayers(layers);
    return this.targets.map(target => this.sampleTarget(target, active));
  }

  /**
   * Blends between two independently evaluated mixes in channel space.
   * Progress uses smoothstep for zero slope at the start and end of the fade.
   */
  sampleCrossfade(
    from: readonly AnimationMixerLayer[],
    to: readonly AnimationMixerLayer[],
    progress: number,
  ): readonly AnimationMixerPose[] {
    if (!Number.isFinite(progress) || progress < 0 || progress > 1) {
      throw new AnimationMixerError('crossfade progress must be in [0, 1]');
    }
    const start = this.bindLayers(from);
    const end = this.bindLayers(to);
    const amount = progress * progress * (3 - 2 * progress);
    if (amount === 0 || amount === 1) {
      const active = amount === 0 ? start : end;
      return this.targets.map(target => this.sampleTarget(target, active));
    }
    return this.targets.map(target => this.sampleTarget(target, start, { layers: end, amount }));
  }

  private bindLayers(layers: readonly AnimationMixerLayer[]): readonly ActiveLayer[] {
    const active: ActiveLayer[] = [];
    let totalWeight = 0;
    for (const { clipIndex, elapsedSeconds, weight, loop = false } of layers) {
      const clip = this.clips.get(clipIndex);
      if (!clip) throw new AnimationMixerError('layer references an unknown clip index');
      if (!Number.isFinite(elapsedSeconds) || elapsedSeconds < 0 || typeof loop !== 'boolean') {
        throw new AnimationMixerError('layer time must be finite and non-negative and loop must be boolean');
      }
      if (!Number.isFinite(weight) || weight < 0 || weight > 1) {
        throw new AnimationMixerError('layer weight must be in [0, 1]');
      }
      if (weight === 0) continue;
      const span = clip.endTime - clip.startTime;
      const elapsed = loop && span > 0 ? elapsedSeconds % span : Math.min(elapsedSeconds, span);
      active.push({ clip, weight, time: clip.startTime + elapsed });
      totalWeight += weight;
    }
    return totalWeight > 1
      ? active.map(layer => ({ ...layer, weight: layer.weight / totalWeight }))
      : active;
  }

  private sampleTarget(
    target: BoundTarget,
    layers: readonly ActiveLayer[],
    fade?: { readonly layers: readonly ActiveLayer[]; readonly amount: number },
  ): AnimationMixerPose {
    const values: Record<AnimationTargetPath, ArrayLike<number>> = { ...target.base };
    for (const path of target.paths) {
      const from = this.samplePath(target, path, layers);
      values[path] = fade ? blendPath(path, from, this.samplePath(target, path, fade.layers), fade.amount) : from;
    }
    const { translation, rotation, scale, weights } = values;
    const hasTrs = target.paths.has('translation') || target.paths.has('rotation') || target.paths.has('scale');
    return {
      node: target.node,
      ...(hasTrs ? { localMatrix: checkedFloat32(composeTRS(translation, rotation, scale), 'local transform') } : {}),
      ...(target.paths.has('weights') ? { weights: checkedFloat32(Float32Array.from(weights), 'morph weights') } : {}),
    };
  }

  private samplePath(target: BoundTarget, path: AnimationTargetPath, layers: readonly ActiveLayer[]): ArrayLike<number> {
    const tracks = [];
    let weightSum = 0;
    for (const layer of layers) {
      const sample = layer.clip.channels.get(target.node)?.get(path);
      if (sample) {
        tracks.push({ sample, time: layer.time, weight: layer.weight });
        weightSum += layer.weight;
      }
    }

    const base = target.base[path];
    let value: ArrayLike<number> = base;
    let accumulated = Math.max(0, 1 - weightSum);
    for (const track of tracks) {
      const sampled = readSample(track.sample(track.time), base.length, path);
      const next = path === 'rotation' ? normalizeRotation(sampled) : sampled;
      accumulated += track.weight;
      const amount = track.weight / accumulated;
      value = amount === 1 ? next : blendPath(path, value, next, amount);
    }
    return value;
  }
}

function blendPath(
  path: AnimationTargetPath,
  a: ArrayLike<number>,
  b: ArrayLike<number>,
  amount: number,
): ArrayLike<number> {
  if (path === 'rotation') return slerpAnimationRotation(a, b, amount);
  return Float64Array.from(a, (value, index) => value * (1 - amount) + b[index]! * amount);
}

function checkedFloat32(values: Float32Array, label: string): Float32Array {
  if (!values.every(Number.isFinite)) throw new AnimationMixerError(label + ' exceeds the finite FLOAT range');
  return values;
}
