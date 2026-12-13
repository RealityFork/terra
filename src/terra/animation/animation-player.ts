import { Node } from '../scene/scene-graph.ts';
import type { AnimationTargetPath, PreparedAnimationSampler } from './animation.ts';

/** A prepared channel paired with the transform property it drives. */
export interface AnimationPlayerChannel {
  readonly targetPath: AnimationTargetPath;
  readonly sampler: PreparedAnimationSampler;
}

type BoundAnimationChannel = {
  readonly targetPath: 'translation' | 'rotation' | 'scale';
  readonly sample: (timeSeconds: number) => ArrayLike<number>;
};

export interface AnimationPlayerOptions {
  readonly node: Node;
  /** Base glTF node translation; defaults to [0, 0, 0]. */
  readonly translation?: ArrayLike<number>;
  /** Base glTF node quaternion in [x, y, z, w] order; defaults to identity. */
  readonly rotation?: ArrayLike<number>;
  /** Base glTF node scale; defaults to [1, 1, 1]. */
  readonly scale?: ArrayLike<number>;
  readonly channels: readonly AnimationPlayerChannel[];
}

export class AnimationPlayerError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'AnimationPlayerError';
  }
}

/**
 * Applies prepared glTF TRS channels to one scene-graph node.
 *
 * Each update rebuilds the local matrix from the captured base TRS, so repeated
 * updates never accumulate transforms. This player handles translation,
 * rotation, and scale channels only; weights channels are rejected.
 */
export class AnimationPlayer {
  private readonly node: Node;
  private readonly baseTranslation: Float64Array;
  private readonly baseRotation: Float64Array;
  private readonly baseScale: Float64Array;
  private readonly channels: readonly BoundAnimationChannel[];

  constructor(options: AnimationPlayerOptions) {
    if (options === null || typeof options !== 'object' || !(options.node instanceof Node)) {
      throw new AnimationPlayerError('animation player requires a scene graph Node');
    }
    if (!Array.isArray(options.channels)) {
      throw new AnimationPlayerError('animation player channels must be an array');
    }

    this.node = options.node;
    this.baseTranslation = readVector(options.translation, [0, 0, 0], 'translation');
    this.baseRotation = normalizeRotation(readVector(options.rotation, [0, 0, 0, 1], 'rotation'));
    this.baseScale = readVector(options.scale, [1, 1, 1], 'scale');

    const seen = new Set<AnimationTargetPath>();
    const channels = options.channels.map((channel) => {
      if (channel === null || typeof channel !== 'object' || channel.sampler === null ||
          typeof channel.sampler !== 'object' || typeof channel.sampler.sample !== 'function') {
        throw new AnimationPlayerError('each animation channel requires a prepared sampler');
      }
      if (channel.targetPath === 'weights') {
        throw new AnimationPlayerError('weights channels are not supported by the TRS animation player');
      }
      if (channel.targetPath !== 'translation' && channel.targetPath !== 'rotation' &&
          channel.targetPath !== 'scale') {
        throw new AnimationPlayerError(`unsupported animation target path: ${String(channel.targetPath)}`);
      }
      if (seen.has(channel.targetPath)) {
        throw new AnimationPlayerError(`conflicting animation channels target ${channel.targetPath}`);
      }
      seen.add(channel.targetPath);
      return Object.freeze({
        targetPath: channel.targetPath,
        sample: channel.sampler.sample.bind(channel.sampler),
      });
    });
    this.channels = channels;
  }

  /** Samples all channels and replaces the node's local matrix for this time. */
  update(timeSeconds: number): this {
    if (!Number.isFinite(timeSeconds)) {
      throw new AnimationPlayerError('animation time must be finite');
    }

    let translation = this.baseTranslation;
    let rotation = this.baseRotation;
    let scale = this.baseScale;

    for (const channel of this.channels) {
      const sampled = channel.sample(timeSeconds);
      switch (channel.targetPath) {
        case 'translation':
          translation = readSample(sampled, 3, 'translation');
          break;
        case 'rotation':
          rotation = normalizeRotation(readSample(sampled, 4, 'rotation'));
          break;
        case 'scale':
          scale = readSample(sampled, 3, 'scale');
          break;
      }
    }

    this.node.setLocalMatrix(composeTRS(translation, rotation, scale));
    return this;
  }
}

export function readVector(
  values: ArrayLike<number> | undefined,
  defaults: readonly number[],
  label: string,
): Float64Array {
  if (values === undefined) {
    return Float64Array.from(defaults);
  }
  return readSample(values, defaults.length, label);
}

export function readSample(values: ArrayLike<number>, expectedLength: number, label: string): Float64Array {
  if (values === null || typeof values !== 'object' ||
      !Number.isSafeInteger(values.length) || values.length !== expectedLength) {
    throw new AnimationPlayerError(`${label} must contain exactly ${expectedLength} components`);
  }
  const result = new Float64Array(expectedLength);
  for (let index = 0; index < expectedLength; index += 1) {
    const value = values[index];
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      throw new AnimationPlayerError(`${label} component ${index} must be finite`);
    }
    result[index] = value;
  }
  return result;
}

export function normalizeRotation(rotation: ArrayLike<number>): Float64Array {
  const length = Math.hypot(rotation[0]!, rotation[1]!, rotation[2]!, rotation[3]!);
  if (!(length > 0) || !Number.isFinite(length)) {
    throw new AnimationPlayerError('rotation quaternion must have non-zero finite length');
  }
  return new Float64Array([
    rotation[0]! / length,
    rotation[1]! / length,
    rotation[2]! / length,
    rotation[3]! / length,
  ]);
}

/** Builds a column-major local transform equivalent to T * R * S. */
export function composeTRS(
  translation: ArrayLike<number>,
  rotation: ArrayLike<number>,
  scale: ArrayLike<number>,
): Float32Array {
  const x = rotation[0]!;
  const y = rotation[1]!;
  const z = rotation[2]!;
  const w = rotation[3]!;
  const xx = x * x;
  const yy = y * y;
  const zz = z * z;
  const xy = x * y;
  const xz = x * z;
  const yz = y * z;
  const wx = w * x;
  const wy = w * y;
  const wz = w * z;
  const sx = scale[0]!;
  const sy = scale[1]!;
  const sz = scale[2]!;

  return new Float32Array([
    (1 - 2 * (yy + zz)) * sx,
    2 * (xy + wz) * sx,
    2 * (xz - wy) * sx,
    0,
    2 * (xy - wz) * sy,
    (1 - 2 * (xx + zz)) * sy,
    2 * (yz + wx) * sy,
    0,
    2 * (xz + wy) * sz,
    2 * (yz - wx) * sz,
    (1 - 2 * (xx + yy)) * sz,
    0,
    translation[0]!,
    translation[1]!,
    translation[2]!,
    1,
  ]);
}
