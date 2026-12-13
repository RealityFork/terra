/**
 * Independent glTF animation sampler for already-decoded accessor values.
 *
 * Inputs and outputs are tightly packed component arrays. For ordinary
 * interpolation each key contributes one value tuple. For CUBICSPLINE each
 * key contributes three tuples in glTF order: in tangent, value, out tangent.
 * A weights channel is backed by the glTF SCALAR output accessor, with
 * weightsCount consecutive scalar components per key (or per cubic tuple).
 *
 * This module samples channel values only. It does not apply animation to a
 * scene graph, resolve nodes, evaluate morph targets, or implement skinning.
 */

export type AnimationInterpolation = 'STEP' | 'LINEAR' | 'CUBICSPLINE';
export type AnimationTargetPath = 'translation' | 'rotation' | 'scale' | 'weights';

export interface AnimationSampler {
  /** Decoded glTF input accessor: one finite, strictly increasing time per key. */
  readonly input: ArrayLike<number>;
  /** Decoded glTF output accessor components, tightly packed as described above. */
  readonly output: ArrayLike<number>;
  /** glTF default is LINEAR. */
  readonly interpolation?: AnimationInterpolation;
  /** Channel target path determines the value tuple width. */
  readonly targetPath: AnimationTargetPath;
  /** Required for weights; number of scalar morph weights in each key value. */
  readonly weightsCount?: number;
}

export class AnimationSamplingError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'AnimationSamplingError';
  }
}

/** Reusable interface for a validated, privately copied animation channel. */
export interface PreparedAnimationSampler {
  /** Samples this channel without rescanning its key or component arrays. */
  sample(timeSeconds: number): Float32Array;
}

/**
 * Validates and snapshots a sampler once for repeated sampling.
 *
 * The returned object keeps private copies of the input and output arrays, so
 * later mutations to the caller's sampler cannot change sampled results.
 */
export function prepareAnimationSampler(sampler: AnimationSampler): PreparedAnimationSampler {
  validateSampler(sampler);
  const snapshot: AnimationSampler = {
    input: Float64Array.from(sampler.input),
    output: Float64Array.from(sampler.output),
    interpolation: sampler.interpolation ?? 'LINEAR',
    targetPath: sampler.targetPath,
    ...(sampler.weightsCount === undefined ? {} : { weightsCount: sampler.weightsCount }),
  };
  return Object.freeze({
    sample(timeSeconds: number): Float32Array {
      return sampleValidated(snapshot, timeSeconds);
    },
  });
}

/**
 * Samples one glTF animation sampler at timeSeconds. This compatibility
 * function validates on every call; use prepareAnimationSampler for repeated
 * sampling of the same channel.
 */
export function sampleAnimationSampler(
  sampler: AnimationSampler,
  timeSeconds: number,
): Float32Array {
  validateSampler(sampler);
  return sampleValidated(sampler, timeSeconds);
}

function sampleValidated(sampler: AnimationSampler, timeSeconds: number): Float32Array {
  if (!Number.isFinite(timeSeconds)) {
    throw new AnimationSamplingError('sample time must be finite');
  }

  const interpolation = sampler.interpolation ?? 'LINEAR';
  const width = valueWidth(sampler);
  const keyCount = sampler.input.length;
  const stride = width * (interpolation === 'CUBICSPLINE' ? 3 : 1);
  const rotation = sampler.targetPath === 'rotation';

  if (keyCount === 1 || timeSeconds <= sampler.input[0]!) {
    return readValue(sampler, 0, width, interpolation, rotation);
  }
  if (timeSeconds >= sampler.input[keyCount - 1]!) {
    return readValue(sampler, keyCount - 1, width, interpolation, rotation);
  }

  const right = upperBound(sampler.input, timeSeconds);
  const left = right - 1;
  const t0 = sampler.input[left]!;
  const t1 = sampler.input[right]!;
  const duration = t1 - t0;
  const amount = (timeSeconds - t0) / duration;

  if (interpolation === 'STEP') {
    return readValue(sampler, left, width, interpolation, rotation);
  }

  if (interpolation === 'LINEAR') {
    const a = readValue(sampler, left, width, interpolation, rotation);
    const b = readValue(sampler, right, width, interpolation, rotation);
    if (rotation) {
      return slerpAnimationRotation(a, b, amount);
    }
    const result = new Float32Array(width);
    for (let component = 0; component < width; component += 1) {
      writeFiniteFloat32(
        result,
        component,
        a[component]! + (b[component]! - a[component]!) * amount,
      );
    }
    return result;
  }

  const leftBase = left * stride;
  const rightBase = right * stride;
  const result = new Float32Array(width);
  const t2 = amount * amount;
  const t3 = t2 * amount;
  const h00 = 2 * t3 - 3 * t2 + 1;
  const h10 = t3 - 2 * t2 + amount;
  const h01 = -2 * t3 + 3 * t2;
  const h11 = t3 - t2;

  for (let component = 0; component < width; component += 1) {
    const outTangent = sampler.output[leftBase + 2 * width + component]!;
    const startValue = sampler.output[leftBase + width + component]!;
    const endValue = sampler.output[rightBase + width + component]!;
    const inTangent = sampler.output[rightBase + component]!;
    writeFiniteFloat32(
      result,
      component,
      h00 * startValue +
        h10 * duration * outTangent +
        h01 * endValue +
        h11 * duration * inTangent,
    );
  }

  return rotation ? normalizeQuaternion(result) : result;
}

function validateSampler(sampler: AnimationSampler): void {
  if (sampler === null || typeof sampler !== 'object') {
    throw new AnimationSamplingError('sampler must be an object');
  }
  if (!isArrayLike(sampler.input) || !isArrayLike(sampler.output)) {
    throw new AnimationSamplingError('sampler input and output must be array-like numeric values');
  }
  if (sampler.targetPath !== 'translation' && sampler.targetPath !== 'rotation' &&
      sampler.targetPath !== 'scale' && sampler.targetPath !== 'weights') {
    throw new AnimationSamplingError(`unsupported animation target path: ${String(sampler.targetPath)}`);
  }
  const interpolation = sampler.interpolation ?? 'LINEAR';
  if (interpolation !== 'STEP' && interpolation !== 'LINEAR' && interpolation !== 'CUBICSPLINE') {
    throw new AnimationSamplingError(`unsupported animation interpolation: ${String(interpolation)}`);
  }
  if (sampler.input.length === 0) {
    throw new AnimationSamplingError('sampler input must contain at least one key time');
  }
  if (interpolation === 'CUBICSPLINE' && sampler.input.length < 2) {
    throw new AnimationSamplingError('CUBICSPLINE samplers require at least two key times');
  }

  let previous = -Infinity;
  for (let index = 0; index < sampler.input.length; index += 1) {
    const time = sampler.input[index];
    if (typeof time !== 'number' || !Number.isFinite(time)) {
      throw new AnimationSamplingError(`sampler input time ${index} must be finite`);
    }
    if (time < 0) {
      throw new AnimationSamplingError('sampler input times must be non-negative');
    }
    if (time <= previous) {
      throw new AnimationSamplingError('sampler input times must be strictly increasing');
    }
    previous = time;
  }

  const width = valueWidth(sampler);
  const cubicFactor = interpolation === 'CUBICSPLINE' ? 3 : 1;
  const expectedLength = sampler.input.length * width * cubicFactor;
  if (!Number.isSafeInteger(expectedLength) || sampler.output.length !== expectedLength) {
    throw new AnimationSamplingError(
      `sampler output must contain exactly ${expectedLength} components for ${sampler.input.length} keys`,
    );
  }
  for (let index = 0; index < sampler.output.length; index += 1) {
    const value = sampler.output[index];
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      throw new AnimationSamplingError(`sampler output component ${index} must be finite`);
    }
  }
}

function isArrayLike(value: unknown): value is ArrayLike<number> {
  return typeof value === 'object' && value !== null &&
    'length' in value && typeof (value as { length?: unknown }).length === 'number' &&
    Number.isSafeInteger((value as { length: number }).length) &&
    (value as { length: number }).length >= 0;
}

function valueWidth(sampler: AnimationSampler): number {
  if (sampler.targetPath === 'weights') {
    if (!Number.isSafeInteger(sampler.weightsCount) || sampler.weightsCount! < 1) {
      throw new AnimationSamplingError('weights channels require a positive integer weightsCount');
    }
    return sampler.weightsCount!;
  }
  if (sampler.weightsCount !== undefined) {
    throw new AnimationSamplingError('weightsCount is only valid for weights channels');
  }
  return sampler.targetPath === 'rotation' ? 4 : 3;
}

function upperBound(values: ArrayLike<number>, target: number): number {
  let low = 0;
  let high = values.length;
  while (low < high) {
    const middle = low + Math.floor((high - low) / 2);
    if (values[middle]! <= target) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  return low;
}

function readValue(
  sampler: AnimationSampler,
  key: number,
  width: number,
  interpolation: AnimationInterpolation,
  rotation: boolean,
): Float32Array {
  const base = key * width * (interpolation === 'CUBICSPLINE' ? 3 : 1) +
    (interpolation === 'CUBICSPLINE' ? width : 0);
  const value = new Float32Array(width);
  for (let component = 0; component < width; component += 1) {
    writeFiniteFloat32(value, component, sampler.output[base + component]!);
  }
  return rotation ? normalizeQuaternion(value) : value;
}

function writeFiniteFloat32(target: Float32Array, index: number, value: number): void {
  if (!Number.isFinite(Math.fround(value))) {
    throw new AnimationSamplingError(`sampled component ${index} exceeds the finite FLOAT range`);
  }
  target[index] = value;
}

function normalizeQuaternion(value: ArrayLike<number>): Float32Array {
  const length = Math.hypot(value[0]!, value[1]!, value[2]!, value[3]!);
  if (!(length > 0) || !Number.isFinite(length)) {
    throw new AnimationSamplingError('rotation quaternion must have non-zero finite length');
  }
  return new Float32Array([
    value[0]! / length,
    value[1]! / length,
    value[2]! / length,
    value[3]! / length,
  ]);
}

/** Interpolates normalized orientations along the shorter quaternion arc. */
export function slerpAnimationRotation(
  aValue: ArrayLike<number>, bValue: ArrayLike<number>, amount: number,
): Float32Array {
  const a = normalizeQuaternion(aValue);
  let b = normalizeQuaternion(bValue);
  let dot = a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]! + a[3]! * b[3]!;

  // q and -q encode the same orientation; flipping b selects the shorter arc.
  if (dot < 0) {
    b = new Float32Array([-b[0]!, -b[1]!, -b[2]!, -b[3]!]);
    dot = -dot;
  }
  dot = Math.min(1, Math.max(-1, dot));

  if (dot > 0.9995) {
    const near = new Float32Array([
      a[0]! + amount * (b[0]! - a[0]!),
      a[1]! + amount * (b[1]! - a[1]!),
      a[2]! + amount * (b[2]! - a[2]!),
      a[3]! + amount * (b[3]! - a[3]!),
    ]);
    return normalizeQuaternion(near);
  }

  const angle = Math.acos(dot);
  const sinAngle = Math.sin(angle);
  const scaleA = Math.sin((1 - amount) * angle) / sinAngle;
  const scaleB = Math.sin(amount * angle) / sinAngle;
  return normalizeQuaternion(new Float32Array([
    scaleA * a[0]! + scaleB * b[0]!,
    scaleA * a[1]! + scaleB * b[1]!,
    scaleA * a[2]! + scaleB * b[2]!,
    scaleA * a[3]! + scaleB * b[3]!,
  ]));
}
