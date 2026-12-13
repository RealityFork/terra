import { AccessorError, readAccessor, type AccessorData } from '../gltf-accessor.ts';
import {
  AnimationSamplingError,
  prepareAnimationSampler,
  type AnimationInterpolation,
  type PreparedAnimationSampler,
} from '../../animation/animation.ts';

export class GltfMorphWeightsAnimationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfMorphWeightsAnimationError';
  }
}

export interface GltfMorphWeightsAnimationSelection {
  readonly animationIndex: number;
  readonly nodeIndex: number;
  readonly meshIndex: number;
}

export interface PreparedGltfMorphWeightsChannel {
  readonly animationIndex: number;
  readonly channelIndex: number;
  readonly samplerIndex: number;
  readonly nodeIndex: number;
  readonly meshIndex: number;
  readonly targetCount: number;
  /** Absolute first input key time in the source animation. */
  readonly startTime: number;
  /** Absolute final input key time in the source animation. */
  readonly duration: number;
  /** Clamped sample of the selected glTF channel, returned as fresh Float32 weights. */
  sample(timeSeconds: number): Float32Array;
}

type JsonRecord = Record<string, unknown>;
const own = (object: JsonRecord, key: string): boolean => Object.prototype.hasOwnProperty.call(object, key);

function record(value: unknown, label: string): JsonRecord {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new GltfMorphWeightsAnimationError(`${label} must be an object`);
  }
  return value as JsonRecord;
}
function array(value: unknown, label: string): unknown[] {
  if (!Array.isArray(value)) throw new GltfMorphWeightsAnimationError(`${label} must be an array`);
  return value;
}
function index(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    throw new GltfMorphWeightsAnimationError(`${label} must be a non-negative safe integer index`);
  }
  return value;
}
function rejectExtensions(object: JsonRecord, label: string): void {
  if (own(object, 'extensions')) throw new GltfMorphWeightsAnimationError(`${label} extensions are not supported`);
}

function readMorphTargetCount(document: unknown, meshIndex: number): number {
  const doc = record(document, 'glTF document');
  const meshes = array(doc.meshes, 'glTF meshes');
  const mesh = record(meshes[meshIndex], `meshes[${meshIndex}]`);
  const primitives = array(mesh.primitives, `meshes[${meshIndex}].primitives`);
  if (primitives.length === 0) throw new GltfMorphWeightsAnimationError(`mesh ${meshIndex} has no primitives`);
  let targetCount: number | undefined;
  primitives.forEach((primitiveValue, primitiveIndex) => {
    const primitive = record(primitiveValue, `mesh ${meshIndex} primitive ${primitiveIndex}`);
    const targets = primitive.targets === undefined ? [] : array(primitive.targets, `mesh ${meshIndex} primitive ${primitiveIndex} targets`);
    if (targetCount === undefined) targetCount = targets.length;
    else if (targets.length !== targetCount) {
      throw new GltfMorphWeightsAnimationError(`mesh ${meshIndex} primitives disagree on morph target count`);
    }
  });
  if (targetCount === undefined || targetCount < 1) {
    throw new GltfMorphWeightsAnimationError(`mesh ${meshIndex} has no morph targets for a weights channel`);
  }
  return targetCount;
}

function validateNoByteStride(document: unknown, accessorIndex: number, label: string): void {
  const doc = record(document, 'glTF document');
  const accessors = array(doc.accessors, 'glTF accessors');
  const accessor = record(accessors[accessorIndex], `accessors[${accessorIndex}]`);
  if (accessor.bufferView === undefined) return;
  const viewIndex = index(accessor.bufferView, `accessors[${accessorIndex}].bufferView`);
  const views = array(doc.bufferViews, 'glTF bufferViews');
  const view = record(views[viewIndex], `bufferViews[${viewIndex}]`);
  if (own(view, 'byteStride')) {
    throw new GltfMorphWeightsAnimationError(`${label} accessor bufferView must not define byteStride`);
  }
}

function readAccessorData(
  document: unknown,
  buffers: readonly Uint8Array[],
  accessorIndex: number,
  label: string,
): AccessorData {
  try {
    return readAccessor(document, buffers, accessorIndex);
  } catch (error) {
    if (error instanceof AccessorError) throw new GltfMorphWeightsAnimationError(`${label}: ${error.message}`);
    throw error;
  }
}

function validateScalarFloat(data: AccessorData, label: string): void {
  if (data.type !== 'SCALAR' || data.componentType !== 5126 || data.normalized) {
    throw new GltfMorphWeightsAnimationError(`${label} must be a non-normalized FLOAT SCALAR accessor`);
  }
}

function validateWeightsOutput(data: AccessorData): void {
  if (data.type !== 'SCALAR') {
    throw new GltfMorphWeightsAnimationError('animation output must be a SCALAR accessor');
  }
  const isFloat = data.componentType === 5126 && !data.normalized;
  const isNormalizedInteger = data.normalized &&
    (data.componentType === 5120 || data.componentType === 5121 ||
      data.componentType === 5122 || data.componentType === 5123);
  if (!isFloat && !isNormalizedInteger) {
    throw new GltfMorphWeightsAnimationError(
      'animation output must be FLOAT or normalized BYTE/UNSIGNED_BYTE/SHORT/UNSIGNED_SHORT SCALAR',
    );
  }
}

function validateInputBounds(document: unknown, accessorIndex: number, input: AccessorData): void {
  const doc = record(document, 'glTF document');
  const accessors = array(doc.accessors, 'glTF accessors');
  const accessor = record(accessors[accessorIndex], `accessors[${accessorIndex}]`);
  if (!Array.isArray(accessor.min) || accessor.min.length !== 1 ||
      !Array.isArray(accessor.max) || accessor.max.length !== 1) {
    throw new GltfMorphWeightsAnimationError(`animation input accessor ${accessorIndex} requires scalar min and max`);
  }
  const declaredMin = accessor.min[0];
  const declaredMax = accessor.max[0];
  if (typeof declaredMin !== 'number' || !Number.isFinite(declaredMin) ||
      typeof declaredMax !== 'number' || !Number.isFinite(declaredMax) ||
      !Number.isFinite(Math.fround(declaredMin)) || !Number.isFinite(Math.fround(declaredMax))) {
    throw new GltfMorphWeightsAnimationError(`animation input accessor ${accessorIndex} min/max must be finite FLOAT values`);
  }
  let actualMin = Infinity;
  let actualMax = -Infinity;
  for (const time of input.values) {
    if (!Number.isFinite(time) || !Number.isFinite(Math.fround(time))) {
      throw new GltfMorphWeightsAnimationError(`animation input accessor ${accessorIndex} contains non-finite time`);
    }
    actualMin = Math.min(actualMin, time);
    actualMax = Math.max(actualMax, time);
  }
  if (Math.fround(declaredMin) !== Math.fround(actualMin) || Math.fround(declaredMax) !== Math.fround(actualMax)) {
    throw new GltfMorphWeightsAnimationError(`animation input accessor ${accessorIndex} min/max do not match its times`);
  }
}

/**
 * Prepare one selected glTF weights channel for a mesh instance. The output is a
 * callable wrapper around Terra's reusable sampler and returns targetCount
 * Float32 weights at a requested time.
 *
 * This does not apply weights to a scene, play clips, animate a viewer, or
 * update GPU buffers. Only one unambiguous weights channel targeting the
 * selected node is supported. Input must be a tightly packed FLOAT SCALAR
 * accessor; output must be a tightly packed FLOAT or normalized integer SCALAR
 * accessor. Output scalar count is keyCount * targetCount (times three for
 * CUBICSPLINE's in/value/out tuples).
 */
export function prepareGltfMorphWeightsChannel(
  document: unknown,
  buffers: readonly Uint8Array[],
  selection: GltfMorphWeightsAnimationSelection,
): PreparedGltfMorphWeightsChannel {
  if (!Array.isArray(buffers) || buffers.some((buffer) => !(buffer instanceof Uint8Array))) {
    throw new GltfMorphWeightsAnimationError('buffers must contain resolved Uint8Array data');
  }
  const animationIndex = index(selection?.animationIndex, 'animationIndex');
  const nodeIndex = index(selection?.nodeIndex, 'nodeIndex');
  const meshIndex = index(selection?.meshIndex, 'meshIndex');
  const doc = record(document, 'glTF document');
  const nodes = array(doc.nodes, 'glTF nodes');
  const selectedNode = record(nodes[nodeIndex], `nodes[${nodeIndex}]`);
  if (index(selectedNode.mesh, `node ${nodeIndex} mesh`) !== meshIndex) {
    throw new GltfMorphWeightsAnimationError(`node ${nodeIndex} does not reference selected mesh ${meshIndex}`);
  }
  const targetCount = readMorphTargetCount(document, meshIndex);

  const animations = array(doc.animations, 'glTF animations');
  const animation = record(animations[animationIndex], `animations[${animationIndex}]`);
  rejectExtensions(animation, `animations[${animationIndex}]`);
  const samplers = array(animation.samplers, `animations[${animationIndex}].samplers`);
  const channels = array(animation.channels, `animations[${animationIndex}].channels`);
  const candidates: Array<{ channelIndex: number; samplerIndex: number }> = [];
  channels.forEach((channelValue, channelIndex) => {
    const channel = record(channelValue, `animation ${animationIndex} channel ${channelIndex}`);
    rejectExtensions(channel, `channel ${channelIndex}`);
    const target = record(channel.target, `channel ${channelIndex} target`);
    rejectExtensions(target, `channel ${channelIndex} target`);
    const path = target.path;
    if (path !== 'translation' && path !== 'rotation' && path !== 'scale' && path !== 'weights') {
      throw new GltfMorphWeightsAnimationError(`channel ${channelIndex} has unsupported target path ${String(path)}`);
    }
    if (target.node === undefined) return;
    const targetNode = index(target.node, `channel ${channelIndex} target node`);
    if (targetNode === nodeIndex && path === 'weights') {
      candidates.push({
        channelIndex,
        samplerIndex: index(channel.sampler, `channel ${channelIndex} sampler`),
      });
    }
  });
  if (candidates.length === 0) {
    throw new GltfMorphWeightsAnimationError(`animation ${animationIndex} has no weights channel for node ${nodeIndex}`);
  }
  if (candidates.length > 1) {
    throw new GltfMorphWeightsAnimationError(`animation ${animationIndex} has multiple conflicting weights channels for node ${nodeIndex}`);
  }
  const selected = candidates[0]!;
  const samplerValue = samplers[selected.samplerIndex];
  if (samplerValue === undefined) throw new GltfMorphWeightsAnimationError(`channel ${selected.channelIndex} references missing sampler ${selected.samplerIndex}`);
  const sampler = record(samplerValue, `samplers[${selected.samplerIndex}]`);
  rejectExtensions(sampler, `sampler ${selected.samplerIndex}`);
  const interpolationValue = sampler.interpolation ?? 'LINEAR';
  if (interpolationValue !== 'STEP' && interpolationValue !== 'LINEAR' && interpolationValue !== 'CUBICSPLINE') {
    throw new GltfMorphWeightsAnimationError(`sampler ${selected.samplerIndex} has unsupported interpolation ${String(interpolationValue)}`);
  }
  const interpolation = interpolationValue as AnimationInterpolation;
  const inputIndex = index(sampler.input, `sampler ${selected.samplerIndex} input`);
  const outputIndex = index(sampler.output, `sampler ${selected.samplerIndex} output`);
  const input = readAccessorData(document, buffers, inputIndex, `sampler ${selected.samplerIndex} input`);
  const output = readAccessorData(document, buffers, outputIndex, `sampler ${selected.samplerIndex} output`);
  validateNoByteStride(document, inputIndex, 'animation input');
  validateNoByteStride(document, outputIndex, 'animation output');
  validateScalarFloat(input, 'animation input');
  validateWeightsOutput(output);
  validateInputBounds(document, inputIndex, input);
  const expectedOutputCount = input.count * targetCount * (interpolation === 'CUBICSPLINE' ? 3 : 1);
  if (!Number.isSafeInteger(expectedOutputCount) || output.count !== expectedOutputCount) {
    throw new GltfMorphWeightsAnimationError(
      `weights output accessor count must be ${expectedOutputCount} for ${input.count} keys, ${targetCount} targets and ${interpolation}`,
    );
  }

  let prepared: PreparedAnimationSampler;
  try {
    prepared = prepareAnimationSampler({
      input: input.values,
      output: output.values,
      interpolation,
      targetPath: 'weights',
      weightsCount: targetCount,
    });
  } catch (error) {
    if (error instanceof AnimationSamplingError) {
      throw new GltfMorphWeightsAnimationError(`sampler ${selected.samplerIndex}: ${error.message}`);
    }
    throw error;
  }
  const duration = input.values[input.count - 1]!;
  return Object.freeze({
    animationIndex,
    channelIndex: selected.channelIndex,
    samplerIndex: selected.samplerIndex,
    nodeIndex,
    meshIndex,
    targetCount,
    startTime: input.values[0]!,
    duration,
    sample(timeSeconds: number): Float32Array {
      let weights: Float32Array;
      try {
        weights = prepared.sample(timeSeconds);
      } catch (error) {
        if (error instanceof AnimationSamplingError) throw new GltfMorphWeightsAnimationError(error.message);
        throw error;
      }
      for (let target = 0; target < weights.length; target += 1) {
        if (!Number.isFinite(weights[target])) {
          throw new GltfMorphWeightsAnimationError(`sampled weight ${target} is not a finite Float32 value`);
        }
      }
      return weights;
    },
  });
}

/**
 * Loop a prepared morph weights channel over its own key interval. The source
 * animation time remains absolute, while elapsed viewer time starts at the
 * channel's first key and wraps exactly at its last key.
 */
export function sampleLoopedGltfMorphWeightsChannel(
  channel: PreparedGltfMorphWeightsChannel,
  elapsedSeconds: number,
): Float32Array {
  if (!Number.isFinite(elapsedSeconds)) {
    throw new GltfMorphWeightsAnimationError('elapsedSeconds must be finite to loop a weights channel');
  }
  const span = channel.duration - channel.startTime;
  if (!Number.isFinite(span) || span <= 0) {
    throw new GltfMorphWeightsAnimationError('weights channel must have a positive key interval to loop');
  }
  const remainder = elapsedSeconds % span;
  const offset = remainder < 0 ? remainder + span : remainder;
  return channel.sample(channel.startTime + offset);
}
