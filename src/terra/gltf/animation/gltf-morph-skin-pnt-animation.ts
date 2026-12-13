import { AccessorError, readAccessor } from '../gltf-accessor.ts';
import { prepareAnimationSampler, type AnimationInterpolation, type AnimationTargetPath } from '../../animation/animation.ts';
import { mapLoopedGltfAnimationTime } from './gltf-animation.ts';
import { AnimationMixer, type AnimationMixerChannel, type AnimationMixerLayer, type AnimationMixerTarget } from '../../animation/animation-mixer.ts';
import { parseGLB } from '../glb.ts';
import { computeSkinJointMatrices, readGltfSkins } from './gltf-skinning.ts';
import { prepareGltfMorphWeightsChannel, type PreparedGltfMorphWeightsChannel } from './gltf-morph-weights-animation.ts';
import { Node } from '../../scene/scene-graph.ts';
import { createGltfGpuMorphSkinPntPoseValidator, type GltfGpuMorphSkinPntPose } from './gltf-morph-skin-pnt.ts';
import type { PreparedGltfGpuMorphSkinPntPrimitive } from './gltf-morph-skin-pnt-gltf-adapter.ts';

const DEFAULT_MAX_GLB_BYTES = 64 * 1024 * 1024;
const DEFAULT_MAX_NODES = 4096;
const DEFAULT_MAX_CLIPS = 64;
const DEFAULT_MAX_CHANNELS = 256;
const DEFAULT_MAX_ANIMATION_DECODED_BYTES = 64 * 1024 * 1024;

export class GltfMorphSkinPntAnimationError extends Error {
  constructor(message: string) { super(message); this.name = 'GltfMorphSkinPntAnimationError'; }
}
export interface GltfMorphSkinPntSceneControllerOptions {
  readonly maxGlbBytes?: number;
  readonly maxNodes?: number;
  readonly maxClips?: number;
  readonly maxChannelsPerClip?: number;
  /** Aggregate Float32-equivalent input/output sampler bytes copied for all clips. */
  readonly maxAnimationDecodedBytes?: number;
  /** Permit independent weight channels only for these fully covered scene nodes. */
  readonly allowedWeightNodeIndices?: readonly number[];
}
export interface GltfMorphSkinPntScenePose extends GltfGpuMorphSkinPntPose {
  /** Exact logical weight count; unlike the GPU packing this is not padded to four slots. */
  readonly weights: Float32Array;
  readonly targetCount: number;
  readonly animationIndex: number;
  readonly timeSeconds: number;
}
export interface GltfMorphSkinPntSceneController {
  readonly clipCount: number;
  readonly activeAnimationIndex: number | undefined;
  readonly activeClipRange: Readonly<{ startTime: number; endTime: number }> | undefined;
  /** Inspect a clip range without selecting or sampling it. */
  getClipRange(animationIndex: number): Readonly<{ startTime: number; endTime: number }>;
  sample(timeSeconds: number): GltfMorphSkinPntScenePose;
  /** Sample independently timed clip layers into one GPU skinning pose. */
  sampleLayers(layers: readonly AnimationMixerLayer[]): GltfGpuMorphSkinPntPose;
  /** Map elapsed playback on the union of weights and TRS key intervals. */
  loopSourceTime(elapsedSeconds: number): number;
  /** Sample elapsed playback using the union of weights and TRS key intervals. */
  sampleLooped(elapsedSeconds: number): GltfMorphSkinPntScenePose;
  selectClip(animationIndex: number): GltfMorphSkinPntScenePose;
  reset(): GltfMorphSkinPntScenePose;
  getNode(nodeIndex: number): Node | undefined;
  dispose(): void;
}

type Rec = Record<string, unknown>;
type TrsPath = 'translation' | 'rotation' | 'scale';
interface Trs { translation: Float32Array; rotation: Float32Array; scale: Float32Array; }
interface TransformChannel {
  readonly nodeIndex: number;
  readonly path: TrsPath;
  readonly sampler: ReturnType<typeof prepareAnimationSampler>;
  readonly startTime: number;
  readonly endTime: number;
}
interface Clip {
  readonly animationIndex: number;
  readonly weights?: PreparedGltfMorphWeightsChannel;
  readonly channels: readonly TransformChannel[];
  readonly startTime: number;
  readonly endTime: number;
}

function rec(value: unknown, label: string): Rec {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new GltfMorphSkinPntAnimationError(label + ' must be an object');
  }
  return value as Rec;
}
function arr(value: unknown, label: string): unknown[] {
  if (!Array.isArray(value)) throw new GltfMorphSkinPntAnimationError(label + ' must be an array');
  return value;
}
function integer(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    throw new GltfMorphSkinPntAnimationError(label + ' must be a non-negative safe integer');
  }
  return value;
}
function bounded(value: unknown, fallback: number, label: string): number {
  const result = value === undefined ? fallback : value;
  if (typeof result !== 'number' || !Number.isSafeInteger(result) || result < 1) {
    throw new GltfMorphSkinPntAnimationError(label + ' must be a positive safe integer');
  }
  return result;
}
function decodedAccessorBytes(document: Rec, accessorIndex: number, label: string): number {
  const accessor = rec(arr(document.accessors, 'accessors')[accessorIndex], label + ' accessor');
  const count = integer(accessor.count, label + ' accessor count');
  const type = accessor.type;
  const components = type === 'SCALAR' ? 1 : type === 'VEC2' ? 2 : type === 'VEC3' ? 3 : type === 'VEC4' ? 4 :
    type === 'MAT2' ? 4 : type === 'MAT3' ? 9 : type === 'MAT4' ? 16 : 0;
  if (components === 0) throw new GltfMorphSkinPntAnimationError(label + ' accessor type is unsupported');
  const bytes = count * components * 4;
  if (!Number.isSafeInteger(bytes)) throw new GltfMorphSkinPntAnimationError(label + ' decoded size overflows safe integer');
  return bytes;
}
function isSharedBuffer(buffer: ArrayBufferLike): boolean {
  const arrayBufferGetter = Object.getOwnPropertyDescriptor(ArrayBuffer.prototype, 'byteLength')?.get;
  try {
    arrayBufferGetter?.call(buffer);
    return false;
  } catch { /* The ArrayBuffer brand check failed; test the actual buffer prototype getter below. */ }
  let prototype: object | null = Object.getPrototypeOf(buffer) as object | null;
  while (prototype) {
    const getter = Object.getOwnPropertyDescriptor(prototype, 'byteLength')?.get;
    if (getter) {
      try { getter.call(buffer); return true; } catch { /* Keep searching the prototype chain. */ }
    }
    prototype = Object.getPrototypeOf(prototype) as object | null;
  }
  return false;
}
function rejectExtensions(value: Rec, label: string): void {
  if (Object.prototype.hasOwnProperty.call(value, 'extensions')) {
    throw new GltfMorphSkinPntAnimationError(label + ' extensions are unsupported');
  }
}
function f32(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
    throw new GltfMorphSkinPntAnimationError(label + ' must be a finite FLOAT value');
  }
  return Math.fround(value);
}
function tuple(value: unknown, width: number, defaults: readonly number[], label: string): Float32Array {
  const values = value === undefined ? defaults : value;
  if (!Array.isArray(values) || values.length !== width) {
    throw new GltfMorphSkinPntAnimationError(label + ' must contain ' + width + ' values');
  }
  return new Float32Array(values.map((component, index) => f32(component, label + '[' + index + ']')));
}
function normalizedQuaternion(input: ArrayLike<number>, label: string): Float32Array {
  if (input.length !== 4) throw new GltfMorphSkinPntAnimationError(label + ' must contain four components');
  const length = Math.hypot(input[0]!, input[1]!, input[2]!, input[3]!);
  if (!(length > 0) || !Number.isFinite(length)) {
    throw new GltfMorphSkinPntAnimationError(label + ' must be a nonzero finite quaternion');
  }
  return new Float32Array([input[0]! / length, input[1]! / length, input[2]! / length, input[3]! / length]);
}
function trsMatrix(trs: Trs): Float32Array {
  const q = normalizedQuaternion(trs.rotation, 'rotation');
  const x = q[0]!, y = q[1]!, z = q[2]!, w = q[3]!;
  const sx = trs.scale[0]!, sy = trs.scale[1]!, sz = trs.scale[2]!;
  const xx = x * x, yy = y * y, zz = z * z;
  const xy = x * y, xz = x * z, yz = y * z;
  const wx = w * x, wy = w * y, wz = w * z;
  return new Float32Array([
    (1 - 2 * (yy + zz)) * sx, (2 * (xy + wz)) * sx, (2 * (xz - wy)) * sx, 0,
    (2 * (xy - wz)) * sy, (1 - 2 * (xx + zz)) * sy, (2 * (yz + wx)) * sy, 0,
    (2 * (xz + wy)) * sz, (2 * (yz - wx)) * sz, (1 - 2 * (xx + yy)) * sz, 0,
    trs.translation[0]!, trs.translation[1]!, trs.translation[2]!, 1,
  ]);
}
function matrix(value: unknown, label: string): Float32Array {
  if (!Array.isArray(value) || value.length !== 16) {
    throw new GltfMorphSkinPntAnimationError(label + ' must contain 16 column-major values');
  }
  const result = new Float32Array(value.map((component, index) => f32(component, label + '[' + index + ']')));
  if (result[3] !== 0 || result[7] !== 0 || result[11] !== 0 || result[15] !== 1) {
    throw new GltfMorphSkinPntAnimationError(label + ' must be affine');
  }
  return result;
}
function baseTrs(definition: Rec, nodeIndex: number): Trs {
  if (definition.matrix !== undefined) {
    throw new GltfMorphSkinPntAnimationError('animated scene nodes must use TRS; nodes[' + nodeIndex + '] has matrix');
  }
  return {
    translation: tuple(definition.translation, 3, [0, 0, 0], 'nodes[' + nodeIndex + '].translation'),
    rotation: normalizedQuaternion(tuple(definition.rotation, 4, [0, 0, 0, 1], 'nodes[' + nodeIndex + '].rotation'), 'nodes[' + nodeIndex + '].rotation'),
    scale: tuple(definition.scale, 3, [1, 1, 1], 'nodes[' + nodeIndex + '].scale'),
  };
}
function cloneTrs(value: Trs): Trs {
  return { translation: new Float32Array(value.translation), rotation: new Float32Array(value.rotation), scale: new Float32Array(value.scale) };
}
function validateInputBounds(document: Rec, accessorIndex: number, values: ArrayLike<number>): void {
  const accessor = rec(arr(document.accessors, 'accessors')[accessorIndex], 'animation input accessor');
  if (!Array.isArray(accessor.min) || accessor.min.length !== 1 || !Array.isArray(accessor.max) || accessor.max.length !== 1) {
    throw new GltfMorphSkinPntAnimationError('animation input requires scalar min/max bounds');
  }
  const min = f32(accessor.min[0], 'animation input min');
  const max = f32(accessor.max[0], 'animation input max');
  let actualMin = Infinity, actualMax = -Infinity, previous = -Infinity;
  for (let i = 0; i < values.length; i += 1) {
    const value = f32(values[i], 'animation input time');
    if (value < 0 || value <= previous) throw new GltfMorphSkinPntAnimationError('animation input times must be non-negative and strictly increasing');
    previous = value;
    actualMin = Math.min(actualMin, value);
    actualMax = Math.max(actualMax, value);
  }
  if (min !== actualMin || max !== actualMax) {
    throw new GltfMorphSkinPntAnimationError('animation input min/max do not match decoded key times');
  }
}
function rejectStride(document: Rec, accessorIndex: number, label: string): void {
  const accessor = rec(arr(document.accessors, 'accessors')[accessorIndex], label + ' accessor');
  if (accessor.bufferView === undefined) return;
  const viewIndex = integer(accessor.bufferView, label + ' bufferView');
  const view = rec(arr(document.bufferViews, 'bufferViews')[viewIndex], label + ' bufferView');
  if (view.byteStride !== undefined) throw new GltfMorphSkinPntAnimationError(label + ' must use a tightly packed accessor');
}
function prepareTransformChannel(
  document: Rec, buffers: readonly Uint8Array[], samplerValue: unknown, nodeIndex: number, path: TrsPath, label: string,
): TransformChannel {
  const sampler = rec(samplerValue, label + ' sampler');
  rejectExtensions(sampler, label + ' sampler');
  const interpolation = sampler.interpolation ?? 'LINEAR';
  if (interpolation !== 'STEP' && interpolation !== 'LINEAR' && interpolation !== 'CUBICSPLINE') {
    throw new GltfMorphSkinPntAnimationError(label + ' interpolation is unsupported');
  }
  const inputIndex = integer(sampler.input, label + ' input');
  const outputIndex = integer(sampler.output, label + ' output');
  let input, output;
  try {
    input = readAccessor(document, buffers, inputIndex);
    output = readAccessor(document, buffers, outputIndex);
  } catch (error) {
    if (error instanceof AccessorError) throw new GltfMorphSkinPntAnimationError(label + ': ' + error.message);
    throw error;
  }
  rejectStride(document, inputIndex, label + ' input');
  rejectStride(document, outputIndex, label + ' output');
  if (input.type !== 'SCALAR' || input.componentType !== 5126 || input.normalized) {
    throw new GltfMorphSkinPntAnimationError(label + ' input must be FLOAT SCALAR');
  }
  validateInputBounds(document, inputIndex, input.values);
  const validOutput = path === 'rotation'
    ? output.type === 'VEC4' && ((output.componentType === 5126 && !output.normalized) ||
        ([5120, 5121, 5122, 5123].includes(output.componentType) && output.normalized))
    : output.type === 'VEC3' && output.componentType === 5126 && !output.normalized;
  if (!validOutput) throw new GltfMorphSkinPntAnimationError(label + ' output accessor has an unsupported type');
  const cubicFactor = interpolation === 'CUBICSPLINE' ? 3 : 1;
  if (output.count !== input.count * cubicFactor) {
    throw new GltfMorphSkinPntAnimationError(label + ' output key count does not match input and interpolation');
  }
  let prepared;
  try {
    prepared = prepareAnimationSampler({
      input: input.values,
      output: output.values,
      interpolation: interpolation as AnimationInterpolation,
      targetPath: path as AnimationTargetPath,
    });
  } catch (error) {
    throw new GltfMorphSkinPntAnimationError(label + ': ' + (error instanceof Error ? error.message : String(error)));
  }
  return Object.freeze({ nodeIndex, path, sampler: prepared, startTime: input.values[0]!, endTime: input.values[input.count - 1]! });
}

/**
 * Bounded standalone controller for one prepared OPAQUE morph+skin primitive.
 * Every clip has one weights channel on the selected mesh node plus core node
 * TRS channels. Sampling applies those channels at one absolute timestamp,
 * computes the mesh-local skin palette, and validates the paired frame before
 * committing scene transforms. Failed samples roll back to the prior pose.
 */
export function createGltfMorphSkinPntSceneController(
  glb: ArrayBuffer | Uint8Array,
  prepared: PreparedGltfGpuMorphSkinPntPrimitive,
  options: GltfMorphSkinPntSceneControllerOptions = {},
): GltfMorphSkinPntSceneController {
  if (!prepared || typeof prepared !== 'object') throw new GltfMorphSkinPntAnimationError('prepared morph+skin primitive is required');
  if (!options || typeof options !== 'object') throw new GltfMorphSkinPntAnimationError('options must be an object');
  const maxGlbBytes = bounded(options.maxGlbBytes, DEFAULT_MAX_GLB_BYTES, 'maxGlbBytes');
  const maxNodes = bounded(options.maxNodes, DEFAULT_MAX_NODES, 'maxNodes');
  const maxClips = bounded(options.maxClips, DEFAULT_MAX_CLIPS, 'maxClips');
  const maxChannels = bounded(options.maxChannelsPerClip, DEFAULT_MAX_CHANNELS, 'maxChannelsPerClip');
  const maxAnimationDecodedBytes = bounded(options.maxAnimationDecodedBytes, DEFAULT_MAX_ANIMATION_DECODED_BYTES, 'maxAnimationDecodedBytes');
  if (!glb || glb.byteLength === 0 || glb.byteLength > maxGlbBytes) {
    throw new GltfMorphSkinPntAnimationError('GLB is empty or exceeds maxGlbBytes');
  }
  const sourceBytes = glb instanceof Uint8Array ? glb : new Uint8Array(glb);
  if (isSharedBuffer(sourceBytes.buffer)) {
    throw new GltfMorphSkinPntAnimationError('SharedArrayBuffer-backed GLB input is unsupported');
  }
  const ownedGlb = new Uint8Array(sourceBytes.byteLength);
  ownedGlb.set(sourceBytes);
  const parsed = parseGLB(ownedGlb);
  if (!parsed.bin) throw new GltfMorphSkinPntAnimationError('GLB must contain embedded BIN data');
  const binary = parsed.bin;
  const document = rec(parsed.json, 'glTF document');
  if (document.asset === undefined || rec(document.asset, 'asset').version !== '2.0') {
    throw new GltfMorphSkinPntAnimationError('glTF asset version must be 2.0');
  }
  if (Array.isArray(document.extensionsRequired) && document.extensionsRequired.length > 0) {
    throw new GltfMorphSkinPntAnimationError('required glTF extensions are unsupported');
  }
  const definitions = arr(document.nodes, 'glTF nodes');
  if (definitions.length === 0 || definitions.length > maxNodes) {
    throw new GltfMorphSkinPntAnimationError('node count is empty or exceeds maxNodes');
  }
  const nodes = new Map<number, Node>();
  const baseTrsValues = new Map<number, Trs>();
  const baseLocal = new Map<number, Float32Array>();
  const matrixNodes = new Set<number>();
  for (let i = 0; i < definitions.length; i += 1) {
    const definition = rec(definitions[i], 'nodes[' + i + ']');
    const node = new Node(typeof definition.name === 'string' ? definition.name : '');
    if (definition.matrix !== undefined) {
      const local = matrix(definition.matrix, 'nodes[' + i + '].matrix');
      node.setLocalMatrix(local);
      matrixNodes.add(i);
      baseLocal.set(i, local);
    } else {
      const trs = baseTrs(definition, i);
      baseTrsValues.set(i, trs);
      const local = trsMatrix(trs);
      node.setLocalMatrix(local);
      baseLocal.set(i, local);
    }
    nodes.set(i, node);
  }
  const parents = new Set<number>();
  for (let i = 0; i < definitions.length; i += 1) {
    const definition = rec(definitions[i], 'nodes[' + i + ']');
    if (definition.children === undefined) continue;
    for (const childValue of arr(definition.children, 'nodes[' + i + '].children')) {
      const child = integer(childValue, 'node child');
      if (child >= definitions.length || child === i || parents.has(child)) {
        throw new GltfMorphSkinPntAnimationError('node hierarchy has an invalid or multiply parented child');
      }
      parents.add(child);
      nodes.get(i)!.add(nodes.get(child)!);
    }
  }
  for (const node of nodes.values()) node.updateWorldMatrix(true);

  const animations = arr(document.animations, 'glTF animations');
  if (animations.length === 0 || animations.length > maxClips) {
    throw new GltfMorphSkinPntAnimationError('clip count is empty or exceeds maxClips');
  }
  const skins = readGltfSkins(document, [binary], (nodeIndex) => nodes.get(nodeIndex));
  const skin = skins.skins[prepared.skinIndex];
  if (!skin || skin.jointNodeIndices.length !== prepared.source.jointCount ||
      skin.jointNodeIndices.some((nodeIndex, i) => nodeIndex !== prepared.jointNodeIndices[i])) {
    throw new GltfMorphSkinPntAnimationError('skin metadata does not match prepared primitive');
  }
  const meshNode = nodes.get(prepared.nodeIndex);
  if (!meshNode) throw new GltfMorphSkinPntAnimationError('selected mesh node is missing');
  const allAnimated = new Set<number>();
  const clips: Clip[] = [];
  let animationDecodedBytes = 0;
  for (let animationIndex = 0; animationIndex < animations.length; animationIndex += 1) {
    const animation = rec(animations[animationIndex], 'animations[' + animationIndex + ']');
    rejectExtensions(animation, 'animation ' + animationIndex);
    const samplers = arr(animation.samplers, 'animation samplers');
    const channels = arr(animation.channels, 'animation channels');
    if (channels.length === 0 || channels.length > maxChannels) {
      throw new GltfMorphSkinPntAnimationError('channel count is empty or exceeds maxChannelsPerClip');
    }
    for (let channelIndex = 0; channelIndex < channels.length; channelIndex += 1) {
      const channel = rec(channels[channelIndex], 'animation channel ' + channelIndex);
      const samplerIndex = integer(channel.sampler, 'animation sampler index');
      if (samplerIndex >= samplers.length) throw new GltfMorphSkinPntAnimationError('animation sampler index is out of range');
      const sampler = rec(samplers[samplerIndex], 'animation sampler');
      const inputIndex = integer(sampler.input, 'animation input accessor');
      const outputIndex = integer(sampler.output, 'animation output accessor');
      const nextBytes = animationDecodedBytes + decodedAccessorBytes(document, inputIndex, 'animation input') +
        decodedAccessorBytes(document, outputIndex, 'animation output');
      if (!Number.isSafeInteger(nextBytes) || nextBytes > maxAnimationDecodedBytes) {
        throw new GltfMorphSkinPntAnimationError('aggregate animation sampler decoding exceeds maxAnimationDecodedBytes');
      }
      animationDecodedBytes = nextBytes;
    }
    const hasSelectedWeights = channels.some((channelValue, channelIndex) => {
      const channel = rec(channelValue, 'animation channel ' + channelIndex);
      const target = rec(channel.target, 'animation target');
      return target.path === 'weights' && target.node === prepared.nodeIndex;
    });
    let weights: PreparedGltfMorphWeightsChannel | undefined;
    if (hasSelectedWeights) {
      try {
        weights = prepareGltfMorphWeightsChannel(document, [parsed.bin], {
          animationIndex, nodeIndex: prepared.nodeIndex, meshIndex: prepared.meshIndex,
        });
      } catch (error) {
        throw new GltfMorphSkinPntAnimationError(error instanceof Error ? error.message : String(error));
      }
    }
    const transformChannels: TransformChannel[] = [];
    const pathsByNode = new Map<number, Set<TrsPath>>();
    for (let channelIndex = 0; channelIndex < channels.length; channelIndex += 1) {
      const channelValue = channels[channelIndex];
      const channel = rec(channelValue, 'animation channel ' + channelIndex);
      rejectExtensions(channel, 'animation channel ' + channelIndex);
      const target = rec(channel.target, 'animation target');
      rejectExtensions(target, 'animation target');
      if (target.node === undefined) throw new GltfMorphSkinPntAnimationError('animation target node is required');
      const nodeIndex = integer(target.node, 'animation target node');
      if (nodeIndex >= definitions.length) throw new GltfMorphSkinPntAnimationError('animation target node is out of range');
      const path = target.path;
      if (path === 'weights') {
        if (nodeIndex !== prepared.nodeIndex && !options.allowedWeightNodeIndices?.includes(nodeIndex)) {
          throw new GltfMorphSkinPntAnimationError('only selected mesh weights channels are supported');
        }
        continue;
      }
      if (path !== 'translation' && path !== 'rotation' && path !== 'scale') {
        throw new GltfMorphSkinPntAnimationError('animation target path is unsupported');
      }
      if (matrixNodes.has(nodeIndex)) throw new GltfMorphSkinPntAnimationError('animated nodes must use TRS, not matrix');
      const paths = pathsByNode.get(nodeIndex) ?? new Set<TrsPath>();
      if (paths.has(path)) throw new GltfMorphSkinPntAnimationError('conflicting channels target one node path');
      paths.add(path);
      pathsByNode.set(nodeIndex, paths);
      const samplerIndex = integer(channel.sampler, 'animation sampler index');
      if (samplerIndex >= samplers.length) throw new GltfMorphSkinPntAnimationError('animation sampler index is out of range');
      const transform = prepareTransformChannel(
        document, [parsed.bin], samplers[samplerIndex], nodeIndex, path,
        'animation ' + animationIndex + ' channel ' + channelIndex,
      );
      transformChannels.push(transform);
      allAnimated.add(nodeIndex);
    }
    if (!weights && transformChannels.length === 0) {
      throw new GltfMorphSkinPntAnimationError('clip without selected weights requires at least one TRS channel');
    }
    clips.push(Object.freeze({
      animationIndex,
      ...(weights ? { weights } : {}),
      channels: Object.freeze(transformChannels),
      startTime: Math.min(...(weights ? [weights.startTime] : []), ...transformChannels.map((channel) => channel.startTime)),
      endTime: Math.max(...(weights ? [weights.duration] : []), ...transformChannels.map((channel) => channel.endTime)),
    }));
  }

  const clipByIndex = new Map(clips.map((clip) => [clip.animationIndex, clip]));
  const poseValidator = createGltfGpuMorphSkinPntPoseValidator(prepared);
  const targetCount = poseValidator.targetCount;
  const initialWeights = prepared.morph.initialWeights.slice();
  let activeAnimationIndex: number | undefined;
  let mixer: AnimationMixer | undefined;
  let disposed = false;
  const assertLive = () => { if (disposed) throw new GltfMorphSkinPntAnimationError('scene animation controller is disposed'); };

  const loopSourceTime = (elapsedSeconds: number): number => {
    assertLive();
    if (activeAnimationIndex === undefined) throw new GltfMorphSkinPntAnimationError('select a clip first');
    const clip = clipByIndex.get(activeAnimationIndex)!;
    return mapLoopedGltfAnimationTime(elapsedSeconds, clip.startTime, clip.endTime);
  };

  const commitPose = (locals: ReadonlyMap<Node, Float32Array>, weights: Float32Array): GltfGpuMorphSkinPntPose => {
    const previousLocal = new Map<Node, Float32Array>();
    try {
      for (const [node, local] of locals) {
        previousLocal.set(node, node.localMatrix);
        node.setLocalMatrix(local);
      }
      const frame = poseValidator.validate(weights, computeSkinJointMatrices(skin, meshNode));
      return Object.freeze({ weights: frame.weights.slice(0, targetCount), jointMatrices: frame.jointMatrices });
    } catch (error) {
      for (const [node, local] of previousLocal) {
        try { node.setLocalMatrix(local); } catch { /* retain original failure */ }
      }
      throw new GltfMorphSkinPntAnimationError(error instanceof Error ? error.message : String(error));
    }
  };

  const createMixer = () => {
    const targets = new Map<Node, Omit<AnimationMixerTarget, 'node'>>(
      [...allAnimated].map(index => [nodes.get(index)!, baseTrsValues.get(index)!]),
    );
    if (targetCount) {
      const base = targets.get(meshNode);
      targets.set(meshNode, { ...base, weights: initialWeights });
    }
    return new AnimationMixer(
      [...targets].map(([node, base]) => ({ node, ...base })),
      clips.map(clip => {
        const channels: AnimationMixerChannel[] = clip.channels.map(channel => ({
          node: nodes.get(channel.nodeIndex)!, targetPath: channel.path, sampler: channel.sampler,
        }));
        if (clip.weights) channels.push({ node: meshNode, targetPath: 'weights', sampler: clip.weights });
        return { clipIndex: clip.animationIndex, startTime: clip.startTime, endTime: clip.endTime, channels };
      }),
    );
  };

  const buildPose = (clip: Clip, timeSeconds: number): GltfMorphSkinPntScenePose => {
    if (!Number.isFinite(timeSeconds)) throw new GltfMorphSkinPntAnimationError('timeSeconds must be finite');
    const weights = clip.weights ? clip.weights.sample(timeSeconds) : initialWeights.slice();
    const trsByNode = new Map<number, Trs>();
    for (const nodeIndex of allAnimated) {
      const base = baseTrsValues.get(nodeIndex);
      if (base) trsByNode.set(nodeIndex, cloneTrs(base));
    }
    for (const channel of clip.channels) {
      const trs = trsByNode.get(channel.nodeIndex)!;
      const value = channel.sampler.sample(timeSeconds);
      if (channel.path === 'translation') trs.translation = value;
      else if (channel.path === 'scale') trs.scale = value;
      else trs.rotation = normalizedQuaternion(value, 'sampled rotation');
    }
    const locals = new Map<Node, Float32Array>();
    for (const [nodeIndex, trs] of trsByNode) locals.set(nodes.get(nodeIndex)!, trsMatrix(trs));
    return Object.freeze({ animationIndex: clip.animationIndex, timeSeconds, targetCount, ...commitPose(locals, weights) });
  };

  return Object.freeze({
    clipCount: clips.length,
    get activeAnimationIndex() { return activeAnimationIndex; },
    get activeClipRange() {
      assertLive();
      if (activeAnimationIndex === undefined) return undefined;
      const clip = clipByIndex.get(activeAnimationIndex)!;
      return Object.freeze({ startTime: clip.startTime, endTime: clip.endTime });
    },
    getClipRange(animationIndex: number) {
      assertLive();
      const clip = clipByIndex.get(integer(animationIndex, 'animationIndex'));
      if (!clip) throw new GltfMorphSkinPntAnimationError('animationIndex is out of range');
      return Object.freeze({ startTime: clip.startTime, endTime: clip.endTime });
    },
    sample(timeSeconds: number): GltfMorphSkinPntScenePose {
      assertLive();
      if (activeAnimationIndex === undefined) throw new GltfMorphSkinPntAnimationError('select a clip first');
      return buildPose(clipByIndex.get(activeAnimationIndex)!, timeSeconds);
    },
    sampleLayers(layers: readonly AnimationMixerLayer[]): GltfGpuMorphSkinPntPose {
      assertLive();
      mixer ??= createMixer();
      const locals = new Map<Node, Float32Array>();
      let weights: Float32Array = initialWeights;
      for (const pose of mixer.sample(layers)) {
        if (pose.localMatrix) locals.set(pose.node, pose.localMatrix);
        if (pose.node === meshNode && pose.weights) weights = pose.weights;
      }
      return commitPose(locals, weights);
    },
    loopSourceTime,
    sampleLooped(elapsedSeconds: number): GltfMorphSkinPntScenePose {
      const sourceTime = loopSourceTime(elapsedSeconds);
      return buildPose(clipByIndex.get(activeAnimationIndex!)!, sourceTime);
    },
    selectClip(animationIndex: number): GltfMorphSkinPntScenePose {
      assertLive();
      const clip = clipByIndex.get(integer(animationIndex, 'animationIndex'));
      if (!clip) throw new GltfMorphSkinPntAnimationError('animationIndex is out of range');
      const pose = buildPose(clip, clip.startTime);
      activeAnimationIndex = clip.animationIndex;
      return pose;
    },
    reset(): GltfMorphSkinPntScenePose {
      assertLive();
      if (activeAnimationIndex === undefined) throw new GltfMorphSkinPntAnimationError('select a clip first');
      const clip = clipByIndex.get(activeAnimationIndex)!;
      return buildPose(clip, clip.startTime);
    },
    getNode(nodeIndex: number): Node | undefined { assertLive(); return nodes.get(nodeIndex); },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      mixer = undefined;
      poseValidator.dispose();
      for (const nodeIndex of allAnimated) {
        const local = baseLocal.get(nodeIndex);
        if (local) nodes.get(nodeIndex)?.setLocalMatrix(local);
      }
      nodes.clear(); baseTrsValues.clear(); baseLocal.clear(); matrixNodes.clear(); allAnimated.clear(); clipByIndex.clear();
    },
  });
}
