import { readAccessor, AccessorError } from '../gltf-accessor.ts';
import type { AccessorData } from '../gltf-accessor.ts';
import { prepareAnimationSampler, type AnimationInterpolation, type AnimationTargetPath } from '../../animation/animation.ts';
import { AnimationPlayer, type AnimationPlayerChannel } from '../../animation/animation-player.ts';
import { AnimationMixer, type AnimationMixerClip, type AnimationMixerLayer, type AnimationMixerPose, type AnimationMixerTarget } from '../../animation/animation-mixer.ts';
import { Node } from '../../scene/scene-graph.ts';

export class GltfAnimationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfAnimationError';
  }
}

export interface GltfAnimationUpdateOptions {
  /** Wrap elapsed playback time at the clip duration. Defaults to false. */
  loop?: boolean;
}

/** Map elapsed playback time onto the clip's source-time key interval. */
export function mapLoopedGltfAnimationTime(elapsedSeconds: number, startTime: number, endTime: number): number {
  if (!Number.isFinite(elapsedSeconds) || elapsedSeconds < 0 ||
      !Number.isFinite(startTime) || startTime < 0 ||
      !Number.isFinite(endTime) || endTime < startTime) {
    throw new GltfAnimationError('loop time bounds must be finite, non-negative, and ordered');
  }
  const span = endTime - startTime;
  return span > 0 ? startTime + (elapsedSeconds % span) : startTime;
}

export interface GltfAnimationPreparationOptions {
  /** Extensions whose node-level data is validated/handled by a separate importer. */
  externalExtensions?: readonly string[];
}

/** A prepared clip. update() takes elapsed seconds from the start of playback. */
export interface GltfAnimationClip {
  readonly animationIndex: number;
  /** First key time across applied channels; zero when all channels were ignored. */
  readonly startTime: number;
  /** Last key time across applied channels; zero when all channels were ignored. */
  readonly duration: number;
  /** Apply one playback time to every animated node. Time is clamped unless loop is true; no-op when empty. */
  update(elapsedSeconds: number, options?: GltfAnimationUpdateOptions): this;
  /** Restore the clip's first sampled pose. */
  reset(): this;
}

export interface GltfAnimationMixer {
  /** Apply a weighted mix to the existing scene nodes. An empty mix restores their base TRS. */
  apply(layers: readonly AnimationMixerLayer[]): void;
  /** Smoothly blend two mixes at caller-supplied progress in [0, 1]. */
  crossfade(from: readonly AnimationMixerLayer[], to: readonly AnimationMixerLayer[], progress: number): void;
}

type PreparedClipGroup = {
  readonly base: ReturnType<typeof readBaseTransform>;
  readonly channels: readonly AnimationPlayerChannel[];
};

const preparedClipGroups = new WeakMap<GltfAnimationClip, ReadonlyMap<Node, PreparedClipGroup>>();

/**
 * Binds imported TRS clips to their existing scene nodes. Prepare all clips
 * against the same glTF document and node map before passing them here.
 */
export function createGltfAnimationMixer(clips: readonly GltfAnimationClip[]): GltfAnimationMixer {
  const targets = new Map<Node, AnimationMixerTarget>();
  const mixerClips: AnimationMixerClip[] = [];
  for (const clip of clips) {
    const groups = preparedClipGroups.get(clip);
    if (!groups) throw new GltfAnimationError('mixer clips must come from the glTF animation importer');
    const channels = [];
    for (const [node, group] of groups) {
      if (!targets.has(node)) targets.set(node, { node, ...group.base });
      for (const channel of group.channels) channels.push({ node, ...channel });
    }
    mixerClips.push({
      clipIndex: clip.animationIndex,
      startTime: clip.startTime,
      endTime: clip.duration,
      channels,
    });
  }
  const mixer = new AnimationMixer([...targets.values()], mixerClips);
  const commit = (poses: readonly AnimationMixerPose[]): void => {
    for (const pose of poses) {
      if (pose.localMatrix) pose.node.setLocalMatrix(pose.localMatrix);
    }
  };
  return Object.freeze({
    apply(layers: readonly AnimationMixerLayer[]): void {
      commit(mixer.sample(layers));
    },
    crossfade(from: readonly AnimationMixerLayer[], to: readonly AnimationMixerLayer[], progress: number): void {
      commit(mixer.sampleCrossfade(from, to, progress));
    },
  });
}

interface GltfNodeDef {
  translation?: unknown;
  rotation?: unknown;
  scale?: unknown;
  matrix?: unknown;
  skin?: unknown;
  extensions?: unknown;
}
interface GltfSamplerDef {
  input?: unknown;
  output?: unknown;
  interpolation?: unknown;
  extensions?: unknown;
}
interface GltfChannelDef {
  sampler?: unknown;
  target?: unknown;
  extensions?: unknown;
}
interface GltfAnimationDef {
  samplers?: unknown;
  channels?: unknown;
  extensions?: unknown;
}
interface GltfDocumentDef {
  nodes?: unknown;
  animations?: unknown;
  skins?: unknown;
  extensionsRequired?: unknown;
}

const own = (object: Record<string, unknown>, key: string): boolean =>
  Object.prototype.hasOwnProperty.call(object, key);

function record(value: unknown, label: string): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new GltfAnimationError(`${label} must be an object`);
  }
  return value as Record<string, unknown>;
}

function array(value: unknown, label: string): unknown[] {
  if (!Array.isArray(value)) throw new GltfAnimationError(`${label} must be an array`);
  return value;
}

function index(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    throw new GltfAnimationError(`${label} must be a non-negative safe integer`);
  }
  return value;
}

function rejectExtensions(
  object: Record<string, unknown>,
  label: string,
  externalExtensions: readonly string[] = [],
): void {
  if (!own(object, 'extensions')) return;
  const value = object.extensions;
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new GltfAnimationError(`${label}.extensions must be an object`);
  }
  const names = Object.keys(value);
  if (names.length === 0 || names.some((name) => !externalExtensions.includes(name))) {
    throw new GltfAnimationError(`${label} extensions are not supported`);
  }
}

function readBaseTransform(
  value: unknown,
  label: string,
  externalExtensions: readonly string[] = [],
): {
  translation?: ArrayLike<number>;
  rotation?: ArrayLike<number>;
  scale?: ArrayLike<number>;
} {
  const node = record(value, label);
  if (own(node, 'matrix')) {
    throw new GltfAnimationError(`${label} uses matrix; animated nodes must use TRS`);
  }
  rejectExtensions(node, label, externalExtensions);
  return {
    ...(node.translation === undefined ? {} : { translation: numericTuple(node.translation, 3, `${label}.translation`) }),
    ...(node.rotation === undefined ? {} : { rotation: numericTuple(node.rotation, 4, `${label}.rotation`) }),
    ...(node.scale === undefined ? {} : { scale: numericTuple(node.scale, 3, `${label}.scale`) }),
  };
}

function numericTuple(value: unknown, length: number, label: string): Float64Array {
  if (!Array.isArray(value) || value.length !== length) {
    throw new GltfAnimationError(`${label} must contain exactly ${length} components`);
  }
  const result = new Float64Array(length);
  value.forEach((component, componentIndex) => {
    if (typeof component !== 'number' || !Number.isFinite(component)) {
      throw new GltfAnimationError(`${label} component ${componentIndex} must be finite`);
    }
    result[componentIndex] = component;
  });
  return result;
}

function rejectAnimationByteStride(gltf: unknown, accessorIndex: number, label: string): void {
  const document = record(gltf, 'glTF document');
  const accessors = array(document.accessors, 'glTF accessors');
  const accessor = record(accessors[accessorIndex], `accessors[${accessorIndex}]`);
  if (accessor.bufferView === undefined) return;
  const viewIndex = index(accessor.bufferView, `accessors[${accessorIndex}].bufferView`);
  const bufferViews = array(document.bufferViews, 'glTF bufferViews');
  const view = record(bufferViews[viewIndex], `bufferViews[${viewIndex}]`);
  if (own(view, 'byteStride')) {
    throw new GltfAnimationError(`${label} accessor bufferView must not define byteStride`);
  }
}

function validateAnimationInputBounds(gltf: unknown, accessorIndex: number, input: AccessorData): void {
  const document = record(gltf, 'glTF document');
  const accessor = record(array(document.accessors, 'glTF accessors')[accessorIndex], `accessors[${accessorIndex}]`);
  if (!Array.isArray(accessor.min) || accessor.min.length !== 1 ||
      !Array.isArray(accessor.max) || accessor.max.length !== 1) {
    throw new GltfAnimationError(`animation input accessor ${accessorIndex} requires scalar min and max`);
  }
  const declaredMin = accessor.min[0];
  const declaredMax = accessor.max[0];
  if (typeof declaredMin !== 'number' || !Number.isFinite(declaredMin) ||
      typeof declaredMax !== 'number' || !Number.isFinite(declaredMax)) {
    throw new GltfAnimationError(`animation input accessor ${accessorIndex} min and max must be finite numbers`);
  }
  const roundedMin = Math.fround(declaredMin);
  const roundedMax = Math.fround(declaredMax);
  if (!Number.isFinite(roundedMin) || !Number.isFinite(roundedMax)) {
    throw new GltfAnimationError(`animation input accessor ${accessorIndex} min and max must fit FLOAT`);
  }
  let actualMin = Infinity;
  let actualMax = -Infinity;
  for (const value of input.values) {
    actualMin = Math.min(actualMin, value);
    actualMax = Math.max(actualMax, value);
  }
  if (roundedMin !== actualMin || roundedMax !== actualMax) {
    throw new GltfAnimationError(
      `animation input accessor ${accessorIndex} min/max do not match decoded FLOAT values`,
    );
  }
}

function isSkinJoint(document: GltfDocumentDef, nodeIndex: number): boolean {
  if (own(record(array(document.nodes, 'glTF nodes')[nodeIndex], `nodes[${nodeIndex}]`), 'skin')) return true;
  const skins = document.skins;
  if (skins === undefined) return false;
  for (const [skinIndex, skinValue] of array(skins, 'glTF skins').entries()) {
    const skin = record(skinValue, `skins[${skinIndex}]`);
    if (array(skin.joints, `skins[${skinIndex}].joints`).some((joint) => joint === nodeIndex)) return true;
  }
  return false;
}

/**
 * Decode and prepare one glTF animation using resolved binary buffers and the
 * existing scene-graph nodes indexed by their glTF node number.
 *
 * Base TRS is read from the document's nodes array (with glTF defaults). Each
 * update rebuilds animated transforms from those captured values, so repeated
 * playback seeks do not accumulate transforms. This helper rejects any
 * non-empty extensionsRequired list; it only prepares the core animation subset.
 */
export function prepareGltfAnimation(
  gltf: unknown,
  buffers: readonly Uint8Array[],
  nodes: ReadonlyMap<number, Node>,
  animationIndex = 0,
  options: GltfAnimationPreparationOptions = {},
): GltfAnimationClip {
  const document = record(gltf, 'glTF document') as GltfDocumentDef;
  if (!Array.isArray(buffers) || buffers.some((buffer) => !(buffer instanceof Uint8Array))) {
    throw new GltfAnimationError('buffers must be an array of resolved Uint8Array values');
  }
  if (nodes === null || typeof nodes !== 'object' || typeof nodes.get !== 'function') {
    throw new GltfAnimationError('nodes must provide a ReadonlyMap get(index) method');
  }
  const externalExtensions = options.externalExtensions ?? [];
  if (!Array.isArray(externalExtensions) || externalExtensions.some((name) => typeof name !== 'string' || name.length === 0)) {
    throw new GltfAnimationError('externalExtensions must be an array of non-empty strings');
  }
  const required = document.extensionsRequired;
  if (required !== undefined) {
    const extensions = array(required, 'extensionsRequired');
    if (extensions.length === 0) {
      throw new GltfAnimationError('extensionsRequired must contain at least one extension when present');
    }
    for (let extensionIndex = 0; extensionIndex < extensions.length; extensionIndex += 1) {
      const extension = extensions[extensionIndex];
      if (typeof extension !== 'string' || extension.length === 0) {
        throw new GltfAnimationError(`extensionsRequired[${extensionIndex}] must be a non-empty string`);
      }
    }
    const unsupported = extensions.filter((extension) => !externalExtensions.includes(extension as string));
    if (unsupported.length > 0) {
      throw new GltfAnimationError(`required glTF extensions are not supported: ${unsupported.join(', ')}`);
    }
  }

  const animations = array(document.animations, 'glTF animations');
  const selectedIndex = index(animationIndex, 'animation index');
  const animationValue = animations[selectedIndex];
  if (animationValue === undefined) throw new GltfAnimationError(`missing animation ${selectedIndex}`);
  const animation = record(animationValue, `animations[${selectedIndex}]`);
  rejectExtensions(animation, `animations[${selectedIndex}]`);
  const samplers = array(animation.samplers, `animations[${selectedIndex}].samplers`);
  const channels = array(animation.channels, `animations[${selectedIndex}].channels`);
  if (channels.length === 0) throw new GltfAnimationError(`animations[${selectedIndex}] has no channels`);
  const documentNodes = array(document.nodes, 'glTF nodes');
  const grouped = new Map<Node, { base: ReturnType<typeof readBaseTransform>; channels: AnimationPlayerChannel[] }>();
  let startTime = Infinity;
  let duration = 0;

  channels.forEach((channelValue, channelIndex) => {
    const channel = record(channelValue, `animations[${selectedIndex}].channels[${channelIndex}]`);
    rejectExtensions(channel, `channel ${channelIndex}`);
    const samplerIndex = index(channel.sampler, `channel ${channelIndex} sampler index`);
    const samplerValue = samplers[samplerIndex];
    if (samplerValue === undefined) throw new GltfAnimationError(`channel ${channelIndex} references missing sampler ${samplerIndex}`);
    const sampler = record(samplerValue, `samplers[${samplerIndex}]`);
    rejectExtensions(sampler, `sampler ${samplerIndex}`);

    const target = record(channel.target, `channel ${channelIndex} target`);
    rejectExtensions(target, `channel ${channelIndex} target`);
    const path = target.path;
    if (path !== 'translation' && path !== 'rotation' && path !== 'scale' && path !== 'weights') {
      throw new GltfAnimationError(`channel ${channelIndex} has unsupported target path ${String(path)}`);
    }
    if (target.node === undefined) return;
    const nodeIndex = index(target.node, `channel ${channelIndex} target node`);
    const nodeDef = documentNodes[nodeIndex];
    if (nodeDef === undefined) throw new GltfAnimationError(`channel ${channelIndex} references missing node ${nodeIndex}`);
    if (isSkinJoint(document, nodeIndex)) throw new GltfAnimationError(`channel ${channelIndex} targets a skin node; skin animation is not supported`);
    if (path === 'weights') throw new GltfAnimationError('weights animation channels are not supported');
    const node = nodes.get(nodeIndex);
    if (!(node instanceof Node)) throw new GltfAnimationError(`node map has no Node for glTF node ${nodeIndex}`);

    const interpolation = sampler.interpolation ?? 'LINEAR';
    if (interpolation !== 'STEP' && interpolation !== 'LINEAR' && interpolation !== 'CUBICSPLINE') {
      throw new GltfAnimationError(`sampler ${samplerIndex} has unsupported interpolation ${String(interpolation)}`);
    }
    const inputIndex = index(sampler.input, `sampler ${samplerIndex} input accessor`);
    const outputIndex = index(sampler.output, `sampler ${samplerIndex} output accessor`);
    let input;
    let output;
    try {
      input = readAccessor(gltf, buffers, inputIndex);
      output = readAccessor(gltf, buffers, outputIndex);
    } catch (error) {
      if (error instanceof AccessorError) {
        throw new GltfAnimationError(`sampler ${samplerIndex}: ${error.message}`);
      }
      throw error;
    }

    rejectAnimationByteStride(gltf, inputIndex, `sampler ${samplerIndex} input`);
    rejectAnimationByteStride(gltf, outputIndex, `sampler ${samplerIndex} output`);

    if (input.type !== 'SCALAR' || input.componentType !== 5126 || input.normalized) {
      throw new GltfAnimationError(`sampler ${samplerIndex} input must be a non-normalized FLOAT SCALAR accessor`);
    }
    validateAnimationInputBounds(gltf, inputIndex, input);
    const expectedType = path === 'rotation' ? 'VEC4' : 'VEC3';
    const validRotationOutput = path === 'rotation' && output.type === 'VEC4' && (
      (output.componentType === 5126 && !output.normalized) ||
      ((output.componentType === 5120 || output.componentType === 5121 ||
        output.componentType === 5122 || output.componentType === 5123) && output.normalized)
    );
    const validVectorOutput = path !== 'rotation' && output.type === expectedType &&
      output.componentType === 5126 && !output.normalized;
    if (!validRotationOutput && !validVectorOutput) {
      throw new GltfAnimationError(
        `sampler ${samplerIndex} output for ${path} must be ${path === 'rotation'
          ? 'FLOAT or normalized integer VEC4'
          : `a non-normalized FLOAT ${expectedType}`} accessor`,
      );
    }
    const cubicFactor = interpolation === 'CUBICSPLINE' ? 3 : 1;
    if (output.count !== input.count * cubicFactor) {
      throw new GltfAnimationError(`sampler ${samplerIndex} output accessor count must be ${input.count * cubicFactor} for ${interpolation}`);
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
      throw new GltfAnimationError(
        `sampler ${samplerIndex}: ${error instanceof Error ? error.message : String(error)}`,
      );
    }
    const channelStartTime = input.values[0]!;
    const channelEndTime = input.values[input.count - 1]!;
    if (channelStartTime < 0) throw new GltfAnimationError(`sampler ${samplerIndex} input times must be non-negative`);
    startTime = Math.min(startTime, channelStartTime);
    duration = Math.max(duration, channelEndTime);

    let group = grouped.get(node);
    if (!group) {
      group = { base: readBaseTransform(nodeDef, `nodes[${nodeIndex}]`, externalExtensions), channels: [] };
      grouped.set(node, group);
    }
    group.channels.push({ targetPath: path, sampler: prepared });
  });

  let players: AnimationPlayer[];
  try {
    players = Array.from(grouped, ([node, group]) => new AnimationPlayer({
      node,
      ...group.base,
      channels: group.channels,
    }));
  } catch (error) {
    throw new GltfAnimationError(error instanceof Error ? error.message : String(error));
  }

  const clip: GltfAnimationClip = {
    animationIndex: selectedIndex,
    startTime: Number.isFinite(startTime) ? startTime : 0,
    duration,
    update(elapsedSeconds: number, options: GltfAnimationUpdateOptions = {}): GltfAnimationClip {
      if (!Number.isFinite(elapsedSeconds) || elapsedSeconds < 0) {
        throw new GltfAnimationError('elapsed playback time must be finite and non-negative');
      }
      if (options === null || typeof options !== 'object' || Array.isArray(options)) {
        throw new GltfAnimationError('update options must be an object');
      }
      const loop = options.loop ?? false;
      if (typeof loop !== 'boolean') throw new GltfAnimationError('update option loop must be a boolean');
      const clipStartTime = Number.isFinite(startTime) ? startTime : 0;
      const sampleTime = loop
        ? mapLoopedGltfAnimationTime(elapsedSeconds, clipStartTime, duration)
        : Math.min(clipStartTime + elapsedSeconds, duration);
      for (const player of players) player.update(sampleTime);
      return this;
    },
    reset(): GltfAnimationClip {
      return this.update(0);
    },
  };
  preparedClipGroups.set(clip, grouped);
  return Object.freeze(clip);
}
