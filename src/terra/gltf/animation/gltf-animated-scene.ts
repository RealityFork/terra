import { Node } from '../../scene/scene-graph.ts';
import { prepareGltfAnimation, type GltfAnimationClip, type GltfAnimationPreparationOptions } from './gltf-animation.ts';
import type { ImportedGltfScene } from '../gltf-scene.ts';

export interface GltfSceneAnimationPreparationOptions extends GltfAnimationPreparationOptions {
  /** Keep strict rejection by default; static scene import can ignore channels for other scenes. */
  outsideSceneTargets?: 'reject' | 'ignore';
}

export class GltfAnimatedSceneError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfAnimatedSceneError';
  }
}

type JsonObject = Record<string, unknown>;

function object(value: unknown, label: string): JsonObject {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new GltfAnimatedSceneError(`${label} must be an object`);
  }
  return value as JsonObject;
}

function array(value: unknown, label: string): unknown[] {
  if (!Array.isArray(value)) throw new GltfAnimatedSceneError(`${label} must be an array`);
  return value;
}

function validIndex(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
}

function validateImportedScene(value: unknown): ImportedGltfScene {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new GltfAnimatedSceneError('importedScene must be an ImportedGltfScene object');
  }
  const scene = value as Partial<ImportedGltfScene>;
  if (!(scene.sceneIndex === null || validIndex(scene.sceneIndex)) ||
      !Array.isArray(scene.roots) || !Array.isArray(scene.nodes) ||
      !Array.isArray(scene.meshInstances) || typeof scene.getNode !== 'function') {
    throw new GltfAnimatedSceneError('importedScene does not satisfy the ImportedGltfScene contract');
  }
  const listedNodes = new Set<Node>();
  for (const [index, node] of scene.nodes.entries()) {
    if (!(node instanceof Node)) {
      throw new GltfAnimatedSceneError(`importedScene.nodes[${index}] must be a Terra Node`);
    }
    if (listedNodes.has(node)) {
      throw new GltfAnimatedSceneError('importedScene.nodes must not contain duplicate Node instances');
    }
    listedNodes.add(node);
  }
  for (const [index, root] of scene.roots.entries()) {
    if (!(root instanceof Node) || !listedNodes.has(root)) {
      throw new GltfAnimatedSceneError(`importedScene.roots[${index}] must reference a node in importedScene.nodes`);
    }
  }
  for (const [index, instanceValue] of scene.meshInstances.entries()) {
    const instance = object(instanceValue, `importedScene.meshInstances[${index}]`);
    if (!validIndex(instance.meshIndex) || !validIndex(instance.nodeIndex) ||
        !(instance.node instanceof Node) || !listedNodes.has(instance.node)) {
      throw new GltfAnimatedSceneError(`importedScene.meshInstances[${index}] is malformed`);
    }
  }
  return scene as ImportedGltfScene;
}

function selectedNodeMap(
  document: JsonObject,
  importedScene: ImportedGltfScene,
): Map<number, Node> {
  const definitions = document.nodes === undefined ? [] : array(document.nodes, 'glTF nodes');
  const sceneNodes = new Map<number, Node>();
  const mappedNodes = new Set<Node>();
  const listedNodes = new Set(importedScene.nodes);
  for (let nodeIndex = 0; nodeIndex < definitions.length; nodeIndex += 1) {
    let node: Node | undefined;
    try {
      node = importedScene.getNode(nodeIndex);
    } catch (error) {
      throw new GltfAnimatedSceneError(
        `importedScene.getNode(${nodeIndex}) failed: ${error instanceof Error ? error.message : String(error)}`,
      );
    }
    if (node === undefined) continue;
    if (!(node instanceof Node) || !listedNodes.has(node)) {
      throw new GltfAnimatedSceneError(
        `importedScene.getNode(${nodeIndex}) must return a listed Terra Node or undefined`,
      );
    }
    if (mappedNodes.has(node)) {
      throw new GltfAnimatedSceneError('importedScene.getNode maps multiple glTF indices to one Node');
    }
    mappedNodes.add(node);
    sceneNodes.set(nodeIndex, node);
  }
  return sceneNodes;
}

function rejectTargetsOutsideScene(
  animationsValue: unknown,
  sceneNodes: ReadonlyMap<number, Node>,
): void {
  const animations = array(animationsValue, 'glTF animations');
  animations.forEach((animationValue, animationIndex) => {
    const animation = object(animationValue, `animations[${animationIndex}]`);
    const channels = array(animation.channels, `animations[${animationIndex}].channels`);
    channels.forEach((channelValue, channelIndex) => {
      const channel = object(channelValue, `animations[${animationIndex}].channels[${channelIndex}]`);
      const target = object(channel.target, `animations[${animationIndex}].channels[${channelIndex}].target`);
      const nodeIndex = target.node;
      // Leave malformed references to the sampler preparer for its detailed diagnostics.
      if (validIndex(nodeIndex) && !sceneNodes.has(nodeIndex)) {
        throw new GltfAnimatedSceneError(
          `animation ${animationIndex} channel ${channelIndex} targets node ${nodeIndex} outside the selected scene`,
        );
      }
    });
  });
}

/**
 * Prepare every glTF animation for an already-imported scene.
 *
 * The imported scene's getNode lookup preserves original glTF node indices while
 * omitting nodes outside the selected scene. By default, a channel targeting
 * another scene is rejected. The explicit ignore policy retains clip indices,
 * with zero-time no-op clips when no channels target the selected scene.
 */
export function prepareSceneAnimations(
  documentValue: unknown,
  buffers: readonly Uint8Array[],
  importedSceneValue: ImportedGltfScene,
  options: GltfSceneAnimationPreparationOptions = {},
): GltfAnimationClip[] {
  const document = object(documentValue, 'glTF document');
  const importedScene = validateImportedScene(importedSceneValue);
  if (!Array.isArray(buffers) || buffers.some((buffer) => !(buffer instanceof Uint8Array))) {
    throw new GltfAnimatedSceneError('buffers must be an array of resolved Uint8Array values');
  }
  const sceneNodes = selectedNodeMap(document, importedScene);
  const animationsValue = document.animations;
  if (animationsValue === undefined) return [];
  const animations = array(animationsValue, 'glTF animations');
  const policy = options.outsideSceneTargets ?? 'reject';
  if (policy !== 'reject' && policy !== 'ignore') {
    throw new GltfAnimatedSceneError('outsideSceneTargets must be reject or ignore');
  }
  if (policy === 'reject') {
    rejectTargetsOutsideScene(animations, sceneNodes);
    return animations.map((_, animationIndex) =>
      prepareGltfAnimation(documentValue, buffers, sceneNodes, animationIndex, options));
  }
  const definitions = document.nodes === undefined ? [] : array(document.nodes, 'glTF nodes');
  const selectedAnimations = animations.map((value, animationIndex) => {
    const animation = object(value, `animations[${animationIndex}]`);
    const channels = array(animation.channels, `animations[${animationIndex}].channels`);
    return { ...animation, channels: channels.map((value, channelIndex) => {
      const label = `animations[${animationIndex}].channels[${channelIndex}]`;
      const channel = object(value, label);
      const target = object(channel.target, label + '.target');
      const nodeIndex = target.node;
      if (nodeIndex === undefined) return channel;
      if (!validIndex(nodeIndex) || nodeIndex >= definitions.length) {
        throw new GltfAnimatedSceneError(label + '.target.node must reference an existing node');
      }
      if (sceneNodes.has(nodeIndex)) return channel;
      return { ...channel, target: { ...target, node: undefined } };
    }) };
  });
  const selectedDocument = { ...document, animations: selectedAnimations };
  return selectedAnimations.map((_, animationIndex) =>
    prepareGltfAnimation(selectedDocument, buffers, sceneNodes, animationIndex, options));
}
