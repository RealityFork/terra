import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';

/**
 * Filter the static caster source used beside a current-pose morph+skin caster.
 * The dynamic mesh, skinned mesh nodes, and every mesh node animated by any
 * core animation (including descendants) are omitted from the static source.
 * Omitting a whole shared mesh index is conservative: a static instance sharing
 * that mesh may lose a shadow, but no bind-pose or stale animated caster remains.
 */
export function filterViewerCsmStaticCastersForDynamicScene(
  scene: StaticSceneGLB,
  document: unknown,
  dynamicMeshIndices: readonly number[],
): { readonly scene: StaticSceneGLB; readonly omittedMeshIndices: readonly number[] } {
  if (!scene || !scene.scene || !Array.isArray(scene.primitives) ||
      !Array.isArray(scene.materials) || !Array.isArray(scene.scene.meshInstances)) {
    throw new TypeError('a parsed scene with primitives, materials and mesh instances is required');
  }
  if (!Array.isArray(dynamicMeshIndices) ||
      dynamicMeshIndices.some(index => !Number.isSafeInteger(index) || index < 0)) {
    throw new TypeError('dynamic mesh indices must be nonnegative safe integers');
  }
  const root = asRecord(document, 'glTF document');
  const rawNodes = root.nodes === undefined ? [] : requireArray(root.nodes, 'nodes');
  const rawAnimations = root.animations === undefined ? [] : requireArray(root.animations, 'animations');
  const rawSkins = root.skins === undefined ? [] : requireArray(root.skins, 'skins');
  const animatedOrSkinnedNodes = new Set<number>();

  for (let animationIndex = 0; animationIndex < rawAnimations.length; animationIndex += 1) {
    const animation = asRecord(rawAnimations[animationIndex], `animations[${animationIndex}]`);
    const channels = requireArray(animation.channels, `animations[${animationIndex}].channels`);
    for (let channelIndex = 0; channelIndex < channels.length; channelIndex += 1) {
      const channel = asRecord(channels[channelIndex], `animations[${animationIndex}].channels[${channelIndex}]`);
      const target = asRecord(channel.target, `animations[${animationIndex}].channels[${channelIndex}].target`);
      if (target.node !== undefined) animatedOrSkinnedNodes.add(requireIndex(
        target.node, `animations[${animationIndex}].channels[${channelIndex}].target.node`,
      ));
    }
  }

  for (let nodeIndex = 0; nodeIndex < rawNodes.length; nodeIndex += 1) {
    const node = asRecord(rawNodes[nodeIndex], `nodes[${nodeIndex}]`);
    if (node.skin !== undefined) animatedOrSkinnedNodes.add(nodeIndex);
  }
  for (let skinIndex = 0; skinIndex < rawSkins.length; skinIndex += 1) {
    const skin = asRecord(rawSkins[skinIndex], `skins[${skinIndex}]`);
    const joints = requireArray(skin.joints, `skins[${skinIndex}].joints`);
    for (let joint = 0; joint < joints.length; joint += 1) {
      animatedOrSkinnedNodes.add(requireIndex(joints[joint], `skins[${skinIndex}].joints[${joint}]`));
    }
  }

  const descendants = new Set(animatedOrSkinnedNodes);
  const stack = [...animatedOrSkinnedNodes];
  while (stack.length > 0) {
    const nodeIndex = stack.pop()!;
    const node = rawNodes[nodeIndex];
    if (node === undefined) {
      throw new RangeError(`animated or skinned node ${nodeIndex} is outside nodes[]`);
    }
    const children = asRecord(node, `nodes[${nodeIndex}]`).children;
    if (children === undefined) continue;
    const list = requireArray(children, `nodes[${nodeIndex}].children`);
    for (let childIndex = 0; childIndex < list.length; childIndex += 1) {
      const child = requireIndex(list[childIndex], `nodes[${nodeIndex}].children[${childIndex}]`);
      if (child >= rawNodes.length) throw new RangeError(`nodes[${nodeIndex}].children[${childIndex}] is outside nodes[]`);
      if (!descendants.has(child)) {
        descendants.add(child);
        stack.push(child);
      }
    }
  }

  const omitted = new Set<number>(dynamicMeshIndices);
  for (const instance of scene.scene.meshInstances) {
    if (descendants.has(instance.nodeIndex)) omitted.add(instance.meshIndex);
  }
  const omittedMeshIndices = [...omitted].sort((a, b) => a - b);
  const filteredScene: StaticSceneGLB = {
    scene: scene.scene,
    primitives: scene.primitives.filter(primitive => !omitted.has(primitive.meshIndex)),
    materials: scene.materials,
  };
  return Object.freeze({
    scene: filteredScene,
    omittedMeshIndices: Object.freeze(omittedMeshIndices),
  });
}

function asRecord(value: unknown, label: string): Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    throw new TypeError(label + ' must be an object');
  }
  return value as Record<string, unknown>;
}

function requireArray(value: unknown, label: string): readonly unknown[] {
  if (!Array.isArray(value)) throw new TypeError(label + ' must be an array');
  return value;
}

function requireIndex(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    throw new RangeError(label + ' must be a nonnegative safe integer');
  }
  return value;
}
