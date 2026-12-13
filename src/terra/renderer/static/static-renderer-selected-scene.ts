import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';

/** Limits bound the view's traversal and the eventual number of instance draws. */
export interface StaticSelectedSceneLimits {
  readonly maxPrimitives: number;
  readonly maxMaterials: number;
  readonly maxInstances: number;
  readonly maxDraws: number;
}

/** Indices refer to the original parsed arrays; referenced geometry is not copied or frozen. */
export interface StaticSelectedSceneView {
  readonly primitives: readonly Readonly<{ sourceIndex: number; primitive: StaticSceneGLB['primitives'][number] }>[];
  readonly materialIndices: readonly number[];
  readonly drawCount: number;
}

/**
 * Build a bounded resource-selection view after the normal strict scene parse.
 * This does not validate or discard the rest of the document, decode fewer images,
 * or authorize relaxing resource estimates. Scene replacement invalidates the view.
 */
export function selectStaticSceneResources(scene: StaticSceneGLB, limits: StaticSelectedSceneLimits): StaticSelectedSceneView {
  for (const name of ['maxPrimitives', 'maxMaterials', 'maxInstances', 'maxDraws'] as const) {
    const value = limits[name];
    if (!Number.isSafeInteger(value) || value < 0) throw new Error('Invalid selected-scene limit: ' + name);
  }
  if (scene.primitives.length > limits.maxPrimitives || scene.materials.length > limits.maxMaterials ||
      scene.scene.meshInstances.length > limits.maxInstances) {
    throw new Error('Selected-scene traversal limit exceeded');
  }
  const instances = new Map<number, number>();
  for (const instance of scene.scene.meshInstances) {
    if (!Number.isSafeInteger(instance.meshIndex) || instance.meshIndex < 0) throw new Error('Invalid selected mesh index');
    instances.set(instance.meshIndex, (instances.get(instance.meshIndex) ?? 0) + 1);
  }
  const materials = new Set<number>();
  const primitives: Array<Readonly<{ sourceIndex: number; primitive: StaticSceneGLB['primitives'][number] }>> = [];
  let drawCount = 0;
  for (let sourceIndex = 0; sourceIndex < scene.primitives.length; sourceIndex++) {
    const primitive = scene.primitives[sourceIndex]!;
    const instanceCount = instances.get(primitive.meshIndex);
    if (instanceCount === undefined) continue;
    if (!Number.isSafeInteger(primitive.primitiveIndex) || primitive.primitiveIndex < 0) throw new Error('Invalid selected primitive index');
    if (primitive.materialIndex !== undefined) {
      if (!Number.isSafeInteger(primitive.materialIndex) || primitive.materialIndex < 0 || primitive.materialIndex >= scene.materials.length) {
        throw new Error('Invalid selected material index');
      }
      materials.add(primitive.materialIndex);
    }
    drawCount += instanceCount;
    if (!Number.isSafeInteger(drawCount) || drawCount > limits.maxDraws) throw new Error('Selected-scene draw limit exceeded');
    primitives.push(Object.freeze({ sourceIndex, primitive }));
  }
  return Object.freeze({
    primitives: Object.freeze(primitives),
    materialIndices: Object.freeze([...materials].sort((a, b) => a - b)),
    drawCount,
  });
}
