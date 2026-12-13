import type { GltfAnimationClip } from '../gltf/animation/gltf-animation.ts';
import type { ImportedGltfScene } from '../gltf/gltf-scene.ts';
import type { StaticMaterial, StaticPrimitive } from '../gltf/gltf-static-mesh.ts';
import type { Node } from '../scene/scene-graph.ts';
import { determinant3x3, inverseTranspose3x3 } from '../geometry/normal-transform.ts';

const MODEL_UNIFORM_BYTES = 144;

export type InstanceTransform = {
  meshIndex: number;
  node: Node;
  nodeIndex: number;
  modelMatrix: Float32Array;
  normalMatrix?: Float32Array;
  determinant: number;
  singular: boolean;
};

export type Bounds = {
  center: [number, number, number];
  radius: number;
  min: Float64Array;
  max: Float64Array;
};

export type ViewerSceneData = {
  scene: ImportedGltfScene;
  primitives: readonly StaticPrimitive[];
  materials: readonly StaticMaterial[];
  animations: readonly GltfAnimationClip[];
};

export function prepareInstanceTransforms(parsed: ViewerSceneData): {
  transforms: InstanceTransform[];
  skippedSingular: number;
} {
  const transforms: InstanceTransform[] = [];
  let skippedSingular = 0;
  for (const instance of parsed.scene.meshInstances) {
    const modelMatrix = instance.node.worldMatrix;
    if (![...modelMatrix].every(Number.isFinite)) {
      throw new Error(`Node ${instance.nodeIndex} has a non-finite world transform.`);
    }
    const determinant = determinant3x3(modelMatrix);
    const scale = Math.max(
      Math.hypot(modelMatrix[0]!, modelMatrix[1]!, modelMatrix[2]!),
      Math.hypot(modelMatrix[4]!, modelMatrix[5]!, modelMatrix[6]!),
      Math.hypot(modelMatrix[8]!, modelMatrix[9]!, modelMatrix[10]!),
    );
    if (!Number.isFinite(determinant) || !Number.isFinite(scale)) {
      throw new Error(`Node ${instance.nodeIndex} has a world transform outside the viewer numeric range.`);
    }
    let normalMatrix: Float32Array | undefined;
    let singular = false;
    try {
      normalMatrix = inverseTranspose3x3(modelMatrix);
    } catch (error) {
      if (!(error instanceof RangeError) || !error.message.includes('singular or near-singular')) throw error;
      singular = true;
      skippedSingular += 1;
    }
    if (scale === 0) {
      singular = true;
      normalMatrix = undefined;
    }
    if (singular && normalMatrix !== undefined) normalMatrix = undefined;
    transforms.push({
      meshIndex: instance.meshIndex,
      node: instance.node,
      nodeIndex: instance.nodeIndex,
      modelMatrix,
      ...(normalMatrix === undefined ? {} : { normalMatrix }),
      determinant,
      singular,
    });
  }
  return { transforms, skippedSingular };
}

export function calculateBounds(primitives: readonly StaticPrimitive[], instances: readonly InstanceTransform[]): Bounds {
  const byMesh = new Map<number, StaticPrimitive[]>();
  const localBounds = new Map<StaticPrimitive, { minimum: [number, number, number]; maximum: [number, number, number] }>();
  for (const primitive of primitives) {
    const list = byMesh.get(primitive.meshIndex) ?? [];
    list.push(primitive);
    byMesh.set(primitive.meshIndex, list);

    const localMin: [number, number, number] = [Infinity, Infinity, Infinity];
    const localMax: [number, number, number] = [-Infinity, -Infinity, -Infinity];
    for (let offset = 0; offset < primitive.positions.length; offset += 3) {
      for (let axis = 0; axis < 3; axis += 1) {
        const value = primitive.positions[offset + axis]!;
        localMin[axis] = Math.min(localMin[axis], value);
        localMax[axis] = Math.max(localMax[axis], value);
      }
    }
    localBounds.set(primitive, { minimum: localMin, maximum: localMax });
  }

  const minimum: [number, number, number] = [Infinity, Infinity, Infinity];
  const maximum: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  let transformedCornerCount = 0;
  for (const instance of instances) {
    for (const primitive of byMesh.get(instance.meshIndex) ?? []) {
      const bounds = localBounds.get(primitive)!;
      for (let corner = 0; corner < 8; corner += 1) {
        const x = (corner & 1) === 0 ? bounds.minimum[0] : bounds.maximum[0];
        const y = (corner & 2) === 0 ? bounds.minimum[1] : bounds.maximum[1];
        const z = (corner & 4) === 0 ? bounds.minimum[2] : bounds.maximum[2];
        const matrix = instance.modelMatrix;
        const world = [
          matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]!,
          matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]!,
          matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]!,
        ];
        if (!world.every(Number.isFinite)) {
          throw new Error(`Node ${instance.nodeIndex} transforms mesh bounds outside the viewer numeric range.`);
        }
        for (let axis = 0; axis < 3; axis += 1) {
          minimum[axis] = Math.min(minimum[axis], world[axis]!);
          maximum[axis] = Math.max(maximum[axis], world[axis]!);
        }
        transformedCornerCount += 1;
      }
    }
  }
  if (transformedCornerCount === 0) {
    throw new Error('The selected scene has no visible mesh instances to render.');
  }

  const center: [number, number, number] = [
    (minimum[0] + maximum[0]) * 0.5,
    (minimum[1] + maximum[1]) * 0.5,
    (minimum[2] + maximum[2]) * 0.5,
  ];
  const radius = Math.max(
    Math.hypot(maximum[0] - center[0], maximum[1] - center[1], maximum[2] - center[2]),
    0.01,
  );
  if (![...center, radius].every(Number.isFinite)) {
    throw new Error('Transformed model bounds are outside the viewer numeric range.');
  }
  return { center, radius, min: new Float64Array(minimum), max: new Float64Array(maximum) };
}

export function modelUniforms(instance: InstanceTransform): Float32Array {
  const uniforms = new Float32Array(MODEL_UNIFORM_BYTES / 4);
  if (!instance.singular && instance.normalMatrix) {
    uniforms.set(instance.modelMatrix, 0);
    uniforms.set(instance.normalMatrix, 16);
    uniforms.set([instance.determinant < 0 ? -1 : 1, 0, 0, 0], 32);
  }
  return uniforms;
}
