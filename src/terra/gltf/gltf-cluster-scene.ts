/**
 * CPU preprocessing that binds imported glTF mesh primitives to scene instances
 * and prepares conservative world-space cluster spheres for later culling.
 * This module creates no GPU resources, draw batches, LODs, or occlusion data.
 */
import type { ClusterCullInput } from '../geometry/cluster-cull-gpu.ts';
import { clusterTriangleMesh, type MeshClusterBounds, type MeshClusterDescriptor, type MeshClusterResult } from '../geometry/mesh-clusters.ts';
import { Node } from '../scene/scene-graph.ts';
import type { ImportedGltfScene } from './gltf-scene.ts';
import type { StaticMaterial, StaticPrimitive } from './gltf-static-mesh.ts';

export class GltfClusterSceneError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfClusterSceneError';
  }
}

export interface GltfClusterSceneInput {
  readonly scene: ImportedGltfScene;
  readonly primitives: readonly StaticPrimitive[];
  readonly materials: readonly StaticMaterial[];
}

export interface GltfClusterSceneOptions {
  readonly maxTrianglesPerCluster?: number;
  /** Reject before expanding per-instance clusters when the bounded count is exceeded. */
  readonly maxInstanceClusters?: number;
}

export interface WorldSphere {
  readonly center: readonly [number, number, number];
  readonly radius: number;
}

/** One unique used glTF primitive, clustered once and shared by all instances. */
export interface PreparedGltfPrimitiveClusters {
  readonly sourcePrimitiveIndex: number;
  readonly meshIndex: number;
  readonly primitiveIndex: number;
  readonly primitive: StaticPrimitive;
  readonly materialIndex: number | undefined;
  readonly material: StaticMaterial | undefined;
  /** Packed source indices, retained once per primitive. */
  readonly indices: Uint32Array;
  readonly clusters: readonly MeshClusterDescriptor[];
  readonly sourceTriangleCount: number;
}

/** A flat draw/cull command mapping for one primitive cluster on one node. */
export interface PreparedGltfInstanceCluster extends ClusterCullInput {
  readonly commandIndex: number;
  readonly primitiveClusters: PreparedGltfPrimitiveClusters;
  readonly primitive: StaticPrimitive;
  readonly primitiveArrayIndex: number;
  readonly meshIndex: number;
  readonly primitiveIndex: number;
  readonly materialIndex: number | undefined;
  readonly material: StaticMaterial | undefined;
  readonly instanceIndex: number;
  readonly nodeIndex: number;
  readonly node: Node;
  readonly clusterIndex: number;
  readonly localBounds: MeshClusterBounds;
  readonly worldSphere: WorldSphere;
}

export interface PreparedGltfClusterScene {
  readonly scene: ImportedGltfScene;
  readonly materials: readonly StaticMaterial[];
  readonly primitives: readonly PreparedGltfPrimitiveClusters[];
  /** Stable command order. Every value also implements ClusterCullInput. */
  readonly clusters: readonly PreparedGltfInstanceCluster[];
  /** Current cull payloads. Sphere getters reflect updateWorldBounds(). */
  readonly cullInputs: readonly ClusterCullInput[];
  /** Recompute per-instance bounds from current node transforms without reclustering. */
  updateWorldBounds(): void;
}

interface RecordObject {
  readonly [key: string]: unknown;
}

function isObject(value: unknown): value is RecordObject {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function validIndex(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
}

function validateScene(value: unknown): ImportedGltfScene {
  if (!isObject(value) || !Array.isArray(value.roots) || !Array.isArray(value.nodes) ||
      !Array.isArray(value.meshInstances) || typeof value.getNode !== 'function') {
    throw new GltfClusterSceneError('input.scene must satisfy the ImportedGltfScene contract');
  }
  const scene = value as unknown as ImportedGltfScene;
  const listed = new Set<Node>();
  for (const [index, node] of scene.nodes.entries()) {
    if (!(node instanceof Node) || listed.has(node)) {
      throw new GltfClusterSceneError('scene.nodes[' + index + '] must be a unique Terra Node');
    }
    listed.add(node);
  }
  for (const [index, root] of scene.roots.entries()) {
    if (!(root instanceof Node) || !listed.has(root)) {
      throw new GltfClusterSceneError('scene.roots[' + index + '] must reference a listed Terra Node');
    }
  }
  return scene;
}

function validateInput(value: unknown): {
  scene: ImportedGltfScene;
  primitives: readonly StaticPrimitive[];
  materials: readonly StaticMaterial[];
} {
  if (!isObject(value)) throw new GltfClusterSceneError('input must be an imported scene GLB result');
  const scene = validateScene(value.scene);
  if (!Array.isArray(value.primitives)) throw new GltfClusterSceneError('input.primitives must be an array');
  if (!Array.isArray(value.materials)) throw new GltfClusterSceneError('input.materials must be an array');
  const primitives = value.primitives as readonly StaticPrimitive[];
  const materials = value.materials as readonly StaticMaterial[];
  for (const [index, materialValue] of materials.entries()) {
    if (!isObject(materialValue)) {
      throw new GltfClusterSceneError('materials[' + index + '] must be an imported material object');
    }
    const material = materialValue as unknown as StaticMaterial;
    if (!(material.baseColorFactor instanceof Float32Array) || material.baseColorFactor.length !== 4 ||
        !(material.emissiveFactor instanceof Float32Array) || material.emissiveFactor.length !== 3 ||
        ![material.metallicFactor, material.roughnessFactor, material.alphaCutoff].every(Number.isFinite) ||
        !['OPAQUE', 'MASK', 'BLEND'].includes(material.alphaMode) || typeof material.doubleSided !== 'boolean') {
      throw new GltfClusterSceneError('materials[' + index + '] does not satisfy the StaticMaterial contract');
    }
  }

  const uniquePrimitiveKeys = new Set<string>();
  for (const [index, primitiveValue] of primitives.entries()) {
    if (!isObject(primitiveValue)) {
      throw new GltfClusterSceneError('primitives[' + index + '] must be an object');
    }
    const primitive = primitiveValue as unknown as StaticPrimitive;
    if (!validIndex(primitive.meshIndex) || !validIndex(primitive.primitiveIndex)) {
      throw new GltfClusterSceneError('primitives[' + index + '] meshIndex/primitiveIndex must be nonnegative safe integers');
    }
    if (primitive.mode !== 4) {
      throw new GltfClusterSceneError('primitives[' + index + '] must be a triangle-list primitive');
    }
    if (!(primitive.positions instanceof Float32Array) || primitive.positions.length % 3 !== 0) {
      throw new GltfClusterSceneError('primitives[' + index + '].positions must be a Float32Array of xyz vertices');
    }
    if (!(primitive.indices instanceof Uint32Array) || primitive.indices.length === 0 ||
        primitive.indices.length % 3 !== 0) {
      throw new GltfClusterSceneError('primitives[' + index + '].indices must contain indexed triangles');
    }
    if (primitive.materialIndex !== undefined &&
        (!validIndex(primitive.materialIndex) || primitive.materialIndex >= materials.length)) {
      throw new GltfClusterSceneError('primitives[' + index + '].materialIndex is outside input.materials');
    }
    const key = String(primitive.meshIndex) + ':' + String(primitive.primitiveIndex);
    if (uniquePrimitiveKeys.has(key)) {
      throw new GltfClusterSceneError('duplicate primitive link for mesh ' + primitive.meshIndex +
        ', primitive ' + primitive.primitiveIndex);
    }
    uniquePrimitiveKeys.add(key);
  }

  const seenNodeIndices = new Set<number>();
  const listedNodes = new Set(scene.nodes);
  for (const [index, instanceValue] of scene.meshInstances.entries()) {
    if (!isObject(instanceValue)) {
      throw new GltfClusterSceneError('scene.meshInstances[' + index + '] must be an object');
    }
    const instance = instanceValue as unknown as { meshIndex: unknown; nodeIndex: unknown; node: unknown };
    if (!validIndex(instance.meshIndex) || !validIndex(instance.nodeIndex) ||
        !(instance.node instanceof Node) || !listedNodes.has(instance.node)) {
      throw new GltfClusterSceneError('scene.meshInstances[' + index + '] has an invalid mesh/node reference');
    }
    if (seenNodeIndices.has(instance.nodeIndex)) {
      throw new GltfClusterSceneError('scene.meshInstances repeats nodeIndex ' + instance.nodeIndex);
    }
    seenNodeIndices.add(instance.nodeIndex);
    let indexedNode: Node | undefined;
    try {
      indexedNode = scene.getNode(instance.nodeIndex);
    } catch (error) {
      throw new GltfClusterSceneError('scene.getNode(' + instance.nodeIndex + ') failed: ' +
        (error instanceof Error ? error.message : String(error)));
    }
    if (indexedNode !== instance.node) {
      throw new GltfClusterSceneError('scene.meshInstances[' + index + '] disagrees with getNode(nodeIndex)');
    }
  }
  return { scene, primitives, materials };
}

function affineMatrix(node: Node, instanceIndex: number): Float32Array {
  const matrix = node.worldMatrix;
  if (matrix.length !== 16) {
    throw new GltfClusterSceneError('mesh instance ' + instanceIndex + ' worldMatrix must contain 16 values');
  }
  for (let index = 0; index < 16; index += 1) {
    if (!Number.isFinite(matrix[index])) {
      throw new GltfClusterSceneError('mesh instance ' + instanceIndex + ' worldMatrix[' + index + '] must be finite');
    }
  }
  if (matrix[3] !== 0 || matrix[7] !== 0 || matrix[11] !== 0 || matrix[15] !== 1) {
    throw new GltfClusterSceneError('mesh instance ' + instanceIndex + ' worldMatrix must be affine');
  }
  return matrix;
}

/**
 * Conservative upper estimate for the largest stretch of the linear transform.
 * Both Frobenius(A) and sqrt(||A||1 * ||A||infinity) upper-bound its spectral
 * norm. Their minimum remains an upper bound and is exact for identity and
 * diagonal nonuniform/negative scales. Rotation plus scale can still be loose.
 */
function maximumStretch(matrix: Float32Array): number {
  let frobeniusSquared = 0;
  const columnSums = [0, 0, 0];
  const rowSums = [0, 0, 0];
  const rows = [
    [matrix[0]!, matrix[4]!, matrix[8]!],
    [matrix[1]!, matrix[5]!, matrix[9]!],
    [matrix[2]!, matrix[6]!, matrix[10]!],
  ];
  for (let row = 0; row < 3; row += 1) {
    for (let column = 0; column < 3; column += 1) {
      const magnitude = Math.abs(rows[row]![column]!);
      frobeniusSquared += magnitude * magnitude;
      rowSums[row]! += magnitude;
      columnSums[column]! += magnitude;
    }
  }
  const frobenius = Math.sqrt(frobeniusSquared);
  const inducedUpperBound = Math.sqrt(Math.max(...columnSums) * Math.max(...rowSums));
  const estimate = Math.min(frobenius, inducedUpperBound);
  if (!Number.isFinite(estimate)) {
    throw new GltfClusterSceneError('world transform has a non-finite maximum stretch');
  }
  return estimate * (1 + 8 * Number.EPSILON);
}

interface PreparedWorldTransform {
  readonly matrix: Float32Array;
  readonly maximumStretch: number;
}

function prepareWorldTransform(node: Node, instanceIndex: number): PreparedWorldTransform {
  const matrix = affineMatrix(node, instanceIndex);
  return { matrix, maximumStretch: maximumStretch(matrix) };
}

function transformedSphere(
  transform: PreparedWorldTransform,
  localBounds: MeshClusterBounds,
  instanceIndex: number,
): WorldSphere {
  const matrix = transform.matrix;
  const [x, y, z] = localBounds.center;
  const center: [number, number, number] = [
    matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]!,
    matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]!,
    matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]!,
  ];
  for (let axis = 0; axis < 3; axis += 1) {
    if (!Number.isFinite(center[axis]) || !Number.isFinite(Math.fround(center[axis]!))) {
      throw new GltfClusterSceneError('mesh instance ' + instanceIndex + ' sphere center is not finite Float32');
    }
  }
  const scaledRadius = localBounds.radius * transform.maximumStretch;
  const radius = scaledRadius + Math.max(1, scaledRadius) * Number.EPSILON * 16;
  if (!Number.isFinite(radius) || !Number.isFinite(Math.fround(radius))) {
    throw new GltfClusterSceneError('mesh instance ' + instanceIndex + ' sphere radius is not finite Float32');
  }
  return Object.freeze({
    center: Object.freeze(center) as readonly [number, number, number],
    radius,
  });
}

/**
 * Cluster every used unique primitive once and attach local clusters to each
 * scene instance. Flat cull input order identifies the corresponding draw link.
 */
export function prepareGltfClusterScene(
  inputValue: GltfClusterSceneInput,
  options: GltfClusterSceneOptions = {},
): PreparedGltfClusterScene {
  const input = validateInput(inputValue);
  if (!isObject(options)) throw new GltfClusterSceneError('options must be an object');
  const optionValue = (options as unknown as RecordObject).maxTrianglesPerCluster;
  const maxTrianglesPerCluster = optionValue === undefined ? 128 : optionValue;
  if (typeof maxTrianglesPerCluster !== 'number' || !Number.isSafeInteger(maxTrianglesPerCluster) || maxTrianglesPerCluster < 1) {
    throw new GltfClusterSceneError('maxTrianglesPerCluster must be a positive safe integer');
  }

  // Snapshot immutable instance links so later array or record mutations cannot remap commands;
  // Node objects intentionally remain live so animation/world-transform updates are observed.
  const meshInstances = Object.freeze(input.scene.meshInstances.map((instance) => Object.freeze({
    node: instance.node,
    nodeIndex: instance.nodeIndex,
    meshIndex: instance.meshIndex,
  })));
  const primitivesByMesh = new Map<number, Array<{ sourceIndex: number; primitive: StaticPrimitive }>>();
  for (let sourceIndex = 0; sourceIndex < input.primitives.length; sourceIndex += 1) {
    const primitive = input.primitives[sourceIndex]!;
    const entries = primitivesByMesh.get(primitive.meshIndex) ?? [];
    entries.push({ sourceIndex, primitive });
    primitivesByMesh.set(primitive.meshIndex, entries);
  }
  const usedMeshes = new Set<number>();
  for (const instance of meshInstances) usedMeshes.add(instance.meshIndex);
  for (const meshIndex of usedMeshes) {
    if (!primitivesByMesh.has(meshIndex)) {
      throw new GltfClusterSceneError('scene references mesh ' + meshIndex + ' with no imported primitives');
    }
  }

  const preparedBySourceIndex = new Map<number, PreparedGltfPrimitiveClusters>();
  const preparedArrayIndexBySource = new Map<number, number>();
  const preparedPrimitives: PreparedGltfPrimitiveClusters[] = [];
  for (let sourceIndex = 0; sourceIndex < input.primitives.length; sourceIndex += 1) {
    const primitive = input.primitives[sourceIndex]!;
    if (!usedMeshes.has(primitive.meshIndex)) continue;
    let localClusters: MeshClusterResult;
    try {
      localClusters = clusterTriangleMesh(
        primitive.positions,
        primitive.indices,
        { maxTriangles: maxTrianglesPerCluster },
      );
    } catch (error) {
      throw new GltfClusterSceneError('primitive ' + sourceIndex + ' clustering failed: ' +
        (error instanceof Error ? error.message : String(error)));
    }
    const materialIndex = primitive.materialIndex as number | undefined;
    const prepared: PreparedGltfPrimitiveClusters = Object.freeze({
      sourcePrimitiveIndex: sourceIndex,
      meshIndex: primitive.meshIndex,
      primitiveIndex: primitive.primitiveIndex,
      primitive,
      materialIndex,
      material: materialIndex === undefined ? undefined : input.materials[materialIndex],
      indices: localClusters.indices,
      clusters: localClusters.clusters,
      sourceTriangleCount: localClusters.sourceTriangleCount,
    });
    preparedArrayIndexBySource.set(sourceIndex, preparedPrimitives.length);
    preparedPrimitives.push(prepared);
    preparedBySourceIndex.set(sourceIndex, prepared);
  }

  const maxInstanceClusters = options.maxInstanceClusters;
  if (maxInstanceClusters !== undefined) {
    if (typeof maxInstanceClusters !== 'number' || !Number.isSafeInteger(maxInstanceClusters) || maxInstanceClusters < 1) {
      throw new GltfClusterSceneError('maxInstanceClusters must be a positive safe integer');
    }
    const clusterCountByMesh = new Map<number, number>();
    for (const primitive of preparedPrimitives) {
      const count = (clusterCountByMesh.get(primitive.meshIndex) ?? 0) + primitive.clusters.length;
      if (!Number.isSafeInteger(count)) throw new GltfClusterSceneError('instance cluster count exceeds safe integer limits');
      clusterCountByMesh.set(primitive.meshIndex, count);
    }
    let total = 0;
    for (const instance of meshInstances) {
      const count = clusterCountByMesh.get(instance.meshIndex) ?? 0;
      if (count > maxInstanceClusters - total) {
        throw new GltfClusterSceneError('instance cluster count exceeds maxInstanceClusters');
      }
      total += count;
    }
  }

  const clusterEntries: PreparedGltfInstanceCluster[] = [];
  const sphereHolders: Array<{ current: WorldSphere }> = [];
  for (let instanceIndex = 0; instanceIndex < meshInstances.length; instanceIndex += 1) {
    const instance = meshInstances[instanceIndex]!;
    const worldTransform = prepareWorldTransform(instance.node, instanceIndex);
    const meshPrimitives = primitivesByMesh.get(instance.meshIndex)!;
    for (const source of meshPrimitives) {
      const primitiveClusters = preparedBySourceIndex.get(source.sourceIndex)!;
      for (let clusterIndex = 0; clusterIndex < primitiveClusters.clusters.length; clusterIndex += 1) {
        const descriptor = primitiveClusters.clusters[clusterIndex]!;
        const holder = { current: transformedSphere(worldTransform, descriptor.bounds, instanceIndex) };
        sphereHolders.push(holder);
        clusterEntries.push({
          commandIndex: clusterEntries.length,
          primitiveClusters,
          primitive: source.primitive,
          primitiveArrayIndex: preparedArrayIndexBySource.get(source.sourceIndex)!,
          meshIndex: instance.meshIndex,
          primitiveIndex: source.primitive.primitiveIndex,
          materialIndex: source.primitive.materialIndex,
          material: source.primitive.materialIndex === undefined
            ? undefined
            : input.materials[source.primitive.materialIndex],
          instanceIndex,
          nodeIndex: instance.nodeIndex,
          node: instance.node,
          clusterIndex,
          localBounds: descriptor.bounds,
          firstIndex: descriptor.firstIndex,
          indexCount: descriptor.indexCount,
          get center() { return holder.current.center; },
          get radius() { return holder.current.radius; },
          get worldSphere() { return holder.current; },
        });
      }
    }
  }

  const updateWorldBounds = (): void => {
    const pending: Array<{ holder: { current: WorldSphere }; sphere: WorldSphere }> = [];
    let holderIndex = 0;
    for (let instanceIndex = 0; instanceIndex < meshInstances.length; instanceIndex += 1) {
      const instance = meshInstances[instanceIndex]!;
      const worldTransform = prepareWorldTransform(instance.node, instanceIndex);
      for (const source of primitivesByMesh.get(instance.meshIndex)!) {
        const prepared = preparedBySourceIndex.get(source.sourceIndex)!;
        for (const descriptor of prepared.clusters) {
          pending.push({
            holder: sphereHolders[holderIndex]!,
            sphere: transformedSphere(worldTransform, descriptor.bounds, instanceIndex),
          });
          holderIndex += 1;
        }
      }
    }
    if (holderIndex !== sphereHolders.length) {
      throw new GltfClusterSceneError('prepared sphere mapping no longer matches the scene mesh instances');
    }
    for (const update of pending) update.holder.current = update.sphere;
  };

  return {
    scene: input.scene,
    materials: input.materials,
    primitives: Object.freeze(preparedPrimitives),
    clusters: clusterEntries,
    cullInputs: clusterEntries,
    updateWorldBounds,
  };
}
