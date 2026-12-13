import type { PreparedGltfClusterScene } from '../../gltf/gltf-cluster-scene.ts';
import type { ViewerHiZStaticCluster } from './viewer-hiz-cluster-orchestrator.ts';
import type { ViewerHiZWorldAabb } from './viewer-hiz-projection.ts';

export class ViewerHiZGltfClusterAdapterError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerHiZGltfClusterAdapterError';
  }
}

export interface ViewerHiZGltfClusterAdapterOptions {
  /** Pass source-document skin links when the scene was parsed with external deformation support. */
  readonly skinnedNodeIndices?: readonly number[];
  /** Pass source-document morph mesh links when morph metadata was handled externally. */
  readonly morphedMeshIndices?: readonly number[];
  readonly maxClusterCount?: number;
  /** Bounds the packed cluster index buffers retained by the prepared primitive set. */
  readonly maxPackedIndexBytes?: number;
}

export interface ViewerHiZGltfClusterCommand extends ViewerHiZStaticCluster {
  readonly commandIndex: number;
  /** Index ranges are relative to this primitive's packed cluster index buffer. */
  readonly primitiveArrayIndex: number;
  readonly sourcePrimitiveIndex: number;
  readonly meshIndex: number;
  readonly nodeIndex: number;
  readonly clusterIndex: number;
}

export type ViewerHiZGltfClusterUpdate =
  | {
      readonly state: 'ready';
      readonly commands: readonly ViewerHiZGltfClusterCommand[];
      readonly failOpenCommandCount: number;
    }
  | {
      readonly state: 'fallback';
      readonly reason: 'cluster-count-cap' | 'index-byte-cap' | 'invalid-prepared-scene';
      readonly commands: readonly [];
      readonly failOpenCommandCount: 0;
    };

export interface ViewerHiZGltfClusterAdapter {
  /** Exact prepared scene whose primitive/node identities back the returned commands. */
  readonly preparedScene: PreparedGltfClusterScene;
  /** Re-reads current Node world matrices; call after scene animation and before projecting. */
  updateWorldBounds(): ViewerHiZGltfClusterUpdate;
}

/** An unbounded box is deliberately rejected by projection as fail-open/visible. */
function unbounded(): ViewerHiZWorldAabb {
  return Object.freeze({
    min: Object.freeze([-Infinity, -Infinity, -Infinity]),
    max: Object.freeze([Infinity, Infinity, Infinity]),
  });
}

const fp64 = new DataView(new ArrayBuffer(8));

function nextFloat64(value: number, direction: 'down' | 'up'): number {
  if (!Number.isFinite(value) || value === 0) return value;
  fp64.setFloat64(0, value, false);
  let bits = fp64.getBigUint64(0, false);
  const incrementBits = (direction === 'up') === (value > 0);
  bits = incrementBits ? bits + 1n : bits - 1n;
  fp64.setBigUint64(0, bits, false);
  return fp64.getFloat64(0, false);
}

function finiteAffine(matrix: ArrayLike<number>): boolean {
  if (matrix.length !== 16 || matrix[3] !== 0 || matrix[7] !== 0 || matrix[11] !== 0 || matrix[15] !== 1) return false;
  for (let i = 0; i < 16; i += 1) if (!Number.isFinite(matrix[i])) return false;
  return true;
}

export function transformViewerHiZGltfLocalBounds(
  matrix: ArrayLike<number>,
  local: { readonly min: ArrayLike<number>; readonly max: ArrayLike<number> },
): ViewerHiZWorldAabb | undefined {
  if (!finiteAffine(matrix) || local.min.length < 3 || local.max.length < 3) return undefined;
  const min = new Array<number>(3);
  const max = new Array<number>(3);
  for (let axis = 0; axis < 3; axis += 1) {
    const translation = matrix[12 + axis]!;
    let lo = translation;
    let hi = translation;
    let magnitude = Math.abs(translation);
    for (let sourceAxis = 0; sourceAxis < 3; sourceAxis += 1) {
      const lower = local.min[sourceAxis]!;
      const upper = local.max[sourceAxis]!;
      const coefficient = matrix[sourceAxis * 4 + axis]!;
      if (!Number.isFinite(lower) || !Number.isFinite(upper) || lower > upper) return undefined;
      const first = coefficient * lower;
      const second = coefficient * upper;
      if (!Number.isFinite(first) || !Number.isFinite(second)) return undefined;
      lo += Math.min(first, second);
      hi += Math.max(first, second);
      magnitude += Math.max(Math.abs(first), Math.abs(second));
    }
    if (!Number.isFinite(lo) || !Number.isFinite(hi) ||
        !Number.isFinite(Math.fround(lo)) || !Number.isFinite(Math.fround(hi))) return undefined;
    // Cover the rounding accumulated by three products and additions, then step outward.
    const guard = Math.max(1, magnitude) * Number.EPSILON * 32;
    min[axis] = nextFloat64(lo - guard, 'down');
    max[axis] = nextFloat64(hi + guard, 'up');
  }
  return Object.freeze({
    min: Object.freeze(min),
    max: Object.freeze(max),
  });
}

function validateIndexSet(values: readonly number[] | undefined, label: string): Set<number> {
  if (values === undefined) return new Set<number>();
  if (!Array.isArray(values)) throw new ViewerHiZGltfClusterAdapterError(label + ' must be an array');
  const result = new Set<number>();
  for (const value of values) {
    if (!Number.isSafeInteger(value) || value < 0) throw new ViewerHiZGltfClusterAdapterError(label + ' entries must be nonnegative safe integers');
    result.add(value);
  }
  return result;
}

function hasSkinAttributes(primitive: { readonly attributes?: Record<string, unknown> }): boolean | undefined {
  const attributes: unknown = primitive.attributes;
  if (attributes === undefined) return false;
  if (attributes === null || typeof attributes !== 'object' || Array.isArray(attributes)) return undefined;
  return Object.hasOwn(attributes, 'JOINTS_0') || Object.hasOwn(attributes, 'JOINTS_1') ||
    Object.hasOwn(attributes, 'WEIGHTS_0') || Object.hasOwn(attributes, 'WEIGHTS_1');
}

function validatePrepared(prepared: PreparedGltfClusterScene): boolean {
  if (!prepared || typeof prepared !== 'object' || !Array.isArray(prepared.clusters) ||
      !Array.isArray(prepared.primitives) || !prepared.scene || !Array.isArray(prepared.scene.meshInstances)) return false;
  for (const [index, cluster] of prepared.clusters.entries()) {
    if (!cluster || !Number.isSafeInteger(cluster.commandIndex) || cluster.commandIndex !== index ||
        !Number.isSafeInteger(cluster.primitiveArrayIndex) || cluster.primitiveArrayIndex < 0 ||
        cluster.primitiveArrayIndex >= prepared.primitives.length ||
        !Number.isSafeInteger(cluster.nodeIndex) || cluster.nodeIndex < 0 ||
        !Number.isSafeInteger(cluster.clusterIndex) || cluster.clusterIndex < 0 ||
        !Number.isSafeInteger(cluster.firstIndex) || cluster.firstIndex < 0 ||
        !Number.isSafeInteger(cluster.indexCount) || cluster.indexCount <= 0 ||
        cluster.indexCount % 3 !== 0) return false;
    const primitive = prepared.primitives[cluster.primitiveArrayIndex]!;
    const instance = prepared.scene.meshInstances[cluster.instanceIndex];
    if (!instance || instance.node !== cluster.node || instance.nodeIndex !== cluster.nodeIndex ||
        instance.meshIndex !== cluster.meshIndex || prepared.scene.getNode(cluster.nodeIndex) !== cluster.node) return false;
    const descriptor = primitive.clusters[cluster.clusterIndex];
    if (!descriptor || descriptor.firstIndex !== cluster.firstIndex || descriptor.indexCount !== cluster.indexCount ||
        cluster.firstIndex + cluster.indexCount > primitive.indices.length ||
        primitive !== cluster.primitiveClusters || primitive.primitive !== cluster.primitive) return false;
  }
  for (const primitive of prepared.primitives) {
    if (!(primitive.indices instanceof Uint32Array) || !primitive.primitive || typeof primitive.primitive !== 'object') return false;
    if (hasSkinAttributes(primitive.primitive) !== false) return false;
  }
  return true;
}

/**
 * Adapt already clustered static GLB primitives to one Hi-Z indexed command per
 * instance/cluster. This module performs no GPU work and never culls on failure.
 *
 * parseStaticSceneGLB rejects skins and morphs by default. If the caller used an
 * external deformation path, it must pass source-document skin/morph indices in
 * options; those commands receive unbounded bounds so the projection predicate
 * keeps them visible. Current node world matrices are re-read on every update.
 */
export function createViewerHiZGltfClusterAdapter(
  prepared: PreparedGltfClusterScene,
  options: ViewerHiZGltfClusterAdapterOptions = {},
): ViewerHiZGltfClusterAdapter {
  if (!options || typeof options !== 'object') throw new ViewerHiZGltfClusterAdapterError('options must be an object');
  const maxClusterCount = options.maxClusterCount ?? 65_536;
  const maxPackedIndexBytes = options.maxPackedIndexBytes ?? 64 * 1024 * 1024;
  if (!Number.isSafeInteger(maxClusterCount) || maxClusterCount <= 0) {
    throw new ViewerHiZGltfClusterAdapterError('maxClusterCount must be a positive safe integer');
  }
  if (!Number.isSafeInteger(maxPackedIndexBytes) || maxPackedIndexBytes <= 0) {
    throw new ViewerHiZGltfClusterAdapterError('maxPackedIndexBytes must be a positive safe integer');
  }
  const skinnedNodes = validateIndexSet(options.skinnedNodeIndices, 'skinnedNodeIndices');
  const morphedMeshes = validateIndexSet(options.morphedMeshIndices, 'morphedMeshIndices');

  let invalidReason: 'invalid-prepared-scene' | 'cluster-count-cap' | 'index-byte-cap' | undefined;
  if (!prepared || typeof prepared !== 'object' || !Array.isArray(prepared.clusters)) {
    invalidReason = 'invalid-prepared-scene';
  } else if (prepared.clusters.length > maxClusterCount) invalidReason = 'cluster-count-cap';
  else {
    let valid = false;
    try { valid = validatePrepared(prepared); }
    catch { valid = false; }
    if (!valid) invalidReason = 'invalid-prepared-scene';
    else {
      let totalBytes = 0;
      for (const primitive of prepared.primitives) {
        const bytes = primitive.indices.byteLength;
        if (!Number.isSafeInteger(bytes) || bytes > maxPackedIndexBytes - totalBytes) {
          invalidReason = 'index-byte-cap';
          break;
        }
        totalBytes += bytes;
      }
    }
  }

  return Object.freeze({
    preparedScene: prepared,
    updateWorldBounds(): ViewerHiZGltfClusterUpdate {
      if (invalidReason !== undefined) {
        return Object.freeze({
          state: 'fallback',
          reason: invalidReason,
          commands: Object.freeze([]) as readonly [],
          failOpenCommandCount: 0 as const,
        });
      }

      const commands: ViewerHiZGltfClusterCommand[] = [];
      let failOpenCommandCount = 0;
      for (const cluster of prepared.clusters) {
        const unsupportedDeformation = skinnedNodes.has(cluster.nodeIndex) || morphedMeshes.has(cluster.meshIndex);
        let transformed: ViewerHiZWorldAabb | undefined;
        if (!unsupportedDeformation) {
          try { transformed = transformViewerHiZGltfLocalBounds(cluster.node.getWorldMatrix(), cluster.localBounds); }
          catch { transformed = undefined; }
        }
        if (transformed === undefined) failOpenCommandCount += 1;
        commands.push(Object.freeze({
          commandIndex: cluster.commandIndex,
          bounds: transformed ?? unbounded(),
          draw: Object.freeze({
            indexCount: cluster.indexCount,
            firstIndex: cluster.firstIndex,
            baseVertex: 0,
          }),
          primitiveArrayIndex: cluster.primitiveArrayIndex,
          sourcePrimitiveIndex: cluster.primitiveClusters.sourcePrimitiveIndex,
          meshIndex: cluster.meshIndex,
          nodeIndex: cluster.nodeIndex,
          clusterIndex: cluster.clusterIndex,
        }));
      }
      return Object.freeze({
        state: 'ready',
        commands: Object.freeze(commands),
        failOpenCommandCount,
      });
    },
  });
}
