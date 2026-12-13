import type { PreparedGltfClusterScene } from '../../gltf/gltf-cluster-scene.ts';
import type { Node } from '../../scene/scene-graph.ts';
import type { StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import {
  getAuthenticPreparedAttributeAwareLodLevels,
  type PreparedAttributeAwareLodSet,
  type PreparedAttributeAwareLodLevel,
} from '../../geometry/attribute-aware-lod-preparation.ts';
import { transformViewerHiZGltfLocalBounds, type ViewerHiZGltfClusterAdapter } from './viewer-hiz-gltf-cluster-adapter.ts';
import type { ViewerHiZWorldAabb } from './viewer-hiz-projection.ts';
import type { ViewerHiZLodSceneLevel } from './viewer-hiz-lod-scene-owner.ts';

const MAX_DRAW_ITEMS = 2_048;
const MAX_CLUSTERS = 65_536;
const MAX_LEVELS = 8;
const doubleScratch = new DataView(new ArrayBuffer(8));

export type ViewerHiZLodGltfDrawBoundsFallbackReason =
  | 'invalid-prepared-scene'
  | 'cluster-count-cap'
  | 'command-mismatch'
  | 'missing-primitive-instance-clusters'
  | 'unbounded-cluster'
  | 'changed-instance-transform'
  | 'duplicate-draw-identity'
  | 'draw-count-cap'
  | 'invalid-lod-error-bound';

export interface ViewerHiZLodGltfDrawBoundsInput {
  readonly prepared: PreparedGltfClusterScene;
  /** Called synchronously so generated bounds use current Node transforms. */
  readonly clusterAdapter: Pick<ViewerHiZGltfClusterAdapter, 'preparedScene' | 'updateWorldBounds'>;
  readonly drawItems: readonly {
    readonly drawItemIdentity: object;
    /** The source StaticPrimitive used to build prepared cluster bounds. */
    readonly primitive: StaticPrimitive;
    readonly node: Node;
    /** Exact current model matrix written for the corresponding direct draw. */
    readonly worldMatrix: ArrayLike<number>;
    /** Caller owns this effective matrix and must invalidate the owner whenever it changes. */
    readonly effectiveWorldOverride?: boolean;
    /** Prepared set returned by prepareAttributeAwareLods for this exact source primitive. */
    readonly preparedLodSet?: PreparedAttributeAwareLodSet;
    /** Use only borrowed source geometry with no simplification or displacement. */
    readonly sourceOnly?: boolean;
    /** GPU records uploaded in the same order from preparedLodSet.levels. */
    readonly levels: readonly ViewerHiZLodSceneLevel[];
  }[];
  readonly maxDrawItems?: number;
  readonly maxClusters?: number;
}

export interface ViewerHiZLodGltfDrawBoundsReady {
  readonly state: 'ready';
  /** Bounds retain draw order and are expanded to include every supplied LOD level. */
  readonly drawItems: readonly {
    readonly drawItemIdentity: object;
    readonly primitive: StaticPrimitive;
    readonly node: Node;
    readonly worldBounds: ViewerHiZWorldAabb;
  }[];
}

export interface ViewerHiZLodGltfDrawBoundsFallback {
  readonly state: 'fallback';
  readonly reason: ViewerHiZLodGltfDrawBoundsFallbackReason;
}

export type ViewerHiZLodGltfDrawBoundsResult =
  | ViewerHiZLodGltfDrawBoundsReady
  | ViewerHiZLodGltfDrawBoundsFallback;

interface MutableUnion {
  readonly min: number[];
  readonly max: number[];
  unbounded: boolean;
}

function fallback(reason: ViewerHiZLodGltfDrawBoundsFallbackReason): ViewerHiZLodGltfDrawBoundsFallback {
  return Object.freeze({ state: 'fallback', reason });
}

function copyMatrix(values: ArrayLike<number>): Float32Array | undefined {
  if (!values || values.length !== 16) return undefined;
  const result = new Float32Array(16);
  for (let i = 0; i < 16; i += 1) {
    const value = values[i]!;
    if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value))) return undefined;
    result[i] = value;
  }
  if (result[3] !== 0 || result[7] !== 0 || result[11] !== 0 || result[15] !== 1) return undefined;
  return result;
}

function matricesEqual(a: ArrayLike<number>, b: ArrayLike<number>): boolean {
  if (a.length !== 16 || b.length !== 16) return false;
  for (let i = 0; i < 16; i += 1) if (!Number.isFinite(a[i]) || a[i] !== b[i]) return false;
  return true;
}

function copyFiniteBounds(bounds: ViewerHiZWorldAabb): ViewerHiZWorldAabb | undefined {
  if (!bounds || bounds.min?.length !== 3 || bounds.max?.length !== 3) return undefined;
  const min = new Array<number>(3);
  const max = new Array<number>(3);
  for (let axis = 0; axis < 3; axis += 1) {
    const lo = bounds.min[axis]!;
    const hi = bounds.max[axis]!;
    if (!Number.isFinite(lo) || !Number.isFinite(hi) ||
        !Number.isFinite(Math.fround(lo)) || !Number.isFinite(Math.fround(hi)) || lo > hi) return undefined;
    // Preserve the source cluster adapter's outward-rounded Float64 values.
    min[axis] = lo;
    max[axis] = hi;
  }
  return Object.freeze({ min: Object.freeze(min), max: Object.freeze(max) });
}

function unionInto(current: MutableUnion, bounds: ViewerHiZWorldAabb): void {
  for (let axis = 0; axis < 3; axis += 1) {
    current.min[axis] = Math.min(current.min[axis]!, bounds.min[axis]!);
    current.max[axis] = Math.max(current.max[axis]!, bounds.max[axis]!);
  }
}

function primitiveMapGet(
  map: Map<Node, Map<StaticPrimitive, MutableUnion>>,
  node: Node,
  primitive: StaticPrimitive,
): MutableUnion | undefined {
  return map.get(node)?.get(primitive);
}

function nextFloat64(value: number, direction: 'down' | 'up'): number {
  if (!Number.isFinite(value)) return value;
  if (value === 0) return direction === 'up' ? Number.MIN_VALUE : -Number.MIN_VALUE;
  doubleScratch.setFloat64(0, value, false);
  let bits = doubleScratch.getBigUint64(0, false);
  const increment = (direction === 'up') === (value > 0);
  bits = increment ? bits + 1n : bits - 1n;
  doubleScratch.setBigUint64(0, bits, false);
  return doubleScratch.getFloat64(0, false);
}

/**
 * Use the Frobenius norm of the affine 3×3 linear part as an upper bound on
 * spectral stretch. This intentionally overestimates rotations/scales, but is
 * safe for arbitrary nonuniform scale and shear.
 */
function worldErrorExpansion(
  matrix: ArrayLike<number>,
  levels: readonly PreparedAttributeAwareLodLevel[],
): number | undefined {
  if (!Array.isArray(levels) || levels.length < 1 || levels.length > MAX_LEVELS) return undefined;
  let maxError = 0;
  let previousError = -1;
  const identities = new Set<object>();
  for (let index = 0; index < levels.length; index += 1) {
    const level = levels[index]!;
    if (!level || (index === 0 ? level.kind !== 'source' : level.kind !== 'reduced') ||
        identities.has(level) || !Number.isFinite(level.objectSpaceErrorBound) ||
        level.objectSpaceErrorBound < 0 || !Number.isFinite(Math.fround(level.objectSpaceErrorBound)) ||
        (index === 0 && level.objectSpaceErrorBound !== 0) ||
        level.objectSpaceErrorBound < previousError) return undefined;
    identities.add(level);
    previousError = level.objectSpaceErrorBound;
    maxError = level.objectSpaceErrorBound;
  }
  if (maxError === 0) return 0;

  let sumSquares = 0;
  for (let column = 0; column < 3; column += 1) {
    for (let row = 0; row < 3; row += 1) {
      const value = matrix[column * 4 + row]!;
      sumSquares += value * value;
      if (!Number.isFinite(sumSquares)) return undefined;
    }
  }
  // Bound accumulated square/add rounding outward before sqrt and multiplication.
  const squareGuard = Math.max(Number.MIN_VALUE, Math.abs(sumSquares) * Number.EPSILON * 32);
  const stretch = nextFloat64(Math.sqrt(sumSquares + squareGuard), 'up');
  const product = maxError * stretch;
  if (!Number.isFinite(product)) return undefined;
  const productGuard = Math.max(Number.MIN_VALUE, Math.abs(product) * Number.EPSILON * 32);
  return nextFloat64(product + productGuard, 'up');
}

/**
 * Reuse the GLB cluster adapter's conservative source AABBs and current node
 * transforms, unioning all source clusters to one DrawItem bound. Then expand
 * by the largest authentic symmetric object-space LOD error times a
 * conservative affine stretch upper bound. CPU level records must come from
 * prepareAttributeAwareLods; each supplied GPU record is checked against its
 * exact registered CPU record. The caller remains responsible for uploading
 * that record's arrays into the corresponding GPU buffers; GPU buffer contents
 * are opaque and cannot be verified here. This creates no GPU resources and
 * does not scan source vertices again.
 */
export function buildViewerHiZLodGltfDrawBounds(
  input: ViewerHiZLodGltfDrawBoundsInput,
): ViewerHiZLodGltfDrawBoundsResult {
  if (!input || !input.prepared || !Array.isArray(input.prepared.clusters) ||
      !Array.isArray(input.drawItems) || input.drawItems.length < 1 ||
      !input.clusterAdapter || input.clusterAdapter.preparedScene !== input.prepared ||
      typeof input.clusterAdapter.updateWorldBounds !== 'function') {
    return fallback('invalid-prepared-scene');
  }
  const maxDrawItems = input.maxDrawItems ?? MAX_DRAW_ITEMS;
  const maxClusters = input.maxClusters ?? MAX_CLUSTERS;
  if (!Number.isSafeInteger(maxDrawItems) || maxDrawItems <= 0 || maxDrawItems > 4096 ||
      !Number.isSafeInteger(maxClusters) || maxClusters <= 0) {
    return fallback('invalid-prepared-scene');
  }
  if (input.drawItems.length > maxDrawItems) return fallback('draw-count-cap');
  if (input.prepared.clusters.length > maxClusters) return fallback('cluster-count-cap');

  let clusterUpdate: ReturnType<ViewerHiZGltfClusterAdapter['updateWorldBounds']>;
  try { clusterUpdate = input.clusterAdapter.updateWorldBounds(); }
  catch { return fallback('invalid-prepared-scene'); }
  if (!clusterUpdate || clusterUpdate.state !== 'ready' ||
      !Array.isArray(clusterUpdate.commands) ||
      clusterUpdate.commands.length !== input.prepared.clusters.length) {
    return fallback('invalid-prepared-scene');
  }

  const grouped = new Map<Node, Map<StaticPrimitive, MutableUnion>>();
  const localGrouped = new Map<Node, Map<StaticPrimitive, MutableUnion>>();
  for (let index = 0; index < input.prepared.clusters.length; index += 1) {
    const source = input.prepared.clusters[index]!;
    const command = clusterUpdate.commands[index]!;
    if (!source || !command || source.commandIndex !== index ||
        command.commandIndex !== index ||
        command.primitiveArrayIndex !== source.primitiveArrayIndex ||
        command.sourcePrimitiveIndex !== source.primitiveClusters.sourcePrimitiveIndex ||
        command.meshIndex !== source.meshIndex || command.nodeIndex !== source.nodeIndex ||
        command.clusterIndex !== source.clusterIndex ||
        command.draw.indexCount !== source.indexCount ||
        command.draw.firstIndex !== source.firstIndex || command.draw.baseVertex !== 0 ||
        command.primitiveArrayIndex < 0 ||
        input.prepared.primitives[source.primitiveArrayIndex]?.primitive !== source.primitive ||
        input.prepared.scene.getNode(source.nodeIndex) !== source.node) {
      return fallback('command-mismatch');
    }

    let nodePrimitives = grouped.get(source.node);
    if (!nodePrimitives) {
      nodePrimitives = new Map<StaticPrimitive, MutableUnion>();
      grouped.set(source.node, nodePrimitives);
    }
    let union = nodePrimitives.get(source.primitive);
    if (!union) {
      union = { min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity], unbounded: false };
      nodePrimitives.set(source.primitive, union);
    }
    let localPrimitives = localGrouped.get(source.node);
    if (!localPrimitives) {
      localPrimitives = new Map<StaticPrimitive, MutableUnion>();
      localGrouped.set(source.node, localPrimitives);
    }
    let localUnion = localPrimitives.get(source.primitive);
    if (!localUnion) {
      localUnion = { min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity], unbounded: false };
      localPrimitives.set(source.primitive, localUnion);
    }
    const localBounds = copyFiniteBounds(source.localBounds);
    if (localBounds) unionInto(localUnion, localBounds);
    else localUnion.unbounded = true;
    const bounds = copyFiniteBounds(command.bounds);
    if (!bounds) {
      union.unbounded = true;
      continue;
    }
    unionInto(union, bounds);
  }

  // Prepared LOD geometry is shared across instances. The worker clone must
  // match the imported primitive, but scanning it for every draw multiplies
  // geometry size by instance count. This cache lives only for this
  // synchronous validation; a later rebuild always checks the arrays again.
  const validatedSources = new Map<StaticPrimitive, Set<PreparedAttributeAwareLodLevel>>();
  const seenIdentities = new Set<object>();
  const result: ViewerHiZLodGltfDrawBoundsReady['drawItems'][number][] = [];
  for (const draw of input.drawItems) {
    if (!draw || !draw.drawItemIdentity || !draw.primitive || !draw.node ||
        typeof draw.node.getWorldMatrix !== 'function' || seenIdentities.has(draw.drawItemIdentity)) {
      return fallback(seenIdentities.has(draw?.drawItemIdentity) ? 'duplicate-draw-identity' : 'invalid-prepared-scene');
    }
    seenIdentities.add(draw.drawItemIdentity);
    let currentWorld: ArrayLike<number>;
    try { currentWorld = draw.node.getWorldMatrix(); }
    catch { return fallback('changed-instance-transform'); }
    const currentMatrix = copyMatrix(currentWorld);
    const submittedMatrix = copyMatrix(draw.worldMatrix);
    if (!currentMatrix || !submittedMatrix || (!draw.effectiveWorldOverride && !matricesEqual(currentMatrix, submittedMatrix))) {
      return fallback('changed-instance-transform');
    }
    let union = primitiveMapGet(grouped, draw.node, draw.primitive);
    if (!union) return fallback('missing-primitive-instance-clusters');
    if (union.unbounded) return fallback('unbounded-cluster');
    if (draw.effectiveWorldOverride) {
      const localUnion = primitiveMapGet(localGrouped, draw.node, draw.primitive);
      if (!localUnion || localUnion.unbounded) return fallback('unbounded-cluster');
      const transformed = transformViewerHiZGltfLocalBounds(submittedMatrix, localUnion);
      if (!transformed) return fallback('unbounded-cluster');
      union = { min: Array.from(transformed.min), max: Array.from(transformed.max), unbounded: false };
    }
    if (!Number.isFinite(union.min[0]) || !Number.isFinite(union.max[0])) {
      return fallback('missing-primitive-instance-clusters');
    }
    let errorExpansion: number | undefined;
    if (draw.sourceOnly === true) {
      const level = draw.levels[0];
      if (draw.preparedLodSet !== undefined || draw.levels.length !== 1 || !level ||
          level.geometryIdentity !== draw.primitive || level.sourceLevelIndex !== 0 ||
          level.indexCount !== draw.primitive.indices.length ||
          level.triangleCount !== draw.primitive.indices.length / 3 ||
          level.objectSpaceErrorBound !== 0) return fallback('invalid-lod-error-bound');
      errorExpansion = 0;
    } else {
      const authenticLevels = getAuthenticPreparedAttributeAwareLodLevels(draw.preparedLodSet!);
      if (!authenticLevels || authenticLevels.length !== draw.levels.length ||
          authenticLevels.length < 1 || authenticLevels.length > MAX_LEVELS) {
        return fallback('invalid-lod-error-bound');
      }
      const sourceLevel = authenticLevels[0]!;
      // Worker transfer returns validated copies, so compare the complete source geometry
      // rather than requiring identity with the importer's arrays.
      let primitiveSources = validatedSources.get(draw.primitive);
      if (!primitiveSources?.has(sourceLevel)) {
        if (sourceLevel.kind !== 'source' ||
            sourceLevel.positions.length !== draw.primitive.positions.length ||
            sourceLevel.indices.length !== draw.primitive.indices.length ||
            sourceLevel.positions.some((value, index) => value !== draw.primitive.positions[index]) ||
            sourceLevel.indices.some((value, index) => value !== draw.primitive.indices[index]) ||
            sourceLevel.triangleCount !== draw.primitive.indices.length / 3) {
          return fallback('invalid-lod-error-bound');
        }
        if (!primitiveSources) {
          primitiveSources = new Set<PreparedAttributeAwareLodLevel>();
          validatedSources.set(draw.primitive, primitiveSources);
        }
        primitiveSources.add(sourceLevel);
      }
      for (let levelIndex = 0; levelIndex < authenticLevels.length; levelIndex += 1) {
        const cpuLevel = authenticLevels[levelIndex]!;
        const gpuLevel = draw.levels[levelIndex]!;
        if (!gpuLevel || gpuLevel.sourceLevelIndex !== levelIndex ||
            gpuLevel.geometryIdentity !== cpuLevel || gpuLevel.indexCount !== cpuLevel.indices.length ||
            gpuLevel.triangleCount !== cpuLevel.triangleCount ||
            gpuLevel.objectSpaceErrorBound !== cpuLevel.objectSpaceErrorBound) {
          return fallback('invalid-lod-error-bound');
        }
      }
      errorExpansion = worldErrorExpansion(submittedMatrix, authenticLevels);
      if (errorExpansion === undefined) return fallback('invalid-lod-error-bound');
    }
    const min = new Array<number>(3);
    const max = new Array<number>(3);
    for (let axis = 0; axis < 3; axis += 1) {
      min[axis] = nextFloat64(union.min[axis]! - errorExpansion, 'down');
      max[axis] = nextFloat64(union.max[axis]! + errorExpansion, 'up');
      if (!Number.isFinite(min[axis]) || !Number.isFinite(max[axis]) ||
          !Number.isFinite(Math.fround(min[axis]!)) || !Number.isFinite(Math.fround(max[axis]!))) {
        return fallback('invalid-lod-error-bound');
      }
    }
    result.push(Object.freeze({
      drawItemIdentity: draw.drawItemIdentity,
      primitive: draw.primitive,
      node: draw.node,
      worldBounds: Object.freeze({ min: Object.freeze(min), max: Object.freeze(max) }),
    }));
  }

  return Object.freeze({ state: 'ready', drawItems: Object.freeze(result) });
}
