import type { ViewerHiZStaticDepthDraw } from './viewer-hiz-depth-prepass.ts';
import type { ViewerHiZStaticCluster } from './viewer-hiz-cluster-orchestrator.ts';
import type {
  ViewerHiZLodSceneBuildInput,
  ViewerHiZLodSceneGate,
  ViewerHiZLodSceneLevel,
  ViewerHiZLodSceneInstance,
  ViewerHiZLodSceneGroup,
} from './viewer-hiz-lod-scene-owner.ts';
import type { ViewerHiZWorldAabb } from './viewer-hiz-projection.ts';

const MAX_DRAW_ITEMS = 2_048;
const MAX_GROUPS = 256;
const MAX_LEVELS = 8;

export type ViewerHiZLodDrawAdapterBlockReason =
  | 'unsupported-scene-gate'
  | 'draw-count-cap'
  | 'invalid-draw-order'
  | 'unsupported-draw-item'
  | 'non-opaque-material'
  | 'invalid-lod-levels'
  | 'invalid-instance-transform'
  | 'invalid-cluster-bounds'
  | 'draw-set-changed'
  | 'draw-order-changed'
  | 'instance-transform-changed'
  | 'source-geometry-changed'
  | 'material-binding-changed';

export class ViewerHiZLodDrawItemAdapterError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerHiZLodDrawItemAdapterError';
  }
}

/**
 * Bounded structural snapshot of one actual direct viewer DrawItem.
 * All GPU buffers and identity objects are borrowed; matrices, spheres and
 * bounds are copied by the adapter. Caller supplies bounds already proven to
 * cover every LOD level for this instance.
 */
export interface ViewerHiZLodDrawItemSnapshot {
  readonly drawOrderIndex: number;
  readonly drawItemIdentity: object;
  readonly primitiveIdentity: object;
  readonly materialBindingIdentity: object;
  readonly instanceIdentity: object;
  readonly alphaMode: 'OPAQUE' | 'MASK' | 'BLEND';
  readonly visible: boolean;
  readonly directOpaquePipeline: boolean;
  readonly animated: boolean;
  readonly skinned: boolean;
  readonly morphed: boolean;
  readonly levels: readonly ViewerHiZLodSceneLevel[];
  readonly worldMatrix: ArrayLike<number>;
  readonly localSphere: { readonly center: ArrayLike<number>; readonly radius: number };
  readonly worldBounds: ViewerHiZWorldAabb;
  readonly doubleSided: boolean;
  readonly usesUv1?: boolean;
}

export interface ViewerHiZLodDrawItemAdapterInput {
  readonly sceneIdentity: object;
  readonly sceneGeneration: number;
  readonly width: number;
  readonly height: number;
  readonly initialClipFromWorld: ArrayLike<number>;
  readonly gate: ViewerHiZLodSceneGate;
  readonly drawItems: readonly ViewerHiZLodDrawItemSnapshot[];
  /** Default 2048, bounded by the selector/composer hard cap of 4096. */
  readonly maxDrawItems?: number;
  readonly maxTotalBytes?: number;
  readonly maxTotalChainBytes?: number;
  readonly chainOptions?: ViewerHiZLodSceneBuildInput['chainOptions'];
  readonly isCurrent?: () => boolean;
}

export interface ViewerHiZLodDrawItemMapping {
  readonly drawItemIdentity: object;
  readonly primitiveIdentity: object;
  readonly materialBindingIdentity: object;
  readonly instanceIdentity: object;
  readonly groupIndex: number;
  readonly instanceIndex: number;
  readonly clusterIndex: number;
  readonly drawOrderIndex: number;
}

export interface ViewerHiZLodDrawItemAdapterReady {
  readonly state: 'ready';
  readonly buildInput: ViewerHiZLodSceneBuildInput;
  /** Captured items remain in original viewer draw order for current-frame validation. */
  readonly drawItems: readonly ViewerHiZLodDrawItemSnapshot[];
  readonly mapping: readonly ViewerHiZLodDrawItemMapping[];
  /** Immutable sidedness in exactly the owner group order. */
  readonly groupDoubleSided: readonly boolean[];
  /** Immutable UV1 stream requirement in owner group order. */
  readonly groupUsesUv1: readonly boolean[];
  /** Recheck before every frame; changed identity/order/transform/buffers forces direct fallback. */
  validateCurrent(drawItems: readonly ViewerHiZLodDrawItemSnapshot[]): ViewerHiZLodDrawAdapterBlockReason | undefined;
}

export interface ViewerHiZLodDrawItemAdapterFallback {
  readonly state: 'fallback';
  readonly reason: ViewerHiZLodDrawAdapterBlockReason;
}

export type ViewerHiZLodDrawItemAdapterResult =
  | ViewerHiZLodDrawItemAdapterReady
  | ViewerHiZLodDrawItemAdapterFallback;

interface CapturedDraw {
  readonly sourceOrder: number;
  readonly drawItemIdentity: object;
  readonly primitiveIdentity: object;
  readonly materialBindingIdentity: object;
  readonly instanceIdentity: object;
  readonly levels: readonly ViewerHiZLodSceneLevel[];
  readonly worldMatrix: Float32Array;
  readonly localSphere: { readonly center: readonly number[]; readonly radius: number };
  readonly worldBounds: ViewerHiZWorldAabb;
  readonly doubleSided: boolean;
  readonly usesUv1: boolean;
}

interface GroupBucket {
  readonly primitiveIdentity: object;
  readonly materialBindingIdentity: object;
  readonly alphaMode: 'OPAQUE';
  readonly doubleSided: boolean;
  readonly usesUv1: boolean;
  readonly levels: readonly ViewerHiZLodSceneLevel[];
  readonly draws: CapturedDraw[];
}

function fallback(reason: ViewerHiZLodDrawAdapterBlockReason): ViewerHiZLodDrawItemAdapterFallback {
  return Object.freeze({ state: 'fallback', reason });
}

function sameArray(a: ArrayLike<number>, b: ArrayLike<number>): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) if (!Number.isFinite(a[i]) || a[i] !== b[i]) return false;
  return true;
}

function sameFloat32Domain(a: ArrayLike<number>, b: ArrayLike<number>): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    if (!Number.isFinite(a[i]) || !Number.isFinite(Math.fround(a[i])) ||
        Math.fround(a[i]!) !== b[i]) return false;
  }
  return true;
}

function copyFixed(values: ArrayLike<number>, length: number, label: string): Float32Array | undefined {
  if (!values || values.length !== length) return undefined;
  const result = new Float32Array(length);
  for (let i = 0; i < length; i += 1) {
    const value = values[i];
    if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value))) return undefined;
    result[i] = value;
  }
  return result;
}

function copyBounds(value: ViewerHiZWorldAabb): ViewerHiZWorldAabb | undefined {
  if (!value || value.min?.length !== 3 || value.max?.length !== 3) return undefined;
  const min = new Array<number>(3);
  const max = new Array<number>(3);
  for (let axis = 0; axis < 3; axis += 1) {
    const lo = value.min[axis]!;
    const hi = value.max[axis]!;
    if (!Number.isFinite(lo) || !Number.isFinite(hi) ||
        !Number.isFinite(Math.fround(lo)) || !Number.isFinite(Math.fround(hi)) || lo > hi) return undefined;
    // Keep the upstream outward-rounded bound in Float64; Float32 narrowing can shrink it.
    min[axis] = lo;
    max[axis] = hi;
  }
  return Object.freeze({ min: Object.freeze(min), max: Object.freeze(max) });
}

function sameBounds(a: ViewerHiZWorldAabb, b: ViewerHiZWorldAabb): boolean {
  return sameArray(a.min, b.min) && sameArray(a.max, b.max);
}

function sameLevels(a: readonly ViewerHiZLodSceneLevel[], b: readonly ViewerHiZLodSceneLevel[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    const x = a[i]!;
    const y = b[i]!;
    if (x.geometryIdentity !== y.geometryIdentity || x.sourceLevelIndex !== y.sourceLevelIndex || x.vertexBuffer !== y.vertexBuffer ||
        x.indexBuffer !== y.indexBuffer || x.indexFormat !== y.indexFormat ||
        x.uv1VertexBuffer !== y.uv1VertexBuffer || x.uv1VertexCount !== y.uv1VertexCount ||
        x.indexCount !== y.indexCount || x.triangleCount !== y.triangleCount ||
        x.objectSpaceErrorBound !== y.objectSpaceErrorBound) return false;
  }
  return true;
}

function gateReason(gate: ViewerHiZLodSceneGate): ViewerHiZLodDrawAdapterBlockReason | undefined {
  if (!gate || !gate.enabled || !gate.directPath || !gate.staticScene ||
      !gate.opaqueMaterials || gate.animationActive || gate.skinActive || gate.morphActive ||
      gate.ssaoActive || gate.shadowsActive || gate.punctualLightsActive ||
      gate.clusterActive || gate.compactActive || !gate.sourceBuffersStable) {
    return 'unsupported-scene-gate';
  }
  return undefined;
}

function validateLevels(levels: readonly ViewerHiZLodSceneLevel[]): boolean {
  if (!Array.isArray(levels) || levels.length < 1 || levels.length > MAX_LEVELS) return false;
  let lastTriangles = Number.POSITIVE_INFINITY;
  let lastError = -1;
  for (let i = 0; i < levels.length; i += 1) {
    const level = levels[i]!;
    if (!level || !level.geometryIdentity || !level.vertexBuffer || !level.indexBuffer ||
        (level.indexFormat !== 'uint16' && level.indexFormat !== 'uint32') ||
        !Number.isSafeInteger(level.indexCount) || level.indexCount < 3 || level.indexCount % 3 !== 0 ||
        level.triangleCount !== level.indexCount / 3 ||
        !Number.isFinite(level.objectSpaceErrorBound) || level.objectSpaceErrorBound < 0 ||
        (i === 0 && level.objectSpaceErrorBound !== 0) ||
        level.triangleCount >= lastTriangles || level.objectSpaceErrorBound < lastError) return false;
    lastTriangles = level.triangleCount;
    lastError = level.objectSpaceErrorBound;
  }
  return true;
}

function equalGroupKey(bucket: GroupBucket, draw: ViewerHiZLodDrawItemSnapshot): boolean {
  return bucket.primitiveIdentity === draw.primitiveIdentity &&
    bucket.materialBindingIdentity === draw.materialBindingIdentity;
}

function findGroup(groups: GroupBucket[], draw: ViewerHiZLodDrawItemSnapshot): number {
  for (let i = 0; i < groups.length; i += 1) if (equalGroupKey(groups[i]!, draw)) return i;
  return -1;
}

function captureDraw(
  draw: ViewerHiZLodDrawItemSnapshot,
  sourceOrder: number,
): CapturedDraw | undefined {
  const worldMatrix = copyFixed(draw.worldMatrix, 16, 'instance world matrix');
  const center = copyFixed(draw.localSphere?.center, 3, 'local sphere center');
  const worldBounds = copyBounds(draw.worldBounds);
  const radius = draw.localSphere?.radius;
  if (!worldMatrix || !center || !worldBounds || !Number.isFinite(radius) ||
      radius < 0 || !Number.isFinite(Math.fround(radius))) return undefined;
  // This owner only accepts affine model matrices. Reject perspective and malformed bottom row.
  if (worldMatrix[3] !== 0 || worldMatrix[7] !== 0 || worldMatrix[11] !== 0 || worldMatrix[15] !== 1) return undefined;
  return Object.freeze({
    sourceOrder,
    drawItemIdentity: draw.drawItemIdentity,
    primitiveIdentity: draw.primitiveIdentity,
    materialBindingIdentity: draw.materialBindingIdentity,
    instanceIdentity: draw.instanceIdentity,
    levels: Object.freeze(draw.levels.map(level => Object.freeze({ ...level }))),
    worldMatrix,
    localSphere: Object.freeze({ center: Object.freeze(Array.from(center)), radius }),
    worldBounds,
    doubleSided: draw.doubleSided,
    usesUv1: draw.usesUv1 === true,
  });
}

function reasonForItem(draw: ViewerHiZLodDrawItemSnapshot): ViewerHiZLodDrawAdapterBlockReason | undefined {
  if (!draw || !draw.drawItemIdentity || !draw.primitiveIdentity ||
      !draw.materialBindingIdentity || !draw.instanceIdentity ||
      typeof draw.visible !== 'boolean' || typeof draw.directOpaquePipeline !== 'boolean' ||
      typeof draw.animated !== 'boolean' || typeof draw.skinned !== 'boolean' ||
      typeof draw.morphed !== 'boolean' || typeof draw.doubleSided !== 'boolean' ||
      (draw.usesUv1 !== undefined && typeof draw.usesUv1 !== 'boolean') ||
      !draw.visible || !draw.directOpaquePipeline || draw.animated || draw.skinned || draw.morphed) {
    return 'unsupported-draw-item';
  }
  if (draw.alphaMode !== 'OPAQUE') return 'non-opaque-material';
  if (!validateLevels(draw.levels)) return 'invalid-lod-levels';
  if (draw.usesUv1 && draw.levels.some(level => !level.uv1VertexBuffer ||
      !Number.isSafeInteger(level.uv1VertexCount) || level.uv1VertexCount! < 1 ||
      !Number.isSafeInteger(level.uv1VertexCount! * 64) || level.uv1VertexCount! * 64 !== level.vertexBuffer.size ||
      !Number.isSafeInteger(level.uv1VertexBuffer.size) || level.uv1VertexCount! * 8 > level.uv1VertexBuffer.size ||
      (level.uv1VertexBuffer.usage & GPUBufferUsage.VERTEX) === 0)) return 'invalid-lod-levels';
  return undefined;
}

/**
 * Convert ordered actual viewer DrawItem snapshots to the exact instance/group/
 * depth order required by ViewerHiZLodSceneOwner. This is preparation only:
 * buffers remain borrowed, a fallback is always explicit, and no viewer files
 * or commands are modified here.
 */
export function adaptViewerHiZLodDrawItems(
  input: ViewerHiZLodDrawItemAdapterInput,
): ViewerHiZLodDrawItemAdapterResult {
  if (!input || typeof input !== 'object') return fallback('unsupported-scene-gate');
  const blocked = gateReason(input.gate);
  if (blocked) return fallback(blocked);
  const maxDrawItems = input.maxDrawItems ?? MAX_DRAW_ITEMS;
  if (!Number.isSafeInteger(maxDrawItems) || maxDrawItems < 1 || maxDrawItems > 4096 ||
      !Array.isArray(input.drawItems) || input.drawItems.length < 1 || input.drawItems.length > maxDrawItems) {
    return fallback('draw-count-cap');
  }

  const groups: GroupBucket[] = [];
  const capturedInInputOrder: CapturedDraw[] = [];
  const drawIdentities = new Set<object>();
  for (let i = 0; i < input.drawItems.length; i += 1) {
    const draw = input.drawItems[i]!;
    if (draw.drawOrderIndex !== i) return fallback('invalid-draw-order');
    const itemReason = reasonForItem(draw);
    if (itemReason) return fallback(itemReason);
    if (drawIdentities.has(draw.drawItemIdentity)) return fallback('draw-set-changed');
    drawIdentities.add(draw.drawItemIdentity);
    if (!copyBounds(draw.worldBounds)) return fallback('invalid-cluster-bounds');
    if (findGroup(groups, draw) < 0 && groups.length >= MAX_GROUPS) return fallback('draw-count-cap');
    const captured = captureDraw(draw, i);
    if (!captured) return fallback('invalid-instance-transform');
    const bucketIndex = findGroup(groups, draw);
    if (bucketIndex < 0) {
      groups.push({
        primitiveIdentity: draw.primitiveIdentity,
        materialBindingIdentity: draw.materialBindingIdentity,
        alphaMode: 'OPAQUE',
        doubleSided: captured.doubleSided,
        usesUv1: captured.usesUv1,
        levels: captured.levels,
        draws: [],
      });
    }
    const bucket = groups[bucketIndex < 0 ? groups.length - 1 : bucketIndex]!;
    if (bucket.doubleSided !== captured.doubleSided || bucket.usesUv1 !== captured.usesUv1) return fallback('material-binding-changed');
    if (bucket.levels.length !== captured.levels.length ||
        !sameLevels(bucket.levels, captured.levels)) return fallback('source-geometry-changed');
    const sourceLevel = bucket.levels[0]!;
    if (sourceLevel.indexCount < 3) return fallback('invalid-lod-levels');
    bucket.draws.push(captured);
    capturedInInputOrder.push(captured);
  }

  const orderedDraws: CapturedDraw[] = [];
  const ownerGroups: ViewerHiZLodSceneGroup[] = [];
  const clusters: ViewerHiZStaticCluster[] = [];
  const depthDraws: ViewerHiZStaticDepthDraw[] = [];
  const mapping: ViewerHiZLodDrawItemMapping[] = [];
  let clusterIndex = 0;
  for (let groupIndex = 0; groupIndex < groups.length; groupIndex += 1) {
    const group = groups[groupIndex]!;
    const instances: ViewerHiZLodSceneInstance[] = [];
    for (let instanceIndex = 0; instanceIndex < group.draws.length; instanceIndex += 1) {
      const draw = group.draws[instanceIndex]!;
      const levels = group.levels;
      const source = levels[0]!;
      instances.push(Object.freeze({
        identity: draw.instanceIdentity,
        worldMatrix: draw.worldMatrix,
        localSphere: draw.localSphere,
        clusterIndex,
      }));
      clusters.push(Object.freeze({
        bounds: draw.worldBounds,
        draw: Object.freeze({ indexCount: source.indexCount, firstIndex: 0, baseVertex: 0 }),
      }));
      depthDraws.push(Object.freeze({
        visible: true,
        alphaMode: 'OPAQUE',
        doubleSided: draw.doubleSided,
        vertexBuffer: source.vertexBuffer,
        indexBuffer: source.indexBuffer,
        indexFormat: source.indexFormat,
        indexCount: source.indexCount,
        firstIndex: 0,
        baseVertex: 0,
        modelMatrix: draw.worldMatrix,
      }));
      mapping.push(Object.freeze({
        drawItemIdentity: draw.drawItemIdentity,
        primitiveIdentity: draw.primitiveIdentity,
        materialBindingIdentity: draw.materialBindingIdentity,
        instanceIdentity: draw.instanceIdentity,
        groupIndex,
        instanceIndex,
        clusterIndex,
        drawOrderIndex: draw.sourceOrder,
      }));
      orderedDraws.push(draw);
      clusterIndex += 1;
    }
    ownerGroups.push(Object.freeze({
      primitiveIdentity: group.primitiveIdentity,
      materialBindingIdentity: group.materialBindingIdentity,
      usesUv1: group.usesUv1,
      alphaMode: 'OPAQUE',
      levels: group.levels,
      instances: Object.freeze(instances),
    }));
  }

  if (!input.sceneIdentity || !Number.isSafeInteger(input.sceneGeneration) || input.sceneGeneration < 0 ||
      !Number.isSafeInteger(input.width) || input.width <= 0 ||
      !Number.isSafeInteger(input.height) || input.height <= 0) return fallback('unsupported-scene-gate');
  const clip = copyFixed(input.initialClipFromWorld, 16, 'initial clip matrix');
  if (!clip) return fallback('invalid-instance-transform');
  const buildInput: ViewerHiZLodSceneBuildInput = Object.freeze({
    sceneIdentity: input.sceneIdentity,
    sceneGeneration: input.sceneGeneration,
    width: input.width,
    height: input.height,
    clusters: Object.freeze(clusters),
    depthDraws: Object.freeze(depthDraws),
    groups: Object.freeze(ownerGroups),
    initialClipFromWorld: clip,
    maxTotalBytes: input.maxTotalBytes,
    maxTotalChainBytes: input.maxTotalChainBytes,
    chainOptions: input.chainOptions,
    isCurrent: input.isCurrent,
  });

  const validateCurrent = (current: readonly ViewerHiZLodDrawItemSnapshot[]): ViewerHiZLodDrawAdapterBlockReason | undefined => {
    if (!Array.isArray(current) || current.length !== capturedInInputOrder.length) return 'draw-set-changed';
    for (let i = 0; i < current.length; i += 1) {
      const now = current[i]!;
      const old = capturedInInputOrder[i]!;
      if (!now || now.drawOrderIndex !== i || now.drawItemIdentity !== old.drawItemIdentity) return 'draw-order-changed';
      if (now.primitiveIdentity !== old.primitiveIdentity) return 'source-geometry-changed';
      if (now.materialBindingIdentity !== old.materialBindingIdentity || now.alphaMode !== 'OPAQUE' ||
          typeof now.visible !== 'boolean' || typeof now.directOpaquePipeline !== 'boolean' ||
          typeof now.animated !== 'boolean' || typeof now.skinned !== 'boolean' ||
          typeof now.morphed !== 'boolean' || !now.visible || !now.directOpaquePipeline ||
          now.animated || now.skinned || now.morphed) {
        return 'material-binding-changed';
      }
      if (now.instanceIdentity !== old.instanceIdentity) return 'draw-set-changed';
      if (!sameFloat32Domain(now.worldMatrix, old.worldMatrix) ||
          !sameFloat32Domain(now.localSphere.center, old.localSphere.center) ||
          !Number.isFinite(now.localSphere.radius) ||
          Math.fround(now.localSphere.radius) !== Math.fround(old.localSphere.radius) ||
          !sameBounds(now.worldBounds, old.worldBounds)) return 'instance-transform-changed';
      if (!sameLevels(now.levels, old.levels) || now.doubleSided !== old.doubleSided || (now.usesUv1 === true) !== old.usesUv1) return 'source-geometry-changed';
    }
    return undefined;
  };

  return Object.freeze({
    state: 'ready',
    buildInput,
    drawItems: Object.freeze(capturedInInputOrder.map(draw => Object.freeze({
      drawOrderIndex: draw.sourceOrder,
      drawItemIdentity: draw.drawItemIdentity,
      primitiveIdentity: draw.primitiveIdentity,
      materialBindingIdentity: draw.materialBindingIdentity,
      instanceIdentity: draw.instanceIdentity,
      alphaMode: 'OPAQUE' as const,
      visible: true,
      directOpaquePipeline: true,
      animated: false,
      skinned: false,
      morphed: false,
      levels: draw.levels,
      worldMatrix: draw.worldMatrix,
      localSphere: draw.localSphere,
      worldBounds: draw.worldBounds,
      doubleSided: draw.doubleSided,
      usesUv1: draw.usesUv1,
    }))),
    mapping: Object.freeze(mapping),
    groupDoubleSided: Object.freeze(groups.map(group => group.doubleSided)),
    groupUsesUv1: Object.freeze(groups.map(group => group.usesUv1)),
    validateCurrent,
  });
}
