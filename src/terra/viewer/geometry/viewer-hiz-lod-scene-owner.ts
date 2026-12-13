import { createViewerLodCompactor, planViewerLodCompactor, type ViewerLodCompactor,
  type ViewerLodCompactBucket } from './viewer-hiz-lod-instance-compactor.ts';
import {
  createViewerHiZStaticFrameChain,
  type ViewerHiZStaticFrameChain,
  type ViewerHiZStaticFrameChainOptions,
  type ViewerHiZStaticFrame,
} from './viewer-hiz-static-frame-chain.ts';
import type { ViewerHiZStaticDepthDraw } from './viewer-hiz-depth-prepass.ts';
import {
  createViewerInstanceLodGpuSelector,
  type ViewerInstanceLodGpuFrame,
  type ViewerInstanceLodGpuLevel,
  type ViewerInstanceLodGpuSelector,
} from './viewer-instance-lod-gpu-selector.ts';
import {
  createViewerHiZLodIndirectComposer,
  snapshotViewerHiZLodFrame,
  summarizeViewerHiZLodIndirectReadback,
  type ViewerHiZLodFrameSnapshot,
  type ViewerHiZLodFrameSnapshotInput,
  type ViewerHiZLodIndirectComposer,
  type ViewerHiZLodIndirectComposerFrame,
} from './viewer-hiz-lod-indirect-compose.ts';
import type { ViewerHiZStaticCluster } from './viewer-hiz-cluster-orchestrator.ts';

const DEFAULT_SCENE_BUDGET_BYTES = 256 * 1024 * 1024;
const MAX_GROUPS = 256;
const MAX_SCENE_INSTANCES = 4096;
const MAX_LEVELS = 8;
const INDIRECT_STRIDE_BYTES = 20;

export class ViewerHiZLodSceneOwnerError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerHiZLodSceneOwnerError';
  }
}

export interface ViewerHiZLodSceneLevel {
  readonly geometryIdentity: object;
  /** Exact index retained from the source prepared/repacked set by the GPU cache. */
  readonly sourceLevelIndex?: number;
  /** Borrowed buffers: they must outlive this owner and are never destroyed by it. */
  readonly vertexBuffer: GPUBuffer;
  /** Optional tightly packed float32x2 UV1 stream for this exact level. */
  readonly uv1VertexBuffer?: GPUBuffer;
  readonly uv1VertexCount?: number;
  readonly indexBuffer: GPUBuffer;
  readonly indexFormat: GPUIndexFormat;
  readonly indexCount: number;
  readonly triangleCount: number;
  readonly objectSpaceErrorBound: number;
}

export interface ViewerHiZLodSceneInstance {
  readonly identity: object;
  /** Must remain static for the lifetime of this owner; changed transforms require a new candidate. */
  readonly worldMatrix: ArrayLike<number>;
  readonly localSphere: { readonly center: ArrayLike<number>; readonly radius: number };
  /** Consecutive global Hi-Z cluster/command index. */
  readonly clusterIndex: number;
}

export interface ViewerHiZLodSceneGroup {
  readonly primitiveIdentity: object;
  readonly materialBindingIdentity: object;
  readonly usesUv1?: boolean;
  readonly alphaMode: 'OPAQUE' | 'MASK' | 'BLEND';
  readonly levels: readonly ViewerHiZLodSceneLevel[];
  readonly instances: readonly ViewerHiZLodSceneInstance[];
}

export interface ViewerHiZLodSceneBuildInput {
  readonly waitForRetirement?: () => Promise<void>;
  readonly sceneIdentity: object;
  readonly sceneGeneration: number;
  readonly width: number;
  readonly height: number;
  /** One conservative union cluster per instance; bounds must cover every candidate LOD level. */
  readonly clusters: readonly ViewerHiZStaticCluster[];
  /** One static opaque source draw per instance, in cluster order, used for validation.
   * Without the frame's selected-depth contract, only single-level groups act as
   * occluders; otherwise the selector's current level is used for each instance. */
  readonly depthDraws: readonly ViewerHiZStaticDepthDraw[];
  readonly groups: readonly ViewerHiZLodSceneGroup[];
  readonly initialClipFromWorld: ArrayLike<number>;
  readonly maxTotalBytes?: number;
  /** Queue-ordered LOD selection for an external shared color pass; skips Hi-Z and compaction resources. */
  readonly selectionOnly?: true;
  /** Opt in to instanced bucket compaction. */
  readonly compaction?: true;
  /** Caller certifies compact color/depth raster parity; selected-depth remains per-frame opt-in. */
  readonly compactionSelectedDepth?: true;
  readonly maxTotalChainBytes?: number;
  readonly chainOptions?: Omit<ViewerHiZStaticFrameChainOptions,
    'width' | 'height' | 'maxTotalChainBytes' | 'maxClusterCount'>;
  /** Called after each async allocation step; false makes the candidate stale and rolls it back. */
  readonly isCurrent?: () => boolean;
}

export interface ViewerHiZLodSceneOwnerFactories {
  readonly createSelector: typeof createViewerInstanceLodGpuSelector;
  readonly createComposer: typeof createViewerHiZLodIndirectComposer;
  readonly createChain: typeof createViewerHiZStaticFrameChain;
  readonly createCompactor?: typeof createViewerLodCompactor;
}

export interface ViewerHiZLodSceneGate {
  readonly enabled: boolean;
  readonly directPath: boolean;
  readonly staticScene: boolean;
  readonly opaqueMaterials: boolean;
  readonly animationActive: boolean;
  readonly skinActive: boolean;
  readonly morphActive: boolean;
  readonly ssaoActive: boolean;
  readonly shadowsActive: boolean;
  readonly punctualLightsActive: boolean;
  readonly clusterActive: boolean;
  readonly compactActive: boolean;
  readonly sourceBuffersStable: boolean;
}

export type ViewerHiZLodSceneBlockReason =
  | 'disabled'
  | 'non-direct-path'
  | 'dynamic-scene'
  | 'non-opaque-material'
  | 'animation-active'
  | 'skin-active'
  | 'morph-active'
  | 'ssao-active'
  | 'shadows-active'
  | 'punctual-lights-active'
  | 'cluster-active'
  | 'compact-active'
  | 'unstable-source'
  | 'stale-scene'
  | 'changed-instance-transform'
  | 'changed-viewport'
  | 'gpu-frame-in-flight'
  | 'resource-unavailable'
  | 'recording-failed';

export interface ViewerHiZLodSceneIndirectDrawGroup {
  readonly primitiveIdentity: object;
  readonly materialBindingIdentity: object;
  readonly instances: readonly ViewerHiZLodSceneInstance[];
  readonly levels: readonly ViewerHiZLodSceneLevel[];
  readonly commandsBuffer: GPUBuffer;
  readonly commandByteOffset: number;
  /** Indexed by instance-local slot and LOD level. */
  readonly getByteOffset: (instanceIndex: number, levelIndex: number) => number;
}

export interface ViewerHiZLodSceneDiagnostics {
  readonly state: 'unavailable' | 'pending' | 'available' | 'stale';
  readonly sceneGeneration: number;
  readonly frameId?: number;
  /** Actual submitted triangle-instance count is populated only by a matching async readback. */
  readonly submittedTriangleInstances: number | null;
  readonly visibleInstanceCount: number | null;
  /** Visible instances by source-first LOD index, decoded from submitted indirect commands. */
  readonly visibleInstancesByLevel?: readonly number[];
  readonly reason?: ViewerHiZLodSceneBlockReason;
}

export type ViewerHiZLodSceneFrameResult =
  | Readonly<{
      mode: 'gpu-indirect';
      frameId: number;
      snapshot: ViewerHiZLodFrameSnapshot;
      /** Reports selected LOD, source-only, or no occluders when color parity fails. */
      occluderDepthMode: 'selected-lod' | 'source-only' | 'disabled';
      groups: readonly ViewerHiZLodSceneIndirectDrawGroup[];
      completion: Promise<void>;
      diagnostics: ViewerHiZLodSceneDiagnostics;
    }>
  | Readonly<{
      mode: 'direct-fallback';
      frameId: number;
      reason: ViewerHiZLodSceneBlockReason;
      completion: Promise<void>;
      diagnostics: ViewerHiZLodSceneDiagnostics;
    }>
  | Readonly<{
      mode: 'unavailable';
      frameId: number;
      reason: 'resource-unavailable';
      completion: Promise<void>;
      diagnostics: ViewerHiZLodSceneDiagnostics;
    }>;

/** One optional profiling transaction; callbacks must be nonthrowing and abort idempotent. */
export interface ViewerHiZLodSceneTiming {
  readonly fullCoverage?: boolean;
  readonly shadowTimestampWrites?: GPURenderPassTimestampWrites;
  stageTimestampWrites?(stage: 'depth' | 'pyramid' | 'occlusion' | 'indirect' | 'composer' | 'compaction', groupIndex?: number): GPUComputePassTimestampWrites | GPURenderPassTimestampWrites | undefined;
  selectorTimestampWrites(groupIndex: number): GPUComputePassTimestampWrites | undefined;
  selectorSubmitted(): void;
  encodeResolve(encoder: GPUCommandEncoder): void;
  submitted(completion: Promise<unknown>): void;
  abort(): void;
}

export interface ViewerHiZLodSceneFrameInput {
  readonly frameId: number;
  readonly timing?: ViewerHiZLodSceneTiming;
  /** Optional synchronous CPU spans around LOD recording and submission. */
  readonly cpuTiming?: {
    start(phase: 'prepare' | 'lodSelection' | 'shadow' | 'submit'): void;
    stop(): void;
  };
  readonly viewportWidthPixels: number;
  readonly viewportHeightPixels: number;
  readonly sceneIdentity: object;
  readonly sceneGeneration: number;
  readonly gate: ViewerHiZLodSceneGate;
  /** Caller guarantees bounded punctual lighting in both indirect and direct fallback callbacks; shadows must be inactive. */
  readonly boundedPunctualLights?: true;
  readonly snapshot: Omit<ViewerHiZLodFrameSnapshotInput, 'worldMatrices' | 'localSpheres'>;
  /** Current OPAQUE depth inputs in exactly the setup cluster order. */
  readonly depthDraws: readonly ViewerHiZStaticDepthDraw[];
  /** Opt in only when color uses this exact clip matrix and identical opaque
   * level buffers, model transforms, raster culling and coverage. A mismatch
   * leaves the depth prepass empty (conservative fail-open). */
  readonly selectedLodDepthClipFromWorld?: ArrayLike<number>;
  /** Exact compact color model snapshots in scene group/instance order. */
  readonly selectedLodDepthColorMatrices?: readonly ArrayLike<number>[];
  /** Records all per-instance/per-level indirect draws with supplied material and geometry mapping. */
  readonly recordIndirect: (
    encoder: GPUCommandEncoder,
    groups: readonly ViewerHiZLodSceneIndirectDrawGroup[],
    snapshot: ViewerHiZLodFrameSnapshot,
  ) => void;
  /** Compacted color path; raw groups remain available for matching diagnostics. */
  readonly recordCompacted?: (encoder: GPUCommandEncoder, groups: readonly ViewerHiZLodSceneIndirectDrawGroup[],
    buckets: readonly (ViewerLodCompactBucket & { readonly groupIndex: number })[], snapshot: ViewerHiZLodFrameSnapshot) => void;
  /** Explicit single-map source-caster shadow contract. The caller retains all resources until completion. */
  readonly sourceShadow?: {
    /** Encode source-geometry caster depth in the same encoder before shadowed LOD color. */
    readonly encodeDepth: (encoder: GPUCommandEncoder, timestampWrites?: GPURenderPassTimestampWrites) => void;
    /** Encode both caster depth and source-geometry shadowed color in the fresh fallback encoder. */
    readonly recordShadowedDirect: (encoder: GPUCommandEncoder) => void;
  };
  /** Must record the ordinary source-geometry direct frame into this fresh encoder. */
  readonly recordDirect: (encoder: GPUCommandEncoder) => void;
}

export interface ViewerHiZLodSceneOwner {
  readonly sceneIdentity: object;
  readonly sceneGeneration: number;
  readonly totalBytes: number;
  readonly groupCount: number;
  readonly instanceCount: number;
  /** Immutable bucket bindings for candidate-time pipeline setup. */
  readonly compactBuckets: readonly (ViewerLodCompactBucket & { readonly groupIndex: number })[];
  renderFrame(input: ViewerHiZLodSceneFrameInput): Promise<ViewerHiZLodSceneFrameResult>;
  encodeSelectionOnly?(encoder: GPUCommandEncoder, input: ViewerHiZLodSceneFrameInput['snapshot']): readonly ViewerHiZLodSceneIndirectDrawGroup[];
  /**
   * Publish copied bytes from the async diagnostics ring, one exact LOD-command
   * buffer per primitive group. Stale captures are ignored; counts are decoded
   * from the actual indexed indirect arguments here.
   */
  publishReadback(
    frameId: number,
    sceneGeneration: number,
    groupCommandBuffers: readonly ArrayBuffer[],
  ): ViewerHiZLodSceneDiagnostics;
  diagnostics(): ViewerHiZLodSceneDiagnostics;
  dispose(): Promise<void>;
}

interface OwnedGroup {
  readonly source: ViewerHiZLodSceneGroup;
  readonly firstClusterIndex: number;
  readonly levels: readonly ViewerHiZLodSceneLevel[];
  readonly selector: ViewerInstanceLodGpuSelector;
  readonly composer?: ViewerHiZLodIndirectComposer;
}

function copyMatrix(source: ArrayLike<number>, label: string): Float32Array {
  if (!source || source.length !== 16) throw new ViewerHiZLodSceneOwnerError(label + ' must contain 16 components');
  const copy = new Float32Array(16);
  for (let i = 0; i < 16; i += 1) {
    const value = Number(source[i]);
    const rounded = Math.fround(value);
    if (!Number.isFinite(value) || !Number.isFinite(rounded)) {
      throw new ViewerHiZLodSceneOwnerError(label + ' must contain finite Float32 values');
    }
    copy[i] = rounded;
  }
  return copy;
}

function copyVector3(source: ArrayLike<number>, label: string): readonly [number, number, number] {
  if (!source || typeof source.length !== 'number' || source.length < 3) {
    throw new ViewerHiZLodSceneOwnerError(label + ' must contain at least three components');
  }
  const values = [Number(source[0]), Number(source[1]), Number(source[2])];
  if (!values.every(value => Number.isFinite(value) && Number.isFinite(Math.fround(value)))) {
    throw new ViewerHiZLodSceneOwnerError(label + ' must contain finite Float32-representable values');
  }
  return Object.freeze(values) as unknown as readonly [number, number, number];
}

function matricesEqual(left: ArrayLike<number>, right: ArrayLike<number>): boolean {
  if (left.length !== 16 || right.length !== 16) return false;
  for (let i = 0; i < 16; i += 1) {
    if (Math.fround(Number(left[i])) !== Math.fround(Number(right[i]))) return false;
  }
  return true;
}

function sameDepthDraw(left: ViewerHiZStaticDepthDraw, right: ViewerHiZStaticDepthDraw, matrix: ArrayLike<number>): boolean {
  return left.selectedLodLevels === undefined && right.selectedLodLevels === undefined &&
    left.vertexBuffer === right.vertexBuffer && left.indexBuffer === right.indexBuffer &&
    left.indexFormat === right.indexFormat && left.indexCount === right.indexCount &&
    (left.firstIndex ?? 0) === (right.firstIndex ?? 0) &&
    (left.baseVertex ?? 0) === (right.baseVertex ?? 0) &&
    left.doubleSided === right.doubleSided && left.alphaMode === 'OPAQUE' && right.alphaMode === 'OPAQUE' &&
    left.visible && right.visible && matricesEqual(right.modelMatrix, matrix);
}

function estimateGroupBytes(group: ViewerHiZLodSceneGroup, countedBuffers: Set<GPUBuffer>): number {
  const instances = group.instances.length;
  const levels = group.levels.length;
  let borrowedGeometryBytes = 0;
  for (const level of group.levels) {
    for (const buffer of [level.vertexBuffer, level.indexBuffer, level.uv1VertexBuffer]) {
      if (buffer && !countedBuffers.has(buffer)) {
        countedBuffers.add(buffer);
        borrowedGeometryBytes += buffer.size;
      }
    }
  }
  return borrowedGeometryBytes + instances * 80 + levels * 16 +
    instances * levels * INDIRECT_STRIDE_BYTES + instances * 4 + 32 +
    instances * levels * INDIRECT_STRIDE_BYTES + 16;
}

function evaluateGate(gate: ViewerHiZLodSceneGate, sourceShadowSupported = false, boundedPunctualLights = false): ViewerHiZLodSceneBlockReason | undefined {
  if (!gate.enabled) return 'disabled';
  if (!gate.directPath) return 'non-direct-path';
  if (!gate.staticScene) return 'dynamic-scene';
  if (!gate.opaqueMaterials) return 'non-opaque-material';
  if (gate.animationActive) return 'animation-active';
  if (gate.skinActive) return 'skin-active';
  if (gate.morphActive) return 'morph-active';
  if (gate.ssaoActive) return 'ssao-active';
  if (gate.shadowsActive && !sourceShadowSupported) return 'shadows-active';
  if (gate.punctualLightsActive && (!boundedPunctualLights || gate.shadowsActive)) return 'punctual-lights-active';
  if (gate.clusterActive) return 'cluster-active';
  if (gate.compactActive) return 'compact-active';
  if (!gate.sourceBuffersStable) return 'unstable-source';
  return undefined;
}

function validateBuildInput(input: ViewerHiZLodSceneBuildInput): {
  readonly sceneIdentity: object;
  readonly sceneGeneration: number;
  readonly width: number;
  readonly height: number;
  readonly instanceCount: number;
  readonly maxBytes: number;
  readonly maxTotalChainBytes: number | undefined;
  readonly chainOptions: ViewerHiZLodSceneBuildInput['chainOptions'];
  readonly groups: readonly { readonly group: ViewerHiZLodSceneGroup; readonly firstClusterIndex: number }[];
  readonly clusters: readonly ViewerHiZStaticCluster[];
  readonly depthDraws: readonly ViewerHiZStaticDepthDraw[];
  readonly initialClipFromWorld: Float32Array;
  readonly isCurrent: (() => boolean) | undefined;
  readonly expectedMatrices: readonly Float32Array[];
  readonly knownBytes: number;
} {
  if (!input || typeof input !== 'object' || !input.sceneIdentity ||
      !Number.isSafeInteger(input.sceneGeneration) || input.sceneGeneration < 0) {
    throw new ViewerHiZLodSceneOwnerError('scene identity and nonnegative generation are required');
  }
  const maxBytes = input.maxTotalBytes ?? DEFAULT_SCENE_BUDGET_BYTES;
  if (!Number.isSafeInteger(maxBytes) || maxBytes <= 0) {
    throw new ViewerHiZLodSceneOwnerError('maxTotalBytes must be a positive safe integer');
  }
  if (!Array.isArray(input.groups) || input.groups.length < 1 || input.groups.length > MAX_GROUPS ||
      !Array.isArray(input.clusters) || input.clusters.length < 1 || input.clusters.length > MAX_SCENE_INSTANCES ||
      !Array.isArray(input.depthDraws) || input.depthDraws.length !== input.clusters.length) {
    throw new ViewerHiZLodSceneOwnerError('bounded groups/clusters and one depth draw per cluster are required');
  }
  if (!Number.isSafeInteger(input.width) || input.width <= 0 ||
      !Number.isSafeInteger(input.height) || input.height <= 0) {
    throw new ViewerHiZLodSceneOwnerError('viewport dimensions must be positive safe integers');
  }
  const sceneIdentity = input.sceneIdentity;
  const sceneGeneration = input.sceneGeneration;
  const width = input.width;
  const height = input.height;
  const maxTotalChainBytes = input.maxTotalChainBytes;
  if (maxTotalChainBytes !== undefined && (!Number.isSafeInteger(maxTotalChainBytes) || maxTotalChainBytes <= 0)) {
    throw new ViewerHiZLodSceneOwnerError('maxTotalChainBytes must be a positive safe integer');
  }
  const chainOptions = input.chainOptions ? Object.freeze({ ...input.chainOptions }) : undefined;
  const initialClipFromWorld = copyMatrix(input.initialClipFromWorld, 'initial clip-from-world matrix');
  const clusters = Object.freeze(input.clusters.map((cluster, index) => Object.freeze({
    bounds: Object.freeze({
      min: copyVector3(cluster.bounds.min, 'cluster ' + index + ' minimum'),
      max: copyVector3(cluster.bounds.max, 'cluster ' + index + ' maximum'),
    }),
    draw: Object.freeze({ ...cluster.draw }),
  })));
  const depthDraws = Object.freeze(input.depthDraws.map((draw, index) => Object.freeze({
    ...draw,
    modelMatrix: copyMatrix(draw.modelMatrix, 'depth draw model matrix ' + index),
  })));
  let cursor = 0;
  let knownBytes = 0;
  const countedBuffers = new Set<GPUBuffer>();
  const groups: { group: ViewerHiZLodSceneGroup; firstClusterIndex: number }[] = [];
  const expectedMatrices: Float32Array[] = [];
  for (const group of input.groups) {
    if (!group || !group.primitiveIdentity || !group.materialBindingIdentity ||
        (group.usesUv1 !== undefined && typeof group.usesUv1 !== 'boolean') ||
        group.alphaMode !== 'OPAQUE' || !Array.isArray(group.levels) || group.levels.length < 1 ||
        group.levels.length > MAX_LEVELS || !Array.isArray(group.instances) || group.instances.length < 1) {
      throw new ViewerHiZLodSceneOwnerError('only non-empty OPAQUE primitive groups with bounded LOD levels are supported');
    }
    const firstClusterIndex = cursor;
    let priorTriangles = Number.POSITIVE_INFINITY;
    let priorError = -1;
    const levels: ViewerHiZLodSceneLevel[] = [];
    for (const level of group.levels) {
      if (!level || !level.geometryIdentity || !level.vertexBuffer || !level.indexBuffer ||
          (level.indexFormat !== 'uint16' && level.indexFormat !== 'uint32') ||
          !Number.isSafeInteger(level.indexCount) || level.indexCount < 3 || level.indexCount % 3 !== 0 ||
          !Number.isSafeInteger(level.vertexBuffer.size) || level.vertexBuffer.size <= 0 ||
          !Number.isSafeInteger(level.indexBuffer.size) || level.indexBuffer.size <= 0 ||
          level.indexCount * (level.indexFormat === 'uint16' ? 2 : 4) > level.indexBuffer.size ||
          (level.vertexBuffer.usage & GPUBufferUsage.VERTEX) === 0 ||
          (level.indexBuffer.usage & GPUBufferUsage.INDEX) === 0 ||
          level.triangleCount !== level.indexCount / 3 || level.triangleCount >= priorTriangles ||
          !Number.isFinite(level.objectSpaceErrorBound) || level.objectSpaceErrorBound < priorError ||
          (priorError < 0 && level.objectSpaceErrorBound !== 0)) {
        throw new ViewerHiZLodSceneOwnerError('each group must provide source-first levels with descending triangles and monotonic error bounds');
      }
      if (group.usesUv1 && (!level.uv1VertexBuffer || !Number.isSafeInteger(level.uv1VertexCount) ||
          level.uv1VertexCount! < 1 || !Number.isSafeInteger(level.uv1VertexCount! * 64) ||
          level.uv1VertexCount! * 64 !== level.vertexBuffer.size ||
          !Number.isSafeInteger(level.uv1VertexBuffer.size) || level.uv1VertexCount! * 8 > level.uv1VertexBuffer.size ||
          (level.uv1VertexBuffer.usage & GPUBufferUsage.VERTEX) === 0)) {
        throw new ViewerHiZLodSceneOwnerError('UV1 level requires a matching bounded vertex stream');
      }
      priorTriangles = level.triangleCount;
      priorError = level.objectSpaceErrorBound;
      levels.push(Object.freeze({ ...level }));
    }
    const instances: ViewerHiZLodSceneInstance[] = [];
    for (const instance of group.instances) {
      if (!instance?.identity || instance.clusterIndex !== cursor) {
        throw new ViewerHiZLodSceneOwnerError('group instances must map to consecutive Hi-Z cluster indices in scene order');
      }
      const world = copyMatrix(instance.worldMatrix, 'instance world matrix');
      const localSphere = Object.freeze({
        center: copyVector3(instance.localSphere?.center, 'instance local sphere center'),
        radius: instance.localSphere?.radius,
      });
      if (!Number.isFinite(localSphere.radius) || localSphere.radius < 0 ||
          !Number.isFinite(Math.fround(localSphere.radius))) {
        throw new ViewerHiZLodSceneOwnerError('instance local sphere radius must be finite and nonnegative');
      }
      const depthDraw = depthDraws[cursor]!;
      const sourceLevel = levels[0]!;
      if (depthDraw.selectedLodLevels !== undefined || depthDraw.alphaMode !== 'OPAQUE' || !depthDraw.visible ||
          depthDraw.vertexBuffer !== sourceLevel.vertexBuffer || depthDraw.indexBuffer !== sourceLevel.indexBuffer ||
          depthDraw.indexFormat !== sourceLevel.indexFormat || depthDraw.indexCount !== sourceLevel.indexCount ||
          (depthDraw.firstIndex ?? 0) !== 0 || (depthDraw.baseVertex ?? 0) !== 0 ||
          !matricesEqual(depthDraw.modelMatrix, world)) {
        throw new ViewerHiZLodSceneOwnerError('depth prepass draw must match the source-level OPAQUE geometry and static instance order');
      }
      expectedMatrices.push(world);
      instances.push(Object.freeze({
        identity: instance.identity,
        worldMatrix: world,
        localSphere,
        clusterIndex: instance.clusterIndex,
      }));
      cursor += 1;
    }
    const snapshotGroup = Object.freeze({
      primitiveIdentity: group.primitiveIdentity,
      materialBindingIdentity: group.materialBindingIdentity,
      usesUv1: group.usesUv1 === true,
      alphaMode: group.alphaMode,
      levels: Object.freeze(levels),
      instances: Object.freeze(instances),
    });
    const groupBytes = estimateGroupBytes(snapshotGroup, countedBuffers);
    if (!Number.isSafeInteger(knownBytes + groupBytes) || knownBytes + groupBytes > maxBytes) {
      throw new ViewerHiZLodSceneOwnerError('LOD selector/composer resources exceed the scene memory budget');
    }
    knownBytes += groupBytes;
    groups.push({ group: snapshotGroup, firstClusterIndex });
  }
  if (cursor !== clusters.length) {
    throw new ViewerHiZLodSceneOwnerError('every Hi-Z cluster must map to exactly one LOD instance');
  }
  for (let index = 0; index < depthDraws.length; index += 1) {
    if (depthDraws[index]!.alphaMode !== 'OPAQUE') {
      throw new ViewerHiZLodSceneOwnerError('scene owner supports opaque depth inputs only');
    }
  }
  return {
    sceneIdentity,
    sceneGeneration,
    width,
    height,
    instanceCount: cursor,
    maxBytes,
    maxTotalChainBytes,
    chainOptions,
    groups: Object.freeze(groups),
    clusters,
    depthDraws,
    initialClipFromWorld,
    isCurrent: input.isCurrent,
    expectedMatrices: Object.freeze(expectedMatrices),
    knownBytes,
  };
}

/** Atomic scene-scoped owner for static opaque LOD+fresh-depth Hi-Z resources. */
export async function createViewerHiZLodSceneOwner(
  device: GPUDevice,
  input: ViewerHiZLodSceneBuildInput,
  factories: ViewerHiZLodSceneOwnerFactories = {
    createSelector: createViewerInstanceLodGpuSelector,
    createComposer: createViewerHiZLodIndirectComposer,
    createChain: createViewerHiZStaticFrameChain,
  },
): Promise<ViewerHiZLodSceneOwner> {
  if (!device || !device.queue || !device.limits) throw new ViewerHiZLodSceneOwnerError('GPU device is required');
  const plan = validateBuildInput(input);
  const useCompaction = input.compaction === true;
  const selectionOnly = input.selectionOnly === true;
  if (selectionOnly && useCompaction) throw new ViewerHiZLodSceneOwnerError('Selection-only LOD cannot use the Hi-Z compactor');
  const allowCompactedSelectedDepth = input.compactionSelectedDepth === true;
  if (allowCompactedSelectedDepth && !useCompaction) {
    throw new ViewerHiZLodSceneOwnerError('compacted selected depth requires compaction');
  }
  let compactionBytes = 0;
  if (useCompaction) {
    for (const { group } of plan.groups) {
      const compactPlan = planViewerLodCompactor(group.instances.length, group.levels.length,
        device.limits.minStorageBufferOffsetAlignment);
      if (Math.max(compactPlan.mapBytes, compactPlan.argsBytes, compactPlan.orientationBytes) >
          Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize)) {
        throw new ViewerHiZLodSceneOwnerError('LOD compactor exceeds device buffer limits');
      }
      compactionBytes += compactPlan.byteSize;
    }
    if (!Number.isSafeInteger(compactionBytes + plan.knownBytes) || compactionBytes + plan.knownBytes >= plan.maxBytes) {
      throw new ViewerHiZLodSceneOwnerError('LOD compactor exceeds scene memory budget');
    }
  }
  // Replace the caller-owned records with the bounded snapshot before any
  // asynchronous factory can yield control. GPU buffers and identity tokens
  // remain borrowed references; scalar/array metadata is owned by this plan.
  input = Object.freeze({
    sceneIdentity: plan.sceneIdentity,
    sceneGeneration: plan.sceneGeneration,
    width: plan.width,
    height: plan.height,
    clusters: plan.clusters,
    depthDraws: plan.depthDraws,
    groups: Object.freeze(plan.groups.map(entry => entry.group)),
    initialClipFromWorld: plan.initialClipFromWorld,
    maxTotalBytes: plan.maxBytes,
    ...(useCompaction ? { compaction: true as const } : {}),
    ...(allowCompactedSelectedDepth ? { compactionSelectedDepth: true as const } : {}),
    maxTotalChainBytes: plan.maxTotalChainBytes,
    chainOptions: plan.chainOptions,
    isCurrent: plan.isCurrent,
  });
  const configuredDepthDrawCap = input.chainOptions?.maxDrawCount;
  if (configuredDepthDrawCap !== undefined && (!Number.isSafeInteger(configuredDepthDrawCap) ||
      configuredDepthDrawCap < plan.instanceCount)) {
    throw new ViewerHiZLodSceneOwnerError('maxDrawCount cannot fit the scene instances');
  }
  const ownsCurrent = (): boolean => input.isCurrent?.() ?? true;
  if (!ownsCurrent()) throw new ViewerHiZLodSceneOwnerError('scene candidate is stale before resource creation');

  const selectors: ViewerInstanceLodGpuSelector[] = [];
  const composers: ViewerHiZLodIndirectComposer[] = [];
  const compactors: ViewerLodCompactor[] = [];
  let chain: ViewerHiZStaticFrameChain | undefined;
  let deviceLost = false;
  void device.lost.then(() => { deviceLost = true; }).catch(() => { deviceLost = true; });
  const assertCurrent = (): void => {
    if (deviceLost) throw new ViewerHiZLodSceneOwnerError('GPU device was lost during scene resource setup');
    if (!ownsCurrent()) throw new ViewerHiZLodSceneOwnerError('scene candidate became stale during resource setup');
  };
  try {
    for (const { group } of plan.groups) {
      assertCurrent();
      const metadata: ViewerInstanceLodGpuLevel[] = group.levels.map(level => ({
        indexCount: level.indexCount,
        triangleCount: level.triangleCount,
        objectSpaceErrorBound: level.objectSpaceErrorBound,
      }));
      const selector = await factories.createSelector(device, metadata, {
        maxInstances: group.instances.length,
        maxTotalBytes: Math.max(1, group.instances.length * 80 + group.levels.length * 16 +
          group.instances.length * group.levels.length * INDIRECT_STRIDE_BYTES + group.instances.length * 4 + 32),
      });
      selectors.push(selector);
      assertCurrent();
      if (selectionOnly) continue;
      const composer = await factories.createComposer(device, {
        maxInstances: group.instances.length,
        maxLevels: group.levels.length,
        maxTotalBytes: group.instances.length * group.levels.length * INDIRECT_STRIDE_BYTES + 16,
      });
      composers.push(composer);
      assertCurrent();
      if (useCompaction) {
        const orientations = group.instances.map(instance => {
          const m = instance.worldMatrix;
          const determinant = m[0]! * (m[5]! * m[10]! - m[9]! * m[6]!) -
            m[4]! * (m[1]! * m[10]! - m[9]! * m[2]!) + m[8]! * (m[1]! * m[6]! - m[5]! * m[2]!);
          if (!Number.isFinite(determinant) || determinant === 0) throw new ViewerHiZLodSceneOwnerError('invalid compact winding matrix');
          return determinant < 0 ? 1 : 0;
        });
        const compact = await (factories.createCompactor ?? createViewerLodCompactor)(device, group.levels, orientations, compactionBytes);
        compactors.push(compact);
        assertCurrent();
      }
    }
    if (!selectionOnly) {
      const chainBudget = Math.min(
        input.maxTotalChainBytes ?? plan.maxBytes - plan.knownBytes - compactionBytes,
        plan.maxBytes - plan.knownBytes - compactionBytes,
      );
      if (chainBudget <= 0) throw new ViewerHiZLodSceneOwnerError('no scene memory budget remains for the Hi-Z chain');
      chain = await factories.createChain(device, input.clusters, input.initialClipFromWorld, {
        ...input.chainOptions,
        waitForRetirement: input.waitForRetirement,
        width: input.width,
        height: input.height,
        maxClusterCount: plan.instanceCount,
        // Each depth record represents one instance, even when its selected GPU
        // LOD has several indirect levels; do not reserve the generic 16k cap.
        maxDrawCount: plan.instanceCount,
        maxTotalDepthBytes: Math.min(input.chainOptions?.maxTotalDepthBytes ?? chainBudget, chainBudget),
        maxTotalChainBytes: chainBudget,
      });
      assertCurrent();
    }
    const totalBytes = plan.knownBytes + compactionBytes + (chain?.totalBytes ?? 0);
    if (!Number.isSafeInteger(totalBytes) || totalBytes > plan.maxBytes) {
      throw new ViewerHiZLodSceneOwnerError('complete LOD+Hi-Z candidate exceeds the scene memory budget');
    }

    let disposed = false;
    let disposing: Promise<void> | undefined;
    let activeFrame = false;
    let frameTransaction: Promise<void> | undefined;
    let latestFrameId = -1;
    // Bound asynchronous tickets while allowing a sample to finish after newer frames.
    const submittedFrames = new Set<number>();
    let latestPublishedFrame = -1;
    let diag: ViewerHiZLodSceneDiagnostics = Object.freeze({
      state: 'pending',
      sceneGeneration: input.sceneGeneration,
      submittedTriangleInstances: null,
      visibleInstanceCount: null,
    });
    const ownedGroups: OwnedGroup[] = plan.groups.map((entry, index) => Object.freeze({
      source: entry.group,
      firstClusterIndex: entry.firstClusterIndex,
      levels: Object.freeze(entry.group.levels.slice()),
      selector: selectors[index]!,
      composer: composers[index]!,
    }));
    const compactBuckets = Object.freeze(compactors.flatMap((compact, groupIndex) =>
      compact.buckets.map(bucket => Object.freeze({ ...bucket, groupIndex }))));
    const disposeOwned = async (): Promise<void> => {
      if (disposed) return;
      disposed = true;
      // A caller callback can re-enter dispose while this frame is still
      // recording. Keep every resource used by the unsubmitted encoder alive
      // until renderFrame either submits and fences it or discards it.
      const pendingFrame = frameTransaction;
      if (pendingFrame) await pendingFrame;
      const tasks: Promise<unknown>[] = [];
      if (chain) tasks.push(chain.dispose());
      for (const selector of selectors) tasks.push(selector.dispose());
      for (const composer of composers) tasks.push(composer.dispose());
      await Promise.allSettled(tasks);
      for (const compact of compactors) compact.dispose();
    };
    const orderedInstances = plan.groups.map(entry => entry.group);
    const localSpheres = orderedInstances.flatMap(group => group.instances.map(instance => instance.localSphere));
    const directFallback = async (
      frameInput: ViewerHiZLodSceneFrameInput,
      reason: ViewerHiZLodSceneBlockReason,
    ): Promise<ViewerHiZLodSceneFrameResult> => {
      try { frameInput.timing?.abort(); } catch { /* Profiling cannot prevent fallback. */ }
      submittedFrames.clear();
      frameInput.cpuTiming?.start('prepare');
      const directEncoder = device.createCommandEncoder({ label: 'Viewer direct fallback after LOD + Hi-Z gate' });
      if (frameInput.sourceShadow) frameInput.sourceShadow.recordShadowedDirect(directEncoder);
      else frameInput.recordDirect(directEncoder);
      frameInput.cpuTiming?.start('submit');
      device.queue.submit([directEncoder.finish()]);
      frameInput.cpuTiming?.stop();
      const completion = input.waitForRetirement?.() ?? device.queue.onSubmittedWorkDone().then(() => undefined);
      diag = Object.freeze({
        state: reason === 'stale-scene' ? 'stale' : 'unavailable',
        sceneGeneration: input.sceneGeneration,
        frameId: frameInput.frameId,
        submittedTriangleInstances: null,
        visibleInstanceCount: null,
        reason,
      });
      return Object.freeze({ mode: 'direct-fallback', frameId: frameInput.frameId, reason, completion, diagnostics: diag });
    };
    const unavailableAfterDeviceLoss = (frameId: number): ViewerHiZLodSceneFrameResult => {
      submittedFrames.clear();
      diag = Object.freeze({ state: 'unavailable', sceneGeneration: input.sceneGeneration,
        frameId, submittedTriangleInstances: null, visibleInstanceCount: null, reason: 'resource-unavailable' });
      return Object.freeze({ mode: 'unavailable', frameId, reason: 'resource-unavailable',
        completion: Promise.resolve(), diagnostics: diag });
    };
    const owner: ViewerHiZLodSceneOwner = Object.freeze({
      sceneIdentity: input.sceneIdentity,
      sceneGeneration: input.sceneGeneration,
      totalBytes,
      groupCount: ownedGroups.length,
      instanceCount: plan.instanceCount,
      compactBuckets,
      ...(selectionOnly ? {
        encodeSelectionOnly(encoder: GPUCommandEncoder, camera: ViewerHiZLodSceneFrameInput['snapshot']) {
          if (disposed || deviceLost || !ownsCurrent()) throw new ViewerHiZLodSceneOwnerError('LOD selector owner is unavailable');
          const { selectorInput } = snapshotViewerHiZLodFrame({
            ...camera, worldMatrices: plan.expectedMatrices, localSpheres,
          });
          return ownedGroups.map(({ source, firstClusterIndex, levels, selector }) => {
            const commandsBuffer = selector.encodeQueueOrdered(encoder, {
              ...selectorInput,
              instances: selectorInput.instances.slice(firstClusterIndex, firstClusterIndex + source.instances.length),
            });
            return {
              primitiveIdentity: source.primitiveIdentity, materialBindingIdentity: source.materialBindingIdentity,
              instances: source.instances, levels, commandsBuffer, commandByteOffset: 0,
              getByteOffset: (instanceIndex: number, levelIndex: number) => (instanceIndex * levels.length + levelIndex) * INDIRECT_STRIDE_BYTES,
            };
          });
        },
      } : {}),
      async renderFrame(frameInput: ViewerHiZLodSceneFrameInput): Promise<ViewerHiZLodSceneFrameResult> {
        frameInput.cpuTiming?.start('prepare');
        if (selectionOnly) throw new ViewerHiZLodSceneOwnerError('Selection-only LOD requires a shared color pass');
        if (deviceLost) {
          try { frameInput.timing?.abort(); } catch { /* Profiling is optional. */ }
          return unavailableAfterDeviceLoss(frameInput.frameId);
        }
        const shadowInput = frameInput.sourceShadow;
        if (!!frameInput.gate.shadowsActive !== (shadowInput !== undefined) ||
            (shadowInput !== undefined && (!shadowInput || typeof shadowInput.encodeDepth !== 'function' ||
              typeof shadowInput.recordShadowedDirect !== 'function'))) {
          try { frameInput.timing?.abort(); } catch { /* Profiling is optional. */ }
          throw new ViewerHiZLodSceneOwnerError('shadow frames require an explicit source caster and shadowed direct fallback contract');
        }
        // Keep both callbacks stable even if a caller mutates its input while recording.
        const sourceShadow = shadowInput && Object.freeze({
          encodeDepth: shadowInput.encodeDepth, recordShadowedDirect: shadowInput.recordShadowedDirect,
        });
        if (sourceShadow) frameInput = { ...frameInput, sourceShadow };
        if (disposed) return directFallback(frameInput, 'resource-unavailable');
        if (!Number.isSafeInteger(frameInput.frameId) || frameInput.frameId < 0) {
          return directFallback(frameInput, 'recording-failed');
        }
        if (frameInput.frameId <= latestFrameId) return directFallback(frameInput, 'stale-scene');
        latestFrameId = frameInput.frameId;
        if (frameInput.viewportWidthPixels !== input.width || frameInput.viewportHeightPixels !== input.height ||
            frameInput.snapshot.viewportHeightPixels !== input.height) {
          return directFallback(frameInput, 'changed-viewport');
        }
        if (frameInput.sceneIdentity !== input.sceneIdentity ||
            frameInput.sceneGeneration !== input.sceneGeneration || !ownsCurrent()) {
          diag = Object.freeze({
            state: 'stale',
            sceneGeneration: input.sceneGeneration,
            submittedTriangleInstances: null,
            visibleInstanceCount: null,
            reason: 'stale-scene',
          });
          return directFallback(frameInput, 'stale-scene');
        }
        const blocked = evaluateGate(frameInput.gate, sourceShadow !== undefined, frameInput.boundedPunctualLights === true);
        if (blocked) {
          diag = Object.freeze({
            state: 'unavailable',
            sceneGeneration: input.sceneGeneration,
            submittedTriangleInstances: null,
            visibleInstanceCount: null,
            reason: blocked,
          });
          return directFallback(frameInput, blocked);
        }
        if (activeFrame) return directFallback(frameInput, 'gpu-frame-in-flight');
        if (useCompaction && (!frameInput.recordCompacted ||
            (frameInput.selectedLodDepthClipFromWorld !== undefined && !allowCompactedSelectedDepth))) {
          return directFallback(frameInput, 'recording-failed');
        }

        let snapshot: ViewerHiZLodFrameSnapshot;
        try {
          snapshot = snapshotViewerHiZLodFrame({
            ...frameInput.snapshot,
            worldMatrices: plan.expectedMatrices,
            localSpheres,
          });
        } catch {
          return directFallback(frameInput, 'recording-failed');
        }
        for (let index = 0; index < plan.expectedMatrices.length; index += 1) {
          if (!matricesEqual(snapshot.worldMatrices[index]!, plan.expectedMatrices[index]!)) {
            diag = Object.freeze({
              state: 'unavailable',
              sceneGeneration: input.sceneGeneration,
              submittedTriangleInstances: null,
              visibleInstanceCount: null,
              reason: 'changed-instance-transform',
            });
            return directFallback(frameInput, 'changed-instance-transform');
          }
        }
        if (useCompaction && frameInput.selectedLodDepthClipFromWorld !== undefined &&
            (!matricesEqual(frameInput.selectedLodDepthClipFromWorld, snapshot.clipFromWorld) ||
             !Array.isArray(frameInput.selectedLodDepthColorMatrices) ||
             frameInput.selectedLodDepthColorMatrices.length !== plan.expectedMatrices.length ||
             frameInput.selectedLodDepthColorMatrices.some((matrix, index) =>
               !matrix || !matricesEqual(matrix, plan.expectedMatrices[index]!)))) {
          return directFallback(frameInput, 'changed-instance-transform');
        }
        if (frameInput.depthDraws.length !== input.depthDraws.length ||
            frameInput.depthDraws.some((draw, index) =>
              !sameDepthDraw(input.depthDraws[index]!, draw, snapshot.worldMatrices[index]!))) {
          return directFallback(frameInput, 'changed-instance-transform');
        }

        const selectorFrames: ViewerInstanceLodGpuFrame[] = [];
        const composerFrames: ViewerHiZLodIndirectComposerFrame[] = [];
        let hizFrame: ViewerHiZStaticFrame | undefined;
        let finishFrameTransaction!: () => void;
        const currentFrameTransaction = new Promise<void>(resolve => { finishFrameTransaction = resolve; });
        frameTransaction = currentFrameTransaction;
        let encoder: GPUCommandEncoder;
        try {
          frameInput.cpuTiming?.start('lodSelection');
          encoder = device.createCommandEncoder({ label: 'Viewer LOD + fresh-depth Hi-Z frame' });
          for (let groupIndex = 0; groupIndex < ownedGroups.length; groupIndex += 1) {
            const entry = ownedGroups[groupIndex]!;
            const groupInstances = snapshot.selectorInput.instances.slice(
              entry.firstClusterIndex,
              entry.firstClusterIndex + entry.source.instances.length,
            );
            const selectorFrame = entry.selector.dispatch({
              instances: groupInstances,
              verticalFovRadians: snapshot.selectorInput.verticalFovRadians,
              viewportHeightPixels: snapshot.selectorInput.viewportHeightPixels,
              nearPlane: snapshot.selectorInput.nearPlane,
              pixelTolerance: snapshot.selectorInput.pixelTolerance,
            }, frameInput.timing?.selectorTimestampWrites(groupIndex));
            selectorFrames.push(selectorFrame);
            frameInput.timing?.selectorSubmitted();
          }
          // Disable occlusion until world bounds and raster depth have proven error bounds.
          // An empty prepass leaves the selector and indirect LOD draw path intact.
          const depthDraws: ViewerHiZStaticDepthDraw[] = [];
          const passTiming = frameInput.timing?.fullCoverage
            ? (stage: 'depth' | 'pyramid' | 'occlusion' | 'indirect') => frameInput.timing?.stageTimestampWrites?.(stage)
            : undefined;
          hizFrame = chain!.encode(encoder, snapshot.clipFromWorld, depthDraws, passTiming);
          const outputGroups: ViewerHiZLodSceneIndirectDrawGroup[] = [];
          for (let groupIndex = 0; groupIndex < ownedGroups.length; groupIndex += 1) {
            const entry = ownedGroups[groupIndex]!;
            const selectorFrame = selectorFrames[groupIndex]!;
            const composerFrame = entry.composer!.encode(
              encoder,
              selectorFrame,
              hizFrame.commandsBuffer,
              plan.instanceCount,
              entry.firstClusterIndex,
              frameInput.timing?.fullCoverage ? frameInput.timing.stageTimestampWrites?.('composer', groupIndex) : undefined,
            );
            composerFrames.push(composerFrame);
            outputGroups.push(Object.freeze({
              primitiveIdentity: entry.source.primitiveIdentity,
              materialBindingIdentity: entry.source.materialBindingIdentity,
              instances: entry.source.instances,
              levels: entry.levels,
              commandsBuffer: composerFrame.commandsBuffer,
              commandByteOffset: 0,
              getByteOffset: (instanceIndex: number, levelIndex: number) => composerFrame.getByteOffset(instanceIndex, levelIndex),
            }));
          }
          const frozenGroups = Object.freeze(outputGroups);
          if (sourceShadow) {
            frameInput.cpuTiming?.start('shadow');
            sourceShadow.encodeDepth(encoder, frameInput.timing?.shadowTimestampWrites);
          }
          if (useCompaction) {
            if (sourceShadow) frameInput.cpuTiming?.start('lodSelection');
            if (!frameInput.recordCompacted) {
              throw new ViewerHiZLodSceneOwnerError('compaction requires a color callback');
            }
            for (let index = 0; index < compactors.length; index++) {
              compactors[index]!.encode(encoder, outputGroups[index]!.commandsBuffer,
                frameInput.timing?.fullCoverage ? frameInput.timing.stageTimestampWrites?.('compaction', index) : undefined);
            }
            frameInput.recordCompacted(encoder, frozenGroups, compactBuckets, snapshot);
          } else frameInput.recordIndirect(encoder, frozenGroups, snapshot);
          frameInput.cpuTiming?.start('submit');
          frameInput.timing?.encodeResolve(encoder);
          // Mark active before submit; callbacks used above may re-enter dispose,
          // which now waits for this transaction before destroying child resources.
          activeFrame = true;
          const completion = hizFrame.submit();
          frameInput.cpuTiming?.stop();
          try { frameInput.timing?.submitted(completion); }
          catch { try { frameInput.timing?.abort(); } catch { /* Ignore optional profiling failure. */ } }
          submittedFrames.add(frameInput.frameId);
          if (submittedFrames.size > 32) submittedFrames.delete(submittedFrames.values().next().value!);
          diag = Object.freeze({
            state: 'pending',
            sceneGeneration: input.sceneGeneration,
            frameId: frameInput.frameId,
            submittedTriangleInstances: null,
            visibleInstanceCount: null,
          });
          const releases = [
            ...selectorFrames.map(frame => frame.releaseAfter(completion)),
            ...composerFrames.map(frame => frame.releaseAfter(completion)),
            completion,
          ];
          const completionAll = Promise.all(releases).then(() => undefined).finally(() => {
            activeFrame = false;
            if (frameTransaction === currentFrameTransaction) frameTransaction = undefined;
            finishFrameTransaction();
          });
          void completionAll.catch(() => {
            diag = Object.freeze({
              state: 'stale',
              sceneGeneration: input.sceneGeneration,
              frameId: frameInput.frameId,
              submittedTriangleInstances: null,
              visibleInstanceCount: null,
              reason: 'resource-unavailable',
            });
          });
          return Object.freeze({
            mode: 'gpu-indirect',
            frameId: frameInput.frameId,
            snapshot,
            occluderDepthMode: 'disabled',
            groups: Object.freeze(outputGroups),
            completion: completionAll,
            diagnostics: diag,
          });
        } catch {
          activeFrame = false;
          const cleanupTasks: Promise<unknown>[] = [];
          if (hizFrame) cleanupTasks.push(Promise.resolve().then(() => hizFrame!.discard()));
          let releaseFence: Promise<unknown>;
          try {
            releaseFence = input.waitForRetirement?.() ?? device.queue.onSubmittedWorkDone();
          } catch {
            releaseFence = Promise.resolve();
          }
          cleanupTasks.push(...selectorFrames.map(frame => Promise.resolve().then(() => frame.releaseAfter(releaseFence))));
          cleanupTasks.push(...composerFrames.map(frame => Promise.resolve().then(() => frame.releaseAfter(releaseFence))));
          void Promise.allSettled(cleanupTasks).finally(() => {
            if (frameTransaction === currentFrameTransaction) frameTransaction = undefined;
            finishFrameTransaction();
          });
          return directFallback(frameInput, 'recording-failed');
        }
      },
      publishReadback(
        frameId: number,
        sceneGeneration: number,
        groupCommandBuffers: readonly ArrayBuffer[],
      ): ViewerHiZLodSceneDiagnostics {
        const ticketIsCurrent = !disposed && ownsCurrent() && sceneGeneration === input.sceneGeneration &&
          submittedFrames.has(frameId) && frameId > latestPublishedFrame;
        if (!ticketIsCurrent) {
          return Object.freeze({
            state: 'stale',
            sceneGeneration: input.sceneGeneration,
            frameId: Number.isSafeInteger(frameId) ? frameId : undefined,
            submittedTriangleInstances: null,
            visibleInstanceCount: null,
            reason: 'stale-scene',
          });
        }
        try {
          if (!Array.isArray(groupCommandBuffers) || groupCommandBuffers.length !== ownedGroups.length) {
            throw new ViewerHiZLodSceneOwnerError('readback must contain one command buffer per primitive group');
          }
          let submittedTriangleInstances = 0;
          let visibleInstanceCount = 0;
          const visibleInstancesByLevel: number[] = [];
          for (let index = 0; index < ownedGroups.length; index += 1) {
            const group = ownedGroups[index]!;
            if (useCompaction) {
              const bytes = groupCommandBuffers[index]!;
              if (!(bytes instanceof ArrayBuffer) || bytes.byteLength !== group.levels.length * 40) {
                throw new ViewerHiZLodSceneOwnerError('compact readback has invalid byte length');
              }
              const view = new DataView(bytes);
              let groupVisible = 0;
              for (let bucket = 0; bucket < group.levels.length * 2; bucket++) {
                const offset = bucket * 20, level = bucket % group.levels.length;
                const count = view.getUint32(offset + 4, true);
                if (view.getUint32(offset, true) !== group.levels[level]!.indexCount ||
                    count > group.source.instances.length || view.getUint32(offset + 8, true) !== 0 ||
                    view.getInt32(offset + 12, true) !== 0 || view.getUint32(offset + 16, true) !== 0) {
                  throw new ViewerHiZLodSceneOwnerError('compact readback has invalid indirect arguments');
                }
                groupVisible += count;
                submittedTriangleInstances += count * group.levels[level]!.triangleCount;
                visibleInstancesByLevel[level] = (visibleInstancesByLevel[level] ?? 0) + count;
              }
              if (groupVisible > group.source.instances.length) throw new ViewerHiZLodSceneOwnerError('compact readback duplicates instances');
              visibleInstanceCount += groupVisible;
            } else {
              const summary = summarizeViewerHiZLodIndirectReadback(
                groupCommandBuffers[index]!, group.source.instances.length, group.levels.map(level => level.triangleCount),
              );
              submittedTriangleInstances += summary.drawnTriangleInstances;
              visibleInstanceCount += summary.visibleDrawCount;
              for (const level of summary.selectedLevelByVisibleInstance) {
                visibleInstancesByLevel[level] = (visibleInstancesByLevel[level] ?? 0) + 1;
              }
            }
          }
          if (!Number.isSafeInteger(submittedTriangleInstances) || !Number.isSafeInteger(visibleInstanceCount)) {
            throw new ViewerHiZLodSceneOwnerError('readback totals exceeded safe integer limits');
          }
          latestPublishedFrame = frameId;
          for (const submitted of submittedFrames) if (submitted <= frameId) submittedFrames.delete(submitted);
          diag = Object.freeze({ state: 'available', sceneGeneration, frameId,
            submittedTriangleInstances, visibleInstanceCount,
            visibleInstancesByLevel: Object.freeze(Array.from(visibleInstancesByLevel, count => count ?? 0)) });
          return diag;
        } catch {
          diag = Object.freeze({ state: 'unavailable', sceneGeneration: input.sceneGeneration,
            frameId, submittedTriangleInstances: null, visibleInstanceCount: null, reason: 'recording-failed' });
          return diag;
        }
      },
      diagnostics() { return diag; },
      dispose() {
        if (disposing) return disposing;
        disposing = disposeOwned();
        return disposing;
      },
    });
    const weakOwner = new WeakRef(owner);
    void device.lost.then(() => {
      void weakOwner.deref()?.dispose().catch(() => undefined);
    }).catch(() => {
      void weakOwner.deref()?.dispose().catch(() => undefined);
    });
    return owner;
  } catch (error) {
    const cleanup: Promise<unknown>[] = [];
    if (chain) cleanup.push(chain.dispose());
    for (const selector of selectors) cleanup.push(selector.dispose());
    for (const composer of composers) cleanup.push(composer.dispose());
    await Promise.allSettled(cleanup);
    for (const compact of compactors) compact.dispose();
    if (error instanceof ViewerHiZLodSceneOwnerError) throw error;
    throw new ViewerHiZLodSceneOwnerError(error instanceof Error ? error.message : String(error));
  }

}

/** Scene diagnostics policy: older readbacks never overwrite a newer frame's status. */
export function isViewerHiZLodSceneReadbackCurrent(
  diagnostics: ViewerHiZLodSceneDiagnostics,
  frameId: number,
  sceneGeneration: number,
): boolean {
  return diagnostics.state === 'pending' && diagnostics.frameId === frameId &&
    diagnostics.sceneGeneration === sceneGeneration;
}
