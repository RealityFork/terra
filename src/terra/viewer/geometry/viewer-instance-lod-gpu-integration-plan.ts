import {
  VIEWER_INSTANCE_LOD_GPU_DEFAULT_MAX_BYTES,
  VIEWER_INSTANCE_LOD_GPU_INDIRECT_STRIDE_BYTES,
  VIEWER_INSTANCE_LOD_GPU_MAX_INSTANCES,
  VIEWER_INSTANCE_LOD_GPU_MAX_LEVELS,
  type ViewerInstanceLodGpuFrame,
  type ViewerInstanceLodGpuFrameInput,
  type ViewerInstanceLodGpuLevel,
  type ViewerInstanceLodGpuSelector,
} from './viewer-instance-lod-gpu-selector.ts';

export const VIEWER_INSTANCE_LOD_GPU_INTEGRATION_LIMITS = Object.freeze({
  maxPrimitiveGroups: 256,
  maxInstancesPerPrimitive: VIEWER_INSTANCE_LOD_GPU_MAX_INSTANCES,
  maxLevelsPerPrimitive: VIEWER_INSTANCE_LOD_GPU_MAX_LEVELS,
  maxBytesPerPrimitive: VIEWER_INSTANCE_LOD_GPU_DEFAULT_MAX_BYTES,
  maxBytesPerScene: 64 * 1024 * 1024,
});

export type ViewerInstanceLodGpuIntegrationReason =
  | 'disabled'
  | 'not-direct-path'
  | 'not-static-opaque'
  | 'animation-active'
  | 'skin-active'
  | 'morph-active'
  | 'ssao-active'
  | 'shadows-active'
  | 'hiz-active'
  | 'cluster-active'
  | 'compact-active'
  | 'incompatible-material-pipeline'
  | 'unstable-source'
  | 'selector-unavailable'
  | 'gpu-frame-in-flight'
  | 'stale-scene'
  | 'invalid-draw-mapping'
  | 'primitive-group-limit'
  | 'instance-limit'
  | 'level-limit'
  | 'buffer-budget';

export interface ViewerInstanceLodGpuIntegrationGate {
  readonly enabled: boolean;
  readonly directPath: boolean;
  readonly staticScene: boolean;
  readonly opaqueMaterials: boolean;
  readonly animationActive: boolean;
  readonly skinActive: boolean;
  readonly morphActive: boolean;
  readonly ssaoActive: boolean;
  readonly shadowsActive: boolean;
  readonly hizActive: boolean;
  readonly clusterActive: boolean;
  readonly compactActive: boolean;
  /** True only when every selected level has the exact vertex ABI/material pipeline required by this draw. */
  readonly materialPipelinesCompatible: boolean;
  readonly sourceArraysStable: boolean;
  readonly selectorReady: boolean;
  /** False while a previous selector frame still has GPU consumers in flight. Never wait in renderFrame. */
  readonly gpuFrameAvailable: boolean;
}

export interface ViewerInstanceLodGpuIntegrationLevel {
  readonly geometryIdentity: object;
  readonly indexCount: number;
  readonly triangleCount: number;
  readonly objectSpaceErrorBound: number;
}

export interface ViewerInstanceLodGpuIntegrationDraw {
  /** Stable primitive identity; instances sharing one primitive must share matching level resources. */
  readonly primitiveIdentity: object;
  readonly sourceGeometryIdentity: object;
  readonly instanceIdentity: object;
  /** Existing material bind group/uniform identity; each level uses the same material state. */
  readonly materialBindingIdentity: object;
  /** OPAQUE is required even if eligibility was checked earlier. */
  readonly alphaMode: string;
  /** Current direct visibility result. Invisible draws are omitted from this frame's selector inputs. */
  readonly visible: boolean;
  readonly levels: readonly ViewerInstanceLodGpuIntegrationLevel[];
}

export interface ViewerInstanceLodGpuIntegrationInput {
  /** Scene identity plus monotonic generation prevent stale prepared mappings after replacement. */
  readonly sceneIdentity: object;
  readonly sceneGeneration: number;
  readonly gate: ViewerInstanceLodGpuIntegrationGate;
  readonly draws: readonly ViewerInstanceLodGpuIntegrationDraw[];
  /** Optional stricter cap; must not exceed the documented 64 MiB scene cap. */
  readonly maxSceneBytes?: number;
}

export interface ViewerInstanceLodGpuIndirectDraw {
  readonly primitiveIdentity: object;
  readonly instanceIdentity: object;
  readonly materialBindingIdentity: object;
  readonly drawIndex: number;
  readonly instanceSlot: number;
  readonly levelIndex: number;
  readonly indirectByteOffset: number;
  readonly geometryIdentity: object;
  readonly indexCount: number;
  readonly triangleCount: number;
}

export interface ViewerInstanceLodGpuPrimitivePlan {
  readonly primitiveIdentity: object;
  readonly levels: readonly ViewerInstanceLodGpuLevel[];
  readonly instanceCount: number;
  readonly allocatedBytes: number;
  readonly indirectDraws: readonly ViewerInstanceLodGpuIndirectDraw[];
}

export interface ViewerInstanceLodGpuIntegrationCounters {
  /** CPU-known setup and workload counters; not a claim about actual selected draws. */
  readonly visibleDrawInstances: number;
  readonly primitiveGroups: number;
  readonly indirectCommandsPerFrame: number;
  /** Sum if every level command for every visible draw were active; diagnostic upper bound only. */
  readonly allLevelsTriangleUpperBound: number;
  /** Actual submitted count stays unavailable without an asynchronous GPU readback. */
  readonly selectedTriangleCount: null;
  readonly selectedTriangleCountState: 'gpu-readback-pending' | 'cpu-hysteresis';
}

export interface ViewerInstanceLodGpuIntegrationPlan {
  readonly mode: 'gpu-indirect' | 'cpu-hysteresis';
  readonly reason?: ViewerInstanceLodGpuIntegrationReason;
  readonly sceneIdentity?: object;
  readonly sceneGeneration?: number;
  readonly primitivePlans: readonly ViewerInstanceLodGpuPrimitivePlan[];
  readonly counters: ViewerInstanceLodGpuIntegrationCounters;
  /** Picking continues to use the existing source BVH in either mode. */
  readonly pickingGeometry: 'source-bvh';
}

export type ViewerInstanceLodGpuDispatchResult =
  | Readonly<{
      mode: 'gpu-indirect';
      frame: ViewerInstanceLodGpuFrame;
      draws: readonly ViewerInstanceLodGpuIndirectDraw[];
    }>
  | Readonly<{
      mode: 'cpu-hysteresis';
      reason: 'gpu-frame-in-flight' | 'selector-unavailable' | 'stale-scene' | 'invalid-draw-mapping';
      draws: readonly [];
    }>;

/**
 * Nonblocking dispatch seam for a single primitive group. It validates the exact
 * level-buffer ABI first, then calls dispatch synchronously. If the previous GPU
 * consumer still owns the selector buffers, this returns CPU/hysteresis fallback
 * immediately rather than waiting in the frame loop.
 */
export function tryDispatchViewerInstanceLodGpuPrimitive(
  selector: ViewerInstanceLodGpuSelector,
  plan: ViewerInstanceLodGpuIntegrationPlan,
  currentSceneIdentity: object,
  currentSceneGeneration: number,
  primitiveGroupIndex: number,
  frameInput: ViewerInstanceLodGpuFrameInput,
): ViewerInstanceLodGpuDispatchResult {
  if (!selector || plan?.mode !== 'gpu-indirect' ||
      !Number.isSafeInteger(primitiveGroupIndex) || primitiveGroupIndex < 0) {
    return Object.freeze({ mode: 'cpu-hysteresis', reason: 'invalid-draw-mapping', draws: Object.freeze([]) as readonly [] });
  }
  if (plan.sceneIdentity !== currentSceneIdentity || plan.sceneGeneration !== currentSceneGeneration) {
    return Object.freeze({ mode: 'cpu-hysteresis', reason: 'stale-scene', draws: Object.freeze([]) as readonly [] });
  }
  const group = plan.primitivePlans[primitiveGroupIndex];
  if (!group || !frameInput || !Array.isArray(frameInput.instances) ||
      frameInput.instances.length !== group.instanceCount || !Array.isArray(selector.levels) ||
      selector.levels.length !== group.levels.length || selector.levels.some((level, index) => {
        const planned = group.levels[index]!;
        return level.indexCount !== planned.indexCount || level.triangleCount !== planned.triangleCount ||
          level.objectSpaceErrorBound !== planned.objectSpaceErrorBound;
      })) {
    return Object.freeze({ mode: 'cpu-hysteresis', reason: 'invalid-draw-mapping', draws: Object.freeze([]) as readonly [] });
  }
  try {
    return Object.freeze({
      mode: 'gpu-indirect',
      frame: selector.dispatch(frameInput),
      draws: group.indirectDraws,
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    return Object.freeze({
      mode: 'cpu-hysteresis',
      reason: /outputs must be released|frame lease/i.test(message) ? 'gpu-frame-in-flight' : 'selector-unavailable',
      draws: Object.freeze([]) as readonly [],
    });
  }
}

export interface ViewerInstanceLodGpuReadbackSummary {
  readonly visibleInstances: number;
  readonly culledInstances: number;
  readonly submittedTriangleCount: number;
  readonly submittedDrawCount: number;
  readonly levelDrawCounts: ReadonlyMap<number, number>;
}

/**
 * Validates an asynchronous copy of the indirect arguments and derives actual
 * draw counters. Do not call this with guessed CPU values; input is the readback
 * result after producer and consumer queue work has completed.
 */
export function summarizeViewerInstanceLodGpuReadback(
  plan: ViewerInstanceLodGpuPrimitivePlan,
  args: readonly { readonly indexCount: number; readonly instanceCount: number }[],
): ViewerInstanceLodGpuReadbackSummary {
  if (!plan || !Array.isArray(args) || args.length !== plan.indirectDraws.length ||
      args.length !== plan.instanceCount * plan.levels.length) {
    throw new Error('indirect readback length does not match the planned command layout');
  }
  let visibleInstances = 0;
  let culledInstances = 0;
  let submittedTriangleCount = 0;
  let submittedDrawCount = 0;
  const levelDrawCounts = new Map<number, number>();
  for (let instanceSlot = 0; instanceSlot < plan.instanceCount; instanceSlot += 1) {
    let activeLevel = -1;
    for (let levelIndex = 0; levelIndex < plan.levels.length; levelIndex += 1) {
      const commandIndex = instanceSlot * plan.levels.length + levelIndex;
      const command = args[commandIndex]!;
      const expected = plan.levels[levelIndex]!;
      if (!command || command.indexCount !== expected.indexCount ||
          (command.instanceCount !== 0 && command.instanceCount !== 1)) {
        throw new Error('indirect readback contains a malformed command');
      }
      if (command.instanceCount === 1) {
        if (activeLevel !== -1) throw new Error('indirect readback activated multiple LOD levels for one instance');
        activeLevel = levelIndex;
      }
    }
    if (activeLevel === -1) {
      culledInstances += 1;
    } else {
      visibleInstances += 1;
      submittedDrawCount += 1;
      submittedTriangleCount += plan.levels[activeLevel]!.triangleCount;
      levelDrawCounts.set(activeLevel, (levelDrawCounts.get(activeLevel) ?? 0) + 1);
    }
  }
  if (![visibleInstances, culledInstances, submittedDrawCount, submittedTriangleCount]
      .every(Number.isSafeInteger)) {
    throw new Error('indirect readback counters exceed safe integer range');
  }
  return Object.freeze({
    visibleInstances,
    culledInstances,
    submittedTriangleCount,
    submittedDrawCount,
    levelDrawCounts: new Map([...levelDrawCounts].sort((a, b) => a[0] - b[0])),
  });
}

const blockedReasons: readonly [keyof ViewerInstanceLodGpuIntegrationGate, ViewerInstanceLodGpuIntegrationReason][] = [
  ['directPath', 'not-direct-path'],
  ['staticScene', 'not-static-opaque'],
  ['opaqueMaterials', 'not-static-opaque'],
  ['animationActive', 'animation-active'],
  ['skinActive', 'skin-active'],
  ['morphActive', 'morph-active'],
  ['ssaoActive', 'ssao-active'],
  ['shadowsActive', 'shadows-active'],
  ['hizActive', 'hiz-active'],
  ['clusterActive', 'cluster-active'],
  ['compactActive', 'compact-active'],
  ['materialPipelinesCompatible', 'incompatible-material-pipeline'],
  ['sourceArraysStable', 'unstable-source'],
  ['selectorReady', 'selector-unavailable'],
  ['gpuFrameAvailable', 'gpu-frame-in-flight'],
];

function cpuPlan(reason: ViewerInstanceLodGpuIntegrationReason): ViewerInstanceLodGpuIntegrationPlan {
  return Object.freeze({
    mode: 'cpu-hysteresis',
    reason,
    primitivePlans: Object.freeze([]),
    counters: Object.freeze({
      visibleDrawInstances: 0,
      primitiveGroups: 0,
      indirectCommandsPerFrame: 0,
      allLevelsTriangleUpperBound: 0,
      selectedTriangleCount: null,
      selectedTriangleCountState: 'cpu-hysteresis' as const,
    }),
    pickingGeometry: 'source-bvh',
  });
}

function validIdentity(value: unknown): value is object {
  return value !== null && (typeof value === 'object' || typeof value === 'function');
}

function primitiveAllocationBytes(instanceCount: number, levelCount: number): number {
  const instanceBytes = instanceCount * 80;
  const levelBytes = levelCount * 16;
  const commandBytes = instanceCount * levelCount * VIEWER_INSTANCE_LOD_GPU_INDIRECT_STRIDE_BYTES;
  const selectedBytes = instanceCount * 4;
  const bytes = instanceBytes + levelBytes + commandBytes + selectedBytes + 32;
  return Number.isSafeInteger(bytes) ? bytes : Number.POSITIVE_INFINITY;
}

/**
 * Pure, fail-closed integration planner. It does not dispatch GPU work or alter CPU
 * hysteresis state. If any pipeline/pass or mapping is unsupported, callers keep
 * their existing CPU/hysteresis path. GPU-selected triangle totals are deliberately
 * reported as pending until an asynchronous indirect-argument readback is added.
 */
export function planViewerInstanceLodGpuIntegration(
  input: ViewerInstanceLodGpuIntegrationInput,
): ViewerInstanceLodGpuIntegrationPlan {
  if (!input || typeof input !== 'object' || !input.gate || !Array.isArray(input.draws)) {
    return cpuPlan('invalid-draw-mapping');
  }
  if (!input.gate.enabled) return cpuPlan('disabled');
  for (const [key, reason] of blockedReasons) {
    const value = input.gate[key];
    if (key === 'animationActive' || key === 'skinActive' || key === 'morphActive' ||
        key === 'ssaoActive' || key === 'shadowsActive' || key === 'hizActive' ||
        key === 'clusterActive' || key === 'compactActive') {
      if (value === true) return cpuPlan(reason);
    } else if (value !== true) {
      return cpuPlan(reason);
    }
  }
  if (!validIdentity(input.sceneIdentity) || !Number.isSafeInteger(input.sceneGeneration) || input.sceneGeneration < 0) {
    return cpuPlan('invalid-draw-mapping');
  }
  const sceneBudget = input.maxSceneBytes ?? VIEWER_INSTANCE_LOD_GPU_INTEGRATION_LIMITS.maxBytesPerScene;
  if (!Number.isSafeInteger(sceneBudget) || sceneBudget < 1 ||
      sceneBudget > VIEWER_INSTANCE_LOD_GPU_INTEGRATION_LIMITS.maxBytesPerScene) {
    return cpuPlan('buffer-budget');
  }

  const groups = new Map<object, {
    levels: readonly ViewerInstanceLodGpuIntegrationLevel[];
    instanceIdentities: Set<object>;
    draws: { drawIndex: number; draw: ViewerInstanceLodGpuIntegrationDraw }[];
  }>();
  for (let drawIndex = 0; drawIndex < input.draws.length; drawIndex += 1) {
    const draw = input.draws[drawIndex]!;
    if (!draw || !validIdentity(draw.primitiveIdentity) || !validIdentity(draw.sourceGeometryIdentity) ||
        !validIdentity(draw.instanceIdentity) || !validIdentity(draw.materialBindingIdentity) ||
        typeof draw.visible !== 'boolean') return cpuPlan('invalid-draw-mapping');
    if (!draw.visible) continue;
    if (draw.alphaMode !== 'OPAQUE') return cpuPlan('not-static-opaque');
    if (!Array.isArray(draw.levels) || draw.levels.length < 1 ||
        draw.levels.length > VIEWER_INSTANCE_LOD_GPU_INTEGRATION_LIMITS.maxLevelsPerPrimitive) {
      return cpuPlan('level-limit');
    }
    let previousTriangles = Number.POSITIVE_INFINITY;
    let previousError = -1;
    for (let levelIndex = 0; levelIndex < draw.levels.length; levelIndex += 1) {
      const level = draw.levels[levelIndex]!;
      if (!level || !validIdentity(level.geometryIdentity) ||
          !Number.isSafeInteger(level.indexCount) || level.indexCount < 3 || level.indexCount % 3 !== 0 ||
          !Number.isSafeInteger(level.triangleCount) || level.triangleCount !== level.indexCount / 3 ||
          level.triangleCount >= previousTriangles ||
          !Number.isFinite(level.objectSpaceErrorBound) || level.objectSpaceErrorBound < 0 ||
          !Number.isFinite(Math.fround(level.objectSpaceErrorBound)) ||
          level.objectSpaceErrorBound < previousError || (levelIndex === 0 && level.objectSpaceErrorBound !== 0)) {
        return cpuPlan('invalid-draw-mapping');
      }
      previousTriangles = level.triangleCount;
      previousError = level.objectSpaceErrorBound;
    }
    if (draw.sourceGeometryIdentity !== draw.levels[0]!.geometryIdentity) return cpuPlan('invalid-draw-mapping');
    const existing = groups.get(draw.primitiveIdentity);
    if (existing) {
      if (existing.levels.length !== draw.levels.length ||
          existing.levels.some((level, index) =>
            level.geometryIdentity !== draw.levels[index]!.geometryIdentity ||
            level.indexCount !== draw.levels[index]!.indexCount ||
            level.triangleCount !== draw.levels[index]!.triangleCount ||
            level.objectSpaceErrorBound !== draw.levels[index]!.objectSpaceErrorBound)) {
        return cpuPlan('invalid-draw-mapping');
      }
      if (existing.instanceIdentities.has(draw.instanceIdentity)) return cpuPlan('invalid-draw-mapping');
      existing.instanceIdentities.add(draw.instanceIdentity);
      existing.draws.push({ drawIndex, draw });
    } else {
      groups.set(draw.primitiveIdentity, {
        levels: draw.levels,
        instanceIdentities: new Set([draw.instanceIdentity]),
        draws: [{ drawIndex, draw }],
      });
    }
  }

  if (groups.size > VIEWER_INSTANCE_LOD_GPU_INTEGRATION_LIMITS.maxPrimitiveGroups) {
    return cpuPlan('primitive-group-limit');
  }
  let totalBytes = 0;
  let visibleDrawInstances = 0;
  let indirectCommandsPerFrame = 0;
  let allLevelsTriangleUpperBound = 0;
  const primitivePlans: ViewerInstanceLodGpuPrimitivePlan[] = [];
  for (const [primitiveIdentity, group] of groups) {
    const instanceCount = group.draws.length;
    if (instanceCount > VIEWER_INSTANCE_LOD_GPU_INTEGRATION_LIMITS.maxInstancesPerPrimitive) {
      return cpuPlan('instance-limit');
    }
    const allocatedBytes = primitiveAllocationBytes(instanceCount, group.levels.length);
    if (allocatedBytes > VIEWER_INSTANCE_LOD_GPU_INTEGRATION_LIMITS.maxBytesPerPrimitive) {
      return cpuPlan('buffer-budget');
    }
    totalBytes += allocatedBytes;
    if (!Number.isSafeInteger(totalBytes) || totalBytes > sceneBudget) return cpuPlan('buffer-budget');

    const levels = Object.freeze(group.levels.map((level) => Object.freeze({
      indexCount: level.indexCount,
      triangleCount: level.triangleCount,
      objectSpaceErrorBound: level.objectSpaceErrorBound,
    })))
    const indirectDraws: ViewerInstanceLodGpuIndirectDraw[] = [];
    for (let instanceSlot = 0; instanceSlot < group.draws.length; instanceSlot += 1) {
      const { drawIndex, draw } = group.draws[instanceSlot]!;
      for (let levelIndex = 0; levelIndex < group.levels.length; levelIndex += 1) {
        const level = group.levels[levelIndex]!;
        indirectDraws.push(Object.freeze({
          primitiveIdentity,
          instanceIdentity: draw.instanceIdentity,
          materialBindingIdentity: draw.materialBindingIdentity,
          drawIndex,
          instanceSlot,
          levelIndex,
          indirectByteOffset: (instanceSlot * group.levels.length + levelIndex) *
            VIEWER_INSTANCE_LOD_GPU_INDIRECT_STRIDE_BYTES,
          geometryIdentity: level.geometryIdentity,
          indexCount: level.indexCount,
          triangleCount: level.triangleCount,
        }));
        indirectCommandsPerFrame += 1;
      }
      allLevelsTriangleUpperBound += group.levels.reduce((sum, level) => sum + level.triangleCount, 0);
      if (!Number.isSafeInteger(allLevelsTriangleUpperBound)) return cpuPlan('invalid-draw-mapping');
    }
    visibleDrawInstances += instanceCount;
    primitivePlans.push(Object.freeze({
      primitiveIdentity,
      levels,
      instanceCount,
      allocatedBytes,
      indirectDraws: Object.freeze(indirectDraws),
    }));
  }
  if (visibleDrawInstances === 0) return cpuPlan('invalid-draw-mapping');

  return Object.freeze({
    mode: 'gpu-indirect',
    sceneIdentity: input.sceneIdentity,
    sceneGeneration: input.sceneGeneration,
    primitivePlans: Object.freeze(primitivePlans),
    counters: Object.freeze({
      visibleDrawInstances,
      primitiveGroups: primitivePlans.length,
      indirectCommandsPerFrame,
      allLevelsTriangleUpperBound,
      selectedTriangleCount: null,
      selectedTriangleCountState: 'gpu-readback-pending',
    }),
    pickingGeometry: 'source-bvh',
  });
}
