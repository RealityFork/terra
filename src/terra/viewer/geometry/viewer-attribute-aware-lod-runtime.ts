import type { LocalBoundingSphere } from '../../geometry/instance-position-lod.ts';

export const VIEWER_ATTRIBUTE_AWARE_LOD_BUDGETS = Object.freeze({
  perPrimitiveBytes: 16 * 1024 * 1024,
  totalSceneBytes: 64 * 1024 * 1024,
});

/** Prevents per-frame retries after an ineligible scene or a failed setup. */
export class ViewerAttributeAwareLodAttemptState {
  private sceneToken: number | undefined;
  private attempted = false;

  tryBegin(sceneToken: number): boolean {
    if (!Number.isSafeInteger(sceneToken) || sceneToken < 0) return false;
    if (this.sceneToken !== sceneToken) {
      this.sceneToken = sceneToken;
      this.attempted = false;
    }
    if (this.attempted) return false;
    this.attempted = true;
    return true;
  }

  reset(sceneToken?: number): void {
    this.sceneToken = sceneToken;
    this.attempted = false;
  }
}

export interface ViewerAttributeAwareLodDrawSummary {
  readonly drawCount: number;
  readonly reducedDrawCount: number;
  readonly submittedIndexCount: number;
  readonly submittedTriangleCount: number;
  readonly levelDrawCounts: ReadonlyMap<number, number>;
}

export function summarizeViewerAttributeAwareLodDraws(
  draws: readonly { readonly indexCount: number; readonly levelIndex: number }[],
): ViewerAttributeAwareLodDrawSummary {
  if (!Array.isArray(draws)) throw new Error('LOD draw summary input must be an array.');
  const levelDrawCounts = new Map<number, number>();
  let submittedIndexCount = 0;
  let reducedDrawCount = 0;
  for (const draw of draws) {
    if (!draw || !Number.isSafeInteger(draw.indexCount) || draw.indexCount < 3 || draw.indexCount % 3 !== 0 ||
        !Number.isSafeInteger(draw.levelIndex) || draw.levelIndex < 0) {
      throw new Error('LOD draw summary contains invalid submitted index or level counts.');
    }
    submittedIndexCount += draw.indexCount;
    if (!Number.isSafeInteger(submittedIndexCount)) throw new Error('LOD submitted index count exceeds safe integer range.');
    levelDrawCounts.set(draw.levelIndex, (levelDrawCounts.get(draw.levelIndex) ?? 0) + 1);
    if (draw.levelIndex > 0) reducedDrawCount += 1;
  }
  return Object.freeze({
    drawCount: draws.length,
    reducedDrawCount,
    submittedIndexCount,
    submittedTriangleCount: submittedIndexCount / 3,
    levelDrawCounts: new Map([...levelDrawCounts].sort((a, b) => a[0] - b[0])),
  });
}

export interface ViewerAttributeAwareLodRuntimeGate {
  readonly enabled: boolean;
  readonly sceneHasAnimation: boolean;
  readonly sceneHasSkin: boolean;
  readonly sceneHasMorphTargets: boolean;
  readonly ssaoEnabled: boolean;
  readonly shadowsEnabled: boolean;
  readonly clusterEnabled: boolean;
  readonly compactEnabled: boolean;
}

export function viewerAttributeAwareLodBlockReason(
  gate: ViewerAttributeAwareLodRuntimeGate,
): string | undefined {
  if (!gate.enabled) return 'Disabled; source geometry.';
  if (gate.sceneHasAnimation) return 'Unavailable: animated scenes use source geometry.';
  if (gate.sceneHasSkin) return 'Unavailable: skinned scenes use source geometry.';
  if (gate.sceneHasMorphTargets) return 'Unavailable: morph-target scenes use source geometry.';
  if (gate.ssaoEnabled) return 'Unavailable while SSAO is enabled; source geometry is used by every pass.';
  if (gate.shadowsEnabled) return 'Unavailable while directional shadows are enabled; shadow casters use source geometry.';
  if (gate.clusterEnabled) return 'Unavailable in cluster mode; indirect indices use source geometry.';
  if (gate.compactEnabled) return 'Unavailable in compact mode; indirect indices use source geometry.';
  return undefined;
}

export function viewerAttributeAwareLodTargets(
  sourceTriangleCount: number,
  profile: 'viewer' | 'public-coarse' | 'surface-cover' = 'viewer',
): readonly number[] {
  if (!Number.isSafeInteger(sourceTriangleCount) || sourceTriangleCount < 2) return Object.freeze([]);
  const targets = new Set<number>();
  // The four slots span coarser meshes when the worker certifies surface errors.
  const fractions = {
    viewer: [0.95, 0.9, 0.85, 0.8],
    'public-coarse': [0.95, 0.8, 0.5, 0.25],
    'surface-cover': [0.8, 0.45, 0.2, 0.08],
  }[profile];
  for (const fraction of fractions) {
    const target = Math.max(1, Math.floor(sourceTriangleCount * fraction));
    if (target < sourceTriangleCount) targets.add(target);
  }
  return Object.freeze([...targets].sort((a, b) => b - a));
}

export function viewerAttributeAwareLodSphere(positions: Float32Array): LocalBoundingSphere {
  if (!(positions instanceof Float32Array) || positions.length < 9 || positions.length % 3 !== 0) {
    throw new Error('LOD sphere needs at least three complete POSITION vertices.');
  }
  const minimum = [Infinity, Infinity, Infinity];
  const maximum = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < positions.length; i += 3) {
    for (let axis = 0; axis < 3; axis += 1) {
      const value = positions[i + axis]!;
      if (!Number.isFinite(value)) throw new Error('LOD sphere POSITION contains a non-finite component.');
      minimum[axis] = Math.min(minimum[axis]!, value);
      maximum[axis] = Math.max(maximum[axis]!, value);
    }
  }
  const center = minimum.map((value, axis) => value + (maximum[axis]! - value) * 0.5) as [number, number, number];
  let radius = 0;
  for (let i = 0; i < positions.length; i += 3) {
    radius = Math.max(radius, Math.hypot(
      positions[i]! - center[0], positions[i + 1]! - center[1], positions[i + 2]! - center[2],
    ));
  }
  if (!Number.isFinite(radius)) throw new Error('LOD sphere radius is outside the numeric range.');
  return Object.freeze({ center: Object.freeze(center), radius });
}

export function validateViewerAttributeAwareLodBudget(
  perPrimitiveBytes: number,
  totalSceneBytes: number,
  maxBufferSize: number,
): void {
  if (!Number.isSafeInteger(perPrimitiveBytes) || perPrimitiveBytes < 0 ||
      !Number.isSafeInteger(totalSceneBytes) || totalSceneBytes < 0 ||
      !Number.isSafeInteger(maxBufferSize) || maxBufferSize < 1) {
    throw new Error('LOD buffer byte counts and maxBufferSize must be valid nonnegative safe integers.');
  }
  if (perPrimitiveBytes > VIEWER_ATTRIBUTE_AWARE_LOD_BUDGETS.perPrimitiveBytes) {
    throw new Error('LOD reduced buffers exceed the 16 MiB per-primitive budget.');
  }
  if (totalSceneBytes > VIEWER_ATTRIBUTE_AWARE_LOD_BUDGETS.totalSceneBytes) {
    throw new Error('LOD reduced buffers exceed the 64 MiB scene budget.');
  }
  if (perPrimitiveBytes > maxBufferSize) {
    throw new Error('An LOD buffer exceeds device.limits.maxBufferSize.');
  }
}
