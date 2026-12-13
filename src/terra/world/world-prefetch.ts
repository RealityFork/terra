import type { TerraWorldCamera, TerraWorldHierarchy, TerraWorldQuality } from './world-streaming-hierarchy.ts';
import type { TerraWorldResource, TerraWorldResourceDemand } from './world-residency.ts';

export interface TerraWorldCameraForecast {
  readonly camera: TerraWorldCamera;
  readonly secondsUntil: number;
}

export interface TerraWorldPrefetchBudget {
  readonly maxResources: number;
  readonly maxCpuBytes: number;
  readonly maxGpuBytes: number;
}

/** Add future visual dependencies within a separate speculative residency budget. */
export function planTerraWorldPrefetch(
  hierarchy: TerraWorldHierarchy, quality: TerraWorldQuality,
  current: readonly TerraWorldResourceDemand[], forecasts: readonly TerraWorldCameraForecast[],
  resources: ReadonlyMap<string, TerraWorldResource>, budget: TerraWorldPrefetchBudget,
): readonly TerraWorldResourceDemand[] {
  const { maxResources, maxCpuBytes, maxGpuBytes } = budget;
  if (![maxResources, maxCpuBytes, maxGpuBytes].every(n => Number.isSafeInteger(n) && n >= 0) ||
      forecasts.length > 8 || forecasts.some(sample => !Number.isFinite(sample.secondsUntil) || sample.secondsUntil <= 0)) {
    throw new RangeError('Invalid world prefetch budget or camera forecast');
  }
  if (!maxResources || !forecasts.length) return [];
  function dependencyClosure(ids: string[], excluded: ReadonlySet<string>) {
    const visited = new Set<string>();
    while (ids.length) {
      const id = ids.pop()!;
      if (excluded.has(id) || visited.has(id)) continue;
      const resource = resources.get(id);
      if (!resource) throw new RangeError('Unknown world prefetch resource ' + id);
      visited.add(id);
      for (const dependency of resource.dependencies ?? []) ids.push(dependency);
    }
    return visited;
  }
  const covered = dependencyClosure(current.map(({ id }) => id), new Set());
  const considered = new Set<string>();
  const result: TerraWorldResourceDemand[] = [];
  let cpuLeft = maxCpuBytes, gpuLeft = maxGpuBytes, countLeft = maxResources;
  for (const { camera } of [...forecasts].sort((a, b) => a.secondsUntil - b.secondsUntil)) {
    const preview = hierarchy.preview(camera, quality);
    // Higher levels provide fallback coverage while their detail is still loading.
    const candidates = [...preview.demands].sort((a, b) => b.priority - a.priority);
    for (const { id } of candidates) {
      if (covered.has(id) || considered.has(id)) continue;
      considered.add(id);
      const dependencies = dependencyClosure([id], covered);
      let cpu = 0, gpu = 0;
      for (const required of dependencies) {
        const resource = resources.get(required)!;
        cpu += resource.cpuBytes;
        gpu += resource.gpuBytes;
      }
      if (dependencies.size > countLeft || cpu > cpuLeft || gpu > gpuLeft) continue;
      for (const required of dependencies) covered.add(required);
      cpuLeft -= cpu;
      gpuLeft -= gpu;
      countLeft -= dependencies.size;
      result.push({ id, priority: -result.length });
      if (!countLeft) return result;
    }
  }
  return result;
}
