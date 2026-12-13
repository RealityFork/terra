import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { createViewerPatchGiEmissiveSampleGlb } from './support/terra/viewer/viewer-patch-gi-emissive-sample.ts';
import {
  applyViewerPatchGiDirectLights,
  prepareViewerPatchGiScene,
} from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';
import { TerraPatchGiGlbSceneGeometryCache } from '../src/terra/gi/patch/patch-gi-glb-scene-cache.ts';

type BenchMode = 'steady-light' | 'moving-light';

function lightFor(iteration: number, mode: BenchMode) {
  const x = mode === 'steady-light' ? 0 : (iteration % 4) * 0.3;
  return {
    kind: 'point' as const,
    light: { position: [x, 0.2, 1] as const, intensity: [8, 6, 4] as const },
  };
}

function assertEquivalent(
  a: ReturnType<typeof prepareViewerPatchGiScene>,
  b: ReturnType<typeof applyViewerPatchGiDirectLights>,
): void {
  if (a.patches.length !== b.patches.length ||
      a.blockerTriangles.length !== b.blockerTriangles.length) {
    throw new Error('cached and uncached scene preparation produced different shapes');
  }
  for (let index = 0; index < a.patches.length; index += 1) {
    const left = a.patches[index]!;
    const right = b.patches[index]!;
    for (let channel = 0; channel < 3; channel += 1) {
      if (!Object.is(left.center[channel], right.center[channel]) ||
          !Object.is(left.normal[channel], right.normal[channel]) ||
          !Object.is(left.albedo[channel], right.albedo[channel]) ||
          !Object.is(left.radiance[channel], right.radiance[channel])) {
        throw new Error('cached and uncached patch data differ at patch ' + index);
      }
    }
    if (!Object.is(left.area, right.area)) throw new Error('cached and uncached patch area differs');
  }
  for (let index = 0; index < a.blockerTriangles.length; index += 1) {
    const left = a.blockerTriangles[index]!;
    const right = b.blockerTriangles[index]!;
    for (const corner of ['a', 'b', 'c'] as const) {
      for (let axis = 0; axis < 3; axis += 1) {
        if (!Object.is(left[corner][axis], right[corner][axis])) {
          throw new Error('cached and uncached blocker data differ');
        }
      }
    }
  }
}

function percentile(sorted: readonly number[], p: number): number {
  return sorted[Math.min(sorted.length - 1, Math.ceil(sorted.length * p) - 1)]!;
}

function summarize(samples: readonly number[]) {
  const sorted = [...samples].sort((a, b) => a - b);
  return {
    batchCount: sorted.length,
    batchOperations: BATCH_OPERATIONS,
    p50MsPerOperation: percentile(sorted, 0.5) / BATCH_OPERATIONS,
    p95MsPerOperation: percentile(sorted, 0.95) / BATCH_OPERATIONS,
    rawBatchMs: [...samples],
  };
}

const runtimeEnv = (globalThis as {
  readonly process?: { readonly env?: Readonly<Record<string, string | undefined>> };
}).process?.env;
const ITERATIONS = Number(runtimeEnv?.TERRA_GI_CACHE_BENCH_ITERATIONS ?? 800);
const BATCH_OPERATIONS = 40;
const BATCHES = Math.max(5, Math.floor(ITERATIONS / BATCH_OPERATIONS));
const WARMUP_OPERATIONS = 40;

if (!Number.isSafeInteger(ITERATIONS) || ITERATIONS < BATCH_OPERATIONS * 5 || ITERATIONS > 20_000) {
  throw new Error('TERRA_GI_CACHE_BENCH_ITERATIONS must be an integer in [200, 20000]');
}

const scene = parseStaticSceneGLB(
  createViewerPatchGiEmissiveSampleGlb(),
  undefined,
  { emissiveStrengthHandling: 'external' },
);

function uncached(iteration: number, mode: BenchMode) {
  return prepareViewerPatchGiScene(scene, { directLight: lightFor(iteration, mode) });
}
function cached(cache: TerraPatchGiGlbSceneGeometryCache, iteration: number, mode: BenchMode) {
  const base = cache.prepare(scene);
  return applyViewerPatchGiDirectLights(base.geometry, { directLight: lightFor(iteration, mode) });
}

function run(mode: BenchMode) {
  const cache = new TerraPatchGiGlbSceneGeometryCache();
  try {
    for (let index = 0; index < WARMUP_OPERATIONS; index += 1) {
      assertEquivalent(uncached(index, mode), cached(cache, index, mode));
    }
    const uncachedBatches: number[] = [];
    const cachedBatches: number[] = [];
    let iteration = WARMUP_OPERATIONS;

    for (let batch = 0; batch < BATCHES; batch += 1) {
      const startUncached = performance.now();
      for (let offset = 0; offset < BATCH_OPERATIONS; offset += 1) {
        uncached(iteration + offset, mode);
      }
      uncachedBatches.push(performance.now() - startUncached);

      const startCached = performance.now();
      for (let offset = 0; offset < BATCH_OPERATIONS; offset += 1) {
        cached(cache, iteration + offset, mode);
      }
      cachedBatches.push(performance.now() - startCached);
      iteration += BATCH_OPERATIONS;
    }

    // Verify the final measured path against an independent uncached preparation.
    const finalIteration = iteration + 13;
    assertEquivalent(uncached(finalIteration, mode), cached(cache, finalIteration, mode));
    return {
      mode,
      uncached: summarize(uncachedBatches),
      cached: summarize(cachedBatches),
      cacheStats: cache.stats,
    };
  } finally {
    cache.dispose();
  }
}

const report = {
  scope: 'Node CPU microbenchmark of GLB patch extraction + direct-radiance preparation only',
  claims: 'No GPU, renderer, frame-time, or performance guarantee is measured.',
  fixture: 'generated self-contained emissive GLB, parsed once; same immutable scene inputs in both paths',
  iterationsPerPath: BATCHES * BATCH_OPERATIONS,
  warmupOperationsPerPath: WARMUP_OPERATIONS,
  scene: {
    selectedSceneIndex: scene.scene.sceneIndex,
    selectedMeshInstances: scene.scene.meshInstances.length,
    sourcePrimitives: scene.primitives.length,
    materialCount: scene.materials.length,
  },
  results: [
    run('steady-light'),
    run('moving-light'),
  ],
};
console.log(JSON.stringify(report, null, 2));
