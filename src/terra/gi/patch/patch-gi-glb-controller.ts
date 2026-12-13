import {
  solveTerraDiffusePatchGiCpu,
  solveTerraDiffusePatchGiCpuSampled,
  validateTerraPointLightRange,
  type TerraDiffusePatch,
  type TerraGiTriangle,
} from './patch-diffuse-gi.ts';
import {
  filterTerraPatchGiSpatialCpu,
  type TerraPatchGiSpatialFilterOptions,
} from './patch-diffuse-gi-spatial-filter.ts';
import {
  interpolateTerraPatchGiSurfaceSamplesCpu,
  type TerraPatchGiInterpolationOptions,
  type TerraPatchGiSurfaceSample,
} from './patch-diffuse-gi-interpolation.ts';
import {
  createTerraPatchGiCpuTemporalAccumulator,
  createTerraPatchGiTemporalSignature,
} from './patch-gi-temporal.ts';
import {
  validateTerraDirectionalPatchLight,
  type TerraDirectionalPatchLight,
} from './patch-directional-light.ts';
import type { TerraDiffusePointLight } from './patch-diffuse-gi.ts';
import { snapshotTerraPatchGiSpotLight, type TerraPatchGiSpotLight } from './patch-gi-punctual-source.ts';
import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';
import {
  applyViewerPatchGiDirectLights,
  VIEWER_PATCH_GI_MAX_DIRECT_LIGHTS,
  type ViewerPatchGiDirectLight,
} from '../../viewer/viewer-patch-gi-scene-adapter.ts';
import {
  TerraPatchGiGlbSceneGeometryCache,
  type TerraPatchGiGlbSceneCacheStats,
} from './patch-gi-glb-scene-cache.ts';

export const TERRA_PATCH_GI_GLB_CONTROLLER_MAX_SURFACE_SAMPLES = 128;

export interface TerraPatchGiGlbControllerOptions {
  readonly historyWeight?: number;
  readonly spatialFilter: TerraPatchGiSpatialFilterOptions;
  readonly surfaceInterpolation: TerraPatchGiInterpolationOptions;
}

export interface TerraPatchGiGlbFrameOptions {
  /** Optional legacy single direct source; mutually exclusive with directLights. */
  readonly directLight?: ViewerPatchGiDirectLight;
  /** Up to VIEWER_PATCH_GI_MAX_DIRECT_LIGHTS sources, summed in linear radiance. */
  readonly directLights?: readonly ViewerPatchGiDirectLight[];
  /** Omit samplesPerReceiver to use the full deterministic CPU source sum. */
  readonly samplesPerReceiver?: number;
  /** Required only for sampled mode. The seed changes sampling, not scene history validity. */
  readonly seed?: number;
}

export interface TerraPatchGiGlbFrameSnapshot {
  readonly frameIndex: number;
  readonly sceneIndex: number | null;
  /** Immutable Float32-normalized source list used for extraction and history. */
  readonly directLights: readonly ViewerPatchGiDirectLight[];
  readonly patches: readonly TerraDiffusePatch[];
  readonly blockerTriangles: readonly TerraGiTriangle[];
  readonly sourcePatchRadiance: Float32Array;
  readonly currentOneBounceRadiance: Float32Array;
  readonly temporalOneBounceRadiance: Float32Array;
  readonly filteredOneBounceRadiance: Float32Array;
  /** Interpolated indirect one-bounce contribution only; exact black when no donors exist. */
  readonly surfaceIndirectRadiance: Float32Array;
  readonly surfaceSampleCount: number;
  readonly patchCount: number;
  readonly blockerCount: number;
  readonly usedTemporalHistory: boolean;
  readonly sampling: 'full' | 'uniform-sampled';
  readonly samplesPerReceiver: number;
  readonly seed: number | null;
  readonly hasOutgoingSource: boolean;
}

export interface TerraPatchGiGlbScenePreparationStats extends TerraPatchGiGlbSceneCacheStats {
  readonly directRadianceEvaluations: number;
  readonly directRadianceCacheHits: number;
}

export interface TerraPatchGiGlbSceneController {
  evaluate(
    selectedScene: StaticSceneGLB,
    surfaceSamples: readonly TerraPatchGiSurfaceSample[],
    frameOptions?: TerraPatchGiGlbFrameOptions,
  ): TerraPatchGiGlbFrameSnapshot;
  invalidate(): void;
  dispose(): void;
  readonly disposed: boolean;
  readonly scenePreparationStats: TerraPatchGiGlbScenePreparationStats;
}

export class TerraPatchGiGlbSceneControllerError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'TerraPatchGiGlbSceneControllerError';
  }
}

function snapshotPointVector(value: unknown, label: string, minimum: number, maximum: number): [number, number, number] {
  if (!Array.isArray(value) || value.length !== 3) {
    throw new TerraPatchGiGlbSceneControllerError(label + ' must be a three-number vector');
  }
  const result: [number, number, number] = [0, 0, 0];
  for (let index = 0; index < 3; index += 1) {
    if (!Object.prototype.hasOwnProperty.call(value, index)) {
      throw new TerraPatchGiGlbSceneControllerError(label + ' must be dense');
    }
    const component: unknown = value[index];
    if (typeof component !== 'number' || !Number.isFinite(component) ||
        component < minimum || component > maximum || !Number.isFinite(Math.fround(component))) {
      throw new TerraPatchGiGlbSceneControllerError(label + ' component is outside the supported finite range');
    }
    result[index] = Math.fround(component);
  }
  return result;
}

/** Copy light controls once, then give the same canonical values to extraction and history. */
function snapshotDirectLight(input: ViewerPatchGiDirectLight | undefined): ViewerPatchGiDirectLight | undefined {
  if (input === undefined) return undefined;
  if (!input || typeof input !== 'object') {
    throw new TerraPatchGiGlbSceneControllerError('directLight must be a point or directional light record');
  }
  if (input.kind === 'point') {
    const source = input.light as TerraDiffusePointLight;
    let range: number | undefined;
    try { range = validateTerraPointLightRange(source?.range); }
    catch (error) { throw new TerraPatchGiGlbSceneControllerError(error instanceof Error ? error.message : String(error)); }
    const position = snapshotPointVector(source?.position, 'point light position', -1e4, 1e4);
    const intensity = snapshotPointVector(source?.intensity, 'point light intensity', 0, 1e4);
    return Object.freeze({
      kind: 'point' as const,
      light: Object.freeze({
        position: Object.freeze(position) as readonly [number, number, number],
        intensity: Object.freeze(intensity) as readonly [number, number, number],
        ...(range === undefined ? {} : { range }),
      }),
    });
  }
  if (input.kind === 'directional') {
    const light = validateTerraDirectionalPatchLight(input.light);
    return Object.freeze({
      kind: 'directional' as const,
      light: Object.freeze({
        directionToLight: Object.freeze([...light.directionToLight]) as readonly [number, number, number],
        irradiance: Object.freeze([...light.irradiance]) as readonly [number, number, number],
      }),
    });
  }
  if (input.kind === 'spot') {
    let light: TerraPatchGiSpotLight;
    try {
      light = snapshotTerraPatchGiSpotLight(input.light);
    } catch (error) {
      throw new TerraPatchGiGlbSceneControllerError(
        error instanceof Error ? error.message : String(error),
        { cause: error },
      );
    }
    return Object.freeze({ kind: 'spot' as const, light });
  }
  throw new TerraPatchGiGlbSceneControllerError('directLight.kind must be point, directional, or spot');
}

function snapshotDirectLights(
  legacy: ViewerPatchGiDirectLight | undefined,
  list: readonly ViewerPatchGiDirectLight[] | undefined,
): readonly ViewerPatchGiDirectLight[] {
  if (legacy !== undefined && list !== undefined) {
    throw new TerraPatchGiGlbSceneControllerError('provide directLight or directLights, not both');
  }
  const input = list === undefined ? (legacy === undefined ? [] : [legacy]) : list;
  if (!Array.isArray(input) || input.length > VIEWER_PATCH_GI_MAX_DIRECT_LIGHTS) {
    throw new TerraPatchGiGlbSceneControllerError('directLights must contain at most ' + VIEWER_PATCH_GI_MAX_DIRECT_LIGHTS + ' sources');
  }
  const result: ViewerPatchGiDirectLight[] = [];
  for (let index = 0; index < input.length; index += 1) {
    if (!Object.prototype.hasOwnProperty.call(input, index)) {
      throw new TerraPatchGiGlbSceneControllerError('directLights must be dense');
    }
    result.push(snapshotDirectLight(input[index])!);
  }
  return Object.freeze(result);
}

function sourceSignature(
  lights: readonly ViewerPatchGiDirectLight[],
  sceneIndex: number | null,
  samplesPerReceiver: number,
): number[] {
  const values: number[] = [sceneIndex ?? -1, samplesPerReceiver, lights.length];
  for (const light of lights) {
    if (light.kind === 'point') values.push(1, ...light.light.position, ...light.light.intensity, light.light.range ?? 0);
    else if (light.kind === 'directional') values.push(2, ...light.light.directionToLight, ...light.light.irradiance);
    else values.push(
      3, ...light.light.position, ...light.light.emissionDirection, ...light.light.color,
      light.light.intensity, light.light.range ?? 0,
      light.light.innerConeAngle, light.light.outerConeAngle,
    );
  }
  return values;
}

/**
 * Standalone, bounded GLB patch GI orchestration. Each evaluate() extracts one
 * selected-scene world-space snapshot and uses those same patch/blocker arrays
 * for solve, signature, temporal blend, spatial filter and surface interpolation.
 * Geometry/light changes invalidate temporal history through an exact Float32
 * signature; changing only the stochastic seed keeps history eligible.
 *
 * The pipeline returns only an indirect one-bounce diffuse contribution. It
 * never adds ambient/IBL fallback. Adapter, solver and filter failures throw and
 * invalidate history. Caps are 128 patches, 256 blocker triangles, 128 surface
 * samples, eight direct point/directional/spot lights, 64 stochastic samples per
 * receiver and 8192 sampled pair evaluations. It retains only bounded temporal
 * radiance/signature arrays; it owns no GPU
 * resources. It does not reconstruct per-fragment material/UV shading.
 */
export function createTerraPatchGiGlbSceneController(
  options: TerraPatchGiGlbControllerOptions,
): TerraPatchGiGlbSceneController {
  if (!options || typeof options !== 'object') {
    throw new TerraPatchGiGlbSceneControllerError('controller options are required');
  }
  const historyWeight = options.historyWeight ?? 0.6;
  const spatialOptions = Object.freeze({ ...options.spatialFilter });
  const interpolationOptions = Object.freeze({ ...options.surfaceInterpolation });
  let history;
  try {
    history = createTerraPatchGiCpuTemporalAccumulator({ historyWeight, maxPatches: 128 });
  } catch (error) {
    throw new TerraPatchGiGlbSceneControllerError(
      error instanceof Error ? error.message : String(error),
      { cause: error },
    );
  }
  let disposed = false;
  let frameIndex = 0;
  let lastGeometryRevision: number | undefined;
  const geometryCache = new TerraPatchGiGlbSceneGeometryCache();
  let cachedRadiance: {
    readonly geometryRevision: number;
    readonly lightSignature: readonly number[];
    readonly prepared: ReturnType<typeof applyViewerPatchGiDirectLights>;
  } | undefined;
  let directRadianceEvaluations = 0;
  let directRadianceCacheHits = 0;

  const assertActive = (): void => {
    if (disposed) throw new TerraPatchGiGlbSceneControllerError('controller is disposed');
  };
  const invalidate = (): void => {
    if (disposed) return;
    history.invalidate();
  };

  return {
    get disposed() { return disposed; },
    get scenePreparationStats() {
      return Object.freeze({
        ...geometryCache.stats,
        directRadianceEvaluations,
        directRadianceCacheHits,
      });
    },
    evaluate(selectedScene, surfaceSamples, frameOptions = {}): TerraPatchGiGlbFrameSnapshot {
      assertActive();
      try {
        if (!Array.isArray(surfaceSamples) ||
            surfaceSamples.length < 1 ||
            surfaceSamples.length > TERRA_PATCH_GI_GLB_CONTROLLER_MAX_SURFACE_SAMPLES) {
          throw new TerraPatchGiGlbSceneControllerError(
            'surfaceSamples must contain 1..' + TERRA_PATCH_GI_GLB_CONTROLLER_MAX_SURFACE_SAMPLES + ' entries',
          );
        }
        const samplesPerReceiver = frameOptions.samplesPerReceiver ?? 0;
        const seed = frameOptions.seed;
        const directLights = snapshotDirectLights(frameOptions.directLight, frameOptions.directLights);
        if (!Number.isSafeInteger(samplesPerReceiver) || samplesPerReceiver < 0 || samplesPerReceiver > 64) {
          throw new TerraPatchGiGlbSceneControllerError('samplesPerReceiver must be 0 (full solve) or in [1, 64]');
        }
        if (samplesPerReceiver > 0 &&
            (!Number.isSafeInteger(seed) || seed! < 0 || seed! > 0xffffffff)) {
          throw new TerraPatchGiGlbSceneControllerError('sampled mode requires an unsigned 32-bit seed');
        }
        const sceneIndex = selectedScene?.scene?.sceneIndex ?? null;
        const cachedGeometry = geometryCache.prepare(selectedScene);
        if (lastGeometryRevision !== undefined && cachedGeometry.revision !== lastGeometryRevision) {
          history.invalidate();
          cachedRadiance = undefined;
        }
        lastGeometryRevision = cachedGeometry.revision;
        const lightSignature = sourceSignature(directLights, sceneIndex, 0);
        const sameLightSnapshot = cachedRadiance !== undefined &&
          cachedRadiance.geometryRevision === cachedGeometry.revision &&
          cachedRadiance.lightSignature.length === lightSignature.length &&
          cachedRadiance.lightSignature.every((value, index) => Object.is(value, lightSignature[index]));
        let prepared: ReturnType<typeof applyViewerPatchGiDirectLights>;
        if (sameLightSnapshot) {
          directRadianceCacheHits += 1;
          prepared = cachedRadiance!.prepared;
        } else {
          prepared = applyViewerPatchGiDirectLights(cachedGeometry.geometry, { directLights });
          directRadianceEvaluations += 1;
          cachedRadiance = {
            geometryRevision: cachedGeometry.revision,
            lightSignature: Object.freeze(lightSignature),
            prepared,
          };
        }
        const patches = prepared.patches;
        const blockers = prepared.blockerTriangles;
        const current = samplesPerReceiver === 0
          ? solveTerraDiffusePatchGiCpu(patches, blockers)
          : solveTerraDiffusePatchGiCpuSampled(
            patches,
            { samplesPerReceiver, seed: seed! },
            blockers,
          ).radiance;
        const signature = createTerraPatchGiTemporalSignature({
          patches,
          blockers,
          sourceValues: sourceSignature(directLights, sceneIndex, samplesPerReceiver),
        });
        const temporal = history.accumulate(current, signature);
        const spatial = filterTerraPatchGiSpatialCpu(
          patches,
          temporal.radiance,
          spatialOptions,
          blockers,
        );
        const surface = interpolateTerraPatchGiSurfaceSamplesCpu(
          surfaceSamples,
          patches,
          spatial,
          interpolationOptions,
          blockers,
        );
        const sourcePatchRadiance = new Float32Array(patches.length * 3);
        let hasOutgoingSource = false;
        for (let patch = 0; patch < patches.length; patch += 1) {
          for (let channel = 0; channel < 3; channel += 1) {
            const value = patches[patch]!.radiance[channel]!;
            sourcePatchRadiance[patch * 3 + channel] = value;
            if (value > 0) hasOutgoingSource = true;
          }
        }
        const result: TerraPatchGiGlbFrameSnapshot = Object.freeze({
          frameIndex,
          sceneIndex,
          directLights,
          patches,
          blockerTriangles: blockers,
          sourcePatchRadiance,
          currentOneBounceRadiance: current,
          temporalOneBounceRadiance: temporal.radiance,
          filteredOneBounceRadiance: spatial,
          surfaceIndirectRadiance: surface,
          surfaceSampleCount: surfaceSamples.length,
          patchCount: patches.length,
          blockerCount: blockers.length,
          usedTemporalHistory: temporal.usedHistory,
          sampling: samplesPerReceiver === 0 ? 'full' : 'uniform-sampled',
          samplesPerReceiver: samplesPerReceiver === 0 ? 0 : samplesPerReceiver,
          seed: samplesPerReceiver === 0 ? null : seed!,
          hasOutgoingSource,
        });
        frameIndex += 1;
        return result;
      } catch (error) {
        invalidate();
        if (error instanceof TerraPatchGiGlbSceneControllerError) throw error;
        throw new TerraPatchGiGlbSceneControllerError(
          error instanceof Error ? error.message : String(error),
          { cause: error },
        );
      }
    },
    invalidate,
    dispose(): void {
      if (disposed) return;
      history.invalidate();
      geometryCache.dispose();
      cachedRadiance = undefined;
      disposed = true;
    },
  };
}
