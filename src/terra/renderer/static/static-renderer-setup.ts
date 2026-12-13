import type { StaticRendererConfig } from './static-renderer-options.ts';
import type { StaticRendererGpuLifetime } from './static-renderer-gpu-lifetime.ts';
import type { RendererLayouts } from './static-renderer-state.ts';
import type { RendererPatchGiLayouts } from './static-renderer-color-frame.ts';
import type { MixedSceneBatchPipelines } from './static-renderer-mixed-batches.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
import { measureStaticRendererSetup } from './static-renderer-cpu-timing.ts';
import { createTerraDirectGpuTimingProfiler, type TerraDirectGpuTimingProfiler } from './static-renderer-gpu-timing.ts';
import { createTerraStaticHdrTargetOwner, type TerraStaticHdrTargetOwner } from './static-renderer-hdr-target.ts';
import { createStaticRendererHdrToneMap } from './static-renderer-hdr-tonemap.ts';
import { createTerraStaticHdrBloomOwner } from './static-renderer-hdr-bloom.ts';
import { INSTANCE_MATERIAL_BYTES } from './static-renderer-draw-model.ts';
import { mixedSceneModelStride } from './static-renderer-mixed-scene.ts';
import {
  createDirectLightingPipeline, createLayouts, createPatchGiLayouts, createUv0LodPipelines, destroyLayouts,
} from './static-renderer-layouts.ts';
import {
  createBoundedExtensionPipeline, createIorClearcoatPipeline, createTexturedIorClearcoatPipeline,
  createIorSpecularPipeline, createTexturedIorSpecularPipeline, createIorSpecularClearcoatPipeline,
} from './static-renderer-extension-pipelines.ts';
import { createStaticRendererSheenPipelines } from './static-renderer-sheen-pipeline.ts';
import { createStaticRendererLayeredPipelines } from './static-renderer-layered-pipeline.ts';
import { createStaticRendererAnisotropyPipelines } from './static-renderer-anisotropy-pipeline.ts';
import { createStaticRendererIridescencePipelines } from './static-renderer-iridescence-pipeline.ts';
import {
  createStaticRendererInstancedLodPipelines, type InstancedLodPipelineOptions,
  type StaticRendererInstancedLodPipelines as CompactPipelines,
} from './static-renderer-instanced-lod-pipeline.ts';
import { createTerraCompactLodGiPipelines, type TerraCompactLodGiPipelines } from './static-renderer-compact-lod-gi-pipeline.ts';
import {
  createTerraPatchGiGlbGpuFrameCoordinator,
  type TerraPatchGiGlbGpuFrameCoordinator,
} from '../../gi/patch/patch-gi-glb-gpu-frame-coordinator.ts';

interface StaticRendererSetup {
  readonly device: GPUDevice;
  readonly format: GPUTextureFormat;
  readonly config: StaticRendererConfig;
  readonly gpuLifetime: StaticRendererGpuLifetime;
  readonly viewportSize: () => { width: number; height: number };
  readonly configureCanvas: (configuration: GPUCanvasConfiguration) => void;
}

async function createLodVariants(
  { device, format, config }: StaticRendererSetup, layouts: RendererLayouts,
  base: InstancedLodPipelineOptions, compactLodPipelines: CompactPipelines | undefined,
) {
  const { normalOcclusionUv1 } = config.materials;
  const { hdrEnabled, hdrFog, hdrBloomOptions, hdrEdgeAa } = config.output;
  const lightLayout = layouts.directLighting?.lightLayout;
  let mixedBatchPipelines: MixedSceneBatchPipelines | undefined;
  if (config.mixed.mixedInstancing) {
    const stride = mixedSceneModelStride(device);
    const limits = device.limits as GPUSupportedLimits & { maxStorageBuffersInFragmentStage?: number };
    const fragmentStorage = limits.maxStorageBuffersInFragmentStage ?? limits.maxStorageBuffersPerShaderStage;
    const instanceMaterials = stride >= INSTANCE_MATERIAL_BYTES && config.shadows.directionalShadowOptions === undefined &&
      fragmentStorage >= (layouts.directLighting ? 2 : 1);
    // Fused display output is only valid when no remaining postprocess needs the linear color.
    const displayFormat = instanceMaterials && hdrEnabled && !hdrFog && !hdrBloomOptions && !hdrEdgeAa ? format : undefined;
    const mixed = {
      ...base, uv1: normalOcclusionUv1, modelStrideBytes: stride, displayFormat,
      untexturedOpaque: instanceMaterials ? 'instance-material' : true,
    } as const;
    const standard = await createStaticRendererInstancedLodPipelines(device, mixed);
    const bounded = lightLayout ? await createStaticRendererInstancedLodPipelines(device, {
      ...mixed, lightLayout, sharedModelLayout: standard.modelLayout,
    }) : undefined;
    mixedBatchPipelines = { standard, bounded, instanceMaterials };
  }

  let boundedCompactLodPipelines: CompactPipelines | undefined;
  let uv1CompactLodPipelines: CompactPipelines | undefined;
  let uv1BoundedCompactLodPipelines: CompactPipelines | undefined;
  if (compactLodPipelines) {
    // All compact variants consume the same model bind group, even when UV streams differ.
    const compact = { ...base, sharedModelLayout: compactLodPipelines.modelLayout };
    if (lightLayout) {
      boundedCompactLodPipelines = await createStaticRendererInstancedLodPipelines(device, { ...compact, lightLayout });
    }
    if (normalOcclusionUv1) {
      uv1CompactLodPipelines = await createStaticRendererInstancedLodPipelines(device, { ...compact, uv1: true });
      if (lightLayout) {
        uv1BoundedCompactLodPipelines = await createStaticRendererInstancedLodPipelines(device, {
          ...compact, uv1: true, lightLayout,
        });
      }
    }
  }
  let uv0LodPipelines: Awaited<ReturnType<typeof createUv0LodPipelines>> | undefined;
  let uv0BoundedLodPipelines: typeof uv0LodPipelines;
  if (config.lod.gpuLodEnabled && normalOcclusionUv1) {
    uv0LodPipelines = await createUv0LodPipelines(device, layouts, base.format, hdrEnabled, false);
    if (lightLayout) uv0BoundedLodPipelines = await createUv0LodPipelines(device, layouts, base.format, hdrEnabled, true);
  }
  return {
    mixedBatchPipelines,
    lodPipelines: {
      compactLodPipelines, boundedCompactLodPipelines, uv1CompactLodPipelines, uv1BoundedCompactLodPipelines,
      uv0LodPipelines, uv0BoundedLodPipelines,
    },
  };
}

/**
 * Own the initial layouts, Patch GI, HDR and timing resources. A failed stage
 * retires the same owners as disposal. The caller retains the canvas lease and device.
 */
export async function createStaticRendererSetup(input: StaticRendererSetup) {
  const { config, device, format, gpuLifetime, viewportSize, configureCanvas } = input;
  const { cpuProfiler, gpuTimingOptions, patchGiOptions } = config;
  const { hdrEnabled, hdrFog, hdrBloomOptions, hdrEdgeAa, transmissionCapability } = config.output;
  const { normalOcclusionUv, normalOcclusionUv1, directLightingCapability } = config.materials;
  const sceneFormat: GPUTextureFormat = hdrEnabled ? 'rgba16float' : format;
  let layouts = await measureStaticRendererSetup(cpuProfiler, 'base-pipelines', () => createLayouts(
    device, sceneFormat, normalOcclusionUv, normalOcclusionUv1, hdrEnabled, !!transmissionCapability, !!directLightingCapability,
  ));
  let patchGiLayouts: RendererPatchGiLayouts | undefined;
  let patchGiCoordinator: TerraPatchGiGlbGpuFrameCoordinator | undefined;
  let patchGiUnavailableReason: string | null = patchGiOptions ? null : 'Patch GI is opt-in; set options.patchGi to enable it';
  let compactGiPipelines: TerraCompactLodGiPipelines | undefined;
  let compactGiUnavailableReason: string | undefined;
  let hdrOwner: TerraStaticHdrTargetOwner | undefined;
  let hdrToneMap: Awaited<ReturnType<typeof createStaticRendererHdrToneMap>> | undefined;
  let hdrBloomOwner: ReturnType<typeof createTerraStaticHdrBloomOwner> | undefined;
  let timingProfiler: TerraDirectGpuTimingProfiler | undefined;

  function assertDeviceReady(): void {
    if (gpuLifetime.deviceLost) throw new TerraStaticGlbRendererError('WebGPU device was lost during renderer initialization');
  }

  async function dispose(): Promise<void> {
    try {
      await timingProfiler?.dispose();
      await Promise.all([hdrBloomOwner?.dispose(), hdrToneMap?.dispose(), hdrOwner?.dispose()]);
    } finally {
      await patchGiCoordinator?.dispose().catch(() => undefined);
      patchGiCoordinator = undefined;
      destroyLayouts(layouts);
    }
  }

  async function prepareMaterials() {
    const {
      iorClearcoatCapability, iorSpecularCapability, iorSpecularClearcoatCapability,
      sheenCapability, layeredCapability, anisotropyCapability, iridescenceCapability,
      texturedIorClearcoat, texturedIorSpecular,
    } = config.materials;
    if (iorClearcoatCapability && !layeredCapability) {
      const createClearcoat = texturedIorClearcoat ? createTexturedIorClearcoatPipeline : createIorClearcoatPipeline;
      layouts = { ...layouts, iorClearcoat: await createClearcoat(device, layouts, sceneFormat, hdrEnabled) };
    }
    if (iorSpecularCapability && !layeredCapability) {
      const createSpecular = texturedIorSpecular ? createTexturedIorSpecularPipeline : createIorSpecularPipeline;
      layouts = { ...layouts, iorSpecular: await createSpecular(device, layouts, sceneFormat, hdrEnabled) };
    }
    if (iorSpecularClearcoatCapability && !layeredCapability) {
      const iorSpecularClearcoat = await createIorSpecularClearcoatPipeline(device, layouts, sceneFormat, hdrEnabled);
      layouts = { ...layouts, iorSpecularClearcoat };
    }
    if (directLightingCapability) {
      const boundedExtensions: NonNullable<RendererLayouts['boundedExtensions']> = {};
      if (layouts.iorClearcoat) {
        boundedExtensions['ior-clearcoat'] = await createBoundedExtensionPipeline(
          device, layouts, sceneFormat, 'ior-clearcoat', hdrEnabled, texturedIorClearcoat,
        );
      }
      if (layouts.iorSpecular) {
        boundedExtensions['ior-specular'] = await createBoundedExtensionPipeline(
          device, layouts, sceneFormat, 'ior-specular', hdrEnabled, false, texturedIorSpecular,
        );
      }
      if (layouts.iorSpecularClearcoat) {
        boundedExtensions['ior-specular-clearcoat'] = await createBoundedExtensionPipeline(
          device, layouts, sceneFormat, 'ior-specular-clearcoat', hdrEnabled,
        );
      }
      layouts = { ...layouts, boundedExtensions };
    }
    const direct = { scene: layouts.scene, model: layouts.model, lightLayout: layouts.directLighting?.lightLayout };
    if (layeredCapability) {
      layouts = { ...layouts, layered: await createStaticRendererLayeredPipelines(device, direct, sceneFormat, hdrEnabled) };
    } else if (sheenCapability) {
      layouts = { ...layouts, sheen: await createStaticRendererSheenPipelines(device, direct, sceneFormat, hdrEnabled) };
    }
    if (anisotropyCapability) {
      layouts = { ...layouts, anisotropy: await createStaticRendererAnisotropyPipelines(device, direct, sceneFormat, hdrEnabled) };
    }
    if (iridescenceCapability) {
      layouts = { ...layouts, iridescence: await createStaticRendererIridescencePipelines(device, direct, sceneFormat, hdrEnabled) };
    }
  }

  // Failures here leave direct rendering available and carry a reason to the caller.
  async function preparePatchGi() {
    if (!patchGiOptions) return;
    try {
      patchGiLayouts = await createPatchGiLayouts(device, layouts, sceneFormat, hdrEnabled);
      const filter = { radius: patchGiOptions.radius, minNormalDot: patchGiOptions.minNormalDot ?? 0.5 };
      patchGiCoordinator = await createTerraPatchGiGlbGpuFrameCoordinator(device, {
        patchCapacity: 128, blockerCapacity: 256, surfaceSampleCapacity: 128,
        historyWeight: patchGiOptions.historyWeight ?? 0,
        spatialFilter: filter, surfaceInterpolation: filter,
      });
    } catch (error) {
      patchGiUnavailableReason = error instanceof Error ? error.message : String(error);
      patchGiLayouts = undefined;
      return;
    }
    if (config.lod.gpuLodPatchGiEnabled && config.lod.gpuLodCompaction) {
      try {
        compactGiPipelines = await createTerraCompactLodGiPipelines(
          device, sceneFormat, layouts.scene, layouts.material, patchGiLayouts.bindGroupLayout, hdrEnabled,
        );
      } catch (error) {
        compactGiUnavailableReason = error instanceof Error ? error.message : String(error);
      }
    }
  }

  async function prepareHdr() {
    hdrOwner = createTerraStaticHdrTargetOwner(device, config.output.maxHdrTargetBytes, !!transmissionCapability, gpuLifetime);
    try {
      hdrToneMap = await measureStaticRendererSetup(cpuProfiler, 'hdr-tonemap', () =>
        createStaticRendererHdrToneMap(device, format, hdrEdgeAa === true, gpuLifetime, hdrFog));
      const size = viewportSize();
      const isCurrent = () => {
        const now = viewportSize();
        return !gpuLifetime.deviceLost && now.width === size.width && now.height === size.height;
      };
      const target = await hdrOwner.prepare(size.width, size.height, isCurrent);
      if (hdrBloomOptions) {
        hdrBloomOwner = createTerraStaticHdrBloomOwner(device, {
          maxBytes: config.output.maxHdrBloomBytes, options: hdrBloomOptions, lifetime: gpuLifetime,
        });
        await hdrBloomOwner.prepare(target, () => isCurrent() && hdrOwner?.current === target);
      }
    } catch (error) {
      throw new TerraStaticGlbRendererError('HDR output initialization failed', { cause: error });
    }
  }

  try {
    const base = {
      format: sceneFormat, sceneLayout: layouts.scene, materialLayout: layouts.material, normalOcclusionUv, hdrLinear: hdrEnabled,
    };
    const compact = config.lod.gpuLodCompaction ? await createStaticRendererInstancedLodPipelines(device, base) : undefined;
    if (directLightingCapability) {
      const directLighting = await measureStaticRendererSetup(cpuProfiler, 'direct-light-pipelines', () =>
        createDirectLightingPipeline(device, layouts, sceneFormat, normalOcclusionUv, normalOcclusionUv1, hdrEnabled));
      layouts = { ...layouts, directLighting };
    }
    const variants = await createLodVariants(input, layouts, base, compact);
    await prepareMaterials();
    if (patchGiOptions) await preparePatchGi();
    assertDeviceReady();
    try {
      configureCanvas({ device, format, colorSpace: 'srgb', alphaMode: 'opaque' });
    } catch (error) {
      throw new TerraStaticGlbRendererError('Failed to configure WebGPU canvas context', { cause: error });
    }
    if (hdrEnabled) await prepareHdr();
    if (gpuTimingOptions) {
      timingProfiler = await createTerraDirectGpuTimingProfiler(
        device, config.lod.gpuLodEnabled ? 256 : 0, !!gpuTimingOptions.coverage,
        gpuTimingOptions.coverage === 'lod-passes-and-shadow', gpuLifetime,
      );
    }
    assertDeviceReady();
    return {
      layouts, sceneFormat, ...variants,
      patchGiLayouts, patchGiCoordinator, patchGiUnavailableReason, compactGiPipelines, compactGiUnavailableReason,
      hdrOwner, hdrToneMap, hdrBloomOwner, timingProfiler, dispose,
    };
  } catch (error) {
    await dispose();
    throw error;
  }
}
