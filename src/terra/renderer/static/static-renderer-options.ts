import type { TerraStaticGlbRendererOptions } from './static-glb-renderer.ts';
import { createStaticRendererCpuProfiler, type StaticRendererCpuProfiler } from './static-renderer-cpu-timing.ts';
import { snapshotHdrDistanceFog } from './static-renderer-hdr-tonemap.ts';
import { failStaticRenderer } from './static-renderer-error.ts';
import type { TerraTextureBloomOptions } from '../../postprocess/bloom-texture.ts';

export const TERRA_STATIC_GLB_RENDERER_MAX_INPUT_BYTES = 64 * 1024 * 1024;
export const TERRA_STATIC_GLB_RENDERER_MAX_SCENE_CPU_BYTES = 256 * 1024 * 1024;
export const TERRA_STATIC_GLB_RENDERER_MAX_SCENE_GPU_BYTES = 256 * 1024 * 1024;
export const TERRA_STATIC_GLB_RENDERER_MAX_SCENE_TEXTURE_BYTES = 128 * 1024 * 1024;
export const TERRA_STATIC_GLB_RENDERER_MAX_SCENE_IMAGE_BYTES = 32 * 1024 * 1024;
export const TERRA_STATIC_GLB_RENDERER_MAX_PENDING_INPUT_BYTES = 64 * 1024 * 1024;
export const TERRA_STATIC_GLB_RENDERER_MAX_DRAW_COUNT = 100_000;

function integerInRange(value: number, min: number, max = Number.MAX_SAFE_INTEGER): boolean {
  return Number.isSafeInteger(value) && value >= min && value <= max;
}

function snapshotWorldGi(options: TerraStaticGlbRendererOptions): TerraStaticGlbRendererOptions['worldGiBvh'] {
  const gi = options.worldGiBvh;
  if (gi === undefined) return undefined;
  if (!gi || !integerInRange(gi.maxBytes, 1) || !integerInRange(gi.maxPackedBytes, 1, 128 * 1024 * 1024)) {
    failStaticRenderer('Invalid worldGiBvh logical budget');
  }
  const { temporal, multiRange, alphaAwareMask, screenFirst, sparseReceivers, sceneAccounting } = gi;
  if (temporal !== undefined && (!temporal || !integerInRange(temporal.maxFrames, 1, 64))) {
    failStaticRenderer('worldGiBvh.temporal.maxFrames must be in [1, 64]');
  }
  if (multiRange !== undefined) {
    const rangeLimit = sparseReceivers || alphaAwareMask ? 1024 : 16;
    const byteLimit = (sceneAccounting?.allowLargeAggregate === true ? 10 : 8) * 1024 ** 3;
    if (!multiRange || !integerInRange(multiRange.maxTrianglesPerRange, 1, 21_845) ||
        !integerInRange(multiRange.maxRanges, 1, rangeLimit) ||
        !integerInRange(multiRange.maxGpuBuffers, 7, 32_768) || gi.maxBytes > byteLimit) {
      failStaticRenderer('Invalid worldGiBvh multiRange limits');
    }
  }
  if (alphaAwareMask !== undefined && (!alphaAwareMask || !multiRange || temporal || screenFirst ||
      !Number.isFinite(alphaAwareMask.uncertaintyBand) || !(Math.fround(alphaAwareMask.uncertaintyBand) > 0) ||
      alphaAwareMask.uncertaintyBand > 0.5)) {
    failStaticRenderer('Invalid approximate alpha-aware MASK option');
  }
  if (screenFirst !== undefined && (!screenFirst || !integerInRange(screenFirst.maxBytes, 616, gi.maxBytes) ||
      multiRange || temporal)) {
    failStaticRenderer('Invalid screen-first budget or incompatible world GI option');
  }
  if (sparseReceivers !== undefined && (!sparseReceivers || !integerInRange(sparseReceivers.maxSamples, 1, 128) ||
      !integerInRange(sparseReceivers.maxBytes, 1, Math.min(gi.maxBytes, 0x7fffffff)) || screenFirst || temporal)) {
    failStaticRenderer('Invalid sparse receiver budget or incompatible world GI option');
  }
  if (sceneAccounting?.allowLargeAggregate !== undefined && sceneAccounting.allowLargeAggregate !== true) {
    failStaticRenderer('Invalid large aggregate opt-in');
  }
  if (sceneAccounting) {
    const allowances = [
      sceneAccounting.documentAllowanceBytes, sceneAccounting.decodeWorkspaceBytes,
      sceneAccounting.rendererAllowanceBytes, sceneAccounting.transientAllowanceBytes,
    ];
    if (!multiRange || !sparseReceivers || options.alphaPicking || options.animation || options.morphSkinPnt ||
        options.gpuLod || options.gpuLodPatchGi || options.directionalShadow || options.hdrBloom ||
        allowances.some(value => !integerInRange(value, 1))) {
      failStaticRenderer('Invalid experimental scene accounting allowances');
    }
  }
  if (sparseReceivers?.reasonDiagnostics !== undefined && (sparseReceivers.reasonDiagnostics !== true || !multiRange)) {
    failStaticRenderer('Reason diagnostics require sparse multi-range');
  }
  if (sparseReceivers?.largeWork !== undefined && sparseReceivers.largeWork !== true) {
    failStaticRenderer('Invalid sparse large-work option');
  }
  if (sparseReceivers?.diagnosticMetallic !== undefined && (sparseReceivers.diagnosticMetallic !== true || !multiRange)) {
    failStaticRenderer('Diagnostic metallic world GI requires sparse multi-range');
  }
  return {
    maxBytes: gi.maxBytes,
    maxPackedBytes: gi.maxPackedBytes,
    ...(sceneAccounting && { sceneAccounting: { ...sceneAccounting } }),
    ...(alphaAwareMask && { alphaAwareMask: { ...alphaAwareMask } }),
    ...(sparseReceivers && { sparseReceivers: { ...sparseReceivers } }),
    ...(screenFirst && { screenFirst: { ...screenFirst } }),
    ...(multiRange && { multiRange: { ...multiRange } }),
    ...(temporal && { temporal: { ...temporal } }),
  };
}

function prepareTiming(options: TerraStaticGlbRendererOptions): StaticRendererCpuProfiler | undefined {
  const { gpuTiming, cpuTiming } = options;
  if (gpuTiming !== undefined && (!gpuTiming || typeof gpuTiming !== 'object' ||
      (gpuTiming.sampleEvery !== undefined && !integerInRange(gpuTiming.sampleEvery, 1, 10_000)))) {
    failStaticRenderer('gpuTiming.sampleEvery must be an integer in [1, 10000]');
  }
  if (cpuTiming !== undefined && (!cpuTiming || typeof cpuTiming !== 'object' || Array.isArray(cpuTiming) ||
      (cpuTiming.sampleEvery !== undefined && !integerInRange(cpuTiming.sampleEvery, 1, 10_000)))) {
    failStaticRenderer('cpuTiming.sampleEvery must be an integer in [1, 10000]');
  }
  if (gpuTiming?.coverage !== undefined && gpuTiming.coverage !== 'lod-passes' && gpuTiming.coverage !== 'lod-passes-and-shadow') {
    failStaticRenderer('gpuTiming.coverage must be lod-passes or lod-passes-and-shadow when provided');
  }
  if (gpuTiming?.coverage && !options.gpuLod) failStaticRenderer('gpuTiming LOD coverage requires gpuLod: true');
  if (gpuTiming?.coverage === 'lod-passes-and-shadow' && !options.directionalShadow) {
    failStaticRenderer('gpuTiming shadow coverage requires directionalShadow');
  }
  return cpuTiming ? createStaticRendererCpuProfiler(cpuTiming) : undefined;
}

function prepareOutput(options: TerraStaticGlbRendererOptions) {
  if (options.canvasSizing !== undefined && options.canvasSizing !== 'backing-store' && options.canvasSizing !== 'css-pixels') {
    failStaticRenderer('canvasSizing must be backing-store or css-pixels');
  }
  if (options.outputColor !== undefined && options.outputColor !== 'hdr-reinhard') {
    failStaticRenderer('unsupported outputColor');
  }
  if (options.transmission !== undefined && options.transmission !== 'screen-space') {
    failStaticRenderer('unsupported transmission mode');
  }
  if (options.transmission && (options.outputColor !== 'hdr-reinhard' || options.gpuLod || options.patchGi ||
      options.worldGiBvh || options.gpuTiming || options.textureTransform === 'pbr-uv0' || options.textureTransform === 'pbr-uv1')) {
    failStaticRenderer('Screen-space transmission requires static HDR rendering and UV0 materials');
  }
  if (options.hdrEdgeAa !== undefined && options.hdrEdgeAa !== true) {
    failStaticRenderer('hdrEdgeAa must be true when provided');
  }
  if (options.hdrEdgeAa && options.outputColor !== 'hdr-reinhard') failStaticRenderer('hdrEdgeAa requires HDR output');
  const hdrFog = options.hdrDistanceFog === undefined ? undefined : snapshotHdrDistanceFog(options.hdrDistanceFog);
  if (hdrFog && options.outputColor !== 'hdr-reinhard') failStaticRenderer('Distance fog requires HDR output');
  let hdrBloomOptions: TerraTextureBloomOptions | undefined;
  if (options.hdrBloom !== undefined) {
    const bloom = options.hdrBloom;
    if (!bloom || typeof bloom !== 'object') failStaticRenderer('hdrBloom must be an options object');
    const { threshold, knee, radius, intensity } = bloom;
    const finite = [threshold, knee, intensity].every(value =>
      typeof value === 'number' && Number.isFinite(value) && Number.isFinite(Math.fround(value)));
    if (!finite || threshold < 0 || knee < 0 || knee > 65504 || intensity < 0 || !integerInRange(radius, 0, 8)) {
      failStaticRenderer('Invalid HDR bloom options');
    }
    if (options.outputColor !== 'hdr-reinhard') failStaticRenderer('hdrBloom requires HDR output');
    hdrBloomOptions = Object.freeze({ threshold, knee, radius, intensity });
  }
  if (options.maxHdrBloomBytes !== undefined && !integerInRange(options.maxHdrBloomBytes, 1)) {
    failStaticRenderer('maxHdrBloomBytes must be a positive safe integer');
  }
  if (options.maxHdrBloomBytes !== undefined && !hdrBloomOptions) failStaticRenderer('maxHdrBloomBytes requires hdrBloom');
  if (options.maxHdrTargetBytes !== undefined && !integerInRange(options.maxHdrTargetBytes, 8)) {
    failStaticRenderer('maxHdrTargetBytes must be a safe integer of at least 8');
  }
  if (options.maxHdrTargetBytes !== undefined && options.outputColor !== 'hdr-reinhard') {
    failStaticRenderer('maxHdrTargetBytes requires HDR output');
  }
  return {
    hdrEnabled: options.outputColor === 'hdr-reinhard',
    hdrEdgeAa: options.hdrEdgeAa,
    hdrFog,
    hdrBloomOptions,
    maxHdrTargetBytes: options.maxHdrTargetBytes ?? 128 * 1024 * 1024,
    maxHdrBloomBytes: options.maxHdrBloomBytes ?? 128 * 1024 * 1024,
    transmissionCapability: options.transmission,
  };
}

function prepareShadows(options: TerraStaticGlbRendererOptions) {
  if (options.directionalShadowFilter !== undefined && options.directionalShadowFilter !== 'receiver-plane-pcf') {
    failStaticRenderer('unsupported directionalShadowFilter');
  }
  if (options.directionalShadowFilter && !options.directionalShadow) {
    failStaticRenderer('directionalShadowFilter requires directionalShadow');
  }
  if (options.directionalShadow !== undefined) {
    const shadow = options.directionalShadow;
    if (!shadow || typeof shadow !== 'object') failStaticRenderer('directionalShadow must be an options object');
    const size = shadow.mapSize ?? 1024;
    const budget = shadow.maxCasterBytes ?? 16 * 1024 * 1024;
    if (shadow.comparisonFilter !== undefined && shadow.comparisonFilter !== 'nearest' && shadow.comparisonFilter !== 'linear') {
      failStaticRenderer('directionalShadow.comparisonFilter must be nearest or linear');
    }
    if (!integerInRange(size, 16, 2048)) {
      failStaticRenderer('directionalShadow.mapSize must be an integer in [16, 2048]');
    }
    if (!integerInRange(budget, 36, 256 * 1024 * 1024)) {
      failStaticRenderer('directionalShadow.maxCasterBytes must be an integer in [36, 268435456]');
    }
  }
  if (options.worldStreaming !== undefined && options.worldStreaming !== true) {
    failStaticRenderer('worldStreaming must be true when enabled');
  }
  if (options.worldStreaming && (options.patchGi || options.worldGiBvh || options.gpuLodSelectedDepth || options.gpuLodCompaction ||
      ((options.gpuLod || options.directionalShadow) && options.textureTransform === 'pbr-uv1') ||
      options.spotShadow || options.animation || options.morphSkinPnt ||
      options.transmission || options.alphaPicking || options.gltfPunctualLights)) {
    failStaticRenderer('World streaming uses the static direct pass and frame-level lights');
  }
  let spotShadowMapSize: number | undefined;
  if (options.spotShadow !== undefined) {
    if (!options.spotShadow || typeof options.spotShadow !== 'object' || Array.isArray(options.spotShadow)) {
      failStaticRenderer('spotShadow must be an options object');
    }
    if (!options.directionalShadow || options.gltfPunctualLights !== true || options.directLighting !== 'bounded') {
      failStaticRenderer('spotShadow requires directionalShadow, gltfPunctualLights, and bounded directLighting');
    }
    spotShadowMapSize = options.spotShadow.mapSize ?? 256;
    if (!integerInRange(spotShadowMapSize, 16, 2048)) {
      failStaticRenderer('spotShadow.mapSize must be an integer in [16, 2048]');
    }
  }
  return {
    directionalShadowOptions: options.directionalShadow,
    directionalShadowFilter: options.directionalShadowFilter,
    spotShadowMapSize,
  };
}

function validateGeometry(options: TerraStaticGlbRendererOptions): void {
  if (options.morphSkinPnt !== undefined && options.morphSkinPnt !== 'single-draw' && options.morphSkinPnt !== 'bounded-draws') {
    failStaticRenderer('morphSkinPnt must be single-draw or bounded-draws when enabled');
  }
  if (options.textureTransform !== undefined && options.textureTransform !== 'base-mr-uv0' &&
      options.textureTransform !== 'pbr-uv0' && options.textureTransform !== 'pbr-uv1') {
    failStaticRenderer('textureTransform must be base-mr-uv0, pbr-uv0 or pbr-uv1 when enabled');
  }
  const usesPbrUv = options.textureTransform === 'pbr-uv0' || options.textureTransform === 'pbr-uv1';
  if (usesPbrUv && (options.patchGi || options.morphSkinPnt || options.iorClearcoat || options.iorSpecular ||
      options.iorSpecularClearcoat || options.sheen || options.layeredMaterials || options.anisotropy || options.iridescence)) {
    failStaticRenderer('normal/occlusion texture transforms cannot be combined with GI, morph+skin, or extension material capabilities');
  }
}

function prepareLod(options: TerraStaticGlbRendererOptions) {
  if (options.gpuLod !== undefined && options.gpuLod !== true) {
    failStaticRenderer('gpuLod must be true when enabled');
  }
  if (options.gpuLodCompaction !== undefined && options.gpuLodCompaction !== true) {
    failStaticRenderer('gpuLodCompaction must be true when enabled');
  }
  if (options.gpuLodCompaction && !options.gpuLod) failStaticRenderer('gpuLodCompaction requires gpuLod: true');
  if (options.maxGpuLodCpuSnapshotBytes !== undefined && !integerInRange(options.maxGpuLodCpuSnapshotBytes, 1)) {
    failStaticRenderer('maxGpuLodCpuSnapshotBytes must be a positive safe integer');
  }
  if (options.maxGpuLodCpuSnapshotBytes !== undefined && !options.gpuLodCompaction) {
    failStaticRenderer('maxGpuLodCpuSnapshotBytes requires gpuLodCompaction: true');
  }
  if (options.gpuLodCompaction && options.gpuLodSelectedDepth) {
    failStaticRenderer('gpuLodCompaction does not support selected-depth yet');
  }
  if (options.gpuLodSelectedDepth !== undefined && options.gpuLodSelectedDepth !== true) {
    failStaticRenderer('gpuLodSelectedDepth must be true when enabled');
  }
  if (options.gpuLodSelectedDepth && !options.gpuLod) {
    failStaticRenderer('gpuLodSelectedDepth requires gpuLod: true');
  }
  if (options.maxGpuLodBytes !== undefined && !integerInRange(options.maxGpuLodBytes, 1)) {
    failStaticRenderer('maxGpuLodBytes must be a positive safe integer');
  }
  if (options.maxGpuLodBytes !== undefined && !options.gpuLod && !options.mixedScene?.gpuLod) {
    failStaticRenderer('maxGpuLodBytes requires gpuLod: true or mixedScene.gpuLod');
  }
  if (options.maxGpuLodDrawCount !== undefined && !integerInRange(options.maxGpuLodDrawCount, 1, 4096)) {
    failStaticRenderer('maxGpuLodDrawCount must be an integer in [1, 4096]');
  }
  if (options.maxGpuLodDrawCount !== undefined && !options.gpuLod) {
    failStaticRenderer('maxGpuLodDrawCount requires gpuLod: true');
  }
  if (options.gpuLodPatchGi !== undefined && options.gpuLodPatchGi !== true) {
    failStaticRenderer('gpuLodPatchGi must be true when provided');
  }
  if (options.gpuLodPatchGi && (!options.gpuLod || !options.patchGi || options.gpuLodSelectedDepth)) {
    failStaticRenderer('gpuLodPatchGi requires GPU LOD and patch GI without selected depth');
  }
  if (options.gpuLod && options.patchGi && !options.gpuLodPatchGi) {
    failStaticRenderer('GPU LOD cannot be combined with patch GI without gpuLodPatchGi');
  }
  return {
    gpuLodEnabled: options.gpuLod,
    gpuLodSelectedDepth: options.gpuLodSelectedDepth,
    gpuLodCompaction: options.gpuLodCompaction,
    gpuLodPatchGiEnabled: options.gpuLodPatchGi,
    maxGpuLodBytes: options.maxGpuLodBytes ?? 256 * 1024 * 1024,
    maxGpuLodDrawCount: options.maxGpuLodDrawCount ?? 2048,
    maxGpuLodCpuSnapshotBytes: options.maxGpuLodCpuSnapshotBytes ?? 2 * 1024 * 1024,
  };
}

function prepareMaterials(options: TerraStaticGlbRendererOptions) {
  if (options.directLighting !== undefined && options.directLighting !== 'bounded') {
    failStaticRenderer('directLighting must be bounded when enabled');
  }
  if (options.anisotropy !== undefined && options.anisotropy !== 'textured-direct') {
    failStaticRenderer('anisotropy must be textured-direct when enabled');
  }
  if (options.iridescence !== undefined && options.iridescence !== 'textured-direct') {
    failStaticRenderer('iridescence must be textured-direct when enabled');
  }
  if ((options.anisotropy || options.iridescence) && options.patchGi) {
    failStaticRenderer('Anisotropy and iridescence direct capabilities require patch GI to be disabled');
  }
  if (options.layeredMaterials !== undefined && options.layeredMaterials !== 'textured-direct') {
    failStaticRenderer('layeredMaterials must be textured-direct when enabled');
  }
  if (options.layeredMaterials && options.patchGi) {
    failStaticRenderer('Layered direct materials cannot be combined with patch GI');
  }
  if (options.sheen !== undefined && options.sheen !== 'textured-direct') {
    failStaticRenderer('sheen must be textured-direct when enabled');
  }
  if (options.sheen && options.patchGi) {
    failStaticRenderer('Sheen direct capability cannot be combined with patch GI');
  }
  if (options.iorClearcoat !== undefined && options.iorClearcoat !== 'factor-only-direct' && options.iorClearcoat !== 'textured-direct') {
    failStaticRenderer('iorClearcoat must be factor-only-direct or textured-direct when enabled');
  }
  if (options.iorClearcoat && options.patchGi) {
    failStaticRenderer('IOR+clearcoat direct capability cannot be combined with patch GI');
  }
  if (options.iorSpecular !== undefined && options.iorSpecular !== 'factor-only-direct' && options.iorSpecular !== 'textured-direct') {
    failStaticRenderer('iorSpecular must be factor-only-direct or textured-direct when enabled');
  }
  if (options.iorSpecular && options.patchGi) {
    failStaticRenderer('IOR+specular direct capability cannot be combined with patch GI');
  }
  if (options.iorSpecularClearcoat !== undefined && options.iorSpecularClearcoat !== 'factor-only-direct') {
    failStaticRenderer('iorSpecularClearcoat must be factor-only-direct when enabled');
  }
  if (options.iorSpecularClearcoat && options.patchGi) {
    failStaticRenderer('IOR+specular+clearcoat direct capability cannot be combined with patch GI');
  }
  const normalOcclusionUv1 = options.textureTransform === 'pbr-uv1';
  const texturedIorClearcoat = options.iorClearcoat === 'textured-direct';
  const texturedIorSpecular = options.iorSpecular === 'textured-direct';

  // Layered materials read both texture extensions through one pipeline.
  return {
    directLightingCapability: options.directLighting,
    textureTransformCapability: options.textureTransform,
    normalOcclusionUv1,
    normalOcclusionUv: options.textureTransform === 'pbr-uv0' || normalOcclusionUv1,
    texturedIorClearcoat,
    texturedIorSpecular,
    iorClearcoatHandling: options.layeredMaterials || texturedIorClearcoat
      ? 'textured-external' : options.iorClearcoat ? 'external' : 'reject',
    iorSpecularHandling: options.layeredMaterials || texturedIorSpecular
      ? 'textured-external' : options.iorSpecular ? 'external' : 'reject',
    iorClearcoatCapability: options.iorClearcoat,
    iorSpecularCapability: options.iorSpecular,
    iorSpecularClearcoatCapability: options.iorSpecularClearcoat,
    sheenCapability: options.sheen,
    layeredCapability: options.layeredMaterials,
    anisotropyCapability: options.anisotropy,
    iridescenceCapability: options.iridescence,
  } as const;
}

function prepareLimits(options: TerraStaticGlbRendererOptions) {
  const limits = {
    maxInputBytes: options.maxInputBytes ?? TERRA_STATIC_GLB_RENDERER_MAX_INPUT_BYTES,
    maxSceneCpuBytes: options.maxSceneCpuBytes ?? TERRA_STATIC_GLB_RENDERER_MAX_SCENE_CPU_BYTES,
    maxSceneGpuBytes: options.maxSceneGpuBytes ?? TERRA_STATIC_GLB_RENDERER_MAX_SCENE_GPU_BYTES,
    maxSceneTextureBytes: options.maxSceneTextureBytes ?? TERRA_STATIC_GLB_RENDERER_MAX_SCENE_TEXTURE_BYTES,
    maxSceneImageBytes: options.maxSceneImageBytes === undefined
      ? TERRA_STATIC_GLB_RENDERER_MAX_SCENE_IMAGE_BYTES : options.maxSceneImageBytes,
    maxPendingInputBytes: options.maxPendingInputBytes ?? TERRA_STATIC_GLB_RENDERER_MAX_PENDING_INPUT_BYTES,
    maxDrawCount: options.maxDrawCount ?? TERRA_STATIC_GLB_RENDERER_MAX_DRAW_COUNT,
  };
  for (const [label, value] of Object.entries(limits)) {
    if (!integerInRange(value, 1)) failStaticRenderer(label + ' must be a positive safe integer');
  }
  return limits;
}

/** Validate before reserving a canvas or requesting an adapter. */
export function preflightStaticRendererOptions(options: TerraStaticGlbRendererOptions) {
  const worldGiOptions = snapshotWorldGi(options);
  const cpuProfiler = prepareTiming(options);
  const output = prepareOutput(options);
  const shadows = prepareShadows(options);
  validateGeometry(options);
  return {
    worldGiOptions, cpuProfiler, output, shadows,
    lod: prepareLod(options),
    materials: prepareMaterials(options),
    limits: prepareLimits(options),
    canvasSizing: options.canvasSizing ?? 'backing-store',
    gpuTimingOptions: options.gpuTiming,
    worldStreaming: options.worldStreaming,
    morphSkinCapability: options.morphSkinPnt,
  };
}

function resolveMixedScene(options: TerraStaticGlbRendererOptions, maxDrawCount: number, vertexStorageBuffers: number) {
  const mixedInstancing = vertexStorageBuffers >= 2 ? options.mixedScene?.instancing : undefined;
  let mixedDrawCapacity: number | undefined;
  let mixedLodTolerance: number | undefined;
  if (options.mixedScene !== undefined) {
    const mixed = options.mixedScene;
    if (!mixed || typeof mixed !== 'object' || Array.isArray(mixed)) {
      failStaticRenderer('mixedScene must be an options object');
    }
    if (mixed.instancing !== undefined && mixed.instancing !== true) {
      failStaticRenderer('mixedScene.instancing must be true when enabled');
    }
    if (mixed.gpuFrustumCulling !== undefined && (mixed.gpuFrustumCulling !== true || !mixed.instancing)) {
      failStaticRenderer('mixedScene.gpuFrustumCulling requires instancing');
    }
    if (mixed.gpuLod !== undefined) {
      if (vertexStorageBuffers < 2) failStaticRenderer('Mixed GPU LOD requires two vertex storage buffers');
      if (!mixed.gpuLod || typeof mixed.gpuLod !== 'object' || Array.isArray(mixed.gpuLod) || !mixed.gpuFrustumCulling) {
        failStaticRenderer('mixedScene.gpuLod requires GPU frustum culling and an options object');
      }
      mixedLodTolerance = Math.fround(mixed.gpuLod.pixelTolerance ?? 2);
      if (!(mixedLodTolerance > 0) || !Number.isFinite(mixedLodTolerance)) {
        failStaticRenderer('Mixed scene LOD tolerance must be positive and finite');
      }
    }
    mixedDrawCapacity = mixed.drawCapacity ?? Math.min(1024, maxDrawCount);
    // The culling pass tiles independent batches across both dispatch dimensions.
    const mixedLimit = mixedInstancing ? 262_144 : 4096;
    if (!integerInRange(mixedDrawCapacity, 1, Math.min(maxDrawCount, mixedLimit))) {
      failStaticRenderer('Mixed scene drawCapacity exceeds its draw limit');
    }
    if (options.worldStreaming || options.patchGi || options.worldGiBvh || options.gpuLod || options.directionalShadow?.bakedSurfaceGi ||
        options.animation || options.transmission || options.alphaPicking || options.gltfPunctualLights) {
      failStaticRenderer('Mixed scenes require compatible direct-rendering and lighting options');
    }
  }
  return {
    mixedInstancing, mixedDrawCapacity, mixedLodTolerance,
    mixedGpuFrustumCulling: mixedInstancing ? options.mixedScene?.gpuFrustumCulling : undefined,
  };
}

function validateSceneFeatures(options: TerraStaticGlbRendererOptions): void {
  const patchGiOptions = options.patchGi;
  if (patchGiOptions) {
    if (!Number.isFinite(patchGiOptions.radius) || patchGiOptions.radius <= 0 || patchGiOptions.radius > 1e4) {
      failStaticRenderer('patchGi.radius must be finite and in (0, 10000]');
    }
    const minNormalDot = Math.fround(patchGiOptions.minNormalDot ?? 0.5);
    if (!Number.isFinite(minNormalDot) || minNormalDot < -1 || minNormalDot >= 1) {
      failStaticRenderer('patchGi.minNormalDot must be finite and in [-1, 1) after Float32 rounding');
    }
    const historyWeight = patchGiOptions.historyWeight ?? 0;
    if (!Number.isFinite(historyWeight) || historyWeight < 0 || historyWeight > 0.98) {
      failStaticRenderer('patchGi.historyWeight must be finite and in [0, 0.98]');
    }
  }
  if (options.alphaPicking !== undefined && options.alphaPicking !== true) {
    failStaticRenderer('alphaPicking must be true when provided');
  }
  if (options.meshQuantization !== undefined && options.meshQuantization !== 'position-normal') {
    failStaticRenderer('meshQuantization must be position-normal when provided');
  }
  if (options.gltfPunctualLights !== undefined && options.gltfPunctualLights !== true) {
    failStaticRenderer('gltfPunctualLights must be true when provided');
  }
  if (options.gltfPunctualLights && options.directLighting !== 'bounded') {
    failStaticRenderer('gltfPunctualLights requires directLighting: bounded');
  }
  if (options.animation !== undefined && options.animation !== 'trs') {
    failStaticRenderer("animation must be 'trs' when provided");
  }
}

/** Finalize the plan against the device actually obtained, including the featureless retry. */
export function resolveStaticRendererOptions(
  options: TerraStaticGlbRendererOptions,
  preflight: ReturnType<typeof preflightStaticRendererOptions>,
  vertexStorageBuffers: number,
) {
  const mixed = resolveMixedScene(options, preflight.limits.maxDrawCount, vertexStorageBuffers);
  validateSceneFeatures(options);
  return {
    ...preflight, mixed,
    patchGiOptions: options.patchGi,
    animationCapability: options.animation,
    gltfPunctualLights: options.gltfPunctualLights,
    alphaPickingEnabled: options.alphaPicking,
    meshQuantization: options.meshQuantization,
  };
}

export type StaticRendererConfig = ReturnType<typeof resolveStaticRendererOptions>;
