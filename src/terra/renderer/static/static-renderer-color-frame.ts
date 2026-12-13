import { determinant3x3 } from '../../geometry/normal-transform.ts';
import { packTerraFrameDirectLights, packTerraPatchGiPbrDirectLights } from '../../gi/patch/patch-gi-pbr-bridge.ts';
import { TerraSpriteBatch } from '../../scene/sprites.ts';
import { TerraWorldEffectBatch } from '../../scene/world-effects.ts';
import type { StaticRendererCpuFrameTiming } from './static-renderer-cpu-timing.ts';
import { beginIndexedShadowPass, drawIndexedShadowCasters } from './static-renderer-directional-shadow-draws.ts';
import type { TerraStaticDirectionalShadowResources } from './static-renderer-directional-shadow.ts';
import { worldTileOffset, matrixF32, packModel, finiteF32 } from './static-renderer-draw-model.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
import { createMixedAnimationRecorder } from './static-renderer-mixed-animation.ts';
import type { MixedColorBundleState } from './static-renderer-mixed-batches.ts';
import type { MixedAnimatedInstance } from './static-renderer-mixed-scene.ts';
import { createTerraStaticMixedShadowResources } from './static-renderer-mixed-shadow.ts';
import type { WorldTile } from './static-renderer-scene-owner.ts';
import { fitTerraStaticDirectionalShadow } from './static-renderer-shadow-casters.ts';
import type { DrawPrimitive, PatchGiDraw, ActiveScene, StaticDrawScene, RendererLayouts } from './static-renderer-state.ts';
import type { WorldSurfaceGiLodStreams } from './static-renderer-world-surface-gi-lod.ts';
import { snapshotViewerHiZLodFrame } from '../../viewer/geometry/viewer-hiz-lod-indirect-compose.ts';
import type { ViewerHiZLodSceneFrameInput, ViewerHiZLodSceneIndirectDrawGroup } from '../../viewer/geometry/viewer-hiz-lod-scene-owner.ts';
import type { TerraStaticGlbRenderer, TerraStaticGlbRendererDirectFrameOptions, TerraStaticGlbRendererFrame, TerraStaticGlbRendererFrameDiagnostics, TerraStaticGlbRendererOptions } from './static-glb-renderer.ts';
import type { createStaticRendererDepthTargetOwner } from './static-renderer-depth-target.ts';
import { createStaticDirectDrawRecorder } from './static-renderer-direct-draws.ts';
import type { StaticBlendPipelineSet } from './static-renderer-blend-pipelines.ts';
import type { TerraCompactLodGiPipelines } from './static-renderer-compact-lod-gi-pipeline.ts';
import type { StaticRendererCpuProfiler } from './static-renderer-cpu-timing.ts';
import type { TerraDirectGpuTimingProfiler } from './static-renderer-gpu-timing.ts';
import type { createTerraStaticHdrBloomOwner } from './static-renderer-hdr-bloom.ts';
import type { TerraStaticHdrTargetOwner } from './static-renderer-hdr-target.ts';
import { hdrClearColor, type createStaticRendererHdrToneMap } from './static-renderer-hdr-tonemap.ts';
import type { createStaticRendererSceneOwner } from './static-renderer-scene-owner.ts';
import { gpuLodPerspectiveReason, packSceneUniform, snapshotBackgroundColor, snapshotStaticDirectionalLight, usesExtendedDirectMaterial } from './static-renderer-frame-input.ts';

export interface WorldSurfaceGiSnapshot {
  readonly sun: ReturnType<typeof snapshotStaticDirectionalLight>;
  readonly participants: ReadonlySet<WorldTile>;
  readonly receivers: ReadonlyMap<WorldTile, ReadonlyMap<DrawPrimitive, GPUBuffer>>;
  readonly packedReceivers: Map<WorldTile, ReadonlyMap<DrawPrimitive, Uint16Array<ArrayBuffer>>>;
  readonly lodReceivers: Map<WorldTile, WorldSurfaceGiLodStreams>;
  lodGpuBytes: number;
}

export interface RendererPatchGiLayouts {
  readonly bindGroupLayout: GPUBindGroupLayout;
  readonly pipelineLayout: GPUPipelineLayout;
  readonly shader: GPUShaderModule;
  readonly pipeline: GPURenderPipeline;
  readonly mirroredPipeline: GPURenderPipeline;
}

export interface StaticPatchGiShadowReceiver {
  readonly sceneGroup: GPUBindGroup;
  readonly pipelines: RendererPatchGiLayouts;
  readonly compactPipelines?: TerraCompactLodGiPipelines;
}
export type StaticFrameDiagnostics = Omit<TerraStaticGlbRendererFrameDiagnostics, 'gpuLodSample'>;

export interface StaticFrameDiagnosticsSink {
  readonly currentFrameId: number;
  readonly generation: number;
  nextFrameId(): number;
  publish(frame: StaticFrameDiagnostics): void;
}

interface StaticWorldColorState {
  readonly worldCut: readonly WorldTile[];
  readonly worldShadowCut?: ReadonlyMap<string, WorldTile>;
  readonly worldSurfaceGi?: WorldSurfaceGiSnapshot;
  readonly worldDrawCount: number;
  readonly worldTriangleCount: number;
  readonly directionalShadowResources?: TerraStaticDirectionalShadowResources;
}

interface ColorFrameOptions {
  readonly device: GPUDevice;
  readonly canvas: HTMLCanvasElement;
  readonly context: GPUCanvasContext;
  readonly format: GPUTextureFormat;
  readonly layouts: RendererLayouts;
  readonly sceneOwner: Pick<ReturnType<typeof createStaticRendererSceneOwner>, 'current'>;
  readonly canvasDepth: ReturnType<typeof createStaticRendererDepthTargetOwner>;
  readonly hdrOwner?: TerraStaticHdrTargetOwner;
  readonly hdrBloomOwner?: ReturnType<typeof createTerraStaticHdrBloomOwner>;
  readonly hdrToneMap?: Awaited<ReturnType<typeof createStaticRendererHdrToneMap>>;
  readonly morphSkinPipeline?: GPURenderPipeline;
  readonly morphSkinBoundedPipeline?: GPURenderPipeline;
  readonly linearBlend?: { readonly standard: StaticBlendPipelineSet; readonly bounded?: StaticBlendPipelineSet };
  readonly patchGiLayouts?: RendererPatchGiLayouts;
  readonly worldStreaming?: true;
  readonly gpuLodEnabled?: true;
  readonly gpuTimingOptions?: TerraStaticGlbRendererOptions['gpuTiming'];
  readonly timingProfiler?: TerraDirectGpuTimingProfiler;
  readonly cpuProfiler?: StaticRendererCpuProfiler;
  readonly diagnostics: StaticFrameDiagnosticsSink;
  readonly world: StaticWorldColorState;
  readonly mixedScene?: {
    getDirectDrawScene(instanced: boolean): StaticDrawScene | undefined;
    readonly animatedCount: number;
    readonly animatedInstances: Iterable<MixedAnimatedInstance>;
    readonly drawCount: number;
    readonly triangleCount: number;
    flushModels(): void;
    prepareInstancedFrame(encoder: GPUCommandEncoder, viewProjection: Float32Array, width: number, height: number): boolean;
    readonly supportsOpaqueDisplay: boolean;
    markCullSubmitted(): void;
    markNodeTransformsSubmitted(): void;
    drawInstanced(pass: GPURenderPassEncoder, bounded: boolean, culled: boolean, shadow?: TerraStaticDirectionalShadowResources, state?: MixedColorBundleState): number | undefined;
    readonly shadowRevision: number;
    getShadowBounds(): { readonly min: readonly number[]; readonly max: readonly number[] } | null;
    drawShadowCasters(pass: GPURenderPassEncoder, shadow: TerraStaticDirectionalShadowResources): number;
  };
  viewportSize(): { width: number; height: number };
  assertHdrViewport(width: number, height: number): void;
  assertReady(): void;
}

export function createStaticRendererColorFrame(options: ColorFrameOptions) {
  const {
    device, canvas, context, format, layouts, sceneOwner, canvasDepth, hdrOwner, hdrBloomOwner, hdrToneMap,
    worldStreaming, gpuLodEnabled, gpuTimingOptions, timingProfiler,
    cpuProfiler, diagnostics, viewportSize, assertHdrViewport, assertReady,
  } = options;
  let directTimingFrames = 0;
  let spriteBatch: TerraSpriteBatch | undefined;
  let effectBatch: TerraWorldEffectBatch | undefined;
  const recordDirectDraws = createStaticDirectDrawRecorder(device);
  // Mixed scenes have one direct frame path. Its camera and light buffers stay resident between frames.
  const recordMixedAnimation = options.mixedScene ? createMixedAnimationRecorder(device) : undefined;
  let mixedSceneData: Float32Array | undefined;
  let mixedLightData: Float32Array<ArrayBuffer> | undefined;
  let mixedCanvasColor: { readonly texture: GPUTexture; readonly view: GPUTextureView } | undefined;
  let mixedShadowData: Float32Array | undefined;
  let activeMixedShadow: { revision: number; direction: readonly number[]; matrix: Float32Array; coverage?: readonly number[] } | undefined;

  const sameData = (prior: Float32Array | undefined, next: Float32Array): boolean =>
    prior?.length === next.length && next.every((value, index) => Object.is(value, prior[index]));

  const snapshotWorldSun = (frameOptions: TerraStaticGlbRendererDirectFrameOptions) => {
    if (frameOptions.worldDirectionalShadow === undefined) return undefined;
    if (!worldStreaming || !options.world.directionalShadowResources?.indexedCasterPipelines) {
      throw new TerraStaticGlbRendererError('Prepare world directional shadows before requesting a shadow frame');
    }
    if (frameOptions.directLights !== undefined) throw new TerraStaticGlbRendererError('A world shadow frame uses one directional light');
    return snapshotStaticDirectionalLight(frameOptions.worldDirectionalShadow);
  };

  const encodeWorldShadow = (
    encoder: GPUCommandEncoder, resources: TerraStaticDirectionalShadowResources,
    sun: ReturnType<typeof snapshotStaticDirectionalLight>, frameOrigin: TerraStaticGlbRendererFrame['worldOrigin'],
    indirectOnly: boolean, preparedModels: Map<DrawPrimitive, boolean>, cpuFrame?: StaticRendererCpuFrameTiming,
  ): number => {
    const { worldCut, worldShadowCut } = options.world;
    cpuFrame?.start('shadowFit');
    const casters = worldShadowCut ? [...worldShadowCut.values()] : worldCut;
    const participants = new Set([...worldCut, ...casters]);
    const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
    const offsets = new Map<WorldTile, number[]>();
    for (const tile of participants) {
      if (!tile.shadowBounds || tile.scene.draws.some(usesExtendedDirectMaterial)) {
        throw new TerraStaticGlbRendererError('World directional shadows require baseline OPAQUE or MASK draws');
      }
      const offset = worldTileOffset(tile.origin, frameOrigin);
      offsets.set(tile, offset);
      for (let axis = 0; axis < 3; axis += 1) {
        min[axis] = Math.min(min[axis]!, tile.shadowBounds.min[axis]! + offset[axis]!);
        max[axis] = Math.max(max[axis]!, tile.shadowBounds.max[axis]! + offset[axis]!);
      }
    }
    const data = new Float32Array(24);
    if (participants.size) {
      const center = [0, 1, 2].map(axis => min[axis]! / 2 + max[axis]! / 2) as [number, number, number];
      const radius = Math.max(.001, Math.hypot(...center.map((value, axis) => max[axis]! - value)));
      data.set(fitTerraStaticDirectionalShadow(center, radius, sun.unit));
    }
    data.set(sun.unit, 16);
    data[19] = indirectOnly ? 2 : 0;
    data.set(sun.radiance, 20);
    cpuFrame?.start('shadow');
    device.queue.writeBuffer(resources.lightBuffer, 0, data);
    const pass = beginIndexedShadowPass(encoder, resources, 'Terra streamed directional shadow casters');
    for (const tile of casters) {
      drawIndexedShadowCasters(device, pass, resources.indexedCasterPipelines!, tile.scene, offsets.get(tile), preparedModels);
    }
    pass.end();
    return casters.length;
  };

  const renderFrameInternal = (
    frame: TerraStaticGlbRendererFrame,
    patchGi?: { readonly group: GPUBindGroup; readonly draws?: readonly PatchGiDraw[]; readonly shadow?: StaticPatchGiShadowReceiver },
    directPacket?: ReturnType<typeof packTerraPatchGiPbrDirectLights>,
    external?: {
      readonly encoder: GPUCommandEncoder;
      readonly timestampWrites?: GPURenderPassTimestampWrites;
      readonly cpuFrame?: StaticRendererCpuFrameTiming;
      readonly recordDraws?: (pass: GPURenderPassEncoder, viewProjection: Float32Array) => void;
      readonly giRendering?: true;
      readonly mixedShadows?: Awaited<ReturnType<typeof createTerraStaticMixedShadowResources>>;
    },
    directMode: 'direct' | 'direct-fallback' = 'direct',
    measureDirect = false,
    worldLodCamera?: ViewerHiZLodSceneFrameInput['snapshot'],
    worldSun?: ReturnType<typeof snapshotStaticDirectionalLight>,
    worldGiView: TerraStaticGlbRendererDirectFrameOptions['worldSurfaceGi'] = 'combined',
    presentation?: Pick<TerraStaticGlbRendererDirectFrameOptions, 'target' | 'sprites' | 'terrain' | 'crowd' | 'directionalShadow' | 'morphSkinLayers' | 'cameraCutout'>,
  ): void => {
    assertReady();
    const { worldSurfaceGi, worldCut, worldDrawCount, worldTriangleCount, directionalShadowResources } = options.world;
    const mixedScene = options.mixedScene;
    const mixedSun = presentation?.directionalShadow !== undefined
      ? snapshotStaticDirectionalLight(presentation.directionalShadow)
      : undefined;
    if (mixedSun && (!mixedScene || !directionalShadowResources?.indexedCasterPipelines || worldSun)) {
      throw new TerraStaticGlbRendererError('render() directionalShadow requires an enabled mixed scene sun');
    }
    const mixedShadow = mixedSun ? directionalShadowResources : undefined;
    const coverage = presentation?.directionalShadow?.coverage;
    if (coverage && (coverage.center.length !== 3 || !coverage.center.every(Number.isFinite) ||
        !Number.isFinite(coverage.radius) || coverage.radius <= 0)) {
      throw new TerraStaticGlbRendererError('Mixed shadow coverage requires a finite center and positive radius');
    }
    const coverageValues = coverage ? [...coverage.center, coverage.radius] : undefined;
    const cpuFrame = external ? external.cpuFrame : cpuProfiler?.beginFrame();
    cpuFrame?.start('prepare');
    const glassScene = sceneOwner.current?.hasTransmission === true;
    const mixedShadows = external?.mixedShadows;
    if (glassScene && (patchGi || (external && !mixedShadows))) {
      throw new TerraStaticGlbRendererError('Transmission requires the static HDR material path');
    }
    const target = presentation?.target;
    const morphSkin = sceneOwner.current?.morphSkin;
    if (morphSkin && sceneOwner.current && !external) {
      if (target) throw new TerraStaticGlbRendererError('Render targets are unavailable for morph+skin frames');
      if (presentation?.crowd) throw new TerraStaticGlbRendererError('Crowds require the regular color pass');
      const pickViewport = viewportSize();
      const pickViewProjection = matrixF32(frame.viewProjectionMatrix, 'viewProjectionMatrix');
      const morphViewport = hdrOwner ? pickViewport : undefined;
      if (morphViewport) assertHdrViewport(morphViewport.width, morphViewport.height);
      if (patchGi) throw new TerraStaticGlbRendererError('Patch GI does not support morph+skin scenes');
      const scene = sceneOwner.current;
      const pipeline = directPacket ? options.morphSkinBoundedPipeline : options.morphSkinPipeline;
      const keyFor = (key: { nodeIndex: number; meshIndex: number; primitiveIndex: number }) =>
        key.nodeIndex + '/' + key.meshIndex + '/' + key.primitiveIndex;
      const draws = new Map(scene.draws.map(draw => [keyFor({
        nodeIndex: draw.instance.nodeIndex, meshIndex: draw.meshIndex, primitiveIndex: draw.primitiveIndex,
      }), draw]));
      if (!pipeline || !scene.draws.length || draws.size !== scene.draws.length ||
          morphSkin.keys.length !== draws.size || morphSkin.keys.some(key => !draws.has(keyFor(key)))) {
        throw new TerraStaticGlbRendererError('Morph+skin PNT draw resources do not match the selected scene');
      }
      const packedModels = new Map<string, Float32Array>();
      const worldModels = new Map<number, Float32Array>();
      cpuFrame?.start('deform');
      const transaction = morphSkin.beginFrame(scene.morphSkinElapsed ?? 0, scene.morphSkinLoop ?? false, (pass, buffers, modelMatrix, key) => {
        const id = keyFor(key), draw = draws.get(id), packed = packedModels.get(id);
        if (!draw || !packed || !modelMatrix.every((value, index) => value === packed[index])) {
          throw new TerraStaticGlbRendererError('Morph+skin model snapshot does not match its selected draw');
        }
        device.queue.writeBuffer(draw.modelBuffer, 0, packed.buffer, packed.byteOffset, packed.byteLength);
        pass.setPipeline(pipeline); pass.setBindGroup(1, draw.materialGroup); pass.setBindGroup(2, draw.modelGroup);
        pass.setVertexBuffer(0, buffers.positions); pass.setVertexBuffer(1, buffers.normals);
        pass.setVertexBuffer(2, draw.vertex); pass.setVertexBuffer(3, buffers.tangents);
        pass.setIndexBuffer(draw.index, 'uint32');
      }, undefined, presentation?.morphSkinLayers);
      let submitted = false;
      try {
        if (transaction.modelMatrices.length !== draws.size) throw new TerraStaticGlbRendererError('Morph+skin model count does not match selected draws');
        for (const entry of transaction.modelMatrices) {
          const id = keyFor(entry.key), model = matrixF32(entry.modelMatrix, 'morph+skin model matrix');
          if (!draws.has(id) || packedModels.has(id)) throw new TerraStaticGlbRendererError('Morph+skin model identity is invalid');
          const prior = worldModels.get(entry.key.nodeIndex);
          if (prior && !prior.every((value, index) => value === model[index])) throw new TerraStaticGlbRendererError('Morph+skin primitives disagree on instance pose');
          worldModels.set(entry.key.nodeIndex, model);
          packedModels.set(id, packModel(model));
        }
        const encoder = device.createCommandEncoder({ label: 'Terra morph+skin direct frame' });
        transaction.encode(encoder);
        renderFrameInternal(frame, undefined, directPacket, { encoder, cpuFrame, recordDraws: pass => transaction.draw(pass) },
          directMode, false, undefined, undefined, undefined, presentation);
        assertReady();
        if (morphViewport) assertHdrViewport(morphViewport.width, morphViewport.height);
        cpuFrame?.start('submit');
        device.queue.submit([encoder.finish()]); submitted = true;
        cpuFrame?.stop();
        // A submitted deformer can overwrite prior output even if commit then fails.
        scene.morphSkinCommittedRevision = undefined;
        scene.morphSkinCommittedFrameId = undefined;
        scene.morphSkinPickFrame = undefined;
        transaction.commit();
        scene.morphSkinWorld = worldModels;
        scene.morphSkinCommittedRevision = scene.morphSkinPoseRevision ?? 0;
        scene.morphSkinPickFrame = { viewProjection:pickViewProjection, width:pickViewport.width, height:pickViewport.height };
        scene.morphSkinCommittedFrameId = diagnostics.nextFrameId();
        const frameDiagnostics: StaticFrameDiagnostics = Object.freeze({ frameId: scene.morphSkinCommittedFrameId, mode: directMode, colorDrawCalls: draws.size,
          sourceTriangleInstances: scene.sourceTriangleInstances, submittedTriangleInstances: null });
        diagnostics.publish(frameDiagnostics);
      cpuFrame?.publish(frameDiagnostics);
      } catch (error) {
        if (!submitted) { try { transaction.cancel(); } catch { /* Preserve the frame error. */ } }
        throw error;
      }
      return;
    }
    const { width, height } = target ?? viewportSize();
    const hdrTarget = hdrOwner?.current;
    const background = frame.backgroundColorLinear === undefined ? undefined : snapshotBackgroundColor(frame.backgroundColorLinear);
    if (background && !hdrTarget) throw new TerraStaticGlbRendererError('backgroundColorLinear requires HDR output');
    if (hdrOwner && target && (hdrTarget?.width !== width || hdrTarget.height !== height)) {
      throw new TerraStaticGlbRendererError('Render target size must match the prepared HDR viewport');
    }
    if (hdrOwner) assertHdrViewport(width, height);
    const viewProjection = matrixF32(frame.viewProjectionMatrix, 'viewProjectionMatrix');
    const layers = presentation?.sprites;
    const worldEffects = layers?.worldEffects;
    if (target && worldEffects?.some(effect => effect.texture === target.texture)) {
      throw new TerraStaticGlbRendererError('A world effect cannot sample its current render target');
    }
    if (layers && (layers.world?.length || layers.hud?.length)) spriteBatch ??= new TerraSpriteBatch(device, format);
    const spriteDraws = layers ? spriteBatch?.prepare(layers, viewProjection, width, height, target) : undefined;
    let depthView: GPUTextureView;
    if (target) {
      depthView = target.depthAttachment(device, format);
    } else {
      if (canvas.width !== width) canvas.width = width;
      if (canvas.height !== height) canvas.height = height;
      depthView = canvasDepth.attachment(width, height);
    }
    const camera = [
      finiteF32(frame.cameraPosition[0], 'cameraPosition[0]'),
      finiteF32(frame.cameraPosition[1], 'cameraPosition[1]'),
      finiteF32(frame.cameraPosition[2], 'cameraPosition[2]'),
    ] as const;
    const sceneData = packSceneUniform(viewProjection, camera,
      patchGi || external?.giRendering ? null : undefined, presentation?.cameraCutout);
    if (!options.mixedScene || !sameData(mixedSceneData, sceneData)) {
      device.queue.writeBuffer(layouts.sceneBuffer, 0, sceneData.buffer, sceneData.byteOffset, sceneData.byteLength);
      if (options.mixedScene) mixedSceneData = sceneData;
    }
    const encoder = external?.encoder ?? device.createCommandEncoder({ label: patchGi ? 'Terra static renderer patch GI frame' : 'Terra static renderer frame' });
    const matchingSurfaceGi = worldGiView !== 'direct' && worldSun && worldSurfaceGi &&
      worldSun.unit.every((value, i) => value === worldSurfaceGi!.sun.unit[i]) &&
      worldSun.radiance.every((value, i) => value === worldSurfaceGi!.sun.radiance[i])
      ? worldSurfaceGi : undefined;
    const worldSurfaceDraws = matchingSurfaceGi
      ? new Map<ActiveScene, { source: ReadonlyMap<DrawPrimitive, GPUBuffer>; reduced?: WorldSurfaceGiLodStreams['draws'] }>() : undefined;
    if (worldSurfaceDraws && matchingSurfaceGi) for (const tile of worldCut) {
      const source = matchingSurfaceGi.receivers.get(tile);
      if (source) worldSurfaceDraws.set(tile.scene, { source, reduced: matchingSurfaceGi.lodReceivers.get(tile)?.draws });
    }
    const giTileCount = worldSurfaceDraws?.size ?? 0;
    const indirectOnly = worldGiView === 'indirect' && giTileCount > 0;
    if (indirectOnly && giTileCount !== worldCut.length) {
      throw new TerraStaticGlbRendererError('The indirect-only view requires a GI bake for the complete color cut');
    }
    const lodDraws = worldLodCamera ? new Map<DrawPrimitive, { group: ViewerHiZLodSceneIndirectDrawGroup; instance: number }>() : undefined;
    let worldLodTileCount = 0, worldColorDrawCalls = worldDrawCount;
    if (worldLodCamera && lodDraws) {
      cpuFrame?.start('lodSelection');
      const view = worldLodCamera.viewFromWorld;
      for (const tile of worldCut) {
        const surface = worldSurfaceDraws?.get(tile.scene);
        if (surface && !surface.reduced) continue;
        const lod = tile.scene.gpuLod;
        if (!lod?.owner.encodeSelectionOnly) continue;
        const tileView = matrixF32(view, 'World LOD view');
        const offset = tile.origin.map((value, axis) => value - (frame.worldOrigin?.[axis] ?? 0));
        for (let row = 0; row < 3; row += 1) {
          tileView[12 + row] = finiteF32(view[12 + row]! +
            view[row]! * offset[0]! + view[4 + row]! * offset[1]! + view[8 + row]! * offset[2]!, 'World LOD camera translation');
        }
        const groups = lod.owner.encodeSelectionOnly(encoder, { ...worldLodCamera, viewFromWorld: tileView });
        groups.forEach((group, index) => {
          const sources = lod.drawsByGroup[index]!;
          sources.forEach((source, instance) => {
            lodDraws.set(source.identity as DrawPrimitive, { group, instance });
            worldColorDrawCalls += group.levels.length - 1;
          });
        });
        worldLodTileCount += 1;
      }
    }
    const worldShadow = worldSun ? directionalShadowResources : undefined;
    const preparedModels = worldShadow && worldSun ? new Map<DrawPrimitive, boolean>() : undefined;
    let worldShadowCasterTileCount: number | undefined;
    if (worldShadow && worldSun && preparedModels) {
      worldShadowCasterTileCount = encodeWorldShadow(encoder, worldShadow, worldSun, frame.worldOrigin, indirectOnly, preparedModels, cpuFrame);
    }
    mixedScene?.flushModels();
    const mixedFrustumCulling = mixedScene?.prepareInstancedFrame(encoder, viewProjection, width, height) ?? false;
    let stagedMixedShadow: typeof activeMixedShadow;
    let mixedShadowCasterDrawCalls: number | undefined;
    if (mixedScene && mixedShadow && mixedSun) {
      const revision = mixedScene.shadowRevision;
      const previous = activeMixedShadow;
      const sameCoverage = !coverageValues ? !previous?.coverage : coverageValues.every((value, i) => value === previous?.coverage?.[i]);
      const sameDirection = mixedSun.unit.every((value, i) => value === previous?.direction[i]);
      if (!previous || previous.revision !== revision || !sameDirection || !sameCoverage) {
        cpuFrame?.start('shadowFit');
        const bounds = coverage ? undefined : mixedScene.getShadowBounds();
        const center = coverage ? [...coverage.center] :
          bounds ? [0, 1, 2].map(i => bounds.min[i]! * 0.5 + bounds.max[i]! * 0.5) : [0, 0, 0];
        const radius = coverage?.radius ?? (bounds ? Math.max(0.001, Math.hypot(...center.map((value, i) => bounds.max[i]! - value))) : 1);
        const matrix = previous && coverage && sameDirection && sameCoverage ? previous.matrix :
          fitTerraStaticDirectionalShadow(center as [number, number, number], radius, mixedSun.unit);
        stagedMixedShadow = { revision, direction: mixedSun.unit, coverage: coverageValues, matrix };
      }
      const data = new Float32Array(24);
      data.set((stagedMixedShadow ?? previous)!.matrix);
      data.set(mixedSun.unit, 16);
      data.set(mixedSun.radiance, 20);
      if (!sameData(mixedShadowData, data)) {
        device.queue.writeBuffer(mixedShadow.lightBuffer, 0, data);
        mixedShadowData = data;
      }
      mixedShadowCasterDrawCalls = 0;
    }
    const frameSun = mixedSun ?? worldSun;
    const frameShadow = mixedShadow ?? worldShadow;
    const crowd = worldGiView === 'indirect' ? undefined : presentation?.crowd;
    const timing = measureDirect && (directTimingFrames + 1) % (gpuTimingOptions?.sampleEvery ?? 30) === 0 ? timingProfiler?.begin() : undefined;
    let animatedFrame: ReturnType<ReturnType<typeof createMixedAnimationRecorder>> | undefined;
    try {
    if (mixedScene?.animatedCount) {
      const pipeline = mixedShadow ? mixedShadow.skinnedReceiverPipeline :
        directPacket ? options.morphSkinBoundedPipeline : options.morphSkinPipeline;
      if (!pipeline || !recordMixedAnimation || external || (mixedShadow && !mixedShadow.skinnedCasterPipeline)) {
        throw new TerraStaticGlbRendererError('Mixed animation requires an enabled direct morph+skin pipeline');
      }
      cpuFrame?.start('deform');
      animatedFrame = recordMixedAnimation(mixedScene.animatedInstances, pipeline, stagedMixedShadow ? mixedShadow : undefined);
      animatedFrame.encode(encoder);
    }
    if (mixedScene && mixedShadow && stagedMixedShadow) {
      cpuFrame?.start('shadow');
      const pass = beginIndexedShadowPass(encoder, mixedShadow, 'Terra mixed directional shadow casters');
      mixedShadowCasterDrawCalls = mixedScene.drawShadowCasters(pass, mixedShadow);
      if (animatedFrame) {
        animatedFrame.drawShadow(pass);
        mixedShadowCasterDrawCalls += animatedFrame.drawCount;
      }
      pass.end();
    }
    crowd?.encodeAnimation(encoder, device);
    cpuFrame?.start('color');
    const opaqueDisplay = !!(hdrTarget && hdrToneMap?.unitExposure && mixedFrustumCulling &&
      mixedScene?.supportsOpaqueDisplay && !external && !target && !frameShadow && !animatedFrame &&
      !patchGi && !presentation?.terrain && !crowd && !spriteDraws?.length && !worldEffects?.length);
    const colorTarget = opaqueDisplay ? undefined : hdrTarget;
    const directOutput = colorTarget ? undefined : target?.texture ?? context.getCurrentTexture();
    const displaySrgb = sceneOwner.current?.hasBlend === true;
    let outputView = colorTarget?.view;
    if (!outputView && options.mixedScene && !displaySrgb) {
      // getCurrentTexture() can return the same texture for multiple submissions before presentation.
      if (target) outputView = target.view;
      else {
        const texture = directOutput!;
        if (mixedCanvasColor?.texture !== texture) mixedCanvasColor = { texture, view: texture.createView() };
        outputView = mixedCanvasColor.view;
      }
    }
    const colorFormat: GPUTextureFormat = colorTarget ? 'rgba16float' : displaySrgb ? (format + '-srgb') as GPUTextureFormat : format;
    let pass = encoder.beginRenderPass({
      ...(timing ? { timestampWrites: timing.timestampWrites } : external?.timestampWrites ? { timestampWrites: external.timestampWrites } : {}),
      colorAttachments: [{
        view: outputView ?? directOutput!.createView(displaySrgb ? { format: colorFormat } : undefined),
        // Clear values for an sRGB view are linear; preserve the existing displayed background.
        clearValue: hdrTarget ? hdrClearColor(background, opaqueDisplay) : displaySrgb
          ? { r: 0.04 / 12.92, g: 0.04 / 12.92, b: ((0.05 + 0.055) / 1.055) ** 2.4, a: 1 }
          : { r: 0.04, g: 0.04, b: 0.05, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: depthView, depthClearValue: 1, depthLoadOp: 'clear',
        depthStoreOp: options.mixedScene && !hdrToneMap?.usesDepth && !target && !external && !spriteDraws?.length && !worldEffects?.length ? 'discard' : 'store',
      },
    });
    const terrainTriangles = worldGiView === 'indirect' ? 0 : (presentation?.terrain?.encode(pass, {
      device, format: colorFormat, viewProjectionMatrix: viewProjection, worldOrigin: frame.worldOrigin,
      cameraPosition: camera, sun: frameSun ? { direction: frameSun.unit, radiance: frameSun.radiance } : undefined,
    }) ?? 0);
    pass.setBindGroup(0, frameShadow?.sceneGroup ?? mixedShadows?.sceneGroup ?? layouts.sceneGroup);
    if (frameShadow) pass.setBindGroup(3, frameShadow.shadowGroup);
    if (directPacket) {
      const direct = layouts.directLighting!;
      if (!options.mixedScene || !sameData(mixedLightData, directPacket.data)) {
        const packetCopy = new Float32Array(directPacket.data);
        device.queue.writeBuffer(direct.buffer, 0, packetCopy);
        if (options.mixedScene) mixedLightData = packetCopy;
      }
      if (!mixedShadows && !frameShadow) pass.setBindGroup(3, direct.group);
    }
    let instancedBatchCount: number | undefined;
    let directRemainderCount = 0;
    if (patchGi) {
      const pipelines = patchGi.shadow?.pipelines ?? options.patchGiLayouts;
      if (!pipelines) throw new TerraStaticGlbRendererError('Patch GI PBR pipeline is unavailable');
      if (patchGi.shadow) pass.setBindGroup(0, patchGi.shadow.sceneGroup);
      pass.setBindGroup(3, patchGi.group);
      for (const draw of patchGi.draws ?? sceneOwner.current?.patchGiDraws ?? []) {
        const model = matrixF32(draw.source.instance.node.worldMatrix, 'mesh instance worldMatrix');
        const mirrored = determinant3x3(model) < 0;
        const packedModel = packModel(model);
        device.queue.writeBuffer(draw.source.modelBuffer, 0, packedModel.buffer, packedModel.byteOffset, packedModel.byteLength);
        pass.setPipeline(mirrored ? pipelines.mirroredPipeline : pipelines.pipeline);
        pass.setBindGroup(1, draw.source.materialGroup);
        pass.setBindGroup(2, draw.source.modelGroup);
        pass.setVertexBuffer(0, draw.vertex);
        pass.setVertexBuffer(1, draw.patchIds);
        pass.setIndexBuffer(draw.index, 'uint32');
        pass.drawIndexed(draw.raster.indices.length, 1, 0, 0, 0);
      }
    } else if (external?.recordDraws) {
      external.recordDraws(pass, viewProjection);
    } else {
      const bundleState = mixedFrustumCulling && !frameShadow && !mixedShadows && !animatedFrame && !crowd
        ? { format: colorFormat, scene: layouts.sceneGroup, lights: directPacket ? layouts.directLighting!.group : undefined, display: opaqueDisplay }
        : undefined;
      instancedBatchCount = mixedScene?.drawInstanced(pass, directPacket !== undefined, mixedFrustumCulling, mixedShadow, bundleState);
      const directScene = mixedScene ? mixedScene.getDirectDrawScene(instancedBatchCount !== undefined) : sceneOwner.current;
      if (worldStreaming || directScene?.draws.length) {
        if (instancedBatchCount !== undefined) {
          directRemainderCount = directScene!.draws.length;
          if (bundleState) {
            // executeBundles clears bindings, including those shared with the direct material pipelines.
            pass.setBindGroup(0, bundleState.scene);
            if (bundleState.lights) pass.setBindGroup(3, bundleState.lights);
          }
        }
        pass = recordDirectDraws({
          encoder, pass, scenes: worldStreaming ? worldCut : [{ scene: directScene! }], viewProjection, frameOrigin: frame.worldOrigin,
          layouts, linearBlend: options.linearBlend, boundedLighting: directPacket !== undefined, glassScene,
          mixedShadows, worldShadow: frameShadow, preparedModels, hdrTarget, depthView, width, height, worldSurfaceDraws, lodDraws,
        });
      }
    }
    animatedFrame?.draw(pass);
    crowd?.draw(pass, { format: colorFormat, clip: viewProjection, origin: frame.worldOrigin });
    pass.end();
    if (colorTarget || spriteDraws?.length || worldEffects?.length) {
      cpuFrame?.start('postprocess');
      const displayView = target?.view ?? (directOutput ?? context.getCurrentTexture()).createView();
      if (hdrTarget) {
        assertHdrViewport(width, height);
        const bloom = hdrBloomOwner?.current;
        if (bloom) bloom.encode(encoder);
        hdrToneMap!.encode(encoder, bloom?.outputView ?? hdrTarget.view, displayView, depthView);
      }
      if (worldEffects?.length) {
        effectBatch ??= new TerraWorldEffectBatch(device, format);
        effectBatch.encode(encoder, displayView, depthView, viewProjection, worldEffects);
      }
      if (spriteDraws?.length) spriteBatch!.encode(encoder, displayView, depthView, width, height, spriteDraws);
    }
    if (!external) {
      cpuFrame?.start('submit');
      timing?.encodeResolve(encoder);
      device.queue.submit([encoder.finish()]);
      animatedFrame?.commit();
      if (mixedFrustumCulling) mixedScene?.markCullSubmitted();
      mixedScene?.markNodeTransformsSubmitted();
      if (stagedMixedShadow) activeMixedShadow = stagedMixedShadow;
      cpuFrame?.stop();
      const crowdStats = crowd?.stats;
      const sourceTriangles = terrainTriangles + (crowdStats?.triangles ?? 0) + (worldStreaming ? worldTriangleCount :
        options.mixedScene?.triangleCount ?? sceneOwner.current?.sourceTriangleInstances ?? 0);
      const frameDiagnostics: StaticFrameDiagnostics = Object.freeze({
        frameId: diagnostics.nextFrameId(),
        mode: frameShadow ? 'directional-shadow' : worldLodTileCount ? 'gpu-indirect' : patchGi ? 'patch-gi' : directMode,
        colorDrawCalls: Number(terrainTriangles > 0) + (crowdStats ? crowdStats.meshDraws + crowdStats.shadowDraws : 0) +
          (worldStreaming ? worldColorDrawCalls :
          patchGi ? sceneOwner.current?.patchGiDraws?.length ?? 0 : instancedBatchCount === undefined
            ? options.mixedScene?.drawCount ?? sceneOwner.current?.draws.length ?? 0
            : instancedBatchCount + directRemainderCount + (animatedFrame?.drawCount ?? 0)),
        ...(instancedBatchCount === undefined ? {} : { instancedBatchCount }),
        sourceTriangleInstances: sourceTriangles,
        submittedTriangleInstances: worldLodTileCount || mixedFrustumCulling || animatedFrame ? null : sourceTriangles,
        ...(mixedFrustumCulling ? { mixedFrustumCulling: true as const } : {}),
        ...(mixedShadowCasterDrawCalls === undefined ? {} : { mixedShadowCasterDrawCalls }),
        ...(worldLodCamera ? { worldLodTileCount } : {}),
        ...(worldShadowCasterTileCount === undefined ? {} : { worldShadowCasterTileCount, worldSurfaceGiTileCount: giTileCount }),
      });
      timing?.submitted(frameDiagnostics.frameId, diagnostics.generation);
      diagnostics.publish(frameDiagnostics);
        cpuFrame?.publish(frameDiagnostics);
    } else {
      cpuFrame?.stop();
    }
    } catch (error) { animatedFrame?.cancel(); timing?.cancel(); throw error; }
  };

  const renderWorldWithGpuLod: TerraStaticGlbRenderer['renderWorldWithGpuLod'] = (frame, options = {}) => {
    assertReady();
    if (!worldStreaming || !gpuLodEnabled) throw new TerraStaticGlbRendererError('World tile LOD requires worldStreaming and gpuLod');
    const { width, height } = viewportSize();
    const view = matrixF32(frame.viewFromWorld, 'World LOD view');
    const projection = matrixF32(frame.projectionFromView, 'World LOD projection');
    const perspectiveReason = gpuLodPerspectiveReason(projection, width, height, frame.verticalFovRadians, frame.nearPlane);
    const camera = {
      timestampSeconds: frame.timestampSeconds, projectionFromView: projection, viewFromWorld: view,
      verticalFovRadians: frame.verticalFovRadians, viewportHeightPixels: height,
      nearPlane: frame.nearPlane, pixelTolerance: frame.pixelTolerance,
    };
    const snapshot = snapshotViewerHiZLodFrame({
      ...camera, worldMatrices: [[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]],
      localSpheres: [{ center: [0, 0, 0], radius: 0 }],
    });
    const worldSun = snapshotWorldSun(options);
    let packet: ReturnType<typeof packTerraPatchGiPbrDirectLights> | undefined;
    if (options.directLights !== undefined) {
      if (!layouts.directLighting) throw new TerraStaticGlbRendererError('Configurable direct lights require directLighting: bounded');
      packet = packTerraFrameDirectLights(options.directLights, layouts.directLighting.buffer.size);
    }
    const scale = Math.max(projection[5]!, projection[0]! * width / height);
    const selectorCamera = perspectiveReason ? undefined : {
      ...camera, verticalFovRadians: Math.min(camera.verticalFovRadians, 2 * Math.atan(1 / scale)) * 0.99999,
      nearPlane: Math.max(camera.nearPlane, projection[14]! / projection[10]!) * 1.00001,
    };
    renderFrameInternal({ viewProjectionMatrix: snapshot.clipFromWorld, cameraPosition: frame.cameraPosition, worldOrigin: frame.worldOrigin },
      undefined, packet, undefined, perspectiveReason ? 'direct-fallback' : 'direct', true, selectorCamera, worldSun, options.worldSurfaceGi,
      options.terrain || options.crowd ? { terrain: options.terrain, crowd: options.crowd } : undefined);
    directTimingFrames += 1;
  };

  return {
    renderFrameInternal,
    renderWorldWithGpuLod,
    snapshotWorldSun,
    countDirectFrame() { directTimingFrames++; },
    disposeSprites() { spriteBatch?.dispose(); spriteBatch = undefined; effectBatch?.dispose(); effectBatch = undefined; },
  };
}

export type RenderStaticColorFrame = ReturnType<typeof createStaticRendererColorFrame>['renderFrameInternal'];
