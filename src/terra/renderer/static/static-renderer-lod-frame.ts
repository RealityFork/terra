import type { StaticRendererGpuLifetime } from './static-renderer-gpu-lifetime.ts';
import { determinant3x3 } from '../../geometry/normal-transform.ts';
import { snapshotTerraPatchGiPbrBridgeLightOptions } from '../../gi/patch/patch-gi-pbr-bridge.ts';
import { type StaticRendererCpuFrameTiming, measureStaticRendererSetup } from './static-renderer-cpu-timing.ts';
import { type TerraStaticDirectionalShadowResources, createTerraStaticDirectionalShadowResources } from './static-renderer-directional-shadow.ts';
import { matrixF32, finiteF32, packModel } from './static-renderer-draw-model.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
import { VERTEX_STRIDE } from './static-renderer-extension-pipelines.ts';
import { createTerraStaticRendererGpuLodScene, type TerraStaticGpuLodSourceDraw } from './static-renderer-gpu-lod-scene.ts';
import type { TerraStaticRendererPatchGiLightsBinding } from './static-renderer-patch-gi-lights.ts';
import { createTerraStaticShadowCasters, fitTerraStaticDirectionalShadow } from './static-renderer-shadow-casters.ts';
import type { DrawPrimitive, ActiveScene } from './static-renderer-state.ts';
import { snapshotViewerHiZLodFrame } from '../../viewer/geometry/viewer-hiz-lod-indirect-compose.ts';
import type { TerraStaticGlbRendererGpuLodFrame, TerraStaticGlbRendererGpuLodStatus, TerraStaticGlbRendererOptions } from './static-glb-renderer.ts';
import type { RendererPatchGiLayouts, RenderStaticColorFrame, StaticFrameDiagnostics, StaticFrameDiagnosticsSink, StaticPatchGiShadowReceiver } from './static-renderer-color-frame.ts';
import type { TerraCompactLodGiPipelines } from './static-renderer-compact-lod-gi-pipeline.ts';
import type { StaticRendererCpuProfiler } from './static-renderer-cpu-timing.ts';
import { SCENE_BYTES, DIFFUSE_SH_BYTES, gpuLodPerspectiveReason, snapshotStaticDirectionalLight, usesExtendedDirectMaterial } from './static-renderer-frame-input.ts';
import type { TerraStaticGpuLodReady } from './static-renderer-gpu-lod-scene.ts';
import type { TerraDirectGpuTimingProfiler } from './static-renderer-gpu-timing.ts';
import type { createStaticRendererInstancedLodPipelines } from './static-renderer-instanced-lod-pipeline.ts';
import type { createStaticRendererSceneOwner } from './static-renderer-scene-owner.ts';
import type { PatchGiInputData, RendererLayouts, StaticLodGiState } from './static-renderer-state.ts';

export const gpuLodDraws = (scene: ActiveScene): TerraStaticGpuLodSourceDraw[] =>
  scene.draws.map(draw => {
    const materialIndex = draw.primitive.materialIndex;
    const material = materialIndex === undefined ? scene.materialDescriptors.defaultMaterial : scene.materialDescriptors.materials[materialIndex];
    const usesUv1 = material?.textures.baseColor?.texCoord === 1 || material?.textures.normal?.texCoord === 1 || material?.textures.occlusion?.texCoord === 1;
    return {
      identity: draw, primitive: draw.primitive, node: draw.instance.node, instanceIdentity: draw.instance,
      ...(scene.worldOverrides.has(draw.instance) ? { effectiveWorldMatrix: scene.worldOverrides.get(draw.instance)! } : {}),
      materialIdentity: draw.materialGroup, vertexBuffer: draw.vertex, indexBuffer: draw.index,
      ...(usesUv1 ? { usesUv1: true, uv1VertexBuffer: draw.uv1Vertex, uv1VertexCount: draw.vertex.size / VERTEX_STRIDE } : {}),
      indexCount: draw.indexCount, doubleSided: draw.doubleSided,
    };
  });

type CompactLodPipelines = Awaited<ReturnType<typeof createStaticRendererInstancedLodPipelines>>;
type SourcePipelines = Pick<RendererLayouts, 'pipeline' | 'mirroredPipeline' | 'doubleSidedPipeline' | 'doubleSidedMirroredPipeline'>;

interface LodFrameOptions {
  readonly device: GPUDevice;
  readonly gpuLifetime: StaticRendererGpuLifetime;
  readonly canvas: HTMLCanvasElement;
  readonly layouts: RendererLayouts;
  readonly format: GPUTextureFormat;
  readonly sceneFormat: GPUTextureFormat;
  readonly sceneOwner: ReturnType<typeof createStaticRendererSceneOwner>;
  readonly diagnostics: StaticFrameDiagnosticsSink;
  readonly renderFrameInternal: RenderStaticColorFrame;
  readonly directionalShadowOptions?: TerraStaticGlbRendererOptions['directionalShadow'];
  readonly directionalShadowFilter?: TerraStaticGlbRendererOptions['directionalShadowFilter'];
  readonly gpuTimingOptions?: TerraStaticGlbRendererOptions['gpuTiming'];
  readonly gpuLodEnabled?: true;
  readonly gpuLodSelectedDepth?: true;
  readonly gpuLodPatchGiEnabled?: true;
  readonly gpuLodCompaction?: true;
  readonly normalOcclusionUv: boolean;
  readonly normalOcclusionUv1: boolean;
  readonly hdrEnabled: boolean;
  readonly maxGpuLodCpuSnapshotBytes: number;
  readonly maxSceneCpuBytes: number;
  readonly maxGpuLodBytes: number;
  readonly maxGpuLodDrawCount: number;
  readonly timingProfiler?: TerraDirectGpuTimingProfiler;
  readonly cpuProfiler?: StaticRendererCpuProfiler;
  readonly compactGiPipelines?: TerraCompactLodGiPipelines;
  readonly patchGiLayouts?: RendererPatchGiLayouts;
  readonly compactLodPipelines?: CompactLodPipelines;
  readonly boundedCompactLodPipelines?: CompactLodPipelines;
  readonly uv1CompactLodPipelines?: CompactLodPipelines;
  readonly uv1BoundedCompactLodPipelines?: CompactLodPipelines;
  readonly uv0LodPipelines?: SourcePipelines;
  readonly uv0BoundedLodPipelines?: SourcePipelines;
  directionalShadowResources?: TerraStaticDirectionalShadowResources;
  viewportSize(): { width: number; height: number };
  assertHdrViewport(width: number, height: number): void;
  assertReady(): void;
  isCurrent(): boolean;
  setGpuLodStatus(status: Omit<TerraStaticGlbRendererGpuLodStatus, 'workBudgetSourceOnlyPrimitiveCount'>): void;
  preparePatchGiShadowReceiver(resources: TerraStaticDirectionalShadowResources): Promise<StaticPatchGiShadowReceiver>;
  prepareLodGiResources(scene: ActiveScene, lod: TerraStaticGpuLodReady, maxGpuBytes: number, maxCpuBytes: number,
    compactGpuBytes: number, compactCpuBytes: number, isCurrent: () => boolean): Promise<StaticLodGiState>;
  prepareLodGiFrame(scene: ActiveScene, samples: PatchGiInputData['surfaceSamples'],
    provided: ReturnType<typeof snapshotTerraPatchGiPbrBridgeLightOptions>, explicitLights: boolean,
    isCurrent: () => boolean, lodGi?: StaticLodGiState, sun?: ReturnType<typeof snapshotStaticDirectionalLight>):
    Promise<TerraStaticRendererPatchGiLightsBinding>;
}

export function createStaticRendererLodFrame(options: LodFrameOptions) {
  const {
    device, gpuLifetime, canvas, layouts, format, sceneFormat, sceneOwner, diagnostics, renderFrameInternal, directionalShadowOptions,
    directionalShadowFilter, gpuTimingOptions, gpuLodEnabled, gpuLodSelectedDepth, gpuLodPatchGiEnabled, gpuLodCompaction,
    normalOcclusionUv, normalOcclusionUv1, hdrEnabled, maxGpuLodCpuSnapshotBytes, maxSceneCpuBytes, maxGpuLodBytes,
    maxGpuLodDrawCount, timingProfiler, cpuProfiler, compactGiPipelines, patchGiLayouts, compactLodPipelines,
    boundedCompactLodPipelines, uv1CompactLodPipelines, uv1BoundedCompactLodPipelines, uv0LodPipelines, uv0BoundedLodPipelines,
    viewportSize, assertHdrViewport, assertReady, preparePatchGiShadowReceiver, prepareLodGiResources, prepareLodGiFrame,
  } = options;
  let gpuLodFrameId = 0;

  const renderGpuLod = async (frame: TerraStaticGlbRendererGpuLodFrame, shadowLight?: { readonly direction: readonly [number, number, number]; readonly radiance: readonly [number, number, number] }, giRequest?: { readonly provided: ReturnType<typeof snapshotTerraPatchGiPbrBridgeLightOptions>; readonly explicitLights: boolean }) => {
    assertReady();
    if (shadowLight !== undefined && !directionalShadowOptions) throw new TerraStaticGlbRendererError('Directional shadow is opt-in; set directionalShadow');
    const combinedLight = shadowLight === undefined ? undefined : snapshotStaticDirectionalLight(shadowLight);
    if (!gpuLodEnabled) throw new TerraStaticGlbRendererError('GPU LOD is opt-in; set gpuLod: true');
    const { width, height } = viewportSize();
    assertHdrViewport(width, height);
    const viewportCurrent = () => {
      const current = viewportSize();
      return current.width === width && current.height === height;
    };
    if (width > device.limits.maxTextureDimension2D || height > device.limits.maxTextureDimension2D) {
      throw new TerraStaticGlbRendererError('Canvas size exceeds device.limits.maxTextureDimension2D');
    }
    const view = matrixF32(frame.viewFromWorld, 'viewFromWorld');
    const projection = matrixF32(frame.projectionFromView, 'projectionFromView');
    const cameraPosition = [
      finiteF32(frame.cameraPosition[0], 'cameraPosition[0]'),
      finiteF32(frame.cameraPosition[1], 'cameraPosition[1]'),
      finiteF32(frame.cameraPosition[2], 'cameraPosition[2]'),
    ] as const;
    const cameraInput = {
      timestampSeconds: frame.timestampSeconds, projectionFromView: projection, viewFromWorld: view,
      verticalFovRadians: frame.verticalFovRadians, viewportHeightPixels: height,
      nearPlane: frame.nearPlane, pixelTolerance: frame.pixelTolerance,
    };
    const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    const camera = snapshotViewerHiZLodFrame({
      ...cameraInput, worldMatrices: [identity], localSpheres: [{ center: [0, 0, 0], radius: 0 }],
    });
    const directFrame = { viewProjectionMatrix: camera.clipFromWorld, cameraPosition };
    let outcome: { readonly mode: 'gpu-indirect' | 'direct-fallback'; readonly reason: string | null; readonly occluderDepthMode?: 'selected-lod' | 'source-only' | 'disabled'; readonly compacted?: true; readonly shadowed?: true } | undefined;
    await sceneOwner.enqueue(async () => {
      assertReady();
      assertHdrViewport(width, height);
      const scene = sceneOwner.current;
      let sourceShadow: {
        encodeDepth(encoder: GPUCommandEncoder, timestampWrites?: GPURenderPassTimestampWrites): void;
        recordShadowedDirect(encoder: GPUCommandEncoder, cpuFrame?: StaticRendererCpuFrameTiming, binding?: TerraStaticRendererPatchGiLightsBinding): void;
      } | undefined;
      let shadowResources: TerraStaticDirectionalShadowResources | undefined;
      let giShadow: StaticPatchGiShadowReceiver | undefined;
      const fallback = async (reason: string): Promise<void> => {
        assertReady();
        assertHdrViewport(width, height);
        if (scene && sceneOwner.current !== scene) throw new TerraStaticGlbRendererError('Scene changed before LOD fallback');
        const binding = giRequest && scene
          ? await prepareLodGiFrame(scene, scene.patchGiInput!.surfaceSamples, giRequest.provided, giRequest.explicitLights, viewportCurrent, undefined, combinedLight)
          : undefined;
        assertReady(); assertHdrViewport(width, height);
        if (binding && (sceneOwner.current !== scene || !viewportCurrent())) throw new TerraStaticGlbRendererError('LOD GI fallback became stale');
        if (sourceShadow && scene) {
          const cpuFrame = cpuProfiler?.beginFrame();
          cpuFrame?.start('prepare');
          const encoder = device.createCommandEncoder({ label: 'Terra source shadow fallback' });
          sourceShadow.recordShadowedDirect(encoder, cpuFrame, binding);
          cpuFrame?.start('submit');
          device.queue.submit([encoder.finish()]);
          cpuFrame?.stop();
          const frameDiagnostics: StaticFrameDiagnostics = Object.freeze({ frameId: diagnostics.nextFrameId(), mode: 'directional-shadow', colorDrawCalls: scene.draws.length,
            sourceTriangleInstances: scene.sourceTriangleInstances, submittedTriangleInstances: scene.sourceTriangleInstances });
          diagnostics.publish(frameDiagnostics);
          cpuFrame?.publish(frameDiagnostics);
        } else if (binding) {
          renderFrameInternal(directFrame, { group: binding.bindGroup }, undefined, undefined, 'direct-fallback');
        } else {
          renderFrameInternal(directFrame, undefined, scene?.gltfLights?.packet, undefined, 'direct-fallback');
        }
        if (scene) {
          scene.gpuLodLastSample = undefined;
          scene.gpuLodSampleEpoch = (scene.gpuLodSampleEpoch ?? 0) + 1;
        }
        options.setGpuLodStatus({ state: 'fallback', reason });
        outcome = { mode: 'direct-fallback', reason, ...(sourceShadow ? { shadowed: true as const } : {}) };
      };
      if (!scene) {
        if (giRequest) throw new TerraStaticGlbRendererError('Patch GI is unavailable');
        await fallback('No active scene'); return;
      }
      if (giRequest && (!scene.patchGiInput || !scene.patchGiDraws)) throw new TerraStaticGlbRendererError(scene.patchGiReason ?? 'Patch GI is unavailable');
      if (giRequest && scene.worldOverrides.size) throw new TerraStaticGlbRendererError('LOD GI does not support instance world overrides');
      if (combinedLight) {
        if (!scene.draws.length || scene.quantized || scene.morphSkin || scene.animations?.length ||
            scene.worldOverrides.size || scene.hasBlend || gpuLodSelectedDepth ||
            scene.draws.some(draw => usesExtendedDirectMaterial(draw) || (draw.primitive.materialIndex !== undefined &&
                scene.parsed.materials[draw.primitive.materialIndex]?.alphaMode !== 'OPAQUE'))) {
          await fallback('Combined LOD and shadow supports static OPAQUE source geometry without overrides or selected depth'); return;
        }
        if (!scene.shadowCasters) {
          const caster = await createTerraStaticShadowCasters(device, {
            gpuLifetime,
            draws: scene.draws.map(draw => ({ primitive: draw.primitive, worldMatrix: draw.instance.node.worldMatrix, doubleSided: draw.doubleSided })),
            maxCpuBytes: directionalShadowOptions!.maxCasterBytes ?? 16 * 1024 * 1024,
            maxGpuBytes: directionalShadowOptions!.maxCasterBytes ?? 16 * 1024 * 1024,
            isCurrent: () => options.isCurrent() && sceneOwner.current === scene && scene.worldOverrides.size === 0,
          });
          try { assertReady(); } catch (error) { if (caster.state === 'ready') await caster.dispose(); throw error; }
          if (caster.state !== 'ready') { await fallback('Directional shadow setup failed: ' + caster.reason); return; }
          if (sceneOwner.current !== scene) { await caster.dispose(); throw new TerraStaticGlbRendererError('Scene changed during shadow setup'); }
          scene.shadowCasters = caster;
        }
        if (!options.directionalShadowResources) {
          let created: TerraStaticDirectionalShadowResources;
          try {
            created = await measureStaticRendererSetup(cpuProfiler, 'directional-shadow-pipelines', () => createTerraStaticDirectionalShadowResources(device, sceneFormat, directionalShadowOptions!.mapSize ?? 1024, {
              sceneBuffer: layouts.sceneBuffer, sceneBytes: SCENE_BYTES, shBuffer: layouts.shBuffer, shBytes: DIFFUSE_SH_BYTES,
              materialLayout: layouts.material, modelLayout: layouts.model, normalOcclusionUv, uv1: normalOcclusionUv1,
              receiverPlanePcf: directionalShadowFilter === 'receiver-plane-pcf', hdrLinear: hdrEnabled, comparisonFilter: directionalShadowOptions?.comparisonFilter,
              bakedSurfaceGi: directionalShadowOptions?.bakedSurfaceGi,
              blendFormat: hdrEnabled ? sceneFormat : (format + '-srgb') as GPUTextureFormat,
              ...(compactLodPipelines ? { compactModelLayout: compactLodPipelines.modelLayout } : {}),
            }));
          } catch (error) {
            assertReady(); await fallback('Directional shadow setup failed: ' + (error instanceof Error ? error.message : String(error))); return;
          }
          try { assertReady(); } catch (error) { created.destroy(); throw error; }
          options.directionalShadowResources = created;
        }
        assertReady();
        if (sceneOwner.current !== scene) throw new TerraStaticGlbRendererError('Scene changed during shadow setup');
        const resources = options.directionalShadowResources;
        if ((compactLodPipelines && !resources.compactPipelines) ||
            (normalOcclusionUv1 && (!resources.uv1Pipelines || (compactLodPipelines && !resources.uv1CompactPipelines)))) {
          await fallback('Directional shadow receiver pipeline is unavailable'); return;
        }
        if (giRequest) {
          try { giShadow = await preparePatchGiShadowReceiver(resources); }
          catch (error) {
            assertReady(); await fallback('Patch GI shadow receiver setup failed: ' + (error instanceof Error ? error.message : String(error))); return;
          }
        }
        let lightMatrix: Float32Array;
        try { lightMatrix = fitTerraStaticDirectionalShadow(scene.shadowCasters.center, scene.shadowCasters.radius, combinedLight.unit); }
        catch (error) { await fallback('Directional shadow bounds are unsupported: ' + (error instanceof Error ? error.message : String(error))); return; }
        const lightData = new Float32Array(24);
        lightData.set(lightMatrix, 0); lightData.set(combinedLight.unit, 16); lightData.set(combinedLight.radiance, 20);
        device.queue.writeBuffer(resources.lightBuffer, 0, lightData);
        const caster = scene.shadowCasters;
        const encodeDepth = (encoder: GPUCommandEncoder, timestampWrites?: GPURenderPassTimestampWrites) => resources.map.encodeCasters(encoder, caster.vertexBuffer, caster.vertexCount, lightMatrix, timestampWrites, caster.drawRanges);
        const recordShadowedDirect = (encoder: GPUCommandEncoder, cpuFrame?: StaticRendererCpuFrameTiming, binding?: TerraStaticRendererPatchGiLightsBinding) => {
          cpuFrame?.start('shadow');
          encodeDepth(encoder);
          if (binding) {
            renderFrameInternal(directFrame, { group: binding.bindGroup, shadow: giShadow }, undefined, { encoder, cpuFrame });
            return;
          }
          renderFrameInternal(directFrame, undefined, undefined, { encoder, cpuFrame, recordDraws: pass => {
            pass.setBindGroup(0, resources.sceneGroup); pass.setBindGroup(3, resources.shadowGroup);
            for (const draw of scene.draws) {
              const model = matrixF32(draw.instance.node.worldMatrix, 'mesh instance worldMatrix');
              const packed = packModel(model); device.queue.writeBuffer(draw.modelBuffer, 0, packed.buffer, packed.byteOffset, packed.byteLength);
              const pipelines = normalOcclusionUv1 ? resources.uv1Pipelines! : resources.pipelines;
              pass.setPipeline(pipelines[(draw.doubleSided ? 2 : 0) + (determinant3x3(model) < 0 ? 1 : 0)]!);
              pass.setBindGroup(1, draw.materialGroup); pass.setBindGroup(2, draw.modelGroup);
              pass.setVertexBuffer(0, draw.vertex);
              if (normalOcclusionUv1) {
                if (!draw.uv1Vertex) throw new TerraStaticGlbRendererError('Source shadow UV1 stream is unavailable');
                pass.setVertexBuffer(1, draw.uv1Vertex);
              }
              pass.setIndexBuffer(draw.index, 'uint32'); pass.drawIndexed(draw.indexCount, 1, 0, 0, 0);
            }
          } });
        };
        shadowResources = resources;
        sourceShadow = { encodeDepth, recordShadowedDirect };
      }
      if (giRequest && scene.draws.some(draw => Object.hasOwn(draw.primitive.attributes, 'COLOR_0'))) {
        await fallback('LOD GI does not support vertex color'); return;
      }
      if (normalOcclusionUv1 && scene.draws.some(draw => {
        const index = draw.primitive.materialIndex;
        const material = index === undefined ? scene.materialDescriptors.defaultMaterial : scene.materialDescriptors.materials[index];
        if (!material) return true;
        const { baseColor, normal, occlusion, metallicRoughness, emissive } = material.textures;
        return (baseColor !== null && baseColor.texCoord !== 0 && baseColor.texCoord !== 1) ||
          (occlusion !== null && occlusion.texCoord !== 0 && occlusion.texCoord !== 1) ||
          (normal !== null && normal.texCoord !== 0 && normal.texCoord !== 1) ||
          (metallicRoughness !== null && metallicRoughness.texCoord !== 0) ||
          (emissive !== null && emissive.texCoord !== 0);
      })) { await fallback('GPU LOD does not support this TEXCOORD_1 material combination'); return; }
      if (sourceShadow && !giRequest && scene.source.kind === 'gltf' && scene.gltfLights) { await fallback('Combined GPU LOD and directional shadow does not support imported glTF lights'); return; }
      // Shadow receivers bind the shadow map at group 3 and use the explicit
      // directional light. A programmatic scene packet applies only without it.
      const lodLightPacket = sourceShadow || giRequest ? undefined : scene.gltfLights?.packet;
      if (lodLightPacket && (!layouts.directLighting || (compactLodPipelines && !boundedCompactLodPipelines))) {
        await fallback('GPU LOD bounded-light pipeline is unavailable'); return;
      }
      if (!viewportCurrent()) { await fallback('Viewport changed before GPU LOD frame'); return; }
      const perspectiveReason = gpuLodPerspectiveReason(projection, width, height, cameraInput.verticalFovRadians, cameraInput.nearPlane);
      if (perspectiveReason) { await fallback(perspectiveReason); return; }
      const conservativeScale = Math.max(projection[5]!, projection[0]! * width / height);
      const selectorCameraInput = {
        ...cameraInput,
        verticalFovRadians: Math.min(cameraInput.verticalFovRadians, 2 * Math.atan(1 / conservativeScale)) * 0.99999,
        nearPlane: Math.max(cameraInput.nearPlane, projection[14]! / projection[10]!) * 1.00001,
      };
      if (scene.morphSkin) { await fallback('GPU LOD does not support morph+skin scenes'); return; }
      if (scene.animations?.length) { await fallback('GPU LOD does not support animated scenes'); return; }
      if (scene.hasBlend) { await fallback('GPU LOD does not support selected BLEND materials'); return; }
      if (scene.draws.some(draw => draw.primitive.materialIndex !== undefined &&
          scene.parsed.materials[draw.primitive.materialIndex]?.alphaMode === 'MASK')) {
        await fallback('GPU LOD does not support selected MASK materials'); return;
      }
      if (scene.draws.some(usesExtendedDirectMaterial)) {
        await fallback('GPU LOD does not support extension material draws'); return;
      }
      if (canvas.width !== width) canvas.width = width;
      if (canvas.height !== height) canvas.height = height;
      if (scene.gpuLod && (scene.gpuLodViewport?.[0] !== width || scene.gpuLodViewport?.[1] !== height)) {
        await scene.gpuLodReadbackTask;
        assertReady();
        await scene.gpuLod.dispose();
        assertReady();
        if (sceneOwner.current !== scene) throw new TerraStaticGlbRendererError('Scene changed during LOD retirement');
        scene.gpuLod = undefined;
        scene.gpuLodGi = undefined;
        scene.gpuLodViewport = undefined;
        scene.gpuLodLastSample = undefined;
      }
      const draws = gpuLodDraws(scene);
      if (scene.gpuLod && scene.gpuLod.validateCurrent(draws)) {
        await scene.gpuLodReadbackTask;
        assertReady();
        await scene.gpuLod.dispose();
        assertReady();
        if (sceneOwner.current !== scene) throw new TerraStaticGlbRendererError('Scene changed during LOD retirement');
        scene.gpuLod = undefined;
        scene.gpuLodGi = undefined;
        scene.gpuLodViewport = undefined;
        scene.gpuLodLastSample = undefined;
      }
      if (scene.gpuLodFailure?.width === width && scene.gpuLodFailure.height === height) {
        await fallback(scene.gpuLodFailure.reason);
        return;
      }
      scene.gpuLodFailure = undefined;
      const sourceSampleCount = scene.patchGiInput?.surfaceSamples.length ?? 0;
      const maxExtraSamples = gpuLodPatchGiEnabled ? Math.max(0, 128 - sourceSampleCount) : 0;
      const lodGiGpuReserve = maxExtraSamples * 216;
      // Compact GI coexists with the legacy GI source/reduced streams until retirement.
      // Every group-level instance consumes at least one of the 128 samples.
      const compactGiGpuReserve = gpuLodPatchGiEnabled && gpuLodCompaction ? 128 * (216 + 4) : 0;
      const compactGiCpuReserve = gpuLodPatchGiEnabled && gpuLodCompaction ? 128 * (216 + 4 + 128 + 64) : 0;
      // Include bounded source draw identity/matrix maps as well as expanded
      // reduced streams; source draw count cannot exceed its sample count.
      const lodGiCpuReserve = maxExtraSamples * (216 + 256 + 128) + sourceSampleCount * 256;
      const sceneCpuReservation = scene.source.kind === 'programmatic' ? scene.source.cpuReservation : scene.cpuReservation;
      const cpuAvailable = gpuLodPatchGiEnabled ? Math.min(maxGpuLodCpuSnapshotBytes, maxSceneCpuBytes - (sceneCpuReservation ?? maxSceneCpuBytes)) : maxGpuLodCpuSnapshotBytes;
      const lodGpuBudget = maxGpuLodBytes - lodGiGpuReserve - compactGiGpuReserve;
      const lodCpuBudget = cpuAvailable - lodGiCpuReserve - compactGiCpuReserve;
      if (lodGpuBudget <= 0 || lodCpuBudget <= 0) { await fallback('LOD GI resource reserve exceeds configured budget'); return; }
      if (!scene.gpuLod) {
        const generation = diagnostics.generation;
        options.setGpuLodStatus({ state: 'preparing', reason: null });
        const built = await measureStaticRendererSetup(cpuProfiler, 'lod-scene', () => createTerraStaticRendererGpuLodScene(device, {
          gpuLifetime,
          parsed: scene.parsed, materials: scene.materialDescriptors, draws,
          width, height, initialClipFromWorld: camera.clipFromWorld, sceneGeneration: generation,
          maxGpuBytes: lodGpuBudget, maxDrawItems: maxGpuLodDrawCount,
          ...(scene.source.kind === 'programmatic' ? { trustedProgrammaticGeometry: true as const } : {}),
          ...(gpuLodPatchGiEnabled ? { giReducedLevels:true as const, maxGpuLodCpuSnapshotBytes:lodCpuBudget } : {}),
          ...(compactLodPipelines ? {
            compactModelLayout: compactLodPipelines.modelLayout,
            maxGpuLodCpuSnapshotBytes: gpuLodPatchGiEnabled ? lodCpuBudget : maxGpuLodCpuSnapshotBytes,
            compactModelRecord: (draw: TerraStaticGpuLodSourceDraw) => packModel(matrixF32(draw.effectiveWorldMatrix ?? draw.node.worldMatrix, 'compact LOD model')),
          } : {}),
          isCurrent: () => options.isCurrent() && sceneOwner.current === scene &&
            diagnostics.generation === generation && canvas.width === width && canvas.height === height && viewportCurrent(),
        }));
        if (!options.isCurrent() || sceneOwner.current !== scene || diagnostics.generation !== generation ||
            canvas.width !== width || canvas.height !== height || !viewportCurrent()) {
          if (built.state === 'ready') await built.dispose();
          assertReady();
          await fallback('GPU LOD candidate became stale');
          return;
        }
        if (built.state !== 'ready') {
          scene.gpuLodFailure = { width, height, reason: built.reason,
            workBudgetSourceOnlyPrimitiveCount: built.workBudgetSourceOnlyPrimitiveCount };
          await fallback(built.reason);
          return;
        }
        scene.gpuLod = built;
        scene.gpuLodViewport = [width, height];
      }
      if (!viewportCurrent()) { await fallback('Viewport changed during GPU LOD preparation'); return; }
      let lod = scene.gpuLod;
      let lodGi = giRequest ? scene.gpuLodGi : undefined;
      if (giRequest && !lodGi) {
        try {
          await scene.gpuLodReadbackTask;
          assertReady();
          if (sceneOwner.current !== scene || !viewportCurrent() || scene.gpuLod !== lod) throw new TerraStaticGlbRendererError('LOD GI owner became stale');
          const original = lod;
          lodGi = await prepareLodGiResources(scene, original, lodGiGpuReserve, lodGiCpuReserve,
            compactGiGpuReserve, compactGiCpuReserve, () => options.isCurrent() && sceneOwner.current === scene && scene.gpuLod === original && viewportCurrent());
          assertReady();
          if (sceneOwner.current !== scene || scene.gpuLod !== original || !viewportCurrent()) {
            await lodGi.compact?.resources.dispose(); await lodGi.resources.dispose(); throw new TerraStaticGlbRendererError('LOD GI owner became stale');
          }
          const state = lodGi;
          let disposePromise: Promise<void> | undefined;
          lod = Object.freeze({ ...original, dispose: () => {
            if (!disposePromise) disposePromise = (async () => {
              await state.compact?.resources.dispose(); await state.resources.dispose(); state.binding?.dispose(); await original.dispose();
            })();
            return disposePromise;
          } });
          scene.gpuLod = lod;
          scene.gpuLodGi = state;
        } catch (error) {
          assertReady();
          if (sceneOwner.current !== scene || !viewportCurrent()) throw error;
          await fallback('LOD GI setup failed: ' + (error instanceof Error ? error.message : String(error)));
          return;
        }
      }
      const giBinding = giRequest && lodGi
        ? await prepareLodGiFrame(scene, lodGi.surfaceSamples, giRequest.provided, giRequest.explicitLights, viewportCurrent, lodGi, combinedLight)
        : undefined;
      const sceneDrawSet = new Set(scene.draws);
      const frameId = ++gpuLodFrameId;
      const sampleEpoch = scene.gpuLodSampleEpoch ?? 0;
      const capture = !scene.gpuLodReadbackOwner && frameId % 30 === 0;
      const readbacks: GPUBuffer[] = [];
      let encodedToken = 0;
      let encodedColorDrawCalls = 0;
      const timingGeneration = diagnostics.generation;
      const lodTiming = !giRequest && frameId % (gpuTimingOptions?.sampleEvery ?? 30) === 0
        ? timingProfiler?.beginLod(lod.owner.groupCount, () => ({ frameId: encodedToken, generation: timingGeneration }),
            !!gpuTimingOptions?.coverage, !!compactLodPipelines,
            gpuTimingOptions?.coverage === 'lod-passes-and-shadow' && !!sourceShadow) : undefined;
      assertHdrViewport(width, height);
      const cpuFrame = cpuProfiler?.beginFrame();
      const result = await lod.owner.renderFrame({
        frameId, cpuTiming: cpuFrame, ...(lodTiming ? { timing: lodTiming } : {}), ...(lodLightPacket ? { boundedPunctualLights: true as const } : {}), viewportWidthPixels: width, viewportHeightPixels: height,
        sceneIdentity: scene.parsed, sceneGeneration: diagnostics.generation,
        gate: {
          enabled: true, directPath: true, staticScene: true, opaqueMaterials: true,
          animationActive: false, skinActive: false, morphActive: false, ssaoActive: false,
          shadowsActive: !!sourceShadow, punctualLightsActive: !!lodLightPacket, clusterActive: false,
          compactActive: false, sourceBuffersStable: true,
        },
        ...(sourceShadow ? { sourceShadow: { encodeDepth: sourceShadow.encodeDepth, recordShadowedDirect: (encoder: GPUCommandEncoder) => {
          sourceShadow!.recordShadowedDirect(encoder, cpuFrame, giBinding);
          encodedColorDrawCalls = scene.draws.length; encodedToken = diagnostics.nextFrameId();
        } } } : {}),
        snapshot: selectorCameraInput,
        ...(gpuLodSelectedDepth ? { selectedLodDepthClipFromWorld: camera.clipFromWorld } : {}),
        depthDraws: lod.adapter.buildInput.depthDraws,
        recordDirect: encoder => {
          renderFrameInternal(directFrame, giBinding ? { group:giBinding.bindGroup } : undefined, lodLightPacket, { encoder, cpuFrame });
          encodedColorDrawCalls = scene.draws.length;
          encodedToken = diagnostics.nextFrameId();
        },
        ...(compactLodPipelines ? { recordCompacted: (encoder, groups, buckets, snapshot) => {
          if (!lod.compactBindings || lod.compactBindings.length !== buckets.length) throw new TerraStaticGlbRendererError('Compact LOD bindings changed');
          encodedColorDrawCalls = buckets.length;
          const lodFrame = { viewProjectionMatrix: snapshot.clipFromWorld, cameraPosition };
          renderFrameInternal(lodFrame, undefined, lodLightPacket, {
            encoder, cpuFrame, ...(giBinding ? { giRendering:true as const } : {}), ...(lodTiming ? { timestampWrites: lodTiming.colorTimestampWrites } : {}),
            recordDraws: pass => {
              if (giShadow) pass.setBindGroup(0, giShadow.sceneGroup);
              else if (shadowResources) { pass.setBindGroup(0, shadowResources.sceneGroup); pass.setBindGroup(3, shadowResources.shadowGroup); }
              if (giBinding) pass.setBindGroup(3, giBinding.bindGroup);
              for (let index = 0; index < buckets.length; index++) {
                const bucket = buckets[index]!;
                const group = groups[bucket.groupIndex];
                const source = lod.drawsByGroup[bucket.groupIndex]?.[0];
                const draw = source?.identity as DrawPrimitive | undefined;
                const level = group?.levels[bucket.levelIndex];
                if (!draw || !sceneDrawSet.has(draw) || !group || !level || !lod.compactBindings![index]) {
                  throw new TerraStaticGlbRendererError('Compact LOD group mapping changed');
                }
                const doubleSided = lod.adapter.groupDoubleSided[bucket.groupIndex];
                if (typeof doubleSided !== 'boolean' || draw.doubleSided !== doubleSided) {
                  throw new TerraStaticGlbRendererError('Compact LOD group sidedness changed');
                }
                const usesUv1 = lod.adapter.groupUsesUv1[bucket.groupIndex];
                if (typeof usesUv1 !== 'boolean') throw new TerraStaticGlbRendererError('Compact LOD UV1 group metadata changed');
                const compactPipelines = usesUv1
                  ? (lodLightPacket ? uv1BoundedCompactLodPipelines : uv1CompactLodPipelines)
                  : (lodLightPacket ? boundedCompactLodPipelines : compactLodPipelines);
                if (!compactPipelines || (usesUv1 && !level.uv1VertexBuffer)) throw new TerraStaticGlbRendererError('Compact LOD UV1 stream or pipeline is unavailable');
                const shadowPipelines = usesUv1 ? shadowResources?.uv1CompactPipelines : shadowResources?.compactPipelines;
                if (shadowResources && !shadowPipelines) throw new TerraStaticGlbRendererError('Compact LOD shadow receiver is unavailable');
                const giLevel = giBinding ? lodGi?.compact?.resources.levels.find(value =>
                  value.groupIndex === bucket.groupIndex && value.levelIndex === bucket.levelIndex) : undefined;
                const giPipelines = giShadow?.compactPipelines ?? compactGiPipelines;
                if (giBinding && (!giLevel || !lodGi?.compact?.bindings[index] || !giPipelines || doubleSided || usesUv1 ||
                    giLevel.indexCount !== level.indexCount)) throw new TerraStaticGlbRendererError('Compact GI level mapping changed');
                pass.setPipeline(giBinding ? (bucket.winding === 'cw' ? giPipelines!.mirrored : giPipelines!.normal) :
                  shadowResources ? shadowPipelines![(doubleSided ? 2 : 0) + (bucket.winding === 'cw' ? 1 : 0)]! :
                  doubleSided ? (bucket.winding === 'cw' ? compactPipelines.doubleSidedMirrored : compactPipelines.doubleSided) :
                  (bucket.winding === 'cw' ? compactPipelines.mirrored : compactPipelines.normal));
                pass.setBindGroup(1, draw.materialGroup);
                pass.setBindGroup(2, giBinding ? lodGi!.compact!.bindings[index]! : lod.compactBindings![index]!);
                pass.setVertexBuffer(0, giLevel?.vertex ?? level.vertexBuffer);
                if (giLevel) pass.setVertexBuffer(1, giLevel.localFaceIds);
                else if (usesUv1) pass.setVertexBuffer(1, level.uv1VertexBuffer!);
                pass.setIndexBuffer(giLevel?.index ?? level.indexBuffer, level.indexFormat);
                pass.drawIndexedIndirect(bucket.commandsBuffer, bucket.commandByteOffset);
              }
            },
          });
          encodedToken = diagnostics.nextFrameId();
          if (capture) {
            try {
              for (let groupIndex = 0; groupIndex < groups.length; groupIndex++) {
                const groupBuckets = buckets.filter(bucket => bucket.groupIndex === groupIndex);
                const group = groups[groupIndex]!;
                const first = groupBuckets[0];
                if (!first || first.commandByteOffset !== 0 || groupBuckets.length !== 2 * group.levels.length ||
                    groupBuckets.some((bucket, index) => bucket.commandsBuffer !== first.commandsBuffer || bucket.commandByteOffset !== index * 20)) {
                  throw new TerraStaticGlbRendererError('Compact LOD readback layout changed');
                }
                readbacks.push(device.createBuffer({ size: groupBuckets.length * 20, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }));
              }
            } catch {
              for (const buffer of readbacks) buffer.destroy();
              readbacks.length = 0;
            }
            for (let groupIndex = 0; groupIndex < readbacks.length; groupIndex++) {
              const first = buckets.find(bucket => bucket.groupIndex === groupIndex)!;
              encoder.copyBufferToBuffer(first.commandsBuffer, 0, readbacks[groupIndex]!, 0, readbacks[groupIndex]!.size);
            }
          }
        } } : {}),
        recordIndirect: (encoder, groups, snapshot) => {
          encodedColorDrawCalls = groups.reduce((sum, group) => sum + group.instances.length * group.levels.length, 0);
          const lodFrame = { viewProjectionMatrix: snapshot.clipFromWorld, cameraPosition };
          renderFrameInternal(lodFrame, undefined, lodLightPacket, {
            encoder, cpuFrame, ...(giBinding ? { giRendering:true as const } : {}), ...(lodTiming ? { timestampWrites: lodTiming.colorTimestampWrites } : {}),
            recordDraws: pass => {
              if (giShadow) pass.setBindGroup(0, giShadow.sceneGroup);
              else if (shadowResources) { pass.setBindGroup(0, shadowResources.sceneGroup); pass.setBindGroup(3, shadowResources.shadowGroup); }
              if (giBinding) { if (!patchGiLayouts) throw new TerraStaticGlbRendererError('LOD GI pipeline is unavailable'); pass.setBindGroup(3, giBinding.bindGroup); }
              for (let groupIndex = 0; groupIndex < groups.length; groupIndex += 1) {
                const group = groups[groupIndex]!;
                for (let instanceIndex = 0; instanceIndex < group.instances.length; instanceIndex += 1) {
                  const source = lod.drawsByGroup[groupIndex]?.[instanceIndex];
                  const draw = source?.identity as DrawPrimitive | undefined;
                  if (!draw || !source || !sceneDrawSet.has(draw)) throw new TerraStaticGlbRendererError('GPU LOD draw mapping changed');
                  const model = matrixF32(source.effectiveWorldMatrix ?? draw.instance.node.worldMatrix, 'mesh instance worldMatrix');
                  const packed = packModel(model);
                  device.queue.writeBuffer(draw.modelBuffer, 0, packed.buffer, packed.byteOffset, packed.byteLength);
                  const mirrored = determinant3x3(model) < 0;
                  const usesUv1 = lod.adapter.groupUsesUv1[groupIndex];
                  if (typeof usesUv1 !== 'boolean') throw new TerraStaticGlbRendererError('LOD UV1 group metadata changed');
                  const lightPipelines = normalOcclusionUv1 && !usesUv1
                    ? (lodLightPacket ? uv0BoundedLodPipelines! : uv0LodPipelines!)
                    : (lodLightPacket ? layouts.directLighting! : layouts);
                  const shadowPipelines = usesUv1 ? shadowResources?.uv1Pipelines : shadowResources?.pipelines;
                  if (shadowResources && !shadowPipelines) throw new TerraStaticGlbRendererError('LOD shadow receiver is unavailable');
                  const giPipelines = giShadow?.pipelines ?? patchGiLayouts;
                  pass.setPipeline(giBinding ? (mirrored ? giPipelines!.mirroredPipeline : giPipelines!.pipeline) :
                    shadowResources ? shadowPipelines![(draw.doubleSided ? 2 : 0) + (mirrored ? 1 : 0)]! :
                    draw.doubleSided ? (mirrored ? lightPipelines.doubleSidedMirroredPipeline : lightPipelines.doubleSidedPipeline) :
                    (mirrored ? lightPipelines.mirroredPipeline : lightPipelines.pipeline));
                  pass.setBindGroup(1, draw.materialGroup);
                  pass.setBindGroup(2, draw.modelGroup);
                  for (let levelIndex = 0; levelIndex < group.levels.length; levelIndex += 1) {
                    const level = group.levels[levelIndex]!;
                    if (giBinding && lodGi) {
                      const giDraw = levelIndex === 0 ? lodGi.sourceDraws.get(draw) : levelIndex === 1 ? lodGi.reducedDraws.get(draw) : undefined;
                      const giIndexCount = giDraw && ('raster' in giDraw ? giDraw.raster.indices.length : giDraw.indexCount);
                      if (!giDraw || giIndexCount !== level.indexCount) throw new TerraStaticGlbRendererError('LOD GI level mapping changed');
                      pass.setVertexBuffer(0, giDraw.vertex); pass.setVertexBuffer(1, giDraw.patchIds);
                      pass.setIndexBuffer(giDraw.index, 'uint32');
                    } else {
                      pass.setVertexBuffer(0, level.vertexBuffer);
                      if (usesUv1) {
                        if (!level.uv1VertexBuffer) throw new TerraStaticGlbRendererError('LOD UV1 level stream is unavailable');
                        pass.setVertexBuffer(1, level.uv1VertexBuffer);
                      }
                      pass.setIndexBuffer(level.indexBuffer, level.indexFormat);
                    }
                    pass.drawIndexedIndirect(group.commandsBuffer, group.getByteOffset(instanceIndex, levelIndex));
                  }
                }
              }
            },
          });
          encodedToken = diagnostics.nextFrameId();
          if (capture) {
            try {
              for (const group of groups) {
                const size = group.instances.length * group.levels.length * 20;
                readbacks.push(device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }));
              }
            } catch {
              for (const buffer of readbacks) buffer.destroy();
              readbacks.length = 0;
            }
            for (let index = 0; index < readbacks.length; index += 1) {
              const group = groups[index]!;
              encoder.copyBufferToBuffer(group.commandsBuffer, group.commandByteOffset, readbacks[index]!, 0, readbacks[index]!.size);
            }
          }
        },
      });
      if (result.mode !== 'gpu-indirect') {
        for (const buffer of readbacks) buffer.destroy();
      } else if (readbacks.length) {
        scene.gpuLodReadbackOwner = lod;
        scene.gpuLodReadbackTask = (async () => {
          try {
            await result.completion;
            const bytes = await Promise.all(readbacks.map(async buffer => {
              await buffer.mapAsync(GPUMapMode.READ);
              const copy = buffer.getMappedRange().slice(0);
              buffer.unmap();
              return copy;
            }));
            if (sceneOwner.current === scene && scene.gpuLod === lod && (scene.gpuLodSampleEpoch ?? 0) === sampleEpoch) {
              const sample = lod.owner.publishReadback(frameId, lod.owner.sceneGeneration, bytes);
              if (sample.state === 'available') scene.gpuLodLastSample = sample;
            }
          } catch { /* Diagnostics do not affect rendering. */ }
          finally {
            for (const buffer of readbacks) buffer.destroy();
            if (scene.gpuLodReadbackOwner === lod) scene.gpuLodReadbackOwner = undefined;
          }
        })();
      }
      if (result.mode === 'unavailable') throw new TerraStaticGlbRendererError('GPU LOD unavailable: ' + result.reason);
      if (encodedToken === diagnostics.currentFrameId && sceneOwner.current === scene && options.isCurrent()) {
        const frameDiagnostics: StaticFrameDiagnostics = Object.freeze({
          frameId: encodedToken,
          mode: sourceShadow && result.mode === 'direct-fallback' ? 'directional-shadow' : result.mode,
          colorDrawCalls: encodedColorDrawCalls,
          sourceTriangleInstances: scene.sourceTriangleInstances,
          submittedTriangleInstances: result.mode === 'direct-fallback' ? scene.sourceTriangleInstances : null,
        });
        diagnostics.publish(frameDiagnostics);
        cpuFrame?.publish(frameDiagnostics);
      }
      const reason = result.mode === 'direct-fallback' ? result.reason : null;
      if (reason) {
        scene.gpuLodLastSample = undefined;
        scene.gpuLodSampleEpoch = (scene.gpuLodSampleEpoch ?? 0) + 1;
      }
      options.setGpuLodStatus(result.mode === 'gpu-indirect' ? { state: 'ready', reason: 'Hi-Z occlusion is disabled; GPU LOD remains active' } : { state: 'fallback', reason });
      outcome = result.mode === 'gpu-indirect'
        ? { mode: result.mode, reason, occluderDepthMode: result.occluderDepthMode, ...(compactLodPipelines ? { compacted: true as const } : {}), ...(sourceShadow ? { shadowed: true as const } : {}) }
        : { mode: result.mode, reason, ...(sourceShadow ? { shadowed: true as const } : {}) };
    });
    return outcome!;
  };

  return renderGpuLod;
}
