import type { StaticBlendPipelineSet } from './static-renderer-blend-pipelines.ts';
import type { TerraStaticDirectionalShadowResources } from './static-renderer-directional-shadow.ts';
import { flushProgrammaticModels, orderedSceneDraws, prepareDrawModel, worldTileOffset } from './static-renderer-draw-model.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
import type { TerraStaticHdrTarget } from './static-renderer-hdr-target.ts';
import type { createTerraStaticMixedShadowResources } from './static-renderer-mixed-shadow.ts';
import type { StaticDrawScene, DrawPrimitive, RendererLayouts } from './static-renderer-state.ts';
import { TERRA_VIEWER_TRANSMISSION_BINDINGS as transmissionBindings } from '../../viewer/materials/viewer-transmission-shader.ts';
import type { ViewerHiZLodSceneIndirectDrawGroup } from '../../viewer/geometry/viewer-hiz-lod-scene-owner.ts';

interface DirectDrawOptions {
  readonly encoder: GPUCommandEncoder;
  readonly pass: GPURenderPassEncoder;
  readonly scenes: readonly { scene: StaticDrawScene; origin?: readonly [number, number, number] }[];
  readonly viewProjection: Float32Array;
  readonly frameOrigin?: readonly [number, number, number];
  readonly layouts: RendererLayouts;
  readonly linearBlend?: { standard: StaticBlendPipelineSet; bounded?: StaticBlendPipelineSet };
  readonly boundedLighting: boolean;
  readonly glassScene: boolean;
  readonly mixedShadows?: Awaited<ReturnType<typeof createTerraStaticMixedShadowResources>>;
  readonly worldShadow?: TerraStaticDirectionalShadowResources;
  readonly preparedModels?: Map<DrawPrimitive, boolean>;
  readonly hdrTarget?: TerraStaticHdrTarget;
  readonly depthView: GPUTextureView;
  readonly width: number;
  readonly height: number;
  readonly worldSurfaceDraws?: ReadonlyMap<StaticDrawScene, {
    readonly source: ReadonlyMap<DrawPrimitive, GPUBuffer>;
    readonly reduced?: ReadonlyMap<DrawPrimitive, readonly GPUBuffer[]>;
  }>;
  readonly lodDraws?: ReadonlyMap<DrawPrimitive, { group: ViewerHiZLodSceneIndirectDrawGroup; instance: number }>;
}

export function createStaticDirectDrawRecorder(device: GPUDevice) {
  const transmissionBackgrounds = new WeakMap<GPUTexture, GPUBindGroup>();
  const boundedTransmissionBackgrounds = new WeakMap<GPUTexture, GPUBindGroup>();
  const mixedTransmissionBackgrounds = new WeakMap<GPUTexture, GPUBindGroup>();

  return function recordDirectDraws({
    encoder, pass, scenes, viewProjection, frameOrigin, layouts, linearBlend, boundedLighting,
    glassScene, mixedShadows, worldShadow, preparedModels, hdrTarget, depthView, width, height, worldSurfaceDraws, lodDraws,
  }: DirectDrawOptions): GPURenderPassEncoder {
    for (const { scene: drawScene, origin } of scenes) {
      flushProgrammaticModels(device, drawScene.instancePool);
      const offset = origin && worldTileOffset(origin, frameOrigin);
      const ordered = orderedSceneDraws(drawScene, viewProjection);
      const drawOrder = glassScene ? [
        ...ordered.filter(draw => !draw.transmission?.refractive && !draw.blend),
        ...ordered.filter(draw => draw.transmission?.refractive),
        ...ordered.filter(draw => draw.blend),
      ] : ordered;
      let snapshotCopied = false;
      const surfaceDraws = worldSurfaceDraws?.get(drawScene);
      for (const draw of drawOrder) {
        const surfaceCoefficients = surfaceDraws?.source.get(draw);
        const glass = layouts.transmission;
        const glassVariant = mixedShadows ? mixedShadows.transmission : boundedLighting ? glass?.bounded : glass;
        if (draw.transmission) {
          const snapshot = hdrTarget?.opaqueSnapshot;
          if (!glass || !glassVariant || !hdrTarget || !snapshot) throw new TerraStaticGlbRendererError('Transmission pipeline or HDR snapshot is unavailable');
          if (draw.transmission.refractive && !snapshotCopied) {
            pass.end();
            encoder.copyTextureToTexture({ texture: hdrTarget.texture }, { texture: snapshot }, [width, height]);
            pass = encoder.beginRenderPass({
              label: 'Terra static transmission and blended color',
              colorAttachments: [{ view: hdrTarget.view, loadOp: 'load', storeOp: 'store' }],
              depthStencilAttachment: { view: depthView, depthLoadOp: 'load', depthStoreOp: 'store' },
            });
            pass.setBindGroup(0, mixedShadows?.sceneGroup ?? layouts.sceneGroup);
            snapshotCopied = true;
          }
          const backgrounds = mixedShadows ? mixedTransmissionBackgrounds : boundedLighting ? boundedTransmissionBackgrounds : transmissionBackgrounds;
          let backgroundGroup = backgrounds.get(snapshot);
          if (!backgroundGroup) {
            const view = snapshot.createView();
            if (mixedShadows) {
              backgroundGroup = mixedShadows.transmission!.createBackgroundGroup(view, layouts.sampler);
            } else {
              const entries: GPUBindGroupEntry[] = [];
              if (boundedLighting) entries.push({ binding: 0, resource: { buffer: layouts.directLighting!.buffer } });
              const offset = boundedLighting ? 1 : 0;
              entries.push(
                { binding: transmissionBindings.backgroundTexture + offset, resource: view },
                { binding: transmissionBindings.backgroundSampler + offset, resource: layouts.sampler },
              );
              backgroundGroup = device.createBindGroup({
                label: 'Terra static transmission background',
                layout: boundedLighting ? glass.bounded!.background : glass.background,
                entries,
              });
            }
            backgrounds.set(snapshot, backgroundGroup);
          }
          pass.setBindGroup(3, backgroundGroup);
        } else if (mixedShadows) {
          pass.setBindGroup(3, mixedShadows.shadowGroup);
        } else if (glassScene && boundedLighting) {
          pass.setBindGroup(3, layouts.directLighting!.group);
        }
        const mirrored = prepareDrawModel(device, drawScene, draw, offset, preparedModels);
        const clearcoatPipelineSet = draw.usesIorClearcoatPipeline ? layouts.iorClearcoat : undefined;
        const specularPipelineSet = draw.usesIorSpecularPipeline ? layouts.iorSpecular : undefined;
        const combinedPipelineSet = draw.usesIorSpecularClearcoatPipeline ? layouts.iorSpecularClearcoat : undefined;
        if (draw.usesIorClearcoatPipeline && !clearcoatPipelineSet) throw new TerraStaticGlbRendererError('IOR+clearcoat pipeline is unavailable');
        if (draw.usesIorSpecularPipeline && !specularPipelineSet) throw new TerraStaticGlbRendererError('IOR+specular pipeline is unavailable');
        if (draw.usesIorSpecularClearcoatPipeline && !combinedPipelineSet) throw new TerraStaticGlbRendererError('IOR+specular+clearcoat pipeline is unavailable');
        const sheenPipelineSet = draw.usesSheenPipeline ? layouts.sheen : undefined;
        if (draw.usesSheenPipeline && !sheenPipelineSet) throw new TerraStaticGlbRendererError('Sheen pipeline is unavailable');
        const layeredPipelineSet = draw.usesLayeredPipeline ? layouts.layered : undefined;
        if (draw.usesLayeredPipeline && !layeredPipelineSet) throw new TerraStaticGlbRendererError('Layered material pipeline is unavailable');
        const mappedPipelineSet = draw.mappedMaterial === undefined ? undefined : layouts[draw.mappedMaterial];
        if (draw.mappedMaterial && !mappedPipelineSet) throw new TerraStaticGlbRendererError('Mapped direct material pipeline is unavailable');
        const directMaterialPipelineSet = mappedPipelineSet ?? layeredPipelineSet ?? sheenPipelineSet;
        const pipelineSet = directMaterialPipelineSet ?? combinedPipelineSet ?? clearcoatPipelineSet ?? specularPipelineSet;
        const boundedVariant = draw.usesIorSpecularClearcoatPipeline ? 'ior-specular-clearcoat' :
          draw.usesIorClearcoatPipeline ? 'ior-clearcoat' : draw.usesIorSpecularPipeline ? 'ior-specular' : undefined;
        const boundedPipeline = directMaterialPipelineSet ? directMaterialPipelineSet.bounded :
          boundedVariant ? layouts.boundedExtensions?.[boundedVariant] : layouts.directLighting;
        if (boundedLighting && !boundedPipeline) throw new TerraStaticGlbRendererError('Bounded material lighting pipeline is unavailable');
        if (worldShadow) {
          const variants = surfaceCoefficients ? worldShadow.bakedSurfacePipelines! :
            draw.usesIorSpecularPipeline && worldShadow.texturedSpecularPipelines ? worldShadow.texturedSpecularPipelines :
            worldShadow.uv1Pipelines ?? worldShadow.pipelines;
          pass.setPipeline(variants[(mirrored ? 1 : 0) + (draw.doubleSided ? 2 : 0)]!);
        } else if (draw.transmission || mixedShadows) {
          const pipelines = draw.transmission ? glassVariant!.pipelines : mixedShadows!.pipelines;
          pass.setPipeline(pipelines[(draw.doubleSided ? 2 : 0) + (mirrored ? 1 : 0)]!);
        } else if (drawScene.hasBlend) {
          const set = boundedLighting ? linearBlend?.bounded : linearBlend?.standard;
          if (!set) throw new TerraStaticGlbRendererError('Linear blend pipeline is unavailable');
          const variants = draw.blend ? set.blend : set.opaque;
          pass.setPipeline(variants[(draw.doubleSided ? 2 : 0) + (mirrored ? 1 : 0)]!);
        } else if (draw.doubleSided) {
          const doubleSet = boundedLighting ? boundedPipeline : pipelineSet ?? layouts;
          const pipeline = doubleSet && (mirrored ? doubleSet.doubleSidedMirroredPipeline : doubleSet.doubleSidedPipeline);
          if (!pipeline) throw new TerraStaticGlbRendererError('Double-sided material pipeline is unavailable');
          pass.setPipeline(pipeline);
        } else {
          pass.setPipeline(boundedLighting
            ? (mirrored ? boundedPipeline!.mirroredPipeline : boundedPipeline!.pipeline)
            : mirrored
              ? (pipelineSet?.mirroredPipeline ?? layouts.mirroredPipeline)
              : (pipelineSet?.pipeline ?? layouts.pipeline));
        }
        pass.setBindGroup(1, draw.materialGroup);
        pass.setBindGroup(2, draw.modelGroup);
        const selection = lodDraws?.get(draw);
        if (selection) {
          const { group, instance } = selection;
          for (const [levelIndex, level] of group.levels.entries()) {
            pass.setVertexBuffer(0, level.vertexBuffer);
            if (surfaceCoefficients) {
              const coefficients = levelIndex === 0 ? surfaceCoefficients : surfaceDraws?.reduced?.get(draw)?.[levelIndex - 1];
              if (!coefficients) throw new TerraStaticGlbRendererError('World Surface GI coefficients do not match the selected LOD');
              pass.setVertexBuffer(1, coefficients);
            }
            pass.setIndexBuffer(level.indexBuffer, level.indexFormat);
            pass.drawIndexedIndirect(group.commandsBuffer, group.getByteOffset(instance, levelIndex));
          }
        } else {
          pass.setVertexBuffer(0, draw.vertex);
          if (surfaceCoefficients) pass.setVertexBuffer(1, surfaceCoefficients);
          else if (draw.uv1Vertex) pass.setVertexBuffer(1, draw.uv1Vertex);
          pass.setIndexBuffer(draw.index, 'uint32');
          pass.drawIndexed(draw.indexCount, 1, 0, 0, 0);
        }
      }
    }
    return pass;
  };
}
