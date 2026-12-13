import type { TerraStaticDirectionalShadowResources } from './static-renderer-directional-shadow.ts';
import { flushProgrammaticModels, orderedSceneDraws, prepareDrawModel } from './static-renderer-draw-model.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
import type { ActiveScene, DrawPrimitive } from './static-renderer-state.ts';

export function beginIndexedShadowPass(
  encoder: GPUCommandEncoder, resources: TerraStaticDirectionalShadowResources, label: string,
): GPURenderPassEncoder {
  const pass = encoder.beginRenderPass({
    label, colorAttachments: [],
    depthStencilAttachment: { view: resources.map.depthView, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
  });
  pass.setBindGroup(0, resources.sceneGroup);
  return pass;
}

export function drawIndexedShadowCasters(
  device: GPUDevice,
  pass: GPURenderPassEncoder, pipelines: readonly GPURenderPipeline[], scene: ActiveScene, offset?: readonly number[],
  preparedModels?: Map<DrawPrimitive, boolean>,
): void {
  for (const draw of scene.draws) {
    const mirrored = prepareDrawModel(device, scene, draw, offset, preparedModels);
    const material = draw.primitive.materialIndex === undefined ? undefined : scene.parsed.materials[draw.primitive.materialIndex];
    const variant = (mirrored ? 1 : 0) + (draw.doubleSided ? 2 : 0) + (material?.alphaMode === 'MASK' ? 4 : 0);
    pass.setPipeline(pipelines[variant]!);
    pass.setBindGroup(1, draw.materialGroup);
    pass.setBindGroup(2, draw.modelGroup);
    pass.setVertexBuffer(0, draw.vertex);
    pass.setIndexBuffer(draw.index, 'uint32');
    pass.drawIndexed(draw.indexCount);
  }
}

export function encodeStaticDirectionalShadowDepth(
  device: GPUDevice, encoder: GPUCommandEncoder, resources: TerraStaticDirectionalShadowResources,
  scene: ActiveScene, lightMatrix: Float32Array, preparedModels: Map<DrawPrimitive, boolean> | undefined,
): void {
  if (scene.instancePool) {
    flushProgrammaticModels(device, scene.instancePool);
    const pass = beginIndexedShadowPass(encoder, resources, 'Terra programmatic directional shadow casters');
    drawIndexedShadowCasters(device, pass, resources.indexedCasterPipelines!, scene, undefined, preparedModels);
    pass.end();
  } else {
    const maskCasters = scene.shadowMaskCasters;
    resources.map.encodeCasters(encoder,
      maskCasters ? maskCasters.opaqueVertexBuffer : scene.shadowCasters!.vertexBuffer,
      maskCasters ? maskCasters.opaqueVertexCount : scene.shadowCasters!.vertexCount, lightMatrix, undefined,
      maskCasters ? maskCasters.opaqueDrawRanges : scene.shadowCasters!.drawRanges);
    if (maskCasters) {
      const pass = encoder.beginRenderPass({
        label: 'Terra static alpha-tested shadow pass', colorAttachments: [],
        depthStencilAttachment: { view: resources.map.depthView, depthLoadOp: 'load', depthStoreOp: 'store' },
      });
      maskCasters.encodeMask(pass, resources.lightMatrixGroup);
      pass.end();
    }
  }
}

export function recordStaticDirectionalShadowReceivers(
  device: GPUDevice, pass: GPURenderPassEncoder, resources: TerraStaticDirectionalShadowResources,
  scene: ActiveScene, viewProjection: Float32Array,
  normalOcclusionUv1: boolean, clusterOwner: ActiveScene['shadowClusters'],
  preparedModels: Map<DrawPrimitive, boolean> | undefined, options?: { readonly bakedSurfaceGi?: 'full' | 'indirect'; readonly drawIndirect?: (pass: GPURenderPassEncoder) => void },
): void {
  pass.setBindGroup(0, resources.sceneGroup);
  pass.setBindGroup(3, resources.shadowGroup);
  let composited = false;
  const composite = () => {
    if (composited || !options?.drawIndirect) return;
    const result = options.drawIndirect(pass);
    if (result !== undefined) throw new TerraStaticGlbRendererError('Indirect composite must be synchronous and return void');
    composited = true;
    pass.setBindGroup(0, resources.sceneGroup);
    pass.setBindGroup(3, resources.shadowGroup);
  };
  for (const draw of orderedSceneDraws(scene, viewProjection)) {
    if (draw.blend) composite();
    const mirrored = prepareDrawModel(device, scene, draw, undefined, preparedModels);
    const surfaceCoefficients = options?.bakedSurfaceGi ? scene.bakedSurfaceGi?.get(draw) : undefined;
    if (options?.bakedSurfaceGi && (!surfaceCoefficients || !resources.bakedSurfacePipelines)) {
      throw new TerraStaticGlbRendererError('Baked GI draw data or pipeline is unavailable');
    }
    const pipelines = surfaceCoefficients ? resources.bakedSurfacePipelines! :
      scene.hasBlend ? (draw.blend ? resources.blendPipelines! : resources.linearPipelines!) :
      normalOcclusionUv1 ? resources.uv1Pipelines! : resources.pipelines;
    pass.setPipeline(pipelines[(draw.doubleSided ? 2 : 0) + (mirrored ? 1 : 0)]!);
    pass.setBindGroup(1, draw.materialGroup);
    pass.setBindGroup(2, draw.modelGroup);
    pass.setVertexBuffer(0, draw.vertex);
    if (surfaceCoefficients) pass.setVertexBuffer(1, surfaceCoefficients);
    else if (normalOcclusionUv1) pass.setVertexBuffer(1, draw.uv1Vertex!);
    if (!clusterOwner?.draw(pass, draw)) {
      pass.setIndexBuffer(draw.index, 'uint32');
      pass.drawIndexed(draw.indexCount, 1, 0, 0, 0);
    }
  }
  composite();
}
