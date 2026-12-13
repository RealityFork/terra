import type { ViewerPreparedDrawItem } from '../viewer-scene-draw-stage.ts';
import type { ViewerCsmFramePlan } from './viewer-cascaded-shadow-controller.ts';
import type { GltfMorphSkinPntDirectionalCascadeSceneFrame, GltfMorphSkinPntDirectionalShadowFrameItem } from '../../gltf/animation/gltf-morph-skin-pnt-directional-shadow.ts';
import { packViewerCsmUniforms } from './viewer-csm-shader.ts';

export interface ViewerCsmReceiverFrameInput<T extends ViewerPreparedDrawItem> {
  readonly device: GPUDevice;
  readonly encoder: GPUCommandEncoder;
  readonly plan: ViewerCsmFramePlan;
  readonly drawItems: readonly T[];
  readonly transparentDrawItems: readonly T[];
  readonly hdrColorTexture: GPUTexture;
  readonly depthTexture: GPUTexture;
  readonly clearColor: GPUColor;
  readonly csmSceneBindGroup: GPUBindGroup;
  readonly sceneBindGroup: GPUBindGroup;
  readonly csmUniformBuffer: GPUBuffer;
  readonly view: ArrayLike<number>;
  readonly morphSkinFrame?: GltfMorphSkinPntDirectionalCascadeSceneFrame;
  pipelineFor(item: T): GPURenderPipeline;
  bindGeometry(pass: GPURenderPassEncoder, item: T): void;
  encodePostprocess(encoder: GPUCommandEncoder): boolean;
}

/** Record the CSM receiver and postprocess work into the caller-owned encoder. */
export function encodeViewerCsmReceiverFrame<T extends ViewerPreparedDrawItem>(input: ViewerCsmReceiverFrameInput<T>): void {
  const uniforms = packViewerCsmUniforms({
    view: input.view,
    splitFarDepths: input.plan.farDepths,
    lightViewProjections: input.plan.fits.map(fit => fit.lightViewProjection),
  });
  input.device.queue.writeBuffer(input.csmUniformBuffer, 0,
    new Uint8Array(uniforms.buffer as ArrayBuffer, uniforms.byteOffset, uniforms.byteLength));
  const pass = input.encoder.beginRenderPass({
    colorAttachments: [{ view: input.hdrColorTexture.createView(), clearValue: input.clearColor, loadOp: 'clear', storeOp: 'store' }],
    depthStencilAttachment: { view: input.depthTexture.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
  });
  for (const item of input.drawItems) {
    if (!item.instance.visible || item.material.alphaMode === 'BLEND' || item.skinningDeformer ||
        item.morphDeformer || item.morphSkinPntInstance) continue;
    const receivesCsm = item.material.alphaMode === 'OPAQUE';
    pass.setPipeline(input.pipelineFor(item));
    pass.setBindGroup(0, receivesCsm ? input.csmSceneBindGroup : input.sceneBindGroup);
    if (receivesCsm) pass.setBindGroup(3, input.plan.receiverBindGroup);
    pass.setBindGroup(1, item.material.materialBindGroup);
    pass.setBindGroup(2, item.instance.modelBindGroup);
    input.bindGeometry(pass, item);
    pass.setIndexBuffer(item.geometry.indexBuffer, 'uint32');
    pass.drawIndexed(item.geometry.indexCount);
  }
  input.morphSkinFrame?.drawPass('color', input.encoder, pass);
  for (const item of input.transparentDrawItems) {
    if (!item.instance.visible || item.skinningDeformer || item.morphDeformer || item.morphSkinPntInstance) continue;
    pass.setPipeline(input.pipelineFor(item));
    pass.setBindGroup(0, input.sceneBindGroup);
    pass.setBindGroup(1, item.material.materialBindGroup);
    pass.setBindGroup(2, item.instance.modelBindGroup);
    pass.setVertexBuffer(0, item.geometry.vertexBuffer);
    pass.setIndexBuffer(item.geometry.indexBuffer, 'uint32');
    pass.drawIndexed(item.geometry.indexCount);
  }
  pass.end();
  if (!input.encodePostprocess(input.encoder)) {
    throw new Error('CSM receiver frame lost its selected edge-AA resources; frame was discarded.');
  }
}

export interface ViewerMorphSkinCsmItemsInput<T extends ViewerPreparedDrawItem> {
  readonly drawItems: readonly T[];
  readonly receiverBindGroup: GPUBindGroup;
  readonly cascadeMatrixBindGroup: { current: GPUBindGroup | undefined };
  readonly crossfadeEnabled: boolean;
  casterPipeline(): GPURenderPipeline | undefined;
  receiverPipeline(item: T): GPURenderPipeline | undefined;
  receiverSceneBindGroup(): GPUBindGroup | undefined;
}

/** Build one matched PNT caster/receiver pair for each visible admitted draw. */
export function createViewerMorphSkinCsmFrameItems<T extends ViewerPreparedDrawItem>(
  input: ViewerMorphSkinCsmItemsInput<T>,
): GltfMorphSkinPntDirectionalShadowFrameItem[] {
  const result: GltfMorphSkinPntDirectionalShadowFrameItem[] = [];
  for (const item of input.drawItems) {
    if (!item.instance.visible || !item.morphSkinPntInstance || !item.morphSkinPntController || !item.morphSkinPntPlan) continue;
    result.push({
      key: item.morphSkinPntPlan.key.meshIndex + '/' + item.morphSkinPntPlan.key.primitiveIndex + '/' + item.morphSkinPntPlan.key.nodeIndex,
      instance: item.morphSkinPntInstance,
      controller: input.crossfadeEnabled && item.morphSkinPntCrossfadeController
        ? item.morphSkinPntCrossfadeController : item.morphSkinPntController,
      modelMatrix: item.instance.node.worldMatrix,
      setupShadowDrawState(pass, buffers) {
        const matrix = input.cascadeMatrixBindGroup.current;
        const pipeline = input.casterPipeline();
        if (!matrix || !pipeline) throw new Error('Current CSM cascade caster pipeline/bind group is unavailable.');
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, matrix);
        pass.setBindGroup(1, item.instance.modelBindGroup);
        pass.setVertexBuffer(0, buffers.positions);
        pass.setIndexBuffer(item.geometry.indexBuffer, 'uint32');
      },
      setupColorDrawState(pass, buffers) {
        const pipeline = input.receiverPipeline(item);
        const sceneGroup = input.receiverSceneBindGroup();
        if (!pipeline || !sceneGroup) throw new Error('Current morph+skin CSM receiver pipeline is unavailable.');
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, sceneGroup);
        pass.setBindGroup(1, item.material.materialBindGroup);
        pass.setBindGroup(2, item.instance.modelBindGroup);
        pass.setBindGroup(3, input.receiverBindGroup);
        pass.setVertexBuffer(0, buffers.positions);
        pass.setVertexBuffer(1, buffers.normals);
        pass.setVertexBuffer(2, item.geometry.vertexBuffer);
        pass.setVertexBuffer(3, buffers.tangents);
        pass.setIndexBuffer(item.geometry.indexBuffer, 'uint32');
      },
    });
  }
  return result;
}
