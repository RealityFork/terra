import type { ViewerPreparedDrawItem } from './viewer-scene-draw-stage.ts';
import type { ViewerClusterRenderState, ViewerWorkgroupCompactRenderState } from './geometry/viewer-cluster-stage.ts';

export interface ViewerFrameGeometryInput<T extends ViewerPreparedDrawItem> {
  readonly pass: GPURenderPassEncoder;
  readonly drawItems: readonly T[];
  /** Already sorted by the owning viewer. */
  readonly transparentDrawItems: readonly T[];
  readonly sceneGroup: GPUBindGroup;
  readonly directionalShadowGroup?: GPUBindGroup;
  readonly punctualDirect?: { readonly pipeline: GPURenderPipeline; readonly sceneGroup: GPUBindGroup };
  readonly punctualShadow?: { readonly pipeline: GPURenderPipeline; readonly sceneGroup: GPUBindGroup; readonly receiverGroup: GPUBindGroup };
  readonly compact?: ViewerWorkgroupCompactRenderState<T>;
  readonly cluster?: ViewerClusterRenderState<T>;
  pipelineFor(item: T): GPURenderPipeline;
  bindGeometry(pass: GPURenderPassEncoder, item: T): void;
  bindSsao(pass: GPURenderPassEncoder, item: T): void;
  /** Uses the same-frame PNT transaction or throws when it was not prepared. */
  drawSkinPnt(pass: GPURenderPassEncoder, item: T): void;
  drawMorphSkin(pass: GPURenderPassEncoder): void;
}

/** Encode the selected geometry color path into the caller-owned active render pass. */
export function encodeViewerFrameGeometry<T extends ViewerPreparedDrawItem>(input: ViewerFrameGeometryInput<T>): void {
  const { pass, punctualShadow, punctualDirect, directionalShadowGroup } = input;
  pass.setBindGroup(0, punctualShadow?.sceneGroup ?? punctualDirect?.sceneGroup ?? input.sceneGroup);
  if (input.compact) {
    const item = input.compact.drawItem;
    if (item.instance.visible) {
      pass.setPipeline(input.pipelineFor(item));
      if (directionalShadowGroup) pass.setBindGroup(3, directionalShadowGroup);
      pass.setBindGroup(1, item.material.materialBindGroup);
      pass.setBindGroup(2, item.instance.modelBindGroup);
      input.bindSsao(pass, item);
      input.bindGeometry(pass, item);
      pass.setIndexBuffer(input.compact.resources.compactIndexBuffer, 'uint32');
      pass.drawIndexedIndirect(input.compact.resources.indirectBuffer, 0);
    }
  } else if (input.cluster) {
    for (const entry of input.cluster.draws) {
      const item = entry.drawItem;
      if (!item.instance.visible || item.material.alphaMode === 'BLEND') continue;
      pass.setPipeline(input.pipelineFor(item));
      if (directionalShadowGroup) pass.setBindGroup(3, directionalShadowGroup);
      pass.setBindGroup(1, item.material.materialBindGroup);
      pass.setBindGroup(2, item.instance.modelBindGroup);
      input.bindSsao(pass, item);
      input.bindGeometry(pass, item);
      pass.setIndexBuffer(entry.indexBuffer, 'uint32');
      pass.drawIndexedIndirect(input.cluster.culling.indirectBuffer, entry.cluster.commandIndex * 20);
    }
  } else {
    for (const item of input.drawItems) {
      if (!item.instance.visible || item.material.alphaMode === 'BLEND' || item.morphDeformer || item.morphSkinPntInstance) continue;
      pass.setPipeline(punctualShadow?.pipeline ?? punctualDirect?.pipeline ?? input.pipelineFor(item));
      if (punctualShadow) pass.setBindGroup(3, punctualShadow.receiverGroup);
      else if (directionalShadowGroup) pass.setBindGroup(3, directionalShadowGroup);
      pass.setBindGroup(1, item.material.materialBindGroup);
      pass.setBindGroup(2, item.instance.modelBindGroup);
      input.bindSsao(pass, item);
      if (item.skinningPntDeformer) {
        input.drawSkinPnt(pass, item);
      } else if (item.skinningDeformer) {
        pass.setVertexBuffer(0, item.skinningDeformer.positionsBuffer);
        pass.setVertexBuffer(1, item.skinningDeformer.normalsBuffer);
        pass.setVertexBuffer(2, item.geometry.vertexBuffer);
        pass.setIndexBuffer(item.skinningDeformer.indexBuffer, item.skinningDeformer.indexFormat);
        pass.drawIndexedIndirect(item.skinningDeformer.drawIndirectBuffer, 0);
      } else {
        input.bindGeometry(pass, item);
        pass.setIndexBuffer(item.geometry.indexBuffer, 'uint32');
        pass.drawIndexed(item.geometry.indexCount);
      }
    }
  }
  input.drawMorphSkin(pass);
  for (const item of input.transparentDrawItems) {
    if (!item.instance.visible || item.morphDeformer || item.morphSkinPntInstance) continue;
    pass.setPipeline(input.pipelineFor(item));
    if (directionalShadowGroup) pass.setBindGroup(3, directionalShadowGroup);
    pass.setBindGroup(1, item.material.materialBindGroup);
    pass.setBindGroup(2, item.instance.modelBindGroup);
    input.bindGeometry(pass, item);
    pass.setIndexBuffer(item.geometry.indexBuffer, 'uint32');
    pass.drawIndexed(item.geometry.indexCount);
  }
}
