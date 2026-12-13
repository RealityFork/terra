import type { ViewerPreparedDrawItem } from '../viewer-scene-draw-stage.ts';
import type { ViewerSceneInstanceResource } from '../viewer-scene-gpu-stage.ts';
import type { GltfIndirectSkinningDeformer } from '../../gltf/animation/gltf-skinning-indirect.ts';
import type { GltfGpuSkinningPntEncoderFrame } from '../../gltf/animation/gltf-skinning-pnt.ts';
import { beginGltfMorphSkinPntViewerSceneFrame, type GltfMorphSkinPntViewerFrameItem,
  type GltfMorphSkinPntViewerSceneFrame } from '../../gltf/animation/gltf-morph-skin-pnt-viewer-plan.ts';
import { sampleLoopedGltfMorphWeightsChannel } from '../../gltf/animation/gltf-morph-weights-animation.ts';

export interface ViewerDeformationFrameInput<T extends ViewerPreparedDrawItem> {
  readonly device: GPUDevice;
  readonly drawItems: readonly T[];
  readonly instances: readonly ViewerSceneInstanceResource[];
  readonly skinningDeformers: readonly GltfIndirectSkinningDeformer[];
  readonly hasSkin: boolean;
  readonly hasMorphSkinInstances: boolean;
  crossfadeEnabled(): boolean;
  animationTime(): number;
  sceneGroup(): GPUBindGroup;
  hdrColorTexture(): GPUTexture;
  depthTexture(): GPUTexture;
  pipelineFor(item: T): GPURenderPipeline;
}

export interface ViewerDeformationFrame<T extends ViewerPreparedDrawItem> {
  /** Update joint palettes before culling/lighting decisions. */
  preparePoses(): void;
  /** Encode skinning and acquire same-frame PNT/morph-skin transactions. */
  encode(encoder: GPUCommandEncoder): void;
  drawSkinPnt(pass: GPURenderPassEncoder, item: T): void;
  drawMorphSkin(pass: GPURenderPassEncoder): void;
  /** Submit the shared encoder before separate morph frames, returning the post encoder. */
  submitMorphBoundary(encoder: GPUCommandEncoder): GPUCommandEncoder;
  /** Call only after submitting the encoder containing the recorded draw transactions. */
  commitSubmitted(): void;
  /** Call after discarding the unsubmitted encoder. */
  abort(): void;
}

export function createViewerDeformationFrame<T extends ViewerPreparedDrawItem>(
  input: ViewerDeformationFrameInput<T>,
): ViewerDeformationFrame<T> {
  const poses = new Map<ViewerSceneInstanceResource, Float32Array>();
  const transactions: Array<{ item: T; frame: GltfGpuSkinningPntEncoderFrame }> = [];
  let morphSkinFrame: GltfMorphSkinPntViewerSceneFrame | undefined;
  const commitSubmitted = () => {
    const pending = transactions.splice(0);
    for (const transaction of pending) transaction.frame.markSubmitted();
    const morph = morphSkinFrame;
    morphSkinFrame = undefined;
    morph?.commit();
  };
  const abort = () => {
    const morph = morphSkinFrame;
    morphSkinFrame = undefined;
    if (morph) { try { morph.cancel(); } catch {} }
    for (const transaction of transactions.splice(0)) { try { transaction.frame.abort(); } catch {} }
  };
  return {
    preparePoses() {
      if (!input.hasSkin || input.hasMorphSkinInstances) return;
      for (const instance of input.instances) {
        if (!instance.skinPose) throw new Error(`Skinned instance ${instance.nodeIndex} has no joint palette.`);
        const matrices = instance.skinPose.update();
        poses.set(instance, matrices);
        for (const item of input.drawItems) {
          if (item.instance === instance && item.skinningDeformer) item.skinningDeformer.updatePose(matrices);
        }
      }
    },
    encode(encoder) {
      for (const deformer of input.skinningDeformers) deformer.encodeFrame(encoder);
      for (const item of input.drawItems) {
        if (!item.skinningPntDeformer || !item.instance.visible) continue;
        const matrices = poses.get(item.instance);
        if (!matrices) throw new Error(`PNT skin draw for node ${item.instance.nodeIndex} has no current pose matrices.`);
        const frame = item.skinningPntDeformer.beginFrame(matrices);
        transactions.push({ item, frame });
        frame.encode(encoder);
      }
      const combined = input.drawItems.filter(item =>
        item.instance.visible && item.morphSkinPntInstance && item.morphSkinPntController && item.morphSkinPntPlan);
      if (!combined.length) return;
      const items: GltfMorphSkinPntViewerFrameItem[] = combined.map(item => ({
        plan: item.morphSkinPntPlan!, instance: item.morphSkinPntInstance!,
        controller: input.crossfadeEnabled() && item.morphSkinPntCrossfadeController
          ? item.morphSkinPntCrossfadeController : item.morphSkinPntController!,
        setupDrawState: (pass, buffers) => {
          pass.setPipeline(input.pipelineFor(item));
          pass.setBindGroup(0, input.sceneGroup());
          pass.setBindGroup(1, item.material.materialBindGroup);
          pass.setBindGroup(2, item.instance.modelBindGroup);
          pass.setVertexBuffer(0, buffers.positions);
          pass.setVertexBuffer(1, buffers.normals);
          pass.setVertexBuffer(2, item.geometry.vertexBuffer);
          pass.setVertexBuffer(3, buffers.tangents);
          pass.setIndexBuffer(item.geometry.indexBuffer, 'uint32');
        },
      }));
      const time = input.crossfadeEnabled() ? input.animationTime()
        : combined[0]!.morphSkinPntController!.loopSourceTime(input.animationTime());
      morphSkinFrame = beginGltfMorphSkinPntViewerSceneFrame(items, time);
      morphSkinFrame.encode(encoder);
    },
    drawSkinPnt(pass, item) {
      const transaction = transactions.find(entry => entry.item === item);
      if (!transaction) throw new Error('Visible PNT draw has no prepared same-frame transaction.');
      transaction.frame.draw(pass, (pntPass, buffers) => {
        pntPass.setPipeline(input.pipelineFor(item));
        pntPass.setBindGroup(0, input.sceneGroup());
        pntPass.setBindGroup(1, item.material.materialBindGroup);
        pntPass.setBindGroup(2, item.instance.modelBindGroup);
        pntPass.setVertexBuffer(0, buffers.positions);
        pntPass.setVertexBuffer(1, buffers.normals);
        pntPass.setVertexBuffer(2, item.geometry.vertexBuffer);
        pntPass.setVertexBuffer(3, buffers.tangents);
        pntPass.setIndexBuffer(item.geometry.indexBuffer, 'uint32');
      });
    },
    drawMorphSkin(pass) { morphSkinFrame?.draw(pass); },
    submitMorphBoundary(encoder) {
      const visible = input.drawItems.filter(item => item.instance.visible && item.morphDeformer !== undefined);
      if (!visible.length) return encoder;
      input.device.queue.submit([encoder.finish()]);
      commitSubmitted();
      for (const item of visible) {
        const weights = item.morphWeightChannel
          ? sampleLoopedGltfMorphWeightsChannel(item.morphWeightChannel, input.animationTime())
          : item.morphInitialWeights!;
        item.morphDeformer!.submitFrame(weights, {
          colorAttachments: [{ view: input.hdrColorTexture().createView(), loadOp: 'load', storeOp: 'store' }],
          depthStencilAttachment: { view: input.depthTexture().createView(), depthLoadOp: 'load', depthStoreOp: 'store' },
        }, (pass, outputs) => {
          pass.setPipeline(input.pipelineFor(item));
          pass.setBindGroup(0, input.sceneGroup());
          pass.setBindGroup(1, item.material.materialBindGroup);
          pass.setBindGroup(2, item.instance.modelBindGroup);
          pass.setVertexBuffer(0, outputs.positions);
          pass.setVertexBuffer(1, outputs.normals);
          pass.setVertexBuffer(2, item.geometry.vertexBuffer);
          pass.setIndexBuffer(item.geometry.indexBuffer, 'uint32');
        });
      }
      return input.device.createCommandEncoder({ label: 'Terra GLB viewer morph post-process frame' });
    },
    commitSubmitted, abort,
  };
}
