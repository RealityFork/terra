import type { ViewerCsmController, ViewerCsmCasterBatch, ViewerCsmFramePlan } from './viewer-cascaded-shadow-controller.ts';
import type { CascadedShadowWorldAabb } from '../../lighting/shadows/cascaded-shadow-caster-expansion.ts';
import type { CascadedShadowExtraCasterEncoder } from '../../lighting/shadows/cascaded-shadow-gpu.ts';
import type { GltfMorphSkinPntDirectionalCascadeSceneFrame, GltfMorphSkinPntDirectionalShadowFrameItem } from '../../gltf/animation/gltf-morph-skin-pnt-directional-shadow.ts';
import { beginGltfMorphSkinPntViewerCsmCascadeFrame, type GltfMorphSkinPntViewerCsmCascadePlan } from '../../gltf/animation/gltf-morph-skin-pnt-viewer-csm-cascade-plan.ts';

export interface ViewerCsmFrameSubmissionInput {
  readonly device: GPUDevice;
  readonly controller: ViewerCsmController;
  readonly casters: ViewerCsmCasterBatch;
  readonly bounds: { readonly center: readonly [number, number, number]; readonly radius: number };
  readonly cameraPosition: readonly [number, number, number];
  readonly cameraForward: readonly [number, number, number];
  readonly viewportWidth: number;
  readonly viewportHeight: number;
  /** Used only by the static path; morph/skin continues to use receiver fits. */
  readonly staticCasterBounds?: readonly CascadedShadowWorldAabb[];
  readonly encodeMaskCasters?: CascadedShadowExtraCasterEncoder;
  readonly encodeReceiver: (encoder: GPUCommandEncoder, plan: ViewerCsmFramePlan,
    morphFrame?: GltfMorphSkinPntDirectionalCascadeSceneFrame) => void;
  readonly morph?: {
    readonly admission: GltfMorphSkinPntViewerCsmCascadePlan | undefined;
    readonly sourceTime: number;
    createItems(receiver: GPUBindGroup, matrixSlot: { current: GPUBindGroup | undefined }):
      GltfMorphSkinPntDirectionalShadowFrameItem[];
  };
}

/**
 * Submit the viewer's static CSM or its single-encoder morph/skin CSM frame.
 * GPU resources and callbacks are borrowed for the duration of this synchronous call.
 * A partial encoder is discarded before both recording leases are cancelled.
 */
export function submitViewerCsmFrame(input: ViewerCsmFrameSubmissionInput): ViewerCsmFramePlan | undefined {
  const radius = Math.max(input.bounds.radius, 0.001);
  const cameraDistance = Math.hypot(
    input.cameraPosition[0] - input.bounds.center[0],
    input.cameraPosition[1] - input.bounds.center[1],
    input.cameraPosition[2] - input.bounds.center[2],
  );
  const camera = {
    position: input.cameraPosition,
    forward: input.cameraForward,
    up: [0, 1, 0] as const,
    verticalFovRadians: Math.PI * 50 / 180,
    aspect: input.viewportWidth / Math.max(input.viewportHeight, 1),
    nearDistance: Math.max(radius * 0.001, 0.001),
    farDistance: cameraDistance + radius * 4,
  };
  const rayScale = 1 / Math.sqrt(3);
  const direction = [-rayScale, -rayScale, -rayScale] as const;
  if (!input.morph) {
    return input.controller.submitFrame(camera, direction, input.casters,
      (encoder, plan) => input.encodeReceiver(encoder, plan),
      input.staticCasterBounds, input.encodeMaskCasters);
  }
  const admitted = input.morph.admission;
  if (!admitted?.enabled) throw new Error(admitted?.reason ?? 'Morph+skin CSM admission is unavailable.');
  const recording = input.controller.beginFrameRecording(camera, direction, input.casters);
  if (!recording) throw new Error('Morph+skin CSM frame could not acquire its shared recording lease.');
  let morphFrame: GltfMorphSkinPntDirectionalCascadeSceneFrame | undefined;
  let submitted = false;
  try {
    const matrixSlot: { current: GPUBindGroup | undefined } = { current: undefined };
    const frameItems = input.morph.createItems(recording.plan.receiverBindGroup, matrixSlot);
    if (frameItems.length !== admitted.morphKeys.length) {
      throw new Error('Current morph+skin casters do not match the admitted CSM plan.');
    }
    morphFrame = beginGltfMorphSkinPntViewerCsmCascadeFrame(admitted, frameItems, input.morph.sourceTime,
      recording.plan.fits.map(fit => fit.lightViewProjection));
    const encoder = input.device.createCommandEncoder({ label: 'Terra morph+skin CSM shared frame' });
    morphFrame.encode(encoder);
    recording.encodeDepth(encoder, (pass, matrixBindGroup, cascadeIndex) => {
      input.encodeMaskCasters?.(pass, matrixBindGroup, cascadeIndex);
      matrixSlot.current = matrixBindGroup;
      try { morphFrame!.drawPass(('shadow-cascade-' + cascadeIndex) as `shadow-cascade-${number}`, encoder, pass); }
      finally { matrixSlot.current = undefined; }
    });
    recording.encodeReceiver(encoder, (sharedEncoder, plan) => input.encodeReceiver(sharedEncoder, plan, morphFrame));
    input.device.queue.submit([encoder.finish()]);
    submitted = true;
    morphFrame.commit();
    recording.commit();
    return recording.plan;
  } catch (error) {
    if (!submitted) {
      try { morphFrame?.cancel(); } catch {}
      try { recording.cancel(); } catch {}
    }
    throw error;
  }
}
