import type { ViewerPreparedDrawItem } from './viewer-scene-draw-stage.ts';
import type { ViewerDeformationFrame } from './animation/viewer-deformation-frame.ts';
import { encodeViewerFrameGeometry, type ViewerFrameGeometryInput } from './viewer-frame-geometry.ts';
import type { DirectionalShadowMap } from '../lighting/shadows/directional-shadow.ts';

export interface ViewerDirectFrameInput<T extends ViewerPreparedDrawItem> {
  readonly device: GPUDevice;
  readonly hdrColorTexture: GPUTexture;
  readonly depthTexture: GPUTexture;
  readonly clearColor: GPUColor;
  readonly deformation: ViewerDeformationFrame<T>;
  readonly directionalShadow?: { readonly map: DirectionalShadowMap; readonly casterBuffer: GPUBuffer;
    readonly vertexCount: number; readonly matrix: Float32Array };
  readonly compact?: { encode(encoder: GPUCommandEncoder): void };
  readonly cluster?: { encode(encoder: GPUCommandEncoder): void };
  encodePunctualShadowCasters(encoder: GPUCommandEncoder): void;
  onDirectionalShadowFailure(error: unknown): void;
  onCompactFailure(error: unknown): void;
  /** Called after optional modes have encoded or fallen back, with current viewer bindings. */
  makeGeometryInput(pass: GPURenderPassEncoder, compactActive: boolean, clusterActive: boolean): ViewerFrameGeometryInput<T>;
  /** False means AA selected an incomplete target and the encoder must be discarded. */
  encodePostprocess(encoder: GPUCommandEncoder): boolean;
}

export type ViewerDirectFrameResult = 'submitted' | 'discarded';

/**
 * Own the direct frame's encoder and deformation transaction until submit or
 * discard. CSM/Hi-Z early-return policy and frame scheduling remain caller-owned.
 */
export function submitViewerDirectFrame<T extends ViewerPreparedDrawItem>(
  input: ViewerDirectFrameInput<T>,
): ViewerDirectFrameResult {
  try {
    const encoder = input.device.createCommandEncoder({ label: 'Terra GLB viewer frame' });
    input.encodePunctualShadowCasters(encoder);
    input.deformation.encode(encoder);
    if (input.directionalShadow) {
      try {
        const shadow = input.directionalShadow;
        shadow.map.encodeCasters(encoder, shadow.casterBuffer, shadow.vertexCount, shadow.matrix);
      } catch (error) { input.onDirectionalShadowFailure(error); }
    }
    let compactActive = input.compact !== undefined;
    if (input.compact) {
      try { input.compact.encode(encoder); }
      catch (error) { input.onCompactFailure(error); compactActive = false; }
    }
    if (input.cluster) input.cluster.encode(encoder);
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: input.hdrColorTexture.createView(), clearValue: input.clearColor, loadOp: 'clear', storeOp: 'store' }],
      depthStencilAttachment: { view: input.depthTexture.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
    });
    encodeViewerFrameGeometry(input.makeGeometryInput(pass, compactActive, input.cluster !== undefined));
    pass.end();
    const postEncoder = input.deformation.submitMorphBoundary(encoder);
    if (!input.encodePostprocess(postEncoder)) {
      input.deformation.abort();
      return 'discarded';
    }
    input.device.queue.submit([postEncoder.finish()]);
    input.deformation.commitSubmitted();
    return 'submitted';
  } catch (error) {
    input.deformation.abort();
    throw error;
  }
}
