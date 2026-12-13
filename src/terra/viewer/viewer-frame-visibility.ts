import type { ViewerPreparedDrawItem } from './viewer-scene-draw-stage.ts';
import type { ViewerClusterRenderState, ViewerWorkgroupCompactRenderState } from './geometry/viewer-cluster-stage.ts';
import type { TerraViewerSsaoPrepass } from '../postprocess/ssao-viewer-prepass.ts';
import type { FrustumPlane } from '../geometry/cluster-cull-gpu.ts';
import { isViewerSsaoDraw, VIEWER_SSAO_OPTIONS } from './effects/viewer-ssao-controller.ts';
import { shouldEncodeViewerClusterDraw, shouldEncodeViewerCompactDraw } from './animation/viewer-skinning-render-gates.ts';

export interface ViewerFrameVisibilityInput<T extends ViewerPreparedDrawItem> {
  readonly drawItems: readonly T[];
  readonly ssao: {
    readonly requested: boolean;
    readonly animationActive: boolean;
    readonly prepass?: TerraViewerSsaoPrepass;
    readonly initializing: boolean;
    readonly projection?: ArrayLike<number>;
    readonly inverseProjection?: ArrayLike<number>;
    readonly view?: ArrayLike<number>;
    readonly viewProjection?: ArrayLike<number>;
    release(): void;
    ensure(): void;
    disableAfterError(error: unknown): void;
    updateStatus(): void;
  };
  readonly deforming: boolean;
  readonly compactEnabled: boolean;
  readonly clusterEnabled: boolean;
  readonly compact?: ViewerWorkgroupCompactRenderState<T>;
  readonly cluster?: ViewerClusterRenderState<T>;
  readonly frustumPlanes?: readonly FrustumPlane[];
  /** Owner disables/releases the failed mode and updates viewer status. */
  onCompactFailure(error: unknown): void;
  onClusterFailure(error: unknown): void;
}

export interface ViewerFrameVisibilityResult {
  readonly useWorkgroupCompactDraw: boolean;
  readonly useClusterDraw: boolean;
}

/** Prepare SSAO and current culling inputs before CSM/Hi-Z frame decisions. */
export function prepareViewerFrameVisibility<T extends ViewerPreparedDrawItem>(
  input: ViewerFrameVisibilityInput<T>,
): ViewerFrameVisibilityResult {
  const ssao = input.ssao;
  if (ssao.requested) {
    if (ssao.animationActive) {
      if (ssao.prepass || ssao.initializing) ssao.release();
    } else if (!ssao.prepass && !ssao.initializing) {
      ssao.ensure();
    } else if (ssao.prepass && ssao.projection && ssao.inverseProjection && ssao.view && ssao.viewProjection) {
      const draws = input.drawItems.filter(item => item.instance.visible && isViewerSsaoDraw(item)).map(item => ({
        visible: item.instance.visible, mirrored: item.instance.mirrored, doubleSided: item.material.doubleSided,
        vertexBuffer: item.geometry.vertexBuffer, indexBuffer: item.geometry.indexBuffer,
        indexCount: item.geometry.indexCount, modelBindGroup: item.instance.modelBindGroup,
      }));
      try {
        ssao.prepass.render(draws, ssao.viewProjection, ssao.view,
          { projection: ssao.projection, inverseProjection: ssao.inverseProjection }, VIEWER_SSAO_OPTIONS);
      } catch (error) {
        ssao.release();
        ssao.disableAfterError(error);
      }
    }
    ssao.updateStatus();
  }
  let useWorkgroupCompactDraw = shouldEncodeViewerCompactDraw(input.deforming, input.compactEnabled, input.compact !== undefined);
  let useClusterDraw = shouldEncodeViewerClusterDraw(input.deforming, input.clusterEnabled, input.cluster !== undefined);
  if (useWorkgroupCompactDraw) {
    try {
      if (!input.frustumPlanes) throw new Error('Current camera frustum planes are unavailable.');
      input.compact!.resources.setFrustum(input.frustumPlanes);
    } catch (error) {
      input.onCompactFailure(error);
      useWorkgroupCompactDraw = false;
    }
  }
  if (useClusterDraw) {
    try {
      if (!input.frustumPlanes) throw new Error('Current camera frustum planes are unavailable.');
      input.cluster!.prepared.updateWorldBounds();
      input.cluster!.culling.updateClusters(input.cluster!.prepared.cullInputs);
      input.cluster!.culling.setFrustum(input.frustumPlanes);
    } catch (error) {
      input.onClusterFailure(error);
      useClusterDraw = false;
    }
  }
  return { useWorkgroupCompactDraw, useClusterDraw };
}
