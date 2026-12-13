import type { ViewerPreparedDrawItem } from '../viewer-scene-draw-stage.ts';
import type { TerraPunctualLightViewerIntegration, TerraPunctualViewerFrame,
  TerraPunctualViewerModeState } from '../../gltf/lighting/gltf-punctual-light-viewer-integration.ts';

export interface ViewerPunctualModeInput<T extends ViewerPreparedDrawItem> {
  readonly drawItems: readonly (T & { readonly attributeAwareLod?: unknown })[];
  readonly requested: boolean;
  readonly unlitMaterialPresent: boolean;
  readonly directionalShadowActive: boolean;
  readonly cascadedShadowActive: boolean;
  readonly ssaoActive: boolean;
  readonly clusterActive: boolean;
  readonly workgroupCompactActive: boolean;
  readonly skinningActive: boolean;
  readonly morphActive: boolean;
  readonly rendererMirrored: boolean;
  readonly hizActive: boolean;
  readonly specularIblActive: boolean;
  readonly lodRequested: boolean;
}

/** Shared mode snapshot; shadow selection additionally requires the current direct frame. */
export function viewerPunctualModes<T extends ViewerPreparedDrawItem>(
  input: ViewerPunctualModeInput<T>,
  currentFrame?: TerraPunctualViewerFrame,
  forShadow = false,
): TerraPunctualViewerModeState {
  return {
    directPbrEnabled: input.requested && (!forShadow || currentFrame?.lightingMode === 'punctual-direct'),
    unlitMaterialPresent: input.unlitMaterialPresent,
    directionalShadowActive: input.directionalShadowActive,
    cascadedShadowActive: input.cascadedShadowActive,
    ssaoActive: input.ssaoActive,
    clusterActive: input.clusterActive,
    workgroupCompactActive: input.workgroupCompactActive,
    skinningActive: input.skinningActive,
    morphActive: input.morphActive,
    mirrorWindingCompatible: input.drawItems.filter(item => item.instance.visible)
      .every(item => item.instance.mirrored === input.rendererMirrored),
    hizActive: input.hizActive,
    specularIblActive: input.specularIblActive,
    attributeAwareLodActive: input.lodRequested || input.drawItems.some(item => item.attributeAwareLod !== undefined),
  };
}

export interface ViewerPunctualFrameSelectionInput<T extends ViewerPreparedDrawItem> {
  readonly modes: ViewerPunctualModeInput<T>;
  readonly integration?: TerraPunctualLightViewerIntegration;
  readonly sceneUniformBuffer?: GPUBuffer;
  readonly diffuseShUniformBuffer?: GPUBuffer;
  readonly sceneBindGroup?: GPUBindGroup;
  readonly opaquePipeline?: GPURenderPipeline;
  readonly nodeCount: number;
  getNodeWorldMatrix(nodeIndex: number): ArrayLike<number> | undefined;
}
export interface ViewerPunctualFrameSelectionResult {
  readonly frame?: TerraPunctualViewerFrame;
  /** Undefined means preserve the existing status text. */
  readonly status?: string;
}

/** Select current imported-light buffers and direct pipeline before any shadow or Hi-Z work. */
export function selectViewerPunctualFrame<T extends ViewerPreparedDrawItem>(
  input: ViewerPunctualFrameSelectionInput<T>,
): ViewerPunctualFrameSelectionResult {
  const { integration, sceneUniformBuffer, diffuseShUniformBuffer, sceneBindGroup, opaquePipeline } = input;
  if (!integration || !sceneUniformBuffer || !diffuseShUniformBuffer || !sceneBindGroup || !opaquePipeline) {
    return { frame: undefined, status: input.modes.requested
      ? 'Fallback · imported-light renderer is unavailable; existing viewer lighting remains active.' : undefined };
  }
  const worldMatrices = Array.from({ length: input.nodeCount }, (_, index) => input.getNodeWorldMatrix(index));
  const frame = integration.selectFrame({
    modes: viewerPunctualModes(input.modes), sceneUniformBuffer, diffuseShUniformBuffer,
    worldMatrices, fallback: { pipeline: opaquePipeline, sceneBindGroup },
  });
  const status = input.modes.requested
    ? frame.lightingMode === 'punctual-direct'
      ? `Enabled · ${frame.controllerFrame.lights?.lightCount ?? 0} imported lights; direct OPAQUE PBR path.`
      : 'Fallback · ' + (frame.reason ?? 'imported direct lights are unavailable') + '; existing viewer lighting remains active.'
    : 'Disabled · existing direct-light path.';
  return { frame, status };
}
