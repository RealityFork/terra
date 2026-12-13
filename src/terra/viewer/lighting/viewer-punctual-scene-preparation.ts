import { createTerraPunctualLightViewerIntegration, TERRA_GLTF_PUNCTUAL_VIEWER_MATERIAL_ABI_BYTES,
  type TerraPunctualLightViewerIntegration } from '../../gltf/lighting/gltf-punctual-light-viewer-integration.ts';
import { createTerraPunctualShadowSceneAdapter, type TerraPunctualShadowSceneAdapter } from '../../gltf/lighting/gltf-punctual-shadow-scene-adapter.ts';
import { createTerraPunctualShadowViewerPipelines, type TerraPunctualShadowViewerPipelines } from '../../gltf/lighting/gltf-punctual-shadow-viewer-renderer.ts';

export interface ViewerPunctualScenePreparationInput {
  readonly device: GPUDevice;
  readonly fileBytes: ArrayBuffer;
  readonly hasExtension: boolean;
  readonly sceneIndex: number | null;
  readonly drawItems: readonly { readonly instance: { readonly visible: boolean; readonly mirrored: boolean };
    readonly material: { readonly doubleSided: boolean } }[];
  readonly materialLayout: GPUBindGroupLayout;
  readonly modelLayout: GPUBindGroupLayout;
  readonly format: GPUTextureFormat;
  readonly isCurrent: () => boolean;
}
export interface ViewerPunctualScenePreparationFactories {
  readonly createLight: typeof createTerraPunctualLightViewerIntegration;
  readonly createShadowAdapter: typeof createTerraPunctualShadowSceneAdapter;
  readonly createShadowPipelines: typeof createTerraPunctualShadowViewerPipelines;
}
export type ViewerPunctualScenePreparationResult =
  | Readonly<{ state: 'absent' | 'stale' }>
  | Readonly<{
      state: 'ready';
      rendererMirrored: boolean;
      /** Optional shadow failure does not disable the successfully prepared direct light. */
      shadowError?: string;
      transferOwnership(): { integration: TerraPunctualLightViewerIntegration;
        shadowAdapter?: TerraPunctualShadowSceneAdapter; shadowPipelines?: TerraPunctualShadowViewerPipelines };
      dispose(): Promise<void>;
    }>;

/** Prepares a scene-bound punctual candidate; no caller-owned source buffers are destroyed. */
export async function prepareViewerPunctualScene(
  input: ViewerPunctualScenePreparationInput,
  factories: ViewerPunctualScenePreparationFactories = {
    createLight: createTerraPunctualLightViewerIntegration,
    createShadowAdapter: createTerraPunctualShadowSceneAdapter,
    createShadowPipelines: createTerraPunctualShadowViewerPipelines,
  },
): Promise<ViewerPunctualScenePreparationResult> {
  if (!input.hasExtension) return Object.freeze({ state: 'absent' });
  if (!input.isCurrent()) return Object.freeze({ state: 'stale' });
  const visible = input.drawItems.filter(item => item.instance.visible);
  const rendererMirrored = visible.length > 0 && visible.every(item => item.instance.mirrored);
  const doubleSided = input.drawItems.length > 0 && input.drawItems.every(item => item.material.doubleSided);
  const vertexBuffers: GPUVertexBufferLayout[] = [{
    arrayStride: 64, attributes: [
      { shaderLocation: 0, offset: 0, format: 'float32x3' },
      { shaderLocation: 1, offset: 12, format: 'float32x3' },
      { shaderLocation: 2, offset: 24, format: 'float32x2' },
      { shaderLocation: 3, offset: 32, format: 'float32x4' },
      { shaderLocation: 4, offset: 48, format: 'float32x4' },
    ],
  }];
  const primitive: GPUPrimitiveState = { topology: 'triangle-list', frontFace: rendererMirrored ? 'cw' : 'ccw',
    cullMode: doubleSided ? 'none' : 'back' };
  const depthStencil: GPUDepthStencilState = { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' };
  const scene = { maxLights: 256, ...(input.sceneIndex === null ? {} : { sceneIndex: input.sceneIndex }) };
  let integration: TerraPunctualLightViewerIntegration | undefined;
  let shadowAdapter: TerraPunctualShadowSceneAdapter | undefined;
  let shadowPipelines: TerraPunctualShadowViewerPipelines | undefined;
  let transferred = false;
  let disposal: Promise<void> | undefined;
  const dispose = () => disposal ??= (async () => {
    try { shadowPipelines?.dispose(); } catch { /* Continue cleanup. */ }
    try { await shadowAdapter?.dispose(); } catch { /* Continue cleanup. */ }
    try { await integration?.dispose(); } catch { /* Continue cleanup. */ }
  })();
  try {
    integration = await factories.createLight(input.device, input.fileBytes, {
      scene, materialUniformBindingBytes: TERRA_GLTF_PUNCTUAL_VIEWER_MATERIAL_ABI_BYTES,
      renderer: { format: input.format, materialLayout: input.materialLayout, modelLayout: input.modelLayout,
        vertexBuffers, alphaMode: 'OPAQUE', doubleSided, mirrored: rendererMirrored, primitive, depthStencil,
        label: 'Terra viewer imported KHR_lights_punctual direct PBR' },
    });
    if (!input.isCurrent()) { await dispose(); return Object.freeze({ state: 'stale' }); }
    let shadowError: string | undefined;
    try {
      shadowAdapter = await factories.createShadowAdapter(input.device, input.fileBytes, scene);
      if (!input.isCurrent()) { await dispose(); return Object.freeze({ state: 'stale' }); }
      shadowPipelines = await factories.createShadowPipelines(input.device, {
        format: input.format, materialLayout: input.materialLayout, modelLayout: input.modelLayout,
        vertexBuffers, alphaMode: 'OPAQUE', doubleSided, mirrored: rendererMirrored, primitive, depthStencil,
        label: 'Terra viewer imported punctual point/spot shadow variants',
      });
    } catch (error) {
      try { shadowPipelines?.dispose(); } catch { /* Preserve light integration. */ }
      shadowPipelines = undefined;
      try { await shadowAdapter?.dispose(); } catch { /* Preserve light integration. */ }
      shadowAdapter = undefined;
      shadowError = error instanceof Error ? error.message : String(error);
    }
    if (!input.isCurrent()) { await dispose(); return Object.freeze({ state: 'stale' }); }
    const readyIntegration = integration;
    return Object.freeze({
      state: 'ready', rendererMirrored, ...(shadowError !== undefined ? { shadowError } : {}),
      transferOwnership() {
        if (transferred || disposal || !input.isCurrent()) throw new Error('Punctual scene candidate is no longer current.');
        transferred = true;
        return { integration: readyIntegration, shadowAdapter, shadowPipelines };
      },
      dispose() { return transferred ? Promise.resolve() : dispose(); },
    });
  } catch (error) {
    if (!transferred) await dispose();
    throw error;
  }
}
