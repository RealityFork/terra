import type { PreparedWorldMatrices } from './gltf-punctual-light-adapter.ts';
import type { StaticMaterial } from '../gltf-static-mesh.ts';
import {
  createTerraGltfPunctualPbrRendererPipeline,
  type TerraGltfPunctualPbrFallback,
  type TerraGltfPunctualPbrPipelineOptions,
  type TerraGltfPunctualPbrRendererPipeline,
  type TerraGltfPunctualPbrSceneSelection,
} from './gltf-punctual-pbr-renderer.ts';
import {
  TERRA_GLTF_PUNCTUAL_VIEWER_MATERIAL_ABI_BYTES,
  terraPunctualViewerModeFallbackReason,
  type TerraPunctualViewerModeState,
} from './gltf-punctual-light-viewer-integration.ts';
export { TERRA_GLTF_PUNCTUAL_VIEWER_MATERIAL_ABI_BYTES };

import {
  createTerraPunctualLightSceneController,
  type TerraPunctualLightSceneController,
  type TerraPunctualLightSceneControllerOptions,
  type TerraPunctualLightSceneFrame,
} from './gltf-punctual-light-scene-controller.ts';

export type TerraPunctualVariantViewerModes = Omit<TerraPunctualViewerModeState, 'mirrorWindingCompatible'>;
export type TerraPunctualVariantRendererOptions = Omit<
  TerraGltfPunctualPbrPipelineOptions,
  'alphaMode' | 'doubleSided' | 'mirrored' | 'primitive'
>;

export interface TerraPunctualLightDrawItem {
  readonly material: Pick<StaticMaterial, 'alphaMode' | 'doubleSided'>;
  readonly mirrored: boolean;
}

export interface TerraPunctualLightPipelineVariantFrame {
  readonly lightingMode: 'punctual-direct' | 'fallback';
  readonly reason?: string;
  readonly controllerFrame: TerraPunctualLightSceneFrame;
  /** Select a matching OPAQUE pipeline for this draw item, or return its supplied fallback. */
  selectDrawItem(
    item: TerraPunctualLightDrawItem,
    fallback: TerraGltfPunctualPbrFallback,
  ): TerraGltfPunctualPbrSceneSelection;
}

export interface TerraPunctualLightPipelineVariantSet {
  readonly sceneController: TerraPunctualLightSceneController;
  readonly pipelines: Readonly<Record<'single' | 'singleMirrored' | 'double' | 'doubleMirrored', TerraGltfPunctualPbrRendererPipeline>>;
  readonly rendererError?: string;
  selectFrame(input: {
    readonly modes: TerraPunctualVariantViewerModes;
    readonly sceneUniformBuffer: GPUBuffer;
    readonly diffuseShUniformBuffer: GPUBuffer;
    readonly worldMatrices?: PreparedWorldMatrices;
  }): TerraPunctualLightPipelineVariantFrame;
  dispose(): Promise<void>;
}

export interface CreateTerraPunctualLightPipelineVariantSetOptions {
  readonly scene?: TerraPunctualLightSceneControllerOptions;
  readonly renderer: TerraPunctualVariantRendererOptions;
  readonly materialUniformBindingBytes: number;
}

function variantPrimitive(doubleSided: boolean, mirrored: boolean): GPUPrimitiveState {
  return {
    topology: 'triangle-list',
    frontFace: mirrored ? 'cw' : 'ccw',
    cullMode: doubleSided ? 'none' : 'back',
  };
}

function allMaterialsOpaqueReason(
  materials: readonly Pick<StaticMaterial, 'alphaMode' | 'doubleSided'>[],
): string | undefined {
  for (let index = 0; index < materials.length; index += 1) {
    const material = materials[index];
    if (!material || material.alphaMode !== 'OPAQUE') {
      return `material ${index} is not OPAQUE; punctual PBR variants preserve MASK/BLEND through fallback`;
    }
    if (typeof material.doubleSided !== 'boolean') {
      return `material ${index} has invalid doubleSided metadata`;
    }
  }
  return undefined;
}

function fallbackSelection(fallback: TerraGltfPunctualPbrFallback): TerraGltfPunctualPbrSceneSelection {
  return { ...fallback, lightingMode: 'fallback' };
}

/**
 * Build the four raster variants required for a mixed mirrored/single-/double-sided
 * OPAQUE scene. This remains a standalone orchestration helper; it does not create
 * geometry pipelines for MASK/BLEND or enable those materials.
 *
 * The four pipelines currently have separate shader/layout objects. They are bounded
 * to exactly four scene variants; bind groups are cached per variant and rebuilt only
 * when a buffer/light-buffer identity changes. Device and queue ownership must match
 * the scene controller and every supplied DrawItem buffer.
 */
export async function createTerraPunctualLightPipelineVariantSet(
  device: GPUDevice,
  glbBytes: ArrayBuffer | Uint8Array,
  options: CreateTerraPunctualLightPipelineVariantSetOptions,
): Promise<TerraPunctualLightPipelineVariantSet> {
  if (options.materialUniformBindingBytes !== TERRA_GLTF_PUNCTUAL_VIEWER_MATERIAL_ABI_BYTES) {
    throw new Error(
      'punctual PBR variant set requires the 160-byte viewer material ABI; got ' +
      String(options.materialUniformBindingBytes),
    );
  }

  const sceneController = await createTerraPunctualLightSceneController(device, glbBytes, options.scene ?? {});
  const materials = sceneController.importedScene?.materials ?? [];
  const materialReason = allMaterialsOpaqueReason(materials);

  const variants = [
    ['single', false, false],
    ['singleMirrored', false, true],
    ['double', true, false],
    ['doubleMirrored', true, true],
  ] as const;
  const built: Partial<Record<(typeof variants)[number][0], TerraGltfPunctualPbrRendererPipeline>> = {};
  let rendererError: string | undefined;
  try {
    for (const [name, doubleSided, mirrored] of variants) {
      built[name] = await createTerraGltfPunctualPbrRendererPipeline(device, {
        ...options.renderer,
        alphaMode: 'OPAQUE',
        doubleSided,
        mirrored,
        primitive: variantPrimitive(doubleSided, mirrored),
        label: (options.renderer.label ?? 'Terra imported punctual PBR') + ' ' + name,
      });
    }
  } catch (error) {
    rendererError = error instanceof Error ? error.message : String(error);
    await sceneController.dispose();
    throw new Error('unable to prepare all four punctual PBR variants: ' + rendererError);
  }

  const pipelines = built as Record<(typeof variants)[number][0], TerraGltfPunctualPbrRendererPipeline>;
  const bindGroupCache = new Map<number, {
    readonly scene: GPUBuffer;
    readonly diffuse: GPUBuffer;
    readonly lights: TerraPunctualLightSceneFrame['lights'];
    readonly bindGroup: GPUBindGroup;
  }>();
  let disposePromise: Promise<void> | undefined;

  const set: TerraPunctualLightPipelineVariantSet = {
    sceneController,
    pipelines: Object.freeze(pipelines),
    get rendererError() { return rendererError; },
    selectFrame(input): TerraPunctualLightPipelineVariantFrame {
      const modes: TerraPunctualViewerModeState = {
        ...input.modes,
        // Raster winding parity is handled per item by the four-pipeline set.
        mirrorWindingCompatible: true,
      };
      const gateReason = terraPunctualViewerModeFallbackReason(modes) ?? materialReason;
      const controllerFrame = sceneController.updateFrame({
        directLightingEligible: gateReason === undefined,
        fallbackReason: gateReason ?? rendererError ?? 'direct PBR variant set is unavailable',
        worldMatrices: input.worldMatrices,
      });
      const lightingMode = controllerFrame.mode === 'punctual-direct' && !rendererError && !materialReason
        ? 'punctual-direct' as const
        : 'fallback' as const;
      const reason = lightingMode === 'fallback'
        ? controllerFrame.reason ?? materialReason ?? rendererError ?? 'punctual direct lights are unavailable'
        : undefined;
      return Object.freeze({
        lightingMode,
        ...(reason ? { reason } : {}),
        controllerFrame,
        selectDrawItem(item: TerraPunctualLightDrawItem, fallback: TerraGltfPunctualPbrFallback) {
          if (lightingMode !== 'punctual-direct') return fallbackSelection(fallback);
          if (!item || !item.material || item.material.alphaMode !== 'OPAQUE') {
            return fallbackSelection(fallback);
          }
          if (typeof item.material.doubleSided !== 'boolean' || typeof item.mirrored !== 'boolean') {
            return fallbackSelection(fallback);
          }
          const key = (item.material.doubleSided ? 2 : 0) | (item.mirrored ? 1 : 0);
          const name = item.material.doubleSided
            ? (item.mirrored ? 'doubleMirrored' : 'double')
            : (item.mirrored ? 'singleMirrored' : 'single');
          const renderer = pipelines[name];
          const lights = controllerFrame.lights;
          if (!lights || lights.status !== 'ready' || lights.error !== undefined || lights.lightCount === 0) {
            return fallbackSelection(fallback);
          }
          const cached = bindGroupCache.get(key);
          if (cached &&
              cached.scene === input.sceneUniformBuffer &&
              cached.diffuse === input.diffuseShUniformBuffer &&
              cached.lights === lights) {
            return {
              pipeline: renderer.pipeline,
              sceneBindGroup: cached.bindGroup,
              lightingMode: 'punctual-direct' as const,
            };
          }
          try {
            const selection = renderer.selectSceneBinding({
              sceneUniformBuffer: input.sceneUniformBuffer,
              diffuseShUniformBuffer: input.diffuseShUniformBuffer,
              lights,
            }, { fallback });
            if (selection.lightingMode !== 'punctual-direct') return fallbackSelection(fallback);
            bindGroupCache.set(key, {
              scene: input.sceneUniformBuffer,
              diffuse: input.diffuseShUniformBuffer,
              lights,
              bindGroup: selection.sceneBindGroup,
            });
            return selection;
          } catch {
            return fallbackSelection(fallback);
          }
        },
      });
    },
    dispose(): Promise<void> {
      if (!disposePromise) {
        disposePromise = (async () => {
          bindGroupCache.clear();
          await sceneController.dispose();
        })();
      }
      return disposePromise;
    },
  };
  return Object.freeze(set);
}
