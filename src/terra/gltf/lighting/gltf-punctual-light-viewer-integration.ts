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
  createTerraPunctualLightSceneController,
  type TerraPunctualLightSceneController,
  type TerraPunctualLightSceneControllerOptions,
  type TerraPunctualLightSceneFrame,
} from './gltf-punctual-light-scene-controller.ts';

export const TERRA_GLTF_PUNCTUAL_VIEWER_MATERIAL_ABI_BYTES = 160;

export interface TerraPunctualViewerModeState {
  /** Existing direct PBR path must be enabled by its owning viewer. */
  readonly directPbrEnabled: boolean;
  /** This single-pipeline route cannot preserve mixed KHR_materials_unlit shading. */
  readonly unlitMaterialPresent?: boolean;
  readonly directionalShadowActive: boolean;
  readonly cascadedShadowActive: boolean;
  readonly ssaoActive: boolean;
  readonly clusterActive: boolean;
  readonly workgroupCompactActive: boolean;
  readonly skinningActive: boolean;
  readonly morphActive: boolean;
  /** True only when every drawn instance uses the frontFace parity of this single renderer pipeline. */
  readonly mirrorWindingCompatible: boolean;
  readonly hizActive: boolean;
  readonly specularIblActive: boolean;
  readonly attributeAwareLodActive: boolean;
}

export interface TerraPunctualViewerFrameInput {
  readonly modes: TerraPunctualViewerModeState;
  readonly sceneUniformBuffer: GPUBuffer;
  readonly diffuseShUniformBuffer: GPUBuffer;
  /**
   * Current matrices from the same selected scene the viewer renders, in glTF node-index
   * order. Pass this after viewer animation/TRS updates to avoid stale transforms in the
   * controller's separately parsed binding scene. If omitted, the controller's parsed scene
   * matrices are used (static-scene/default path).
   */
  readonly worldMatrices?: PreparedWorldMatrices;
  /** Required; used whenever this direct-only route is gated or unavailable. */
  readonly fallback: TerraGltfPunctualPbrFallback;
}

export interface TerraPunctualViewerFrame {
  readonly lightingMode: 'punctual-direct' | 'fallback';
  readonly reason?: string;
  readonly controllerFrame: TerraPunctualLightSceneFrame;
  readonly selection: TerraGltfPunctualPbrSceneSelection;
}

export interface TerraPunctualLightViewerIntegration {
  readonly sceneController: TerraPunctualLightSceneController;
  readonly renderer?: TerraGltfPunctualPbrRendererPipeline;
  readonly rendererError?: string;
  /** Build a fresh frame selection. Call after animation/TRS evaluation and before encoding draws. */
  selectFrame(input: TerraPunctualViewerFrameInput): TerraPunctualViewerFrame;
  /** Owns the scene controller and its light buffer; shared renderer resources are caller-owned. */
  dispose(): Promise<void>;
}

export interface CreateTerraPunctualLightViewerIntegrationOptions {
  readonly scene?: TerraPunctualLightSceneControllerOptions;
  readonly renderer: TerraGltfPunctualPbrPipelineOptions;
  /**
   * Declared minimum size of group-1 binding 0 in renderer.materialLayout.
   * The current direct PBR MaterialUniforms ABI is 160 bytes. The WebGPU pipeline
   * creation validates the opaque bind-group layout against the WGSL resource.
   */
  readonly materialUniformBindingBytes: number;
}

const MODE_FIELDS: readonly (keyof TerraPunctualViewerModeState)[] = [
  'directPbrEnabled',
  'directionalShadowActive',
  'cascadedShadowActive',
  'ssaoActive',
  'clusterActive',
  'workgroupCompactActive',
  'skinningActive',
  'morphActive',
  'mirrorWindingCompatible',
  'hizActive',
  'specularIblActive',
  'attributeAwareLodActive',
];

export function terraPunctualViewerModeFallbackReason(modes: TerraPunctualViewerModeState): string | undefined {
  if (modes?.unlitMaterialPresent !== undefined && typeof modes.unlitMaterialPresent !== 'boolean') {
    return 'viewer unlit material state is malformed';
  }
  if (modes?.unlitMaterialPresent === true) {
    return 'KHR_materials_unlit requires per-material shading; imported direct PBR is disabled for this scene';
  }
  for (const field of MODE_FIELDS) {
    if (typeof modes?.[field] !== 'boolean') return 'viewer mode state is incomplete: ' + field;
  }
  if (!modes.directPbrEnabled) return 'direct PBR route is disabled';
  const gates: readonly [keyof TerraPunctualViewerModeState, string][] = [
    ['directionalShadowActive', 'directional shadows are active'],
    ['cascadedShadowActive', 'cascaded shadows are active'],
    ['ssaoActive', 'SSAO is active'],
    ['clusterActive', 'cluster rendering is active'],
    ['workgroupCompactActive', 'workgroup compact rendering is active'],
    ['skinningActive', 'skinning is active'],
    ['morphActive', 'morphing is active'],
    ['hizActive', 'Hi-Z draw path is active'],
    ['specularIblActive', 'specular IBL path is active'],
    ['attributeAwareLodActive', 'attribute-aware LOD is active'],
  ];
  const activeGate = gates.find(([field]) => modes[field])?.[1];
  if (activeGate) return activeGate;
  if (!modes.mirrorWindingCompatible) {
    return 'instance mirror winding does not match the direct renderer pipeline';
  }
  return undefined;
}

/**
 * The current coordinator has one OPAQUE raster pipeline per integration. It can only
 * enable imported direct lights when every parsed scene material is OPAQUE and has the
 * same sidedness state as that pipeline. This conservative all-material check also covers
 * materials not currently referenced by a visible primitive; callers may use a less
 * restrictive scene-specific check only after they have authoritative draw-material data.
 */
export function terraPunctualMaterialCompatibilityReason(
  materials: readonly Pick<StaticMaterial, 'alphaMode' | 'doubleSided'>[],
  rendererAlphaMode: StaticMaterial['alphaMode'] | undefined = 'OPAQUE',
  rendererDoubleSided = false,
  hasImplicitDefaultMaterial = materials.length === 0,
): string | undefined {
  if (rendererAlphaMode !== 'OPAQUE') {
    return 'punctual direct route only supports an OPAQUE renderer pipeline';
  }
  if (typeof rendererDoubleSided !== 'boolean') {
    return 'punctual direct renderer sidedness is invalid';
  }
  const expectedDoubleSided = rendererDoubleSided;
  if (hasImplicitDefaultMaterial && expectedDoubleSided) {
    return 'implicit default OPAQUE material sidedness does not match the punctual direct pipeline';
  }
  for (let index = 0; index < materials.length; index += 1) {
    const material = materials[index];
    if (!material || (material.alphaMode !== 'OPAQUE' && material.alphaMode !== 'MASK' && material.alphaMode !== 'BLEND')) {
      return `material ${index} has an unsupported alpha mode`;
    }
    if (material.alphaMode !== 'OPAQUE') {
      return `material ${index} uses ${material.alphaMode}; punctual direct route requires all materials to be OPAQUE`;
    }
    if (typeof material.doubleSided !== 'boolean') {
      return `material ${index} has invalid sidedness metadata`;
    }
    if (material.doubleSided !== expectedDoubleSided) {
      return `material ${index} sidedness does not match the punctual direct pipeline`;
    }
  }
  return undefined;
}

function fallbackSelection(
  fallback: TerraGltfPunctualPbrFallback,
): TerraGltfPunctualPbrSceneSelection {
  return {
    pipeline: fallback.pipeline,
    sceneBindGroup: fallback.sceneBindGroup,
    lightingMode: 'fallback',
  };
}

/**
 * Creates per-scene light state and attempts to build a direct-only PBR renderer
 * against the current 160-byte material ABI. The integration owns only the scene
 * controller/light buffer. Pass an existing fallback selection for every frame.
 *
 * Animation remains caller-owned: evaluate selected-scene TRS first, then call
 * selectFrame. CSM/directional shadows, SSAO, cluster/compact paths, skinning and
 * morphing select the caller's fallback. This coordinator does not edit or drive a viewer.
 */
export async function createTerraPunctualLightViewerIntegration(
  device: GPUDevice,
  glbBytes: ArrayBuffer | Uint8Array,
  options: CreateTerraPunctualLightViewerIntegrationOptions,
): Promise<TerraPunctualLightViewerIntegration> {
  if (options.materialUniformBindingBytes !== TERRA_GLTF_PUNCTUAL_VIEWER_MATERIAL_ABI_BYTES) {
    throw new Error(
      'punctual direct renderer requires the 160-byte viewer material ABI; got ' +
      String(options.materialUniformBindingBytes),
    );
  }

  const sceneController = await createTerraPunctualLightSceneController(device, glbBytes, options.scene ?? {});
  let renderer: TerraGltfPunctualPbrRendererPipeline | undefined;
  let rendererError: string | undefined;
  try {
    renderer = await createTerraGltfPunctualPbrRendererPipeline(device, options.renderer);
  } catch (error) {
    rendererError = error instanceof Error ? error.message : String(error);
  }

  const materialCompatibilityReason = terraPunctualMaterialCompatibilityReason(
    sceneController.importedScene?.materials ?? [],
    options.renderer.alphaMode,
    options.renderer.doubleSided ?? false,
    sceneController.importedScene?.primitives.some((primitive) => primitive.materialIndex === undefined) ?? true,
  );

  let disposePromise: Promise<void> | undefined;
  let cachedSceneUniform: GPUBuffer | undefined;
  let cachedDiffuseSh: GPUBuffer | undefined;
  let cachedLights: TerraPunctualLightSceneFrame['lights'];
  let cachedSceneBindGroup: GPUBindGroup | undefined;
  const integration: TerraPunctualLightViewerIntegration = {
    sceneController,
    get renderer() { return renderer; },
    get rendererError() { return rendererError; },
    selectFrame(input): TerraPunctualViewerFrame {
      const gatedReason = terraPunctualViewerModeFallbackReason(input.modes) ?? materialCompatibilityReason;
      const controllerFrame = sceneController.updateFrame({
        directLightingEligible: gatedReason === undefined && renderer !== undefined,
        fallbackReason: gatedReason ?? rendererError ?? 'direct PBR renderer is unavailable',
        worldMatrices: input.worldMatrices,
      });
      if (controllerFrame.mode !== 'punctual-direct' || !renderer || !controllerFrame.lights) {
        const reason = controllerFrame.reason ?? rendererError ?? gatedReason ?? 'punctual direct lighting is unavailable';
        return {
          lightingMode: 'fallback',
          reason,
          controllerFrame,
          selection: fallbackSelection(input.fallback),
        };
      }

      try {
        const cached = cachedSceneUniform === input.sceneUniformBuffer &&
          cachedDiffuseSh === input.diffuseShUniformBuffer &&
          cachedLights === controllerFrame.lights &&
          cachedSceneBindGroup !== undefined;
        const selection = cached
          ? {
              pipeline: renderer.pipeline,
              sceneBindGroup: cachedSceneBindGroup!,
              lightingMode: 'punctual-direct' as const,
            }
          : renderer.selectSceneBinding({
              sceneUniformBuffer: input.sceneUniformBuffer,
              diffuseShUniformBuffer: input.diffuseShUniformBuffer,
              lights: controllerFrame.lights,
            }, { fallback: input.fallback });
        if (selection.lightingMode !== 'punctual-direct') {
          return {
            lightingMode: 'fallback',
            reason: 'renderer selected a fallback binding',
            controllerFrame,
            selection,
          };
        }
        cachedSceneUniform = input.sceneUniformBuffer;
        cachedDiffuseSh = input.diffuseShUniformBuffer;
        cachedLights = controllerFrame.lights;
        cachedSceneBindGroup = selection.sceneBindGroup;
        return { lightingMode: 'punctual-direct', controllerFrame, selection };
      } catch (error) {
        return {
          lightingMode: 'fallback',
          reason: error instanceof Error ? error.message : String(error),
          controllerFrame,
          selection: fallbackSelection(input.fallback),
        };
      }
    },
    dispose(): Promise<void> {
      if (!disposePromise) {
        disposePromise = (async () => {
          await sceneController.dispose();
          cachedSceneUniform = undefined;
          cachedDiffuseSh = undefined;
          cachedLights = undefined;
          cachedSceneBindGroup = undefined;
        })();
      }
      return disposePromise;
    },
  };
  return Object.freeze(integration);
}
