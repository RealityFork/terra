import { parseStaticGLB } from '../gltf/gltf-static-mesh.ts';
import { filterViewerCsmStaticCastersForDynamicScene } from './lighting/viewer-csm-dynamic-static-filter.ts';
import type { ViewerSceneData, Bounds } from './viewer-scene-geometry.ts';
import type { StaticSceneGLB } from '../gltf/gltf-static-scene.ts';
import type { GltfTextureTransformDocument } from '../gltf/materials/gltf-texture-transform.ts';
import type { GltfMorphSkinPntViewerScenePlan } from '../gltf/animation/gltf-morph-skin-pnt-viewer-plan.ts';
import type { TerraTexture } from '../materials/texture.ts';
import type { createViewerCsmSceneController } from './lighting/viewer-csm-scene-controller.ts';
import type { createViewerDirectionalShadowController } from './lighting/viewer-directional-shadow-controller.ts';

export interface ViewerSceneShadowPreparationInput {
  readonly fileBytes: ArrayBuffer;
  readonly parsed: ViewerSceneData;
  readonly gltfDocument: GltfTextureTransformDocument;
  readonly bounds: Bounds;
  readonly requestId: number;
  readonly isCurrent: () => boolean;
  readonly hasClip: boolean;
  readonly sceneHasMorphSkin: boolean;
  readonly sceneHasSkins: boolean;
  readonly sceneHasMorphTargets: boolean;
  readonly sceneHasPbrUv1: boolean;
  readonly sceneHasNormalOcclusionUv: boolean;
  readonly morphSkinCsmScenePlan?: GltfMorphSkinPntViewerScenePlan;
  readonly maskTextures: ReadonlyMap<number, TerraTexture>;
  /** Borrowed from active viewer scene; caller retains it through CSM retirement. */
  readonly whiteFallback?: TerraTexture;
  readonly morphCsmPipelinesReady: () => boolean;
  readonly prepareDirectional: ReturnType<typeof createViewerDirectionalShadowController>['prepare'];
  readonly prepareCsm: ReturnType<typeof createViewerCsmSceneController>['prepare'];
  readonly setDirectionalUnavailable: (reason: string) => void;
  readonly setCsmUnavailable: (reason: string) => void;
}

/** Orchestrates scene activation; shadow controllers retain all GPU ownership. */
export async function prepareViewerSceneShadows(input: ViewerSceneShadowPreparationInput): Promise<'ready' | 'stale'> {
  const { parsed, fileBytes, gltfDocument, bounds, requestId } = input;
  if (!input.isCurrent()) return 'stale';
  if (input.sceneHasMorphSkin) {
    input.setDirectionalUnavailable('Single-map directional shadows are unavailable for animated morph+skin; the opt-in CSM path is available when its full cascade gate passes.');
    try {
      const maskMeshData = parseStaticGLB(fileBytes, {
        sceneHandling: 'external', animationHandling: 'external', morphHandling: 'external',
        textureHandling: 'external', textureTransformHandling: 'external', emissiveStrengthHandling: 'external',
      });
      const dynamicMeshes = [...new Set((input.morphSkinCsmScenePlan?.entries ?? []).map(entry => entry.key.meshIndex))];
      const selection = filterViewerCsmStaticCastersForDynamicScene(
        { scene: parsed.scene, primitives: parsed.primitives, materials: parsed.materials }, gltfDocument, dynamicMeshes);
      const staticScene: ViewerSceneData = { ...selection.scene, animations: [] };
      const omitted = new Set(selection.omittedMeshIndices);
      const maskScene: StaticSceneGLB = { scene: parsed.scene,
        primitives: maskMeshData.primitives.filter(primitive => !omitted.has(primitive.meshIndex)), materials: maskMeshData.materials };
      if (!input.whiteFallback) throw new Error('CSM white fallback texture was not created');
      await input.prepareCsm(staticScene, maskScene, gltfDocument, input.maskTextures, input.whiteFallback,
        bounds.radius, requestId, true);
      if (!input.isCurrent()) return 'stale';
      if (!input.morphCsmPipelinesReady()) input.setCsmUnavailable(
        'Morph+skin CSM unavailable; required current-pose caster or receiver pipeline did not initialize.');
    } catch (error) {
      if (!input.isCurrent()) return 'stale';
      input.setCsmUnavailable('Morph+skin CSM unavailable; direct rendering remains active: ' +
        (error instanceof Error ? error.message : String(error)));
    }
  } else if (input.sceneHasSkins || input.sceneHasMorphTargets || input.sceneHasPbrUv1 || input.sceneHasNormalOcclusionUv) {
    input.setDirectionalUnavailable(input.sceneHasNormalOcclusionUv
      ? 'Directional shadows are unavailable for the 224-byte normal/occlusion UV direct-only subset.'
      : input.sceneHasPbrUv1 ? 'Directional shadows are unavailable for the TEXCOORD_1 PBR direct-only subset.'
      : input.sceneHasMorphTargets ? 'Directional shadows are unavailable for the GPU-morphed subset.'
      : 'Directional shadows are unavailable for the GPU-skinned subset.');
    input.setCsmUnavailable(input.sceneHasNormalOcclusionUv
      ? 'CSM unavailable for 224-byte normal/occlusion UV direct-only scenes.'
      : input.sceneHasPbrUv1 ? 'CSM unavailable for TEXCOORD_1 PBR direct-only scenes.'
      : input.sceneHasMorphTargets ? 'CSM unavailable for GPU-morphed scenes.'
      : 'CSM unavailable for GPU-skinned scenes.');
  } else {
    await input.prepareDirectional(bounds.center, bounds.radius, input.hasClip, requestId);
    if (!input.isCurrent()) return 'stale';
    if (parsed.animations.length === 0) {
      try {
        const maskMeshData = parseStaticGLB(fileBytes, {
          sceneHandling: 'external', animationHandling: 'external', textureHandling: 'external',
          textureTransformHandling: 'external', emissiveStrengthHandling: 'external',
        });
        const maskScene: StaticSceneGLB = { scene: parsed.scene, primitives: maskMeshData.primitives, materials: maskMeshData.materials };
        if (!input.whiteFallback) throw new Error('CSM white fallback texture was not created');
        await input.prepareCsm(parsed, maskScene, gltfDocument, input.maskTextures, input.whiteFallback,
          bounds.radius, requestId);
      } catch (error) {
        if (!input.isCurrent()) return 'stale';
        input.setCsmUnavailable('CSM unavailable; single-map directional shadows remain available: ' +
          (error instanceof Error ? error.message : String(error)));
      }
    } else {
      input.setCsmUnavailable('CSM unavailable: animation clips are outside the static subset.');
    }
  }
  return input.isCurrent() ? 'ready' : 'stale';
}
