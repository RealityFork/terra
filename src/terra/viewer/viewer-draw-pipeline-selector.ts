import type { ViewerPreparedDrawItem } from './viewer-scene-draw-stage.ts';
import type { ViewerPbrUv1PipelineVariants, ViewerNormalOcclusionPipelineVariants, ViewerUnlitPipelineVariants } from './viewer-pipeline-factory.ts';
import type { ViewerSpecularPipelineSet } from './viewer-main-pipeline-bootstrap.ts';
import { isViewerSsaoDraw } from './effects/viewer-ssao-controller.ts';

export type ViewerPipelineVariants = (index: number) => GPURenderPipeline | undefined;
export interface ViewerDrawPipelineSnapshot {
  readonly csmActive: boolean; readonly directionalActive: boolean; readonly directionalReady: boolean;
  readonly ssaoEnabled: boolean; readonly specularActive: boolean; readonly punctualActive: boolean;
  readonly clusterEnabled: boolean; readonly compactEnabled: boolean; readonly hizRequested: boolean; readonly lodActive: boolean;
  readonly sceneHasNormalOcclusionUv: boolean; readonly sceneHasPbrUv1: boolean;
  readonly unlit?: ViewerUnlitPipelineVariants;
  readonly normalOcclusion?: ViewerNormalOcclusionPipelineVariants;
  readonly pbrUv1?: ViewerPbrUv1PipelineVariants;
  readonly specular?: ViewerSpecularPipelineSet;
  readonly direct: ViewerPipelineVariants; readonly transparent: ViewerPipelineVariants; readonly directional: ViewerPipelineVariants;
  readonly ssao: ViewerPipelineVariants; readonly ssaoShadow: ViewerPipelineVariants;
  readonly skinned: ViewerPipelineVariants; readonly skinnedPnt: ViewerPipelineVariants;
  selectMorphCsm(doubleSided: boolean, mirrored: boolean): GPURenderPipeline | undefined;
  selectStaticCsm(doubleSided: boolean, mirrored: boolean): GPURenderPipeline | undefined;
}

export function selectViewerDrawPipeline(item: ViewerPreparedDrawItem, s: ViewerDrawPipelineSnapshot): GPURenderPipeline {
  const mirrored = item.instance.mirrored, doubleSided = item.material.doubleSided;
  const variant = (mirrored ? 1 : 0) + (doubleSided ? 2 : 0);
  const directional = s.directionalActive && s.directionalReady;
  if (item.material.isUnlit) {
    if (item.skinningPntDeformer || item.morphSkinPntInstance || item.skinningDeformer || item.morphDeformer)
      throw new Error('KHR_materials_unlit with skinning or morph deformation is unsupported in this viewer subset.');
    if (s.csmActive) throw new Error('CSM is disabled for scenes containing KHR_materials_unlit materials.');
    if (s.specularActive) throw new Error('Specular IBL is disabled for scenes containing KHR_materials_unlit materials.');
    if (!s.unlit) throw new Error('Unlit viewer pipeline variants are unavailable; refusing PBR fallback.');
    if (item.material.alphaMode === 'BLEND') return s.unlit.directTransparent[variant]!;
    if (s.ssaoEnabled && isViewerSsaoDraw(item)) return (directional ? s.unlit.ssaoShadow : s.unlit.ssao)[variant]!;
    if (directional) return s.unlit.shadow[variant]!;
    return s.unlit.direct[variant]!;
  }
  if (item.material.usesNormalOcclusionUv) {
    if (!s.sceneHasNormalOcclusionUv || !s.normalOcclusion)
      throw new Error('The normal/occlusion transform draw is missing its 224-byte material pipeline/scene state.');
    if (s.csmActive || s.directionalActive || s.ssaoEnabled || s.specularActive || s.punctualActive ||
        s.clusterEnabled || s.compactEnabled || s.hizRequested || s.lodActive)
      throw new Error('224-byte normal/occlusion draws require direct OPAQUE PBR mode.');
    return (item.material.usesPbrUv1 || item.material.usesNormalOcclusionUv1
      ? s.normalOcclusion.directUv1 : s.normalOcclusion.direct)[variant]!;
  }
  if (item.material.usesPbrUv1) {
    if (!s.sceneHasPbrUv1 || !s.pbrUv1) throw new Error('The TEXCOORD_1 material draw is missing its matching prepared pipeline/scene state.');
    if (s.csmActive || s.directionalActive || s.ssaoEnabled || s.specularActive || s.punctualActive ||
        s.clusterEnabled || s.compactEnabled || s.hizRequested)
      throw new Error('TEXCOORD_1 MR/emissive draws require direct PBR mode; unsupported lighting/culling modes are blocked.');
    return s.pbrUv1.direct[variant]!;
  }
  if (item.skinningPntDeformer || item.morphSkinPntInstance) {
    if (s.csmActive && item.morphSkinPntInstance) {
      const pipeline = s.selectMorphCsm(doubleSided, mirrored);
      if (!pipeline) throw new Error('Morph+skin CSM receiver pipelines are unavailable; suppressing the deformed draw.');
      return pipeline;
    }
    const pipeline = s.skinnedPnt(variant);
    if (!pipeline) throw new Error('A PNT normal-mapped draw has no compatible direct GPU deformation pipeline.');
    return pipeline;
  }
  if (item.skinningDeformer || item.morphDeformer) {
    const pipeline = s.skinned(variant);
    if (!pipeline) throw new Error('A deformed draw has no compatible direct GPU deformation pipeline.');
    return pipeline;
  }
  if (s.csmActive && item.material.alphaMode === 'OPAQUE') {
    const pipeline = s.selectStaticCsm(doubleSided, mirrored);
    if (!pipeline) throw new Error('A complete cascaded-shadow pipeline set is not initialized.');
    return pipeline;
  }
  if (s.specularActive && s.specular) {
    const x = s.specular;
    if (item.material.alphaMode === 'BLEND') {
      return doubleSided ? (mirrored ? x.mirroredDoubleSidedTransparent : x.doubleSidedTransparent)
        : (mirrored ? x.mirroredTransparent : x.transparent);
    }
    return doubleSided ? (mirrored ? x.mirroredDoubleSided : x.doubleSided)
      : (mirrored ? x.mirrored : x.opaque);
  }
  if (s.ssaoEnabled && isViewerSsaoDraw(item)) {
    const pipeline = (directional ? s.ssaoShadow : s.ssao)(variant);
    if (pipeline) return pipeline;
  }
  const pipeline = (item.material.alphaMode === 'BLEND' ? s.transparent
    : item.material.alphaMode === 'OPAQUE' && directional ? s.directional : s.direct)(variant);
  if (!pipeline) throw new Error('A required viewer draw pipeline is not initialized.');
  return pipeline;
}
