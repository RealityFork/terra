import { createViewerPostprocessResourceOwner } from '../../../../src/terra/viewer/effects/viewer-postprocess-resource-owner.ts';
import { routeViewerFrame } from '../../../../src/terra/viewer/viewer-frame-routing.ts';
import { createViewerLifetime, cleanupViewerFailedInitialization } from '../../../../src/terra/viewer/viewer-lifetime.ts';
import { createViewerCsmResourceOwner } from '../../../../src/terra/viewer/lighting/viewer-csm-resource-owner.ts';
import { createViewerClusterSceneOwner } from '../../../../src/terra/viewer/geometry/viewer-cluster-scene-owner.ts';
import { createViewerShadowModeController } from '../../../../src/terra/viewer/lighting/viewer-shadow-mode-controller.ts';
import { createViewerDrawSceneOwner } from '../../../../src/terra/viewer/viewer-draw-scene-owner.ts';
import { createViewerDeformationSceneOwner } from '../../../../src/terra/viewer/animation/viewer-deformation-scene-owner.ts';
import { createViewerCsmSelectionController, csmPipelineForVariant, type ViewerCsmPipelineSet } from '../../../../src/terra/viewer/lighting/viewer-csm-selection-controller.ts';
import { createViewerPunctualSceneOwner } from '../../../../src/terra/viewer/lighting/viewer-punctual-scene-owner.ts';
import { createViewerCameraUniformController } from '../../../../src/terra/viewer/viewer-camera-uniform-controller.ts';
import type { Bounds } from '../../../../src/terra/viewer/viewer-scene-geometry.ts';
import { prepareViewerSceneRequest } from '../../../../src/terra/viewer/viewer-scene-request.ts';
import { browserModelCodecs, normalizeBrowserGlb } from '../host/host-browser-model-codecs.ts';
import { bindViewerGeneratedFixtures } from './viewer-generated-fixtures.ts';
import { bindViewerNetworkSamples } from './viewer-network-samples.ts';
import { prepareViewerSceneDeformation } from '../../../../src/terra/viewer/viewer-scene-deformation-preparation.ts';
import { createViewerSceneBuildTransaction, prepareViewerSceneBuild, commitViewerSceneBuild } from '../../../../src/terra/viewer/viewer-scene-build-transaction.ts';
import type { ViewerSceneInstanceResource as InstanceResource } from '../../../../src/terra/viewer/viewer-scene-gpu-stage.ts';
import type { ViewerPreparedDrawItem } from '../../../../src/terra/viewer/viewer-scene-draw-stage.ts';
import { TerraDevice } from '../../../../src/terra/gpu/device.ts';
import type { GltfGpuMorphFailClosedInstance } from '../../../../src/terra/gltf/animation/gltf-morph-fail-closed.ts';
import type { createViewerMorphAutoFitSceneAdapter } from '../../../../src/terra/viewer/animation/viewer-deformation-auto-fit-adapter.ts';
import type { GltfIndirectSkinningDeformer } from '../../../../src/terra/gltf/animation/gltf-skinning-indirect.ts';
import {
  type GltfGpuSkinningPntInstance,
} from '../../../../src/terra/gltf/animation/gltf-skinning-pnt.ts';
import { prepareViewerFrameVisibility } from '../../../../src/terra/viewer/viewer-frame-visibility.ts';
import type { GltfGpuMorphSkinPntInstance } from '../../../../src/terra/gltf/animation/gltf-morph-skin-pnt.ts';
import type { GltfMorphSkinPntSceneController } from '../../../../src/terra/gltf/animation/gltf-morph-skin-pnt-animation.ts';
import type { GltfMorphSkinPntCrossfadeController } from '../../../../src/terra/gltf/animation/gltf-morph-skin-pnt-crossfade.ts';
import type { GltfMorphSkinPntViewerScenePlan } from '../../../../src/terra/gltf/animation/gltf-morph-skin-pnt-viewer-plan.ts';
import { createViewerDeformationFrame, type ViewerDeformationFrame } from '../../../../src/terra/viewer/animation/viewer-deformation-frame.ts';
import { estimateViewerSkinningSceneBudget } from '../../../../src/terra/viewer/animation/viewer-skinning-budget.ts';
import type { FrustumPlane } from '../../../../src/terra/geometry/cluster-cull-gpu.ts';
import { releaseViewerClusterState as releaseClusterState, releaseViewerWorkgroupCompactState as releaseWorkgroupCompactState, type ViewerClusterRenderState, type ViewerWorkgroupCompactRenderState } from '../../../../src/terra/viewer/geometry/viewer-cluster-stage.ts';
import { bindViewerGltfPackageControls } from '../../../../src/terra/viewer/viewer-gltf-package-controls.ts';
import type { TexturedSceneGLB, AnimatedTexturedSceneGLB } from '../../../../src/terra/gltf/gltf-textured-scene.ts';
import type { GltfMaterialDescriptors, GltfMaterialDocument } from '../../../../src/terra/gltf/materials/gltf-materials.ts';
import type { GltfImageDocument, GltfImageResolution } from '../../../../src/terra/gltf/gltf-images.ts';
import type { GltfTextureTransformDocument } from '../../../../src/terra/gltf/materials/gltf-texture-transform.ts';
import { captureViewerSceneResources, releaseViewerSceneResources as releaseDrawItems } from '../../../../src/terra/viewer/viewer-scene-retirement.ts';
import { clearViewerScene } from '../../../../src/terra/viewer/viewer-scene-clear.ts';
import { createViewerAttributeAwareLodController, type ViewerAttributeAwareDrawLod } from '../../../../src/terra/viewer/geometry/viewer-attribute-aware-lod-controller.ts';
import type { TerraTexture } from '../../../../src/terra/materials/texture.ts';
import type { GltfAnimationClip } from '../../../../src/terra/gltf/animation/gltf-animation.ts';
import { createViewerAnimationController } from '../../../../src/terra/viewer/animation/viewer-animation-controller.ts';
import type { ImportedGltfScene } from '../../../../src/terra/gltf/gltf-scene.ts';
import { determinant3x3 } from '../../../../src/terra/geometry/normal-transform.ts';
import { refreshViewerInstanceTransforms } from '../../../../src/terra/viewer/animation/viewer-animated-instance-transforms.ts';
import { prepareViewerNormalMappedTangents } from '../../../../src/terra/viewer/materials/viewer-normal-mapped-tangent-preparation.ts';
import type { StaticMaterial, StaticPrimitive } from '../../../../src/terra/gltf/gltf-static-mesh.ts';
import { resolveGltfUnlitMaterialDescriptors } from '../../../../src/terra/gltf/materials/gltf-unlit-materials.ts';
import { createViewerPipelinePublicationOwner } from '../../../../src/terra/viewer/viewer-pipeline-publication-owner.ts';
import { installViewerDeviceLossHandler } from '../../../../src/terra/viewer/viewer-device-loss-controller.ts';
import { createViewerCoreResources, createViewerPublishedCoreOwner } from '../../../../src/terra/viewer/viewer-core-resources.ts';
import { createViewerPipelineFactory, type ViewerPbrUv1PipelineVariants, type ViewerNormalOcclusionPipelineVariants, type ViewerUnlitPipelineVariants } from '../../../../src/terra/viewer/viewer-pipeline-factory.ts';
import { createViewerSsaoController } from '../../../../src/terra/viewer/effects/viewer-ssao-controller.ts';
import { selectViewerDrawPipeline, type ViewerDrawPipelineSnapshot } from '../../../../src/terra/viewer/viewer-draw-pipeline-selector.ts';
import { terraToneMapShader } from '../../../../src/terra/postprocess/tone-map-shader.ts';
import { createViewerBloomController } from '../../../../src/terra/viewer/effects/viewer-bloom-controller.ts';
import { createViewerEdgeAaController, type ViewerEdgeAaController } from '../../../../src/terra/viewer/effects/viewer-edge-aa-controller.ts';
import { createViewerRenderTargetController } from '../../../../src/terra/viewer/effects/viewer-render-target-controller.ts';
import { isViewerSpecularIblAvailable } from '../../../../src/terra/viewer/effects/viewer-specular-availability.ts';
import { createViewerSpecularController } from '../../../../src/terra/viewer/effects/viewer-specular-controller.ts';
import { createViewerDirectionalShadowController } from '../../../../src/terra/viewer/lighting/viewer-directional-shadow-controller.ts';
import type { ViewerCsmController, ViewerCsmFramePlan } from '../../../../src/terra/viewer/lighting/viewer-cascaded-shadow-controller.ts';
import { bootstrapViewerCsm } from '../../../../src/terra/viewer/lighting/viewer-csm-bootstrap.ts';
import { runViewerCsmFrameGate } from '../../../../src/terra/viewer/lighting/viewer-csm-frame-gate.ts';
import { encodeViewerCsmReceiverFrame as encodeCsmReceiverFrame, createViewerMorphSkinCsmFrameItems } from '../../../../src/terra/viewer/lighting/viewer-csm-receiver-frame.ts';
import { submitViewerDirectFrame } from '../../../../src/terra/viewer/viewer-direct-frame-submission.ts';
import { encodeViewerPostprocessFrame } from '../../../../src/terra/viewer/effects/viewer-postprocess-frame.ts';
import { bootstrapViewerCsmPipelines } from '../../../../src/terra/viewer/lighting/viewer-csm-pipeline-bootstrap.ts';
import { prepareViewerSceneShadows } from '../../../../src/terra/viewer/viewer-scene-shadow-preparation.ts';
import { prepareViewerSceneMorphAutoFit, prepareViewerSceneMorphCrossfade, prepareViewerSceneAlphaPicker } from '../../../../src/terra/viewer/viewer-scene-runtime-preparation.ts';
import { createViewerActiveSceneOwner, formatViewerSceneLoadReport } from '../../../../src/terra/viewer/viewer-scene-activation.ts';
import { applyViewerSceneFeatureGates } from '../../../../src/terra/viewer/viewer-scene-feature-gates.ts';
import {
  type GltfMorphSkinDirectionalShadowPlan,
  type GltfMorphSkinPntDirectionalCascadeSceneFrame,
  type GltfMorphSkinPntDirectionalShadowFrameItem,
} from '../../../../src/terra/gltf/animation/gltf-morph-skin-pnt-directional-shadow.ts';
import {
  planGltfMorphSkinPntViewerCsmCascades,
  type GltfMorphSkinPntViewerCsmCascadePlan,
} from '../../../../src/terra/gltf/animation/gltf-morph-skin-pnt-viewer-csm-cascade-plan.ts';
import type { GltfMaterialCsmPlan } from '../../../../src/terra/gltf/lighting/gltf-material-csm-plan.ts';
import { createViewerCsmSceneController } from '../../../../src/terra/viewer/lighting/viewer-csm-scene-controller.ts';
import type { ViewerCsmMaskSceneLifecycle } from '../../../../src/terra/viewer/lighting/viewer-csm-mask-scene-lifecycle.ts';
import { ViewerCsmCasterBoundsLifecycle } from '../../../../src/terra/viewer/lighting/viewer-csm-caster-bounds-lifecycle.ts';
import {
  viewerCsmBlockReason as resolveViewerCsmBlockReason,
  type ViewerCsmEligibilityInput,
} from '../../../../src/terra/viewer/lighting/viewer-csm-eligibility.ts';
import type { TerraViewerCsmSplitBlendLifecycle } from '../../../../src/terra/viewer/lighting/viewer-csm-split-blend-lifecycle.ts';
import type { TerraViewerCsmSplitBlendPipelineSets } from '../../../../src/terra/viewer/lighting/viewer-csm-split-blend-mode.ts';
import type { TerraDirectionalShadowPcfPattern } from '../../../../src/terra/lighting/shadows/directional-shadow-filter.ts';
import { sortTransparentBackToFront } from '../../../../src/terra/materials/transparency-sort.ts';
import {
  createTerraProceduralDiffuseEnvironment,
  packDiffuseEnvironmentSHForGpu,
  projectDiffuseEnvironmentSH,
} from '../../../../src/terra/lighting/environment/diffuse-ibl.ts';
import { createViewerDiffuseEnvironmentController } from '../../../../src/terra/viewer/effects/viewer-diffuse-environment-controller.ts';
import { bindCanvasClickWithoutDrag } from '../../../../src/terra/interaction/canvas-click.ts';
import { createTerraPointerDispatcher } from '../../../../src/terra/interaction/pointer-dispatcher.ts';
import { createViewerPickingController } from '../../../../src/terra/viewer/picking/viewer-picking-controller.ts';
import { ViewerOrbitCamera } from '../../../../src/terra/viewer/viewer-orbit-camera.ts';
import { bindViewerOrbitControls } from '../../../../src/terra/viewer/viewer-orbit-controls.ts';
import {
  createTerraEnvironmentGenerationWorker,
} from '../../../../src/terra/lighting/environment/environment-generation-worker.ts';
import { disposeViewerSpecularEnvironment, type ViewerSpecularEnvironmentState } from '../../../../src/terra/viewer/effects/viewer-specular-environment-owner.ts';
import { createViewerHiZActivationCoordinator } from '../../../../src/terra/viewer/geometry/viewer-hiz-activation-coordinator.ts';
import type { ViewerHiZGltfClusterAdapter } from '../../../../src/terra/viewer/geometry/viewer-hiz-gltf-cluster-adapter.ts';
import { createViewerHiZStaticController } from '../../../../src/terra/viewer/geometry/viewer-hiz-static-controller.ts';
import { createViewerHiZLodController } from '../../../../src/terra/viewer/geometry/viewer-hiz-lod-controller.ts';
import {
  type TerraPunctualLightViewerIntegration,
  type TerraPunctualViewerFrame,
} from '../../../../src/terra/gltf/lighting/gltf-punctual-light-viewer-integration.ts';
import { activateViewerPunctualScene } from '../../../../src/terra/viewer/lighting/viewer-punctual-scene-activation.ts';
import {
  type TerraPunctualShadowSceneAdapter,
  type TerraPunctualShadowSceneFrame,
} from '../../../../src/terra/gltf/lighting/gltf-punctual-shadow-scene-adapter.ts';
import {
  type TerraPunctualShadowViewerPlan,
} from '../../../../src/terra/gltf/lighting/gltf-punctual-shadow-viewer-planner.ts';
import {
  type TerraPunctualShadowViewerPipelines,
  type TerraPunctualShadowViewerPipeline,
} from '../../../../src/terra/gltf/lighting/gltf-punctual-shadow-viewer-renderer.ts';
import { createViewerPunctualShadowController } from '../../../../src/terra/viewer/lighting/viewer-punctual-shadow-controller.ts';
import { viewerPunctualModes, selectViewerPunctualFrame } from '../../../../src/terra/viewer/lighting/viewer-punctual-frame-selection.ts';
import {
  decideTerraSpecularIblViewerFrame,
  packTerraSpecularIblViewerDiffuseUniforms,
} from '../../../../src/terra/lighting/environment/specular-ibl-viewer-runtime.ts';

const canvasElement = document.querySelector<HTMLCanvasElement>('#canvas');
const fileInputElement = document.querySelector<HTMLInputElement>('#glb-file');
const gltfPackageInputElement = document.querySelector<HTMLInputElement>('#gltf-package-files');
const gltfPackageSceneElement = document.querySelector<HTMLSelectElement>('#gltf-package-scene');
const gltfPackageLoadElement = document.querySelector<HTMLButtonElement>('#load-gltf-package');
const gltfPackageStatusElement = document.querySelector<HTMLSpanElement>('#gltf-package-status');
const statusElement = document.querySelector<HTMLDivElement>('#status');
const detailsElement = document.querySelector<HTMLPreElement>('#details');
const hintElement = document.querySelector<HTMLDivElement>('#hint');
const animationControlsElement = document.querySelector<HTMLDivElement>('#animation-controls');
const animationToggleElement = document.querySelector<HTMLButtonElement>('#animation-toggle');
const animationResetElement = document.querySelector<HTMLButtonElement>('#animation-reset');
const animationStatusElement = document.querySelector<HTMLSpanElement>('#animation-status');
const morphSkinCrossfadeToggleElement = document.querySelector<HTMLInputElement>('#morph-skin-crossfade-toggle');
const morphSkinCrossfadeClipElement = document.querySelector<HTMLSelectElement>('#morph-skin-crossfade-clip');
const morphSkinCrossfadeStatusElement = document.querySelector<HTMLSpanElement>('#morph-skin-crossfade-status');
const textureSampleElement = document.querySelector<HTMLButtonElement>('#load-texture-sample');
const mipmapTextureSampleElement = document.querySelector<HTMLButtonElement>('#load-mipmap-texture-sample');
const animatedTextureClusterSampleElement = document.querySelector<HTMLButtonElement>('#load-animated-texture-cluster-sample');
const drawModeControlsElement = document.querySelector<HTMLDivElement>('#draw-mode-controls');
const drawModeToggleElement = document.querySelector<HTMLButtonElement>('#draw-mode-toggle');
const drawModeStatusElement = document.querySelector<HTMLSpanElement>('#draw-mode-status');
const hizToggleElement = document.querySelector<HTMLInputElement>('#hiz-toggle');
const hizStatusElement = document.querySelector<HTMLSpanElement>('#hiz-status');
const alphaMaskSampleElement = document.querySelector<HTMLButtonElement>('#load-alpha-mask-sample');
const blendAnimationSampleElement = document.querySelector<HTMLButtonElement>('#load-blend-animation-sample');
const generatedTangentSampleElement = document.querySelector<HTMLButtonElement>('#load-generated-tangent-sample');
const textureTransformToggleElement = document.querySelector<HTMLInputElement>('#texture-transform-toggle');
const textureTransformSampleElement = document.querySelector<HTMLButtonElement>('#load-texture-transform-sample');
const pbrTextureTransformSampleElement = document.querySelector<HTMLButtonElement>('#load-pbr-texture-transform-sample');
const pbrUv1ToggleElement = document.querySelector<HTMLInputElement>('#pbr-uv1-toggle');
const pbrUv1StatusElement = document.querySelector<HTMLSpanElement>('#pbr-uv1-status');
const pbrUv1SampleElement = document.querySelector<HTMLButtonElement>('#load-pbr-uv1-sample');
const normalOcclusionUvToggleElement = document.querySelector<HTMLInputElement>('#normal-occlusion-uv-toggle');
const normalOcclusionUvStatusElement = document.querySelector<HTMLSpanElement>('#normal-occlusion-uv-status');
const normalOcclusionUvSampleElement = document.querySelector<HTMLButtonElement>('#load-normal-occlusion-transform-sample');
const experimentalTangentGenerationElement = document.querySelector<HTMLInputElement>('#experimental-tangent-generation');
const diffuseIblToggleElement = document.querySelector<HTMLInputElement>('#diffuse-ibl-toggle');
const diffuseIblStatusElement = document.querySelector<HTMLSpanElement>('#diffuse-ibl-status');
const punctualLightToggleElement = document.querySelector<HTMLInputElement>('#punctual-light-toggle');
const punctualLightStatusElement = document.querySelector<HTMLSpanElement>('#punctual-light-status');
const punctualShadowToggleElement = document.querySelector<HTMLInputElement>('#punctual-shadow-toggle');
const punctualShadowSourceElement = document.querySelector<HTMLSelectElement>('#punctual-shadow-source');
const punctualShadowStatusElement = document.querySelector<HTMLSpanElement>('#punctual-shadow-status');
const specularIblToggleElement = document.querySelector<HTMLInputElement>('#specular-ibl-toggle');
const specularIblStatusElement = document.querySelector<HTMLSpanElement>('#specular-ibl-status');
const ssaoToggleElement = document.querySelector<HTMLInputElement>('#ssao-toggle');
const ssaoStatusElement = document.querySelector<HTMLSpanElement>('#ssao-status');
const diffuseHdrFileElement = document.querySelector<HTMLInputElement>('#diffuse-hdr-file');
const diffuseHdrFixtureElement = document.querySelector<HTMLButtonElement>('#load-diffuse-hdr-fixture');
const diffuseHdrResetElement = document.querySelector<HTMLButtonElement>('#reset-diffuse-hdr');
const diffuseHdrYawElement = document.querySelector<HTMLInputElement>('#diffuse-hdr-yaw');
const diffuseHdrStatusElement = document.querySelector<HTMLSpanElement>('#diffuse-hdr-status');
const bloomToggleElement = document.querySelector<HTMLInputElement>('#bloom-toggle');
const bloomStatusElement = document.querySelector<HTMLSpanElement>('#bloom-status');
const edgeAaToggleElement = document.querySelector<HTMLInputElement>('#edge-aa-toggle');
const edgeAaStatusElement = document.querySelector<HTMLSpanElement>('#edge-aa-status');
const shadowToggleElement = document.querySelector<HTMLInputElement>('#directional-shadow-toggle');
const shadowStatusElement = document.querySelector<HTMLSpanElement>('#directional-shadow-status');
const csmToggleElement = document.querySelector<HTMLInputElement>('#csm-shadow-toggle');
const csmStatusElement = document.querySelector<HTMLSpanElement>('#csm-shadow-status');
const csmPcfCross5ToggleElement = document.querySelector<HTMLInputElement>('#csm-pcf-cross5-toggle');
const csmSplitBlendToggleElement = document.querySelector<HTMLInputElement>('#csm-split-blend-toggle');
const csmPcfStatusElement = document.querySelector<HTMLSpanElement>('#csm-pcf-status');
const attributeAwareLodToggleElement = document.querySelector<HTMLInputElement>('#attribute-aware-lod-toggle');
const attributeAwareLodHysteresisToggleElement = document.querySelector<HTMLInputElement>('#attribute-aware-lod-hysteresis-toggle');
const attributeAwareLodStatusElement = document.querySelector<HTMLSpanElement>('#attribute-aware-lod-status');
const attributeAwareLodFixtureElement = document.querySelector<HTMLButtonElement>('#load-attribute-aware-lod-fixture');
const attributeAwareLodPixelToleranceElement = document.querySelector<HTMLInputElement>('#attribute-aware-lod-pixel-tolerance');
const attributeAwareLodPixelToleranceValueElement = document.querySelector<HTMLOutputElement>('#attribute-aware-lod-pixel-tolerance-value');
const pickResultElement = document.querySelector<HTMLPreElement>('#pick-result');
const meshHoverToggle = document.querySelector<HTMLInputElement>('#mesh-hover-toggle');
const meshHoverStatus = document.querySelector<HTMLOutputElement>('#mesh-hover-status');
const alphaPickingToggleElement = document.querySelector<HTMLInputElement>('#alpha-aware-picking-toggle');
const alphaPickingFixtureElement = document.querySelector<HTMLButtonElement>('#load-alpha-picking-fixture');
const orbitControlsToggleElement = document.querySelector<HTMLInputElement>('#orbit-controls-toggle');
const resetViewElement = document.querySelector<HTMLButtonElement>('#reset-view');
const orbitControlsStatusElement = document.querySelector<HTMLSpanElement>('#orbit-controls-status');
const gpuSkinningToggleElement = document.querySelector<HTMLInputElement>('#gpu-skinning-toggle');
const gpuSkinningStatusElement = document.querySelector<HTMLSpanElement>('#gpu-skinning-status');
const gpuSkinningFixtureElement = document.querySelector<HTMLButtonElement>('#load-skinning-fixture');
const gpuSkinningShowcaseElement = document.querySelector<HTMLButtonElement>('#load-skinning-showcase');
const gpuSkinningColorFixtureElement = document.querySelector<HTMLButtonElement>('#load-skinning-color-fixture');
const gpuSkinningPntNormalMapFixtureElement = document.querySelector<HTMLButtonElement>('#load-skinning-pnt-normal-map-fixture');
const gpuMorphSkinPntFixtureElement = document.querySelector<HTMLButtonElement>('#load-morph-skin-pnt-fixture');
const gpuMorphToggleElement = document.querySelector<HTMLInputElement>('#gpu-morph-toggle');
const gpuMorphStatusElement = document.querySelector<HTMLSpanElement>('#gpu-morph-status');
const gpuMorphFixtureElement = document.querySelector<HTMLButtonElement>('#load-morph-fixture');
const gpuMorphColorFixtureElement = document.querySelector<HTMLButtonElement>('#load-morph-color-fixture');

if (!canvasElement || !fileInputElement || !gltfPackageInputElement || !gltfPackageSceneElement || !gltfPackageLoadElement || !gltfPackageStatusElement || !statusElement || !detailsElement || !hintElement ||
    !animationControlsElement || !animationToggleElement || !animationResetElement || !animationStatusElement || !textureSampleElement ||
    !drawModeControlsElement || !drawModeToggleElement || !drawModeStatusElement || !hizToggleElement || !hizStatusElement || !animatedTextureClusterSampleElement || !mipmapTextureSampleElement ||
    !generatedTangentSampleElement || !experimentalTangentGenerationElement || !alphaMaskSampleElement || !pbrTextureTransformSampleElement ||
    !blendAnimationSampleElement || !diffuseIblToggleElement || !diffuseIblStatusElement || !punctualLightToggleElement || !punctualLightStatusElement || !punctualShadowToggleElement || !punctualShadowSourceElement || !punctualShadowStatusElement || !specularIblToggleElement || !specularIblStatusElement || !ssaoToggleElement || !ssaoStatusElement ||
    !diffuseHdrFileElement || !diffuseHdrFixtureElement || !diffuseHdrResetElement || !diffuseHdrYawElement ||
    !diffuseHdrStatusElement || !bloomToggleElement || !bloomStatusElement || !edgeAaToggleElement || !edgeAaStatusElement || !pickResultElement ||
    !alphaPickingToggleElement || !alphaPickingFixtureElement || !meshHoverToggle || !meshHoverStatus ||
    !shadowToggleElement || !shadowStatusElement || !csmToggleElement || !csmStatusElement || !csmPcfCross5ToggleElement || !csmSplitBlendToggleElement || !csmPcfStatusElement || !attributeAwareLodToggleElement || !attributeAwareLodHysteresisToggleElement || !attributeAwareLodStatusElement ||
    !attributeAwareLodFixtureElement || !attributeAwareLodPixelToleranceElement || !attributeAwareLodPixelToleranceValueElement ||
    !orbitControlsToggleElement || !resetViewElement || !orbitControlsStatusElement ||
    !gpuSkinningToggleElement || !gpuSkinningStatusElement || !gpuSkinningFixtureElement || !gpuSkinningShowcaseElement ||
    !gpuSkinningColorFixtureElement || !gpuSkinningPntNormalMapFixtureElement || !gpuMorphSkinPntFixtureElement ||
    !pbrUv1ToggleElement || !pbrUv1StatusElement || !pbrUv1SampleElement ||
    !normalOcclusionUvToggleElement || !normalOcclusionUvStatusElement || !normalOcclusionUvSampleElement ||
    !gpuMorphToggleElement || !gpuMorphStatusElement || !gpuMorphFixtureElement || !gpuMorphColorFixtureElement) {
  throw new Error('Terra GLB viewer page is missing one or more required UI elements.');
}

const canvas: HTMLCanvasElement = canvasElement;
const fileInput: HTMLInputElement = fileInputElement;
const gltfPackageInput: HTMLInputElement = gltfPackageInputElement;
const gltfPackageScene: HTMLSelectElement = gltfPackageSceneElement;
const gltfPackageLoad: HTMLButtonElement = gltfPackageLoadElement;
const gltfPackageStatus: HTMLSpanElement = gltfPackageStatusElement;
const status: HTMLDivElement = statusElement;
const details: HTMLPreElement = detailsElement;
const hint: HTMLDivElement = hintElement;
const animationControls: HTMLDivElement = animationControlsElement;
const animationToggle: HTMLButtonElement = animationToggleElement;
const animationReset: HTMLButtonElement = animationResetElement;
const animationStatus: HTMLSpanElement = animationStatusElement;
const drawModeControls: HTMLDivElement = drawModeControlsElement;
const drawModeToggle: HTMLButtonElement = drawModeToggleElement;
const drawModeStatus: HTMLSpanElement = drawModeStatusElement;
const hizToggle: HTMLInputElement = hizToggleElement;
const hizStatus: HTMLSpanElement = hizStatusElement;
const alphaMaskSample: HTMLButtonElement = alphaMaskSampleElement;
const blendAnimationSample: HTMLButtonElement = blendAnimationSampleElement;
const generatedTangentSample: HTMLButtonElement = generatedTangentSampleElement;
const textureTransformToggle: HTMLInputElement = textureTransformToggleElement!;
const textureTransformSample: HTMLButtonElement = textureTransformSampleElement!;
const pbrTextureTransformSample: HTMLButtonElement = pbrTextureTransformSampleElement!;
const pbrUv1Toggle: HTMLInputElement = pbrUv1ToggleElement!;
const pbrUv1Status: HTMLSpanElement = pbrUv1StatusElement!;
const pbrUv1Sample: HTMLButtonElement = pbrUv1SampleElement!;
const normalOcclusionUvToggle: HTMLInputElement = normalOcclusionUvToggleElement!;
const normalOcclusionUvStatus: HTMLSpanElement = normalOcclusionUvStatusElement!;
const normalOcclusionUvSample: HTMLButtonElement = normalOcclusionUvSampleElement!;
const experimentalTangentGeneration: HTMLInputElement = experimentalTangentGenerationElement;
const diffuseIblToggle: HTMLInputElement = diffuseIblToggleElement;
const diffuseIblStatus: HTMLSpanElement = diffuseIblStatusElement;
const punctualLightToggle: HTMLInputElement = punctualLightToggleElement;
const punctualLightStatus: HTMLSpanElement = punctualLightStatusElement;
const punctualShadowToggle: HTMLInputElement = punctualShadowToggleElement;
const punctualShadowSource: HTMLSelectElement = punctualShadowSourceElement;
const punctualShadowStatus: HTMLSpanElement = punctualShadowStatusElement;
const specularIblToggle: HTMLInputElement = specularIblToggleElement;
const specularIblStatus: HTMLSpanElement = specularIblStatusElement;
const ssaoToggle: HTMLInputElement = ssaoToggleElement;
const ssaoStatus: HTMLSpanElement = ssaoStatusElement;
const diffuseHdrFile: HTMLInputElement = diffuseHdrFileElement;
const diffuseHdrFixture: HTMLButtonElement = diffuseHdrFixtureElement;
const diffuseHdrReset: HTMLButtonElement = diffuseHdrResetElement;
const diffuseHdrYaw: HTMLInputElement = diffuseHdrYawElement;
const diffuseHdrStatus: HTMLSpanElement = diffuseHdrStatusElement;
const bloomToggle: HTMLInputElement = bloomToggleElement;
const bloomStatus: HTMLSpanElement = bloomStatusElement;
const edgeAaToggle: HTMLInputElement = edgeAaToggleElement;
const edgeAaStatus: HTMLSpanElement = edgeAaStatusElement;
const shadowToggle: HTMLInputElement = shadowToggleElement;
const shadowStatus: HTMLSpanElement = shadowStatusElement;
const csmToggle: HTMLInputElement = csmToggleElement;
const csmStatus: HTMLSpanElement = csmStatusElement;
const csmPcfCross5Toggle: HTMLInputElement = csmPcfCross5ToggleElement;
const csmSplitBlendToggle: HTMLInputElement = csmSplitBlendToggleElement;
const csmPcfStatus: HTMLSpanElement = csmPcfStatusElement;
const attributeAwareLodToggle: HTMLInputElement = attributeAwareLodToggleElement;
const attributeAwareLodHysteresisToggle: HTMLInputElement = attributeAwareLodHysteresisToggleElement;
const attributeAwareLodStatus: HTMLSpanElement = attributeAwareLodStatusElement;
const attributeAwareLodFixture: HTMLButtonElement = attributeAwareLodFixtureElement;
const attributeAwareLodPixelTolerance: HTMLInputElement = attributeAwareLodPixelToleranceElement;
const attributeAwareLodPixelToleranceValue: HTMLOutputElement = attributeAwareLodPixelToleranceValueElement;
const pickResult: HTMLPreElement = pickResultElement;
const alphaAwarePickingToggle: HTMLInputElement = alphaPickingToggleElement;
const alphaPickingFixture: HTMLButtonElement = alphaPickingFixtureElement;
const orbitControlsToggle: HTMLInputElement = orbitControlsToggleElement;
const resetView: HTMLButtonElement = resetViewElement;
const orbitControlsStatus: HTMLSpanElement = orbitControlsStatusElement;
const gpuSkinningToggle: HTMLInputElement = gpuSkinningToggleElement;
const gpuSkinningStatus: HTMLSpanElement = gpuSkinningStatusElement;
const gpuSkinningFixture: HTMLButtonElement = gpuSkinningFixtureElement;
const gpuSkinningShowcase: HTMLButtonElement = gpuSkinningShowcaseElement;
const gpuSkinningColorFixture: HTMLButtonElement = gpuSkinningColorFixtureElement;
const gpuSkinningPntNormalMapFixture: HTMLButtonElement = gpuSkinningPntNormalMapFixtureElement;
const gpuMorphSkinPntFixture: HTMLButtonElement = gpuMorphSkinPntFixtureElement;
const gpuMorphToggle: HTMLInputElement = gpuMorphToggleElement;
const gpuMorphStatus: HTMLSpanElement = gpuMorphStatusElement;
const gpuMorphFixture: HTMLButtonElement = gpuMorphFixtureElement;
const gpuMorphColorFixture: HTMLButtonElement = gpuMorphColorFixtureElement;


interface ViewerSpecularPipelines {
  readonly opaque: GPURenderPipeline;
  readonly mirrored: GPURenderPipeline;
  readonly doubleSided: GPURenderPipeline;
  readonly mirroredDoubleSided: GPURenderPipeline;
  readonly transparent: GPURenderPipeline;
  readonly mirroredTransparent: GPURenderPipeline;
  readonly doubleSidedTransparent: GPURenderPipeline;
  readonly mirroredDoubleSidedTransparent: GPURenderPipeline;
}


type DrawItem = ViewerPreparedDrawItem & { attributeAwareLod?: ViewerAttributeAwareDrawLod };


type ClusterRenderState = ViewerClusterRenderState<DrawItem>;
type WorkgroupCompactRenderState = ViewerWorkgroupCompactRenderState<DrawItem>;

const SCENE_UNIFORM_BYTES = 112;
const SHADOW_UNIFORM_BYTES = 96;
const DIFFUSE_SH_UNIFORM_BYTES = 160;
const DIFFUSE_SH_UNIFORM_FLOATS = DIFFUSE_SH_UNIFORM_BYTES / 4;
const MATERIAL_UNIFORM_BYTES = 160;
const MODEL_UNIFORM_BYTES = 144;
const HDR_COLOR_FORMAT: GPUTextureFormat = 'rgba16float';
const viewerDiffuseEnvironmentSource = createTerraProceduralDiffuseEnvironment(128, 64);
const viewerDiffuseEnvironmentSH = projectDiffuseEnvironmentSH(
  viewerDiffuseEnvironmentSource.linearRgb,
  viewerDiffuseEnvironmentSource.width,
  viewerDiffuseEnvironmentSource.height,
  { yawRadians: 0.27 },
);
const viewerProceduralDiffuseCoefficients = packDiffuseEnvironmentSHForGpu(viewerDiffuseEnvironmentSH);
const MAX_VIEWER_HDR_INPUT_BYTES = 16 * 1024 * 1024;
const MAX_VIEWER_HDR_PIXELS = 512 * 1024;
const TRANSPARENCY_LIMITATIONS = 'BLEND uses primitive-center back-to-front sorting; intersecting or large meshes may sort incorrectly, double-sided faces may overdraw, and there is no OIT.';
const CLEAR_COLOR: GPUColor = { r: 0.035, g: 0.047, b: 0.064, a: 1 };
function displayChannelToSceneLinear(value: number): number {
  const mapped = Math.pow(value, 2.2);
  return mapped / (1 - mapped);
}
const LINEAR_CLEAR_COLOR: GPUColor = {
  r: displayChannelToSceneLinear(CLEAR_COLOR.r),
  g: displayChannelToSceneLinear(CLEAR_COLOR.g),
  b: displayChannelToSceneLinear(CLEAR_COLOR.b),
  a: 1,
};
const INITIAL_CULLING_PLANES: readonly FrustumPlane[] = [
  [1, 0, 0, 1e20], [-1, 0, 0, 1e20],
  [0, 1, 0, 1e20], [0, -1, 0, 1e20],
  [0, 0, 1, 1e20], [0, 0, -1, 1e20],
];

let terra: TerraDevice | undefined;
const coreOwner = createViewerPublishedCoreOwner();
let csmDevice: GPUDevice | undefined;
const csmOwner = createViewerCsmResourceOwner({
  get device() { return csmDevice!; },
  releaseCasters: () => releaseViewerCsmCasters() ?? Promise.resolve(),
  invalidateSelection: () => csmSelection.invalidate(),
});
const csmCasterBoundsLifecycle = new ViewerCsmCasterBoundsLifecycle();
const CSM_SPLIT_BLEND_FRACTION = 0.4;
const csmSelection = createViewerCsmSelectionController({
  read: () => ({
    controller: csmOwner.state.csmController, lifecycle: csmOwner.state.csmSplitBlendLifecycle,
    opaque: csmOwner.state.csmOpaquePipeline, mirrored: csmOwner.state.csmMirroredPipeline,
    doubleSided: csmOwner.state.csmDoubleSidedPipeline, mirroredDoubleSided: csmOwner.state.csmMirroredDoubleSidedPipeline,
    cross5: csmOwner.state.csmCross5Pipelines, overlap: csmOwner.state.csmOverlapPipelines,
    cross5Checked: csmPcfCross5Toggle.checked, cross5Disabled: csmPcfCross5Toggle.disabled,
    splitChecked: csmSplitBlendToggle.checked, pcfUnavailableReason: csmOwner.state.csmPcfUnavailableReason,
    splitUnavailableReason: csmOwner.state.csmSplitBlendUnavailableReason,
  }),
  setChecks: (cross5, split) => { csmPcfCross5Toggle.checked = cross5; csmSplitBlendToggle.checked = split; },
  setSplitUnavailableReason: reason => { csmOwner.state.csmSplitBlendUnavailableReason = reason; },
  setStatus: text => { csmPcfStatus.textContent = text; }, overlapFraction: CSM_SPLIT_BLEND_FRACTION,
});
const syncViewerCsmPcfStatus = csmSelection.syncStatus;
const viewerCsmHardSplitPipelineSet = csmSelection.hardSplitPipelineSet;
const requestViewerCsmSplitBlendSelection = csmSelection.requestSelection;
let diffuseIblEnabled = false;
const punctualOwner = createViewerPunctualSceneOwner({
  invalidateShadow: () => punctualShadowController.invalidate(),
  resetShadow: () => punctualShadowController.reset(),
  lightToggle: punctualLightToggle, lightStatus: punctualLightStatus,
  shadowToggle: punctualShadowToggle, shadowSource: punctualShadowSource, shadowStatus: punctualShadowStatus,
});
function invalidateViewerPunctualShadowRequest(): void {
  punctualShadowController.invalidate();
}

let csmShadowPipelineLayout: GPUPipelineLayout | undefined;


const postprocessOwner = createViewerPostprocessResourceOwner({
  device: () => terra?.device,
  isCurrent: device => !viewerLifetime.closing && terra?.device === device && terra.state === 'active',
  toggle: edgeAaToggle, status: edgeAaStatus,
  invalidateResize: () => renderTargetController.invalidateEdgeAaResize(),
});
let pipelineOwner: ReturnType<typeof createViewerPipelinePublicationOwner> | undefined;

const activeSceneOwner = createViewerActiveSceneOwner();
let unlitPipelineVariants: ViewerUnlitPipelineVariants | undefined;
const drawOwner = createViewerDrawSceneOwner();
const deformationOwner = createViewerDeformationSceneOwner({
  getInstances: () => drawOwner.instances,
  crossfadeToggle: morphSkinCrossfadeToggleElement, crossfadeClip: morphSkinCrossfadeClipElement,
  crossfadeStatus: morphSkinCrossfadeStatusElement,
});
const clusterOwner = createViewerClusterSceneOwner();

const viewerHiZCoordinator = createViewerHiZActivationCoordinator();
const viewerOrbitCamera = new ViewerOrbitCamera();
let resetOrbitPointer = (): void => {};
let requestSequence = 0;
const deviceBuildQueues = new WeakMap<GPUDevice, Promise<void>>();
const VIEWER_LOD_PER_PRIMITIVE_BUDGET_BYTES = 16 * 1024 * 1024;
const VIEWER_LOD_TOTAL_BUDGET_BYTES = 64 * 1024 * 1024;
let animationFrame = 0;
const viewerLifetime = createViewerLifetime(callback => requestAnimationFrame(callback));
function scheduleViewerFrame(): void {
  animationFrame = viewerLifetime.schedule(renderFrame) ?? animationFrame;
}

// Viewer resource creation keeps an outer validation scope open while async mip uploads
// complete. Serialize viewer builds so another GLB request cannot interleave its own scope;
// uploadImageBitmapWithMipmaps closes its inner scope synchronously before awaiting work.
async function acquireDeviceBuildQueue(device: GPUDevice): Promise<() => void> {
  const previous = deviceBuildQueues.get(device) ?? Promise.resolve();
  let unlockCurrent!: () => void;
  const current = new Promise<void>((resolve) => { unlockCurrent = resolve; });
  const tail = previous.then(() => current);
  deviceBuildQueues.set(device, tail);
  await previous;
  let released = false;
  return () => {
    if (released) return;
    released = true;
    unlockCurrent();
    if (deviceBuildQueues.get(device) === tail) deviceBuildQueues.delete(device);
  };
}

function setStatus(message: string, state: 'loading' | 'ready' | 'error' = 'loading'): void {
  status.dataset.state = state;
  status.textContent = message;
}

const animationController = createViewerAnimationController({
  get activeMorphSkinPntControllers() { return deformationOwner.state.activeMorphSkinPntControllers; },
  get activeMorphSkinPntCrossfadeControllers() { return deformationOwner.state.activeMorphSkinPntCrossfadeControllers; },
  get activeMorphSkinCrossfadeClipIndices() { return deformationOwner.state.activeMorphSkinCrossfadeClipIndices; },
  get activeMorphAnimationDuration() { return deformationOwner.state.activeMorphAnimationDuration; },
  get activeMorphHasAnimation() { return deformationOwner.state.activeMorphHasAnimation; },
  get morphSkinCrossfadeEnabled() { return deformationOwner.state.morphSkinCrossfadeEnabled; },
  set morphSkinCrossfadeEnabled(value) { deformationOwner.state.morphSkinCrossfadeEnabled = value; },
  get morphSkinCrossfadeTargetIndex() { return deformationOwner.state.morphSkinCrossfadeTargetIndex; },
  set morphSkinCrossfadeTargetIndex(value) { deformationOwner.state.morphSkinCrossfadeTargetIndex = value; },
  get skippedSingularInstanceCount() { return activeSceneOwner.state.skippedSingularInstanceCount; },
  set skippedSingularInstanceCount(value) { activeSceneOwner.state.skippedSingularInstanceCount = value; },
  get visibleInstanceCount() { return activeSceneOwner.state.visibleInstanceCount; },
  set visibleInstanceCount(value) { activeSceneOwner.state.visibleInstanceCount = value; },
  get activeInstances() { return drawOwner.instances; },
  get drawItems() { return drawOwner.drawItems; },
  animationControls, animationToggle, animationReset, animationStatus,
  morphSkinCrossfadeToggleElement, morphSkinCrossfadeClipElement, morphSkinCrossfadeStatusElement,
  TRANSPARENCY_LIMITATIONS,
  refreshTransforms: () => refreshViewerInstanceTransforms(terra?.device, drawOwner.instances),
  invalidateViewerPunctualShadowRequest,
  setStatus,
});
const { updateAnimationControls, syncActiveClipToMorphSkinTime, advanceAnimation } = animationController;

const drawModeUi = {
  controls: drawModeControls, toggle: drawModeToggle, status: drawModeStatus, details,
  read: () => ({ drawCount: drawOwner.drawItems.length, csmActive: csmOwner.state.csmShadowActiveForFrame,
    sceneHasPbrUv1: activeSceneOwner.state.activeSceneHasPbrUv1,
    sceneHasNormalOcclusionUv: activeSceneOwner.state.activeSceneHasNormalOcclusionUv }),
  setStatus,
};
function updateDrawModeControls(): void { clusterOwner.updateControls(drawModeUi); }

const attributeAwareLodController = createViewerAttributeAwareLodController({
  read: () => ({
    gate: {
      enabled: attributeAwareLodToggle.checked,
      sceneHasAnimation: activeSceneOwner.state.activeSceneHasAnimation || animationController.state.activeClip !== undefined || animationController.state.animationPlaying,
      sceneHasSkin: activeSceneOwner.state.activeSceneHasSkin,
      sceneHasMorphTargets: activeSceneOwner.state.activeSceneHasMorphTargets,
      ssaoEnabled: ssaoToggle.checked || ssaoController.enabled,
      shadowsEnabled: shadowToggle.checked || directionalShadowController.enabled,
      clusterEnabled: clusterOwner.state.clusterModeEnabled,
      compactEnabled: clusterOwner.state.workgroupCompactModeEnabled,
    },
    sceneToken: requestSequence,
    device: terra?.device,
    deviceActive: terra?.state === 'active',
    materials: activeSceneOwner.state.activeLodMaterialDescriptors,
    drawItems: drawOwner.drawItems,
    view: cameraUniformController.state.viewerView,
    boundsRadius: activeSceneOwner.state.modelBounds?.radius,
    canvasWidth: canvas.width,
    canvasHeight: canvas.height,
    cameraIdentity: viewerOrbitCamera,
    pixelTolerance: Number(attributeAwareLodPixelTolerance.value),
    hysteresis: attributeAwareLodHysteresisToggle.checked,
  }),
  setStatus: message => { attributeAwareLodStatus.textContent = message; },
  retireHiZ: () => viewerHiZLodController.retire(),
  acquireDeviceBuildQueue,
});
const { blockReason: viewerLodBlockReason, resetHistory: resetViewerAttributeAwareLodHistory,
  release: releaseViewerAttributeAwareLod, ensure: ensureViewerAttributeAwareLod,
  update: updateViewerAttributeAwareLodSelection } = attributeAwareLodController;

const releaseViewerSkinning = deformationOwner.releaseSkinning;
const releaseViewerMorphing = deformationOwner.releaseMorphing;

const releaseViewerPunctualShadowIntegration = punctualOwner.releaseShadow;
const releaseViewerPunctualLightIntegration = punctualOwner.release;

function clearCurrentModel(): void {
  const staticFence = viewerHiZCoordinator.retire();
  const geometryFence = () => Promise.allSettled([staticFence, viewerHiZLodController.retirement]);
  clearViewerScene({
    releasePunctual: releaseViewerPunctualLightIntegration,
    clearHiZReferences: clusterOwner.clearHiZ,
    releaseSkinning: releaseViewerSkinning, releaseMorphing: releaseViewerMorphing,
    releaseCsmCasters: releaseViewerCsmCasters, csmRendererUnavailableReason: csmOwner.state.csmRendererUnavailableReason,
    setCsmUnavailableReason: reason => { csmOwner.state.csmUnavailableReason = reason; },
    hasSkinningPipeline: pipelineOwner?.state.skinning?.[0] !== undefined, hasSsaoPipeline: pipelineOwner?.state.ssao?.[0] !== undefined,
    specularAvailableWithoutScene: isViewerSpecularIblAvailable(pipelineOwner?.state.specular !== undefined, diffuseEnvironmentController.state.viewerDiffuseHdrBytes !== undefined, false),
    releaseAttributeAwareLod: releaseViewerAttributeAwareLod,
    clearSceneFeatures: activeSceneOwner.clearFeatures,
    hasNormalOcclusionPipeline: pipelineOwner?.state.normalOcclusion !== undefined, hasPbrUv1Pipeline: pipelineOwner?.state.pbrUv1 !== undefined,
    resetCamera: () => viewerOrbitCamera.reset(), resetLodHistory: () => resetViewerAttributeAwareLodHistory(true),
    resetPointer: () => resetOrbitPointer(), releaseSsao: releaseViewerSsao,
    releaseDirectionalShadow: releaseViewerDirectionalShadow,
    setDirectionalShadowUnavailable: reason => { directionalShadowController.unavailable = reason; },
    releaseClusters: () => { void clusterOwner.releaseCluster(geometryFence()); },
    releaseWorkgroupCompaction: () => { void clusterOwner.releaseCompact(geometryFence()); },
    clearPicking: () => {
      pickingController.clear();
      resetScenePointer();
    },
    get hiZRetirement() { return geometryFence(); },
    retireDrawResources: (mask, geometry) => { void drawOwner.retire(mask, geometry); },
    clearSceneReferences: () => {},
    resetDrawMode: () => {
      animationController.state.activeClip = undefined; cameraUniformController.clearScene(); clusterOwner.state.clusterModeEnabled = false; clusterOwner.state.workgroupCompactModeEnabled = false;
      clusterOwner.state.clusterUnavailableReason = 'Cluster culling has not been prepared for a scene yet.';
      clusterOwner.state.workgroupCompactUnavailableReason = 'Workgroup compaction has not been prepared for a scene yet.';
      updateDrawModeControls();
    },
    resetAnimation: () => {
      animationController.clear();
      updateAnimationControls();
    },
    resetBounds: activeSceneOwner.clearBounds, updateOrbitStatus: updateOrbitControlsStatus,
    resetCounts: activeSceneOwner.clearCounts,
    updateSsaoStatus,
    controls: {
      hizToggle, hizStatus, csmToggle, csmStatus, gpuMorphToggle, gpuMorphStatus, gpuSkinningToggle,
      ssaoToggle, shadowToggle, specularIblToggle, normalOcclusionUvToggle, normalOcclusionUvStatus,
      pbrUv1Toggle, pbrUv1Status, attributeAwareLodToggle, attributeAwareLodStatus,
      shadowStatus, alphaAwarePickingToggle, pickResult, details, hint,
    },
  });
}

function makeDiffuseIblUniformData(coefficients: Float32Array, enabled: boolean): ArrayBuffer {
  return packTerraSpecularIblViewerDiffuseUniforms(coefficients, enabled).buffer as ArrayBuffer;
}

function writeDiffuseIblBuffer(buffer: GPUBuffer, coefficients: Float32Array, enabled: boolean): void {
  if (!terra) throw new Error('WebGPU diffuse environment is not ready.');
  terra.device.queue.writeBuffer(buffer, 0, makeDiffuseIblUniformData(coefficients, enabled));
}

const specularController = createViewerSpecularController({
  get terra() { return terra; },
  get sceneUniformBuffer() { return coreOwner.resources?.sceneUniformBuffer; },
  get shadowUniformBuffer() { return coreOwner.resources?.shadowUniformBuffer; },
  get specularDirectSceneLayout() { return coreOwner.resources?.specularLayouts?.scene; },
  get diffuseShUniformBuffer() { return coreOwner.resources?.diffuseShUniformBuffer; },
  get diffuseIblEnabled() { return diffuseIblEnabled; },
  get activeSceneHasUnlitMaterials() { return activeSceneOwner.state.activeSceneHasUnlitMaterials; },
  get activeSceneHasSkin() { return activeSceneOwner.state.activeSceneHasSkin; },
  get specularPipelines() { return pipelineOwner?.state.specular; },
  get viewerDiffuseHdrBytes() { return diffuseEnvironmentController.state.viewerDiffuseHdrBytes; },
  set viewerDiffuseHdrBytes(value) { diffuseEnvironmentController.state.viewerDiffuseHdrBytes = value; },
  get viewerDiffuseCoefficients() { return diffuseEnvironmentController.state.viewerDiffuseCoefficients; },
  set viewerDiffuseCoefficients(value) { diffuseEnvironmentController.state.viewerDiffuseCoefficients = value; },
  get viewerDiffuseEnvironmentSourceName() { return diffuseEnvironmentController.state.viewerDiffuseEnvironmentSourceName; },
  set viewerDiffuseEnvironmentSourceName(value) { diffuseEnvironmentController.state.viewerDiffuseEnvironmentSourceName = value; },
  get viewerDiffuseEnvironmentLabel() { return diffuseEnvironmentController.state.viewerDiffuseEnvironmentLabel; },
  set viewerDiffuseEnvironmentLabel(value) { diffuseEnvironmentController.state.viewerDiffuseEnvironmentLabel = value; },
  get viewerDiffuseEnvironmentYaw() { return diffuseEnvironmentController.state.viewerDiffuseEnvironmentYaw; },
  set viewerDiffuseEnvironmentYaw(value) { diffuseEnvironmentController.state.viewerDiffuseEnvironmentYaw = value; },
  specularIblToggle, specularIblStatus, diffuseHdrYaw, diffuseHdrStatus, writeDiffuseIblBuffer,
  updateDiffuseIblUi: () => updateDiffuseIblUi(),
});
const { prepare: prepareViewerSpecularEnvironment, updateStatus: updateSpecularIblStatus,
  cancel: cancelViewerSpecularRequest, release: releaseViewerSpecularState } = specularController;

const diffuseEnvironmentController = createViewerDiffuseEnvironmentController({
  get terra() { return terra; },
  get diffuseShUniformBuffer() { return coreOwner.resources?.diffuseShUniformBuffer; },
  get diffuseIblEnabled() { return diffuseIblEnabled; },
  get activeSpecularEnvironment() { return specularController.state.activeSpecularEnvironment; },
  set activeSpecularEnvironment(value) { specularController.state.activeSpecularEnvironment = value; },
  get activeSpecularForFrame() { return specularController.state.activeSpecularForFrame; },
  set activeSpecularForFrame(value) { specularController.state.activeSpecularForFrame = value; },
  initialState: {
    viewerDiffuseCoefficients: viewerProceduralDiffuseCoefficients,
    viewerDiffuseEnvironmentLabel: 'procedural 128×64', viewerDiffuseEnvironmentSourceName: 'procedural 128×64',
    viewerDiffuseHdrBytes: undefined, viewerDiffuseEnvironmentYaw: 0.27, diffuseHdrRequestSequence: 0,
  },
  get specularEnvironmentRevision() { return specularController.state.specularEnvironmentRevision; },
  set specularEnvironmentRevision(value) { specularController.state.specularEnvironmentRevision = value; },
  viewerDiffuseEnvironmentSource, viewerProceduralDiffuseCoefficients,
  diffuseIblStatus, specularIblToggle, diffuseHdrYaw, diffuseHdrStatus, diffuseHdrFile,
  MAX_VIEWER_HDR_INPUT_BYTES, MAX_VIEWER_HDR_PIXELS,
  writeDiffuseIblBuffer, cancelViewerSpecularRequest, prepareViewerSpecularEnvironment, updateSpecularIblStatus,
});
const { writeDiffuseIblUniforms, updateDiffuseIblUi, applyLocalDiffuseHdr, loadLocalDiffuseHdr,
  generatedDiffuseHdrFixture, resetDiffuseHdrEnvironment, reprojectDiffuseEnvironmentForYaw } = diffuseEnvironmentController;

const { createPipeline, createViewerPbrUv1PipelineVariants, createViewerNormalOcclusionPipelineVariants,
  createViewerUnlitPipelineVariants } = createViewerPipelineFactory(() => ({
  sceneBindGroup: coreOwner.resources?.sceneBindGroup, materialLayout: coreOwner.resources?.layouts.material, modelLayout: coreOwner.resources?.layouts.model, pipelineLayout: coreOwner.resources?.layouts.directPipeline, normalOcclusionMaterialLayout: coreOwner.resources?.normalOcclusionMaterialLayout,
  normalOcclusionPipelineLayout: coreOwner.resources?.normalOcclusionPipelineLayout, shadowPipelineLayout: coreOwner.resources?.layouts.shadowPipeline, csmPipelineLayout: csmOwner.state.csmPipelineLayout, ssaoDirectPipelineLayout: coreOwner.resources?.ssaoLayouts.direct,
  ssaoShadowPipelineLayout: coreOwner.resources?.ssaoLayouts.shadowed, specularDirectPipelineLayout: coreOwner.resources?.specularLayouts?.pipeline,
}));


async function initializeRenderer(): Promise<void> {
  try {
    const candidate = viewerLifetime.adopt(await TerraDevice.create(canvas));
    if (!candidate) return;
    terra = candidate;
    const device = terra.device;
    csmDevice = device;
    unlitPipelineVariants = undefined;
    postprocessOwner.initializeEdgeAa(device, canvas.width, canvas.height, terra.format);
    installViewerDeviceLossHandler(device, {
      controls: {
        edgeAa: edgeAaToggle, edgeAaStatus, specular: specularIblToggle, specularStatus: specularIblStatus,
        lod: attributeAwareLodToggle, lodStatus: attributeAwareLodStatus, hiz: hizToggle, hizStatus,
        normalOcclusion: normalOcclusionUvToggle, normalOcclusionStatus: normalOcclusionUvStatus,
        morph: gpuMorphToggle, morphStatus: gpuMorphStatus, csmPcf: csmPcfCross5Toggle, csm: csmToggle, csmStatus,
      },
      isCurrentDevice: candidate => terra?.device === candidate,
      invalidateFrameAndRequests: () => { requestSequence += 1; cancelAnimationFrame(animationFrame); },
      releaseEdgeAa: postprocessOwner.release,
      releaseSpecular: () => { releaseViewerSpecularState(); pipelineOwner?.invalidate(); },
      retireLodAndHiZ: () => { releaseViewerAttributeAwareLod(); return Promise.allSettled([viewerHiZCoordinator.retire(), viewerHiZLodController.retirement]); },
      detachCullResources: () => {
        const release = clusterOwner.detach();
        clusterOwner.state.clusterModeEnabled = false;
        clusterOwner.state.clusterUnavailableReason = 'Cluster resources were released after WebGPU device loss.';
        return release;
      },
      retirePunctual: () => {
        releaseViewerPunctualLightIntegration('Unavailable after WebGPU device loss.');
        return punctualOwner.state.punctualShadowRetirement;
      },
      releaseSkinningAndMorph: () => { releaseViewerSkinning(); releaseViewerMorphing(); activeSceneOwner.state.activeSceneHasMorphTargets = false; },
      clearNormalOcclusion: () => {
        activeSceneOwner.state.activeSceneHasNormalOcclusionUv = false;
      },
      releaseSsaoBloomAndDirectionalShadow: () => {
        releaseViewerSsao(); releaseTextureBloom(); releaseViewerDirectionalShadow();
      },
      retireCsmMask: () => Promise.allSettled([csmOwner.retire(), directionalShadowController.retirement]),
      detachSceneResources: () => {
        const captured = drawOwner.detach();
        return () => { void captured.release(); };
      },
      releaseCsm: () => { csmOwner.state.csmPcfUnavailableReason = 'WebGPU device lost'; },
      detachFrameResources: () => {
        const releaseCore = coreOwner.detach();
        return () => { releaseCore(); void renderTargetController.retire(bloomController.retirement); };
      },
      syncCsmPcfStatus: syncViewerCsmPcfStatus, updateDrawModeControls,
      setStatus: message => setStatus(message, 'error'),
    });
    device.addEventListener('uncapturederror', (event) => {
      const gpuEvent = event as GPUUncapturedErrorEvent;
      setStatus(`WebGPU validation error: ${gpuEvent.error.message}`, 'error');
    });

    const coreCandidate = await createViewerCoreResources(device, {
      sceneUniformBytes: SCENE_UNIFORM_BYTES, diffuseShUniformBytes: DIFFUSE_SH_UNIFORM_BYTES,
      shadowUniformBytes: SHADOW_UNIFORM_BYTES, materialUniformBytes: MATERIAL_UNIFORM_BYTES,
      modelUniformBytes: MODEL_UNIFORM_BYTES,
    }, () => !viewerLifetime.closing && terra?.device === device && terra.state === 'active');
    if (coreCandidate.status === 'stale') return;
    let core: ReturnType<typeof coreCandidate.owner.transfer>;
    try { core = coreOwner.install(coreCandidate.owner); }
    catch (error) { await coreCandidate.owner.dispose(); throw error; }
    const layouts = core.layouts;
    if (core.specularError) {
      specularIblStatus.textContent = 'Unavailable on this device: ' +
        (core.specularError instanceof Error ? core.specularError.message : String(core.specularError));
    }
    diffuseIblEnabled = false;
    shadowToggle.checked = false;
    shadowToggle.disabled = true;
    shadowStatus.textContent = directionalShadowController.unavailable;
    diffuseIblToggle.checked = false;
    updateDiffuseIblUi();
    writeDiffuseIblUniforms();
    const csmBootstrap = await csmOwner.bootstrap({
      device, sceneUniformBuffer: core.sceneUniformBuffer, diffuseShUniformBuffer: core.diffuseShUniformBuffer, shadowUniformBuffer: core.shadowUniformBuffer,
      materialLayout: layouts.material, modelLayout: layouts.model,
      sceneUniformBytes: SCENE_UNIFORM_BYTES, diffuseShUniformBytes: DIFFUSE_SH_UNIFORM_BYTES,
      shadowUniformBytes: SHADOW_UNIFORM_BYTES,
      isCurrent: () => !viewerLifetime.closing && terra?.device === device && terra.state === 'active',
    });
    if (csmBootstrap.status === 'stale') return;
    if (csmBootstrap.status !== 'ready') {
      csmToggle.disabled = true;
      csmOwner.state.csmRendererUnavailableReason = 'CSM unavailable; single-map directional shadows remain available: ' + csmBootstrap.reason;
      csmOwner.state.csmUnavailableReason = csmOwner.state.csmRendererUnavailableReason;
      shadowStatus.textContent = csmOwner.state.csmUnavailableReason;
    }

    if (!await postprocessOwner.bootstrapToneMap(device, terra.format)) return;
    pipelineOwner = createViewerPipelinePublicationOwner({
      device, format: HDR_COLOR_FORMAT,
      factory: { createPipeline, createViewerPbrUv1PipelineVariants, createViewerNormalOcclusionPipelineVariants, createViewerUnlitPipelineVariants },
      controls: { pbrUv1: pbrUv1Toggle, pbrUv1Status, normalOcclusion: normalOcclusionUvToggle, normalOcclusionStatus: normalOcclusionUvStatus,
        specular: specularIblToggle, specularStatus: specularIblStatus, shadowStatus, ssao: ssaoToggle, ssaoStatus,
        skinning: gpuSkinningToggle, skinningStatus: gpuSkinningStatus },
      isCurrent: () => !viewerLifetime.closing && terra?.device === device && terra.state === 'active',
      specularAvailable: () => coreOwner.resources?.specularLayouts?.pipeline !== undefined,
      hasDiffuseEnvironment: () => diffuseEnvironmentController.state.viewerDiffuseHdrBytes !== undefined,
      canEnableSpecular: () => isViewerSpecularIblAvailable(true, diffuseEnvironmentController.state.viewerDiffuseHdrBytes !== undefined, activeSceneOwner.state.activeSceneHasSkin),
      setSpecularWorker: enabled => {
        if (enabled) specularController.worker = createTerraEnvironmentGenerationWorker();
        else { specularController.worker?.dispose(); specularController.worker = undefined; }
      },
    });
    const mainPipelinesReady = await pipelineOwner.bootstrapMain();
    if (pipelineOwner.state.directionalShadowUnavailable) directionalShadowController.unavailable = pipelineOwner.state.directionalShadowUnavailable;
    if (!mainPipelinesReady) return;
    const csmPipelinesReady = await bootstrapViewerCsmPipelines({
      get terra() { return viewerLifetime.closing ? undefined : terra; },
      state: csmOwner.state,
      get modelLayout() { return coreOwner.resources?.layouts.model; },
      onLifecycleChanged: csmSelection.invalidate,
      csmToggle, csmStatus, csmPcfCross5Toggle, csmSplitBlendToggle,
      syncViewerCsmPcfStatus, viewerCsmHardSplitPipelineSet,
    }, device, HDR_COLOR_FORMAT, createPipeline, CSM_SPLIT_BLEND_FRACTION);
    if (!csmPipelinesReady || viewerLifetime.closing) return;
    const auxiliaryPipelinesReady = await pipelineOwner.bootstrapAuxiliary();
    if (!auxiliaryPipelinesReady) return;

    resizeCanvas();
    setStatus('WebGPU ready. Choose a .glb file to display.', 'ready');
    scheduleViewerFrame();
  } catch (error) {
    const failedDevice = terra;
    terra = undefined;
    setStatus(`Viewer initialization failed: ${error instanceof Error ? error.message : String(error)}`, 'error');
    await cleanupViewerFailedInitialization({
      invalidatePipelines: () => pipelineOwner?.invalidate(),
      releaseSpecular: releaseViewerSpecularState,
      releasePostprocess: postprocessOwner.release,
      retireCsm: () => csmOwner.retire(),
      retireCore: fence => coreOwner.retire(fence),
      destroyDevice: () => failedDevice?.destroy(),
    });
  }
}

const cameraUniformController = createViewerCameraUniformController({
  get terra() { return terra; },
  get sceneUniformBuffer() { return coreOwner.resources?.sceneUniformBuffer; },
  get shadowUniformBuffer() { return coreOwner.resources?.shadowUniformBuffer; },
  get modelBounds() { return activeSceneOwner.state.modelBounds; },
  get shadowMatrix() { return directionalShadowController.state?.matrix; },
  canvas, viewerOrbitCamera,
});
const uploadSceneUniforms = cameraUniformController.upload;

const pickingController = createViewerPickingController({
  get activeSceneHasSkin() { return activeSceneOwner.state.activeSceneHasSkin; },
  get activeSceneHasMorphTargets() { return activeSceneOwner.state.activeSceneHasMorphTargets; },
  get viewerInverseViewProjection() { return cameraUniformController.state.viewerInverseViewProjection; },
  get drawItems() { return drawOwner.drawItems; },
  canvas, pickResult, alphaAwarePickingToggle, uploadSceneUniforms,
});
const pickCanvasPointer = pickingController.pick;
const scenePointer = createTerraPointerDispatcher({
  getCamera: () => meshHoverToggle.checked ? pickingController.getPointerCamera() : undefined,
  pick(input) {
    try {
      return pickingController.pickPointerNode(input);
    } catch (error) {
      meshHoverStatus.value = 'Hover unavailable: ' + (error instanceof Error ? error.message : String(error));
      return null;
    }
  },
});
function resetScenePointer(): void {
  scenePointer.reset();
  meshHoverStatus!.value = '';
}
scenePointer.onView('pointerover', ({ target, hit }) => {
  const name = target.name.trim() || '(unnamed node)';
  meshHoverStatus.value = `Hovered node: ${name} (#${hit.nodeIndex})`;
});
scenePointer.onView('pointerout', () => {
  if (meshHoverStatus.value.startsWith('Hovered node: ')) meshHoverStatus.value = '';
});
meshHoverToggle.addEventListener('change', resetScenePointer);

function updateOrbitControlsStatus(): void {
  canvas.dataset.orbitControls = orbitControlsToggle.checked ? 'enabled' : 'disabled';
  if (!orbitControlsToggle.checked) delete canvas.dataset.orbitDragging;
  orbitControlsStatus.textContent = orbitControlsToggle.checked
    ? activeSceneOwner.state.modelBounds
      ? `Orbit/zoom enabled · requested zoom ${viewerOrbitCamera.zoom.toFixed(2)}× (minimum camera distance may clamp it) · drag to orbit, wheel to zoom.`
      : 'Orbit/zoom enabled · load a scene to use the controls.'
    : viewerOrbitCamera.isDefault
      ? 'Auto-fit view · controls disabled.'
      : 'Current orbit/zoom view retained · controls disabled. Reset view restores auto-fit.';
}

function sortedTransparentDrawItems(): DrawItem[] {
  const transparentItems = drawOwner.drawItems.filter((item) => item.material.alphaMode === 'BLEND' && item.instance.visible);
  return sortTransparentBackToFront(
    transparentItems.map((item) => ({
      item,
      localCenter: item.localCenter,
      modelMatrix: item.instance.node.worldMatrix,
      stableKey: [item.instance.nodeIndex, item.primitive.meshIndex, item.primitive.primitiveIndex]
        .map((value) => String(value).padStart(10, '0'))
        .join(':'),
    })),
    cameraUniformController.state.viewerCameraPosition,
    cameraUniformController.state.viewerCameraForward,
  ).map((entry) => entry.item);
}

const directionalShadowController = createViewerDirectionalShadowController({
  get terra() { return terra; },
  get shadowLayout() { return coreOwner.resources?.layouts.shadowMap; },
  get shadowUniformBuffer() { return coreOwner.resources?.shadowUniformBuffer; },
  get shadowOpaquePipeline() { return pipelineOwner?.state.directionalShadow?.[0]; },
  get shadowMirroredPipeline() { return pipelineOwner?.state.directionalShadow?.[1]; },
  get shadowDoubleSidedPipeline() { return pipelineOwner?.state.directionalShadow?.[2]; },
  get shadowMirroredDoubleSidedPipeline() { return pipelineOwner?.state.directionalShadow?.[3]; },
  get drawItems() { return drawOwner.drawItems; },
  get requestSequence() { return requestSequence; },
  shadowToggle, shadowStatus,
});
const releaseViewerDirectionalShadow = directionalShadowController.release;
const prepareViewerDirectionalShadow = directionalShadowController.prepare;

const csmSceneController = createViewerCsmSceneController({
  get terra() { return terra; },
  get csmController() { return csmOwner.state.csmController; },
  get csmMaskSceneLifecycle() { return csmOwner.state.csmMaskSceneLifecycle; },
  csmCasterBoundsLifecycle,
  get csmOpaquePipeline() { return csmOwner.state.csmOpaquePipeline; },
  get csmSceneBindGroup() { return csmOwner.state.csmSceneBindGroup; },
  get csmRendererUnavailableReason() { return csmOwner.state.csmRendererUnavailableReason; },
  get drawItems() { return drawOwner.drawItems; },
  get requestSequence() { return requestSequence; },
  get csmShadowActiveForFrame() { return csmOwner.state.csmShadowActiveForFrame; },
  set csmShadowActiveForFrame(value) { csmOwner.state.csmShadowActiveForFrame = value; },
  get csmUnavailableReason() { return csmOwner.state.csmUnavailableReason; },
  set csmUnavailableReason(value) { csmOwner.state.csmUnavailableReason = value; },
  csmToggle, csmStatus, updateViewerShadowState,
});
const releaseViewerCsmCasters = csmSceneController.release;
const prepareViewerCsmScene = csmSceneController.prepare;

const shadowMode = createViewerShadowModeController({
  read: () => ({
    csmController: csmOwner.state.csmController, casterBatch: csmSceneController.batch, casterBoundsGeneration: csmSceneController.boundsGeneration,
    maskReady: Boolean(csmOwner.state.csmMaskSceneLifecycle?.canSubmitCsmFrame), hasMaskDraws: Boolean(csmOwner.state.csmMaskSceneLifecycle?.hasMaskDraws),
    staticPipelinesReady: Boolean(csmOwner.state.csmOpaquePipeline && csmOwner.state.csmMirroredPipeline && csmOwner.state.csmDoubleSidedPipeline && csmOwner.state.csmMirroredDoubleSidedPipeline),
    csmOpaqueReady: Boolean(csmOwner.state.csmOpaquePipeline), csmReceiverReady: Boolean(csmOwner.state.csmSceneBindGroup),
    morphColorReady: Boolean(csmOwner.state.csmMorphPntPipelines), morphDepthReady: Boolean(csmOwner.state.csmMorphPntCasterPipeline),
    morphScenePlan: deformationOwner.state.activeMorphSkinPntCsmScenePlan,
    morphDirectionalPlan: deformationOwner.state.activeMorphSkinPntCsmDirectionalPlan,
    morphMaterialPlan: deformationOwner.state.activeMorphSkinPntCsmMaterialPlan,
    splitMode: csmOwner.state.csmSplitBlendLifecycle?.active, cross5Checked: csmPcfCross5Toggle.checked, splitChecked: csmSplitBlendToggle.checked,
    punctualActive: Boolean(punctualOwner.state.activePunctualLightIntegration || punctualOwner.state.activePunctualShadowAdapter),
    shadowChecked: shadowToggle.checked, csmChecked: csmToggle.checked, csmDisabled: csmToggle.disabled,
    sceneAnimated: activeSceneOwner.state.activeSceneHasAnimation || animationController.state.activeClip !== undefined || animationController.state.animationPlaying,
    singularInstances: activeSceneOwner.state.skippedSingularInstanceCount > 0, sceneSkinned: activeSceneOwner.state.activeSceneHasSkin, sceneMorphed: activeSceneOwner.state.activeSceneHasMorphTargets,
    sceneUnlit: activeSceneOwner.state.activeSceneHasUnlitMaterials, ssao: ssaoToggle.checked || ssaoController.enabled, specularIbl: specularIblToggle.checked,
    cluster: clusterOwner.state.clusterModeEnabled, compact: clusterOwner.state.workgroupCompactModeEnabled,
    lod: attributeAwareLodToggle.checked || attributeAwareLodController.scene !== undefined,
    directionalReady: directionalShadowController.state !== undefined,
    csmUnavailableReason: csmOwner.state.csmUnavailableReason, directionalUnavailableReason: directionalShadowController.unavailable,
  }),
  setCsmActive: value => { csmOwner.state.csmShadowActiveForFrame = value; },
  setDirectionalEnabled: value => { directionalShadowController.enabled = value; },
  setShadowToggle: (disabled, checked) => { shadowToggle.disabled = disabled; shadowToggle.checked = checked; },
  setCsmStatus: text => { csmStatus.textContent = text; }, setShadowStatus: text => { shadowStatus.textContent = text; },
  boundsDetail: (generation, eligibility) => {
    const boundsFrame = csmCasterBoundsLifecycle.resolveFrame(generation, eligibility);
    return boundsFrame.status === 'ready'
      ? ' Static caster bounds prepared; per-frame Float32 fit representability is still checked.'
      : ' ' + csmCasterBoundsLifecycle.describeFrame(boundsFrame);
  },
  updateDrawModeControls,
});
const viewerCsmEligibilityInput = shadowMode.eligibility;
const viewerMorphSkinCsmCascadePlan = shadowMode.morphCascadePlan;
const viewerCsmBlockReason = shadowMode.blockReason;
function updateViewerShadowState(): void { shadowMode.update(); }

const makeToneMapBindGroup = postprocessOwner.makeToneMapBindGroup;

const bloomController = createViewerBloomController({
  read: () => ({
    requested: bloomToggle.checked,
    device: terra?.device,
    deviceActive: terra?.state === 'active',
    hdrTexture: renderTargetController.state.hdrColorTexture,
    width: canvas.width,
    height: canvas.height,
  }),
  awaitReady: () => initializePromise,
  makeToneMapBindGroup: view => makeToneMapBindGroup(view, 'Terra viewer bloom HDR tone-map input'),
  setStatus: message => { bloomStatus.textContent = message; },
  disable: () => { bloomToggle.checked = false; },
});
const releaseTextureBloom = bloomController.release;
const setTextureBloomEnabled = bloomController.setEnabled;

const ssaoController = createViewerSsaoController<DrawItem>({
  read: () => ({
    device: terra?.device,
    modelLayout: coreOwner.resources?.layouts.model,
    visibilityLayout: coreOwner.resources?.ssaoLayouts.visibility,
    shadowVisibilityLayout: coreOwner.resources?.ssaoLayouts.shadowedVisibility,
    requested: ssaoToggle.checked,
    width: canvas.width,
    height: canvas.height,
    animationActive: Boolean(animationController.state.activeClip || animationController.state.animationPlaying),
    drawItems: drawOwner.drawItems,
    shadow: directionalShadowController.enabled ? directionalShadowController.state : undefined,
  }),
  setStatus: message => { ssaoStatus.textContent = message; },
  disable: () => { ssaoToggle.checked = false; },
  pipelineForDrawItem,
});
const releaseViewerSsao = ssaoController.release;
const updateSsaoStatus = ssaoController.updateStatus;
const ensureViewerSsao = ssaoController.ensure;
const bindViewerSsao = ssaoController.bind;

const syncViewerEdgeAaStatus = postprocessOwner.syncStatus;

const renderTargetController = createViewerRenderTargetController({
  read: () => ({
    device: terra?.device, width: canvas.width, height: canvas.height, hdrColorTexture: renderTargetController.state.hdrColorTexture, depthTexture: renderTargetController.state.depthTexture,
    edgeAa: postprocessOwner.edgeAa, ssaoActiveOrInitializing: Boolean(ssaoController.prepass || ssaoController.initializing),
    ssaoRequested: ssaoToggle.checked,
  }),
  resizeDevice: (width, height, ratio) => terra!.resize(width, height, ratio),
  canvasBounds: () => canvas.getBoundingClientRect(),
  pixelRatio: () => window.devicePixelRatio,
  invalidatePicking: () => pickingController.invalidate(),
  releaseSsao: releaseViewerSsao, ensureSsao: () => { void ensureViewerSsao(); },
  makeToneMapBindGroup: view => makeToneMapBindGroup(view, 'Terra viewer HDR tone-map input'),
  resizeBloom: bloomController.resize,
  syncEdgeAaStatus: syncViewerEdgeAaStatus, uploadSceneUniforms,
});
const { resizeCanvas, updateRenderTargets } = renderTargetController;

const viewerDrawPipelineState: ViewerDrawPipelineSnapshot = {
    get csmActive() { return csmOwner.state.csmShadowActiveForFrame; }, get directionalActive() { return directionalShadowController.enabled; },
    get directionalReady() { return directionalShadowController.state !== undefined; },
    get ssaoEnabled() { return ssaoController.enabled; }, get specularActive() { return specularController.state.activeSpecularForFrame !== undefined; },
    get punctualActive() { return punctualOwner.state.activePunctualFrame?.lightingMode === 'punctual-direct'; },
    get clusterEnabled() { return clusterOwner.state.clusterModeEnabled; }, get compactEnabled() { return clusterOwner.state.workgroupCompactModeEnabled; },
    get hizRequested() { return hizToggle.checked; }, get lodActive() { return attributeAwareLodController.scene !== undefined; },
    get sceneHasNormalOcclusionUv() { return activeSceneOwner.state.activeSceneHasNormalOcclusionUv; }, get sceneHasPbrUv1() { return activeSceneOwner.state.activeSceneHasPbrUv1; },
    get unlit() { return unlitPipelineVariants; }, get normalOcclusion() { return pipelineOwner?.state.normalOcclusion; }, get pbrUv1() { return pipelineOwner?.state.pbrUv1; }, get specular() { return pipelineOwner?.state.specular; },
    direct: index => index === 0 ? pipelineOwner?.state.base?.[0] : index === 1 ? pipelineOwner?.state.base?.[1] : index === 2 ? pipelineOwner?.state.base?.[2] : pipelineOwner?.state.base?.[3],
    transparent: index => index === 0 ? pipelineOwner?.state.transparent?.[0] : index === 1 ? pipelineOwner?.state.transparent?.[1] : index === 2 ? pipelineOwner?.state.transparent?.[2] : pipelineOwner?.state.transparent?.[3],
    directional: index => index === 0 ? pipelineOwner?.state.directionalShadow?.[0] : index === 1 ? pipelineOwner?.state.directionalShadow?.[1] : index === 2 ? pipelineOwner?.state.directionalShadow?.[2] : pipelineOwner?.state.directionalShadow?.[3],
    ssao: index => index === 0 ? pipelineOwner?.state.ssao?.[0] : index === 1 ? pipelineOwner?.state.ssao?.[1] : index === 2 ? pipelineOwner?.state.ssao?.[2] : pipelineOwner?.state.ssao?.[3],
    ssaoShadow: index => index === 0 ? pipelineOwner?.state.ssao?.[4] : index === 1 ? pipelineOwner?.state.ssao?.[5] : index === 2 ? pipelineOwner?.state.ssao?.[6] : pipelineOwner?.state.ssao?.[7],
    skinned: index => index === 0 ? pipelineOwner?.state.skinning?.[0] : index === 1 ? pipelineOwner?.state.skinning?.[1] : index === 2 ? pipelineOwner?.state.skinning?.[2] : pipelineOwner?.state.skinning?.[3],
    skinnedPnt: index => index === 0 ? pipelineOwner?.state.skinningPnt?.[0] : index === 1 ? pipelineOwner?.state.skinningPnt?.[1] : index === 2 ? pipelineOwner?.state.skinningPnt?.[2] : pipelineOwner?.state.skinningPnt?.[3],
    selectMorphCsm: (doubleSided, mirrored) => csmOwner.state.csmMorphPntPipelines
      ? csmPipelineForVariant(csmOwner.state.csmMorphPntPipelines, doubleSided, mirrored) : undefined,
    selectStaticCsm: (doubleSided, mirrored) => {
      const activeSet = csmOwner.state.csmSplitBlendLifecycle?.active.pipeline ?? viewerCsmHardSplitPipelineSet();
      if (!activeSet) return undefined;
      if (csmOwner.state.csmSplitBlendLifecycle?.active.fellBack) {
        syncViewerCsmPcfStatus(csmOwner.state.csmSplitBlendLifecycle.active.fallbackReason ?? 'CSM request fell back to a hard-split pipeline.');
      }
      return csmPipelineForVariant(activeSet, doubleSided, mirrored);
    },
};
function pipelineForDrawItem(item: DrawItem): GPURenderPipeline {
  return selectViewerDrawPipeline(item, viewerDrawPipelineState);
}

function bindViewerGeometryVertexBuffers(pass: GPURenderPassEncoder, item: DrawItem): void {
  pass.setVertexBuffer(0, item.geometry.vertexBuffer);
  if (item.material.usesPbrUv1 || item.material.usesNormalOcclusionUv1) {
    if (!item.geometry.uv1VertexBuffer) {
      throw new Error('TEXCOORD_1 material draw is missing its paired UV1 vertex buffer.');
    }
    pass.setVertexBuffer(1, item.geometry.uv1VertexBuffer);
  }
}

function encodeViewerPostprocess(encoder: GPUCommandEncoder, onEdgeAaError?: (error: unknown) => void): boolean {
  return encodeViewerPostprocessFrame({
    encoder, width: canvas.width, height: canvas.height,
    canvasView: () => terra!.currentTexture().createView(),
    toneMapPipeline: postprocessOwner.toneMapPipeline!, toneMapBindGroup: renderTargetController.state.toneMapBindGroup!,
    bloom: { resource: bloomController.resource, toneMapBindGroup: bloomController.toneMapBindGroup },
    edgeAa: postprocessOwner.edgeAa, onEdgeAaError,
  });
}

function encodeViewerCsmReceiverFrame(
  encoder: GPUCommandEncoder,
  plan: ViewerCsmFramePlan,
  transparentDrawItems: readonly DrawItem[],
  morphSkinFrame?: GltfMorphSkinPntDirectionalCascadeSceneFrame,
): void {
  if (!terra || !renderTargetController.state.hdrColorTexture || !renderTargetController.state.depthTexture || !postprocessOwner.toneMapPipeline || !csmOwner.state.csmSceneBindGroup ||
      !renderTargetController.state.toneMapBindGroup || !csmOwner.state.csmUniformBuffer) throw new Error('CSM receiver-frame resources are unavailable.');
  if (!cameraUniformController.state.viewerView) throw new Error('CSM camera view matrix is unavailable.');
  encodeCsmReceiverFrame({
    device: terra.device, encoder, plan, drawItems: drawOwner.drawItems, transparentDrawItems, hdrColorTexture: renderTargetController.state.hdrColorTexture, depthTexture: renderTargetController.state.depthTexture,
    clearColor: LINEAR_CLEAR_COLOR, csmSceneBindGroup: csmOwner.state.csmSceneBindGroup, sceneBindGroup: coreOwner.resources?.sceneBindGroup!, csmUniformBuffer: csmOwner.state.csmUniformBuffer,
    view: cameraUniformController.state.viewerView, morphSkinFrame, pipelineFor: pipelineForDrawItem,
    bindGeometry: bindViewerGeometryVertexBuffers, encodePostprocess: encodeViewerPostprocess,
  });
}

function viewerMorphSkinCsmFrameItems(
  receiverBindGroup: GPUBindGroup,
  cascadeMatrixBindGroup: { current: GPUBindGroup | undefined },
): GltfMorphSkinPntDirectionalShadowFrameItem[] {
  return createViewerMorphSkinCsmFrameItems({
    drawItems: drawOwner.drawItems, receiverBindGroup, cascadeMatrixBindGroup, crossfadeEnabled: deformationOwner.state.morphSkinCrossfadeEnabled,
    casterPipeline: () => csmOwner.state.csmMorphPntCasterPipeline,
    receiverPipeline: item => csmOwner.state.csmMorphPntPipelines
      ? csmPipelineForVariant(csmOwner.state.csmMorphPntPipelines, item.material.doubleSided, item.instance.mirrored)
      : undefined,
    receiverSceneBindGroup: () => csmOwner.state.csmSceneBindGroup,
  });
}

const staticHiZController = createViewerHiZStaticController<DrawItem>({
  coordinator: viewerHiZCoordinator,
  read: () => ({
    device: terra?.device, sceneIdentity: clusterOwner.state.activeHiZSceneIdentity, cluster: clusterOwner.state.activeClusterState,
    clusterAdapter: clusterOwner.state.activeHiZClusterAdapter, packedIndexBuffers: clusterOwner.state.activeHiZPackedIndexBuffers,
    drawItems: drawOwner.drawItems, viewProjection: cameraUniformController.state.viewerViewProjection, width: canvas.width, height: canvas.height,
    requested: hizToggle.checked, postprocessBlocked: Boolean(bloomController.resource || bloomToggle.checked || edgeAaToggle.checked),
    animated: activeSceneOwner.state.activeSceneHasAnimation || animationController.state.activeClip !== undefined || animationController.state.animationPlaying,
    skinned: activeSceneOwner.state.activeSceneHasSkin, morphed: activeSceneOwner.state.activeSceneHasMorphTargets,
    ssaoActive: ssaoToggle.checked || ssaoController.enabled,
    shadowsActive: shadowToggle.checked || directionalShadowController.enabled || csmToggle.checked || csmOwner.state.csmShadowActiveForFrame,
    clusterActive: clusterOwner.state.clusterModeEnabled, compactActive: clusterOwner.state.workgroupCompactModeEnabled,
    lodActive: attributeAwareLodToggle.checked || drawOwner.drawItems.some((item: DrawItem) => item.attributeAwareLod !== undefined),
  }),
  pipelineFor: pipelineForDrawItem, bindGeometry: bindViewerGeometryVertexBuffers,
  encodeColor: encodeViewerHiZColorAndPost,
  setStatus: message => { hizStatus.textContent = message; },
  disableRequested: () => { hizToggle.checked = false; },
});
const viewerHiZGateSnapshot = staticHiZController.gateSnapshot;
const tryRenderViewerHiZFrame = staticHiZController.render;

function viewerPunctualModeInput(clusterActive: boolean, workgroupCompactActive: boolean) {
  return {
    drawItems: drawOwner.drawItems, requested: punctualLightToggle.checked, unlitMaterialPresent: activeSceneOwner.state.activeSceneHasUnlitMaterials,
    directionalShadowActive: directionalShadowController.enabled && directionalShadowController.state !== undefined,
    cascadedShadowActive: csmOwner.state.csmShadowActiveForFrame, ssaoActive: ssaoToggle.checked || ssaoController.enabled,
    clusterActive, workgroupCompactActive, skinningActive: activeSceneOwner.state.activeSceneHasSkin, morphActive: activeSceneOwner.state.activeSceneHasMorphTargets,
    rendererMirrored: punctualOwner.state.activePunctualRendererMirrored, hizActive: hizToggle.checked,
    specularIblActive: specularController.state.activeSpecularForFrame !== undefined, lodRequested: attributeAwareLodToggle.checked,
  };
}
function currentViewerPunctualShadowModes(clusterActive: boolean, workgroupCompactActive: boolean) {
  return viewerPunctualModes(viewerPunctualModeInput(clusterActive, workgroupCompactActive), punctualOwner.state.activePunctualFrame, true);
}

let punctualShadowClusterActive = false;
let punctualShadowCompactActive = false;
const punctualShadowController = createViewerPunctualShadowController({
  read: () => ({
    device: terra?.device,
    adapter: punctualOwner.state.activePunctualShadowAdapter,
    pipelines: punctualOwner.state.activePunctualShadowPipelines,
    sceneUniformBuffer: coreOwner.resources?.sceneUniformBuffer,
    diffuseShUniformBuffer: coreOwner.resources?.diffuseShUniformBuffer,
    sceneGeneration: punctualOwner.state.punctualShadowSceneGeneration,
    requested: punctualShadowToggle.checked,
    sourceValue: punctualShadowSource.value,
    punctualLightEnabled: punctualLightToggle.checked,
    modes: currentViewerPunctualShadowModes(punctualShadowClusterActive, punctualShadowCompactActive),
    lightingMode: punctualOwner.state.activePunctualFrame?.lightingMode ?? 'fallback',
    animationTime: animationController.state.activeClip ? animationController.state.animationElapsedSeconds : undefined,
    getNodeWorldMatrix: nodeIndex => punctualOwner.state.activePunctualViewerScene?.getNode(nodeIndex)?.worldMatrix,
  }),
  publish: state => {
    punctualOwner.state.activePunctualShadowFrame = state.frame;
    punctualOwner.state.activePunctualShadowPlan = state.plan;
    punctualOwner.state.activePunctualShadowPipeline = state.pipeline;
    punctualOwner.state.activePunctualShadowSceneGroup = state.sceneGroup;
    punctualOwner.state.activePunctualShadowReceiverGroup = state.receiverGroup;
  },
  setUi: state => {
    punctualShadowStatus.textContent = state.status;
    if (state.disabled !== undefined) punctualShadowToggle.disabled = state.disabled;
  },
});
function updateViewerPunctualShadowFrame(clusterActive: boolean, workgroupCompactActive: boolean): Promise<void> {
  punctualShadowClusterActive = clusterActive;
  punctualShadowCompactActive = workgroupCompactActive;
  return punctualShadowController.update();
}
const encodeViewerPunctualShadowCasters = punctualShadowController.encodeCasters;

function selectViewerPunctualLightFrame(clusterActive: boolean, workgroupCompactActive: boolean): TerraPunctualViewerFrame | undefined {
  const result = selectViewerPunctualFrame({
    modes: viewerPunctualModeInput(clusterActive, workgroupCompactActive), integration: punctualOwner.state.activePunctualLightIntegration,
    sceneUniformBuffer: coreOwner.resources?.sceneUniformBuffer, diffuseShUniformBuffer: coreOwner.resources?.diffuseShUniformBuffer, sceneBindGroup: coreOwner.resources?.sceneBindGroup, opaquePipeline: pipelineOwner?.state.base?.[0], nodeCount: punctualOwner.state.activePunctualNodeCount,
    getNodeWorldMatrix: index => punctualOwner.state.activePunctualViewerScene?.getNode(index)?.worldMatrix,
  });
  punctualOwner.state.activePunctualFrame = result.frame;
  if (result.status !== undefined) punctualLightStatus.textContent = result.status;
  return result.frame;
}

function encodeViewerHiZColorAndPost(
  encoder: GPUCommandEncoder,
  draw: (pass: GPURenderPassEncoder) => void,
): void {
  if (!terra || !renderTargetController.state.hdrColorTexture || !renderTargetController.state.depthTexture || !coreOwner.resources?.sceneBindGroup || !renderTargetController.state.toneMapBindGroup || !postprocessOwner.toneMapPipeline) {
    throw new Error('viewer color targets are unavailable');
  }
  const pass = encoder.beginRenderPass({
    colorAttachments: [{ view: renderTargetController.state.hdrColorTexture.createView(), clearValue: LINEAR_CLEAR_COLOR, loadOp: 'clear', storeOp: 'store' }],
    depthStencilAttachment: { view: renderTargetController.state.depthTexture.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
  });
  pass.setBindGroup(0, specularController.state.activeSpecularForFrame?.bindGroup ?? coreOwner.resources?.sceneBindGroup);
  draw(pass);
  pass.end();
  if (!encodeViewerPostprocess(encoder)) {
    throw new Error('edge-AA resources changed while recording the Hi-Z frame');
  }
}

function viewerHiZSelectedDepthEligible(): boolean {
  if (!renderTargetController.state.hdrColorTexture || !renderTargetController.state.depthTexture ||
      renderTargetController.state.hdrColorTexture.width !== canvas.width || renderTargetController.state.hdrColorTexture.height !== canvas.height ||
      renderTargetController.state.depthTexture.width !== canvas.width || renderTargetController.state.depthTexture.height !== canvas.height ||
      specularController.state.activeSpecularForFrame || punctualOwner.state.activePunctualFrame?.lightingMode === 'punctual-direct' ||
      ssaoController.enabled || directionalShadowController.enabled || csmOwner.state.csmShadowActiveForFrame) return false;
  return drawOwner.drawItems.every(item => {
    if (item.material.isUnlit || item.material.alphaMode !== 'OPAQUE' ||
        item.material.usesPbrUv1 || item.material.usesNormalOcclusionUv || item.material.usesNormalOcclusionUv1 ||
        item.skinningDeformer || item.skinningPntDeformer || item.morphDeformer || item.morphSkinPntInstance) return false;
    const determinant = determinant3x3(item.instance.node.worldMatrix);
    if (!Number.isFinite(determinant) || determinant === 0 || (determinant < 0) !== item.instance.mirrored) return false;
    const expected = item.material.doubleSided
      ? (item.instance.mirrored ? pipelineOwner?.state.base?.[3] : pipelineOwner?.state.base?.[2])
      : (item.instance.mirrored ? pipelineOwner?.state.base?.[1] : pipelineOwner?.state.base?.[0]);
    if (!expected) return false;
    try { return pipelineForDrawItem(item) === expected; } catch { return false; }
  });
}

const viewerHiZLodController = createViewerHiZLodController<DrawItem>({
  read: () => ({
    device: terra?.device,
    deviceActive: terra?.state === 'active',
    scene: attributeAwareLodController.scene,
    cluster: clusterOwner.state.activeClusterState,
    clusterAdapter: clusterOwner.state.activeHiZClusterAdapter,
    drawItems: drawOwner.drawItems,
    gate: viewerHiZLodGate(),
    width: canvas.width,
    height: canvas.height,
    view: cameraUniformController.state.viewerView,
    projection: cameraUniformController.state.viewerProjection,
    viewProjection: cameraUniformController.state.viewerViewProjection,
    radius: activeSceneOwner.state.modelBounds?.radius,
    postBlocked: !!bloomController.resource || bloomToggle.checked || edgeAaToggle.checked || specularIblToggle.checked,
    pixelTolerance: Number(attributeAwareLodPixelTolerance.value),
    selectedDepthEligible: viewerHiZSelectedDepthEligible(),
  }),
  setStatus: message => { hizStatus.textContent = message; },
  setLodStatus: message => { attributeAwareLodStatus.textContent = message; },
  encodeColorAndPost: encodeViewerHiZColorAndPost,
  pipelineForDrawItem,
  bindGeometry: bindViewerGeometryVertexBuffers,
});

function viewerHiZLodGate() {
  return {
    enabled: hizToggle.checked && attributeAwareLodToggle.checked,
    directPath: !clusterOwner.state.clusterModeEnabled && !clusterOwner.state.workgroupCompactModeEnabled,
    staticScene: !activeSceneOwner.state.activeSceneHasAnimation && !animationController.state.activeClip && !animationController.state.animationPlaying,
    opaqueMaterials: drawOwner.drawItems.every(item => item.instance.visible && item.material.alphaMode === 'OPAQUE'),
    animationActive: activeSceneOwner.state.activeSceneHasAnimation || !!animationController.state.activeClip || animationController.state.animationPlaying,
    skinActive: activeSceneOwner.state.activeSceneHasSkin,
    morphActive: activeSceneOwner.state.activeSceneHasMorphTargets,
    ssaoActive: ssaoToggle.checked || ssaoController.enabled,
    shadowsActive: shadowToggle.checked || directionalShadowController.enabled || csmToggle.checked || csmOwner.state.csmShadowActiveForFrame,
    punctualLightsActive: punctualLightToggle.checked || punctualShadowToggle.checked,
    clusterActive: clusterOwner.state.clusterModeEnabled,
    compactActive: clusterOwner.state.workgroupCompactModeEnabled,
    sourceBuffersStable: !!attributeAwareLodController.scene,
  };
}

async function renderFrame(timestamp: number): Promise<void> {
  let deformationFrame: ViewerDeformationFrame<DrawItem> | undefined;
  if (viewerLifetime.closing) return;
  if (!terra || terra.state !== 'active') {
    if (terra?.state === 'lost') setStatus('WebGPU device was lost. Reload the page to try again.', 'error');
    return;
  }
  try {
    resizeCanvas();
    if (!renderTargetController.state.hdrColorTexture || !renderTargetController.state.depthTexture || !coreOwner.resources?.sceneBindGroup || !renderTargetController.state.toneMapBindGroup || !postprocessOwner.toneMapPipeline ||
        !pipelineOwner?.state.base?.[0] || !pipelineOwner?.state.base?.[1] || !pipelineOwner?.state.base?.[2] || !pipelineOwner?.state.base?.[3] ||
        !pipelineOwner?.state.transparent?.[0] || !pipelineOwner?.state.transparent?.[1] || !pipelineOwner?.state.transparent?.[2] || !pipelineOwner?.state.transparent?.[3]) {
      scheduleViewerFrame();
      return;
    }
    if (canvas.width !== renderTargetController.state.width || canvas.height !== renderTargetController.state.height) updateRenderTargets();
    advanceAnimation(timestamp);
    const frameSceneToken = requestSequence;
    const frameDevice = terra.device;
    deformationFrame = createViewerDeformationFrame({
      device: frameDevice, drawItems: drawOwner.drawItems, instances: drawOwner.instances, skinningDeformers: deformationOwner.state.activeSkinningDeformers,
      hasSkin: activeSceneOwner.state.activeSceneHasSkin, hasMorphSkinInstances: deformationOwner.state.activeMorphSkinPntInstances.length > 0,
      crossfadeEnabled: () => deformationOwner.state.morphSkinCrossfadeEnabled, animationTime: () => animationController.state.animationElapsedSeconds,
      sceneGroup: () => specularController.state.activeSpecularForFrame?.bindGroup ?? coreOwner.resources?.sceneBindGroup!,
      hdrColorTexture: () => renderTargetController.state.hdrColorTexture!, depthTexture: () => renderTargetController.state.depthTexture!,
      pipelineFor: pipelineForDrawItem,
    });
    deformationFrame.preparePoses();
    updateViewerAttributeAwareLodSelection();
    const transparentDrawItems = sortedTransparentDrawItems();
    let { useWorkgroupCompactDraw, useClusterDraw } = prepareViewerFrameVisibility({
      drawItems: drawOwner.drawItems,
      ssao: {
        requested: ssaoToggle.checked, animationActive: Boolean(animationController.state.activeClip || animationController.state.animationPlaying),
        prepass: ssaoController.prepass, initializing: ssaoController.initializing,
        projection: cameraUniformController.state.viewerProjection, inverseProjection: cameraUniformController.state.viewerInverseProjection,
        view: cameraUniformController.state.viewerView, viewProjection: cameraUniformController.state.viewerViewProjection,
        release: releaseViewerSsao, ensure: () => { void ensureViewerSsao(); }, updateStatus: updateSsaoStatus,
        disableAfterError: error => {
          ssaoToggle.checked = false;
          ssaoStatus.textContent = 'SSAO disabled; baseline rendering continues: ' +
            (error instanceof Error ? error.message : String(error));
        },
      },
      deforming: activeSceneOwner.state.activeSceneHasSkin || activeSceneOwner.state.activeSceneHasMorphTargets,
      compactEnabled: clusterOwner.state.workgroupCompactModeEnabled, clusterEnabled: clusterOwner.state.clusterModeEnabled,
      compact: clusterOwner.state.activeWorkgroupCompactState, cluster: clusterOwner.state.activeClusterState, frustumPlanes: cameraUniformController.state.activeFrustumPlanes,
      onCompactFailure: error => {
        const message = clusterOwner.failCompact(error, Promise.allSettled([viewerHiZCoordinator.retire(), viewerHiZLodController.retire()]));
        updateDrawModeControls();
        setStatus(message, 'error');
      },
      onClusterFailure: error => {
        const message = clusterOwner.failCluster(error, Promise.allSettled([viewerHiZCoordinator.retire(), viewerHiZLodController.retire()]));
        updateDrawModeControls();
        setStatus(message, 'error');
      },
    });

    const csmEligibility = viewerCsmEligibilityInput();
    const route = await routeViewerFrame({
      csm: {
      eligibility: csmEligibility, sceneGeneration: csmSceneController.boundsGeneration,
      previousCsmActive: csmOwner.state.csmShadowActiveForFrame, csmRequested: csmToggle.checked,
      shadowsRequested: shadowToggle.checked, csmBlockReason: csmToggle.checked ? viewerCsmBlockReason(csmEligibility) : undefined,
      directionalReady: directionalShadowController.state !== undefined, hizRequested: hizToggle.checked,
      splitPending: Boolean(csmOwner.state.csmSplitBlendLifecycle?.pending), controller: csmOwner.state.csmController,
      canSubmit: Boolean(csmSceneController.batch && activeSceneOwner.state.modelBounds && cameraUniformController.state.viewerView),
      resolveBounds: (generation, eligibility) => csmCasterBoundsLifecycle.resolveFrame(generation, eligibility),
      setCsmActive: active => { csmOwner.state.csmShadowActiveForFrame = active; },
      setDirectionalActive: active => { directionalShadowController.enabled = active; },
      updateDrawModeControls,
      disableHiZ: () => {
        viewerHiZGateSnapshot();
        viewerHiZLodController.disable();
        hizToggle.checked = false;
        hizStatus.textContent = 'Disabled · directional shadows are active; Hi-Z resources are being retired.';
      },
      setStatus: message => { csmStatus.textContent = message; },
      beforeSubmission: uploadSceneUniforms,
      makeSubmission: boundsFrame => ({
        device: terra!.device, controller: csmOwner.state.csmController!, casters: csmSceneController.batch!, bounds: activeSceneOwner.state.modelBounds!,
        cameraPosition: cameraUniformController.state.viewerCameraPosition, cameraForward: cameraUniformController.state.viewerCameraForward,
        viewportWidth: canvas.width, viewportHeight: canvas.height,
        staticCasterBounds: boundsFrame.status === 'ready' ? boundsFrame.bounds : undefined,
        encodeMaskCasters: csmOwner.state.csmMaskSceneLifecycle?.encodeAdditionalCasters,
        encodeReceiver: (encoder, framePlan, morphFrame) =>
          encodeViewerCsmReceiverFrame(encoder, framePlan, transparentDrawItems, morphFrame),
        ...(deformationOwner.state.activeMorphSkinPntCsmScenePlan ? {
          morph: {
            admission: viewerMorphSkinCsmCascadePlan(),
            sourceTime: deformationOwner.state.morphSkinCrossfadeEnabled ? animationController.state.animationElapsedSeconds : deformationOwner.state.activeMorphSkinPntControllers[0]!.loopSourceTime(animationController.state.animationElapsedSeconds),
            createItems: viewerMorphSkinCsmFrameItems,
          },
        } : {}),
      }),
      describeSubmitted: (plan, boundsFrame) => {
        const dynamicText = deformationOwner.state.activeMorphSkinPntCsmScenePlan
          ? `; ${plan.casterCount} static OPAQUE + ${deformationOwner.state.activeMorphSkinPntCsmScenePlan.entries.length} current-pose P/N/T casters`
          : `, ${plan.casterCount} OPAQUE casters`;
        return `Enabled · 3 cascades${dynamicText} + ${csmOwner.state.csmMaskSceneLifecycle?.hasMaskDraws ? 'alpha-tested MASK' : '0 MASK'}; BLEND is unshadowed. ` +
          (deformationOwner.state.activeMorphSkinPntCsmScenePlan
            ? 'Hard-split box9 only; animated/skinned mesh sources are omitted from the static caster batch (shared mesh instances may lose shadows); fits use receiver slices and light-depth padding, with no dynamic off-camera bounds.'
            : csmCasterBoundsLifecycle.describeFrame(boundsFrame, plan));
      },
      rollbackSplit: error => {
        const selected = csmOwner.state.csmSplitBlendLifecycle !== undefined &&
          (csmOwner.state.csmSplitBlendLifecycle.active.activePattern === 'cross5' || csmOwner.state.csmSplitBlendLifecycle.active.activeFraction > 0);
        if (selected && csmOwner.state.csmSplitBlendLifecycle && csmOwner.state.csmController) {
          const failed = csmOwner.state.csmSplitBlendLifecycle.active;
          csmPcfCross5Toggle.checked = false;
          csmSplitBlendToggle.checked = false;
          csmOwner.state.csmSplitBlendUnavailableReason = 'Previous selection ' + failed.activePattern + '/' + failed.activeFraction +
            ' failed: ' + (error instanceof Error ? error.message : String(error));
          void requestViewerCsmSplitBlendSelection();
          syncViewerCsmPcfStatus();
        }
      },
      disableFailedCsm: error => {
        csmToggle.checked = false;
        try { csmOwner.state.csmController?.setEnabled(false); } catch { /* fallback remains available */ }
        csmOwner.state.csmUnavailableReason = 'CSM frame failed; switched to the prepared single-map shadow path: ' +
          (error instanceof Error ? error.message : String(error));
        csmStatus.textContent = csmOwner.state.csmUnavailableReason;
      },
    },
      timestamp,
      isCurrent: () => !viewerLifetime.closing && frameSceneToken === requestSequence && terra?.device === frameDevice && terra.state === 'active',
      readSpecular: () => ({
        requested: specularIblToggle.checked,
        prepared: specularController.state.activeSpecularEnvironment !== undefined,
        directionalShadows: csmOwner.state.csmShadowActiveForFrame || (directionalShadowController.enabled && directionalShadowController.state !== undefined),
        ssao: ssaoToggle.checked, clusterDraw: useClusterDraw, compactDraw: useWorkgroupCompactDraw,
      }),
      publishSpecular: (enabled, reason) => {
        specularController.state.activeSpecularForFrame = enabled ? specularController.state.activeSpecularEnvironment : undefined;
        if (specularIblToggle.checked) {
          const modeBlocked = specularController.state.activeSpecularEnvironment !== undefined && !enabled;
          updateSpecularIblStatus(modeBlocked ? reason : undefined);
        }
      },
      uploadUniforms: uploadSceneUniforms,
      selectPunctual: () => { selectViewerPunctualLightFrame(useClusterDraw, useWorkgroupCompactDraw); },
      updatePunctual: () => updateViewerPunctualShadowFrame(useClusterDraw, useWorkgroupCompactDraw),
      hizRequested: () => hizToggle.checked, lodRequested: () => attributeAwareLodToggle.checked,
      renderLod: timestamp => viewerHiZLodController.render(timestamp), disableLod: () => viewerHiZLodController.disable(),
      reconcileStaticHiZ: viewerHiZGateSnapshot,
      bloomBlocked: () => Boolean(bloomController.resource || bloomToggle.checked),
      edgeAaBlocked: () => edgeAaToggle.checked, renderStaticHiZ: tryRenderViewerHiZFrame,
      hasClusterScene: () => clusterOwner.state.activeClusterState !== undefined,
      setHiZStatus: message => { hizStatus.textContent = message; },
    });
    if (route !== 'direct' || viewerLifetime.closing || frameSceneToken !== requestSequence ||
        terra?.device !== frameDevice || terra.state !== 'active') {
      scheduleViewerFrame();
      return;
    }
    const directFrame = submitViewerDirectFrame({
      device: terra.device, hdrColorTexture: renderTargetController.state.hdrColorTexture, depthTexture: renderTargetController.state.depthTexture, clearColor: LINEAR_CLEAR_COLOR, deformation: deformationFrame,
      directionalShadow: directionalShadowController.enabled ? directionalShadowController.state : undefined,
      compact: useWorkgroupCompactDraw ? clusterOwner.state.activeWorkgroupCompactState?.resources : undefined,
      cluster: useClusterDraw ? clusterOwner.state.activeClusterState?.culling : undefined,
      encodePunctualShadowCasters: encodeViewerPunctualShadowCasters,
      onDirectionalShadowFailure: error => {
        const message = error instanceof Error ? error.message : String(error);
        releaseViewerDirectionalShadow();
        directionalShadowController.unavailable = 'Directional shadows disabled after encode failure: ' + message;
        shadowStatus.textContent = directionalShadowController.unavailable;
      },
      onCompactFailure: error => {
        const message = clusterOwner.failCompact(error, Promise.allSettled([viewerHiZCoordinator.retire(), viewerHiZLodController.retire()]));
        updateDrawModeControls();
        setStatus(message, 'error');
      },
      makeGeometryInput: (pass, compactActive, clusterActive) => {
        const punctualShadowSelected = punctualOwner.state.activePunctualShadowPlan?.mode === 'selected-shadow' &&
          punctualOwner.state.activePunctualShadowPipeline !== undefined && punctualOwner.state.activePunctualShadowSceneGroup !== undefined && punctualOwner.state.activePunctualShadowReceiverGroup !== undefined;
        return {
          pass, drawItems: drawOwner.drawItems, transparentDrawItems, sceneGroup: specularController.state.activeSpecularForFrame?.bindGroup ?? coreOwner.resources?.sceneBindGroup!,
          punctualShadow: punctualShadowSelected ? {
            pipeline: punctualOwner.state.activePunctualShadowPipeline!.pipeline, sceneGroup: punctualOwner.state.activePunctualShadowSceneGroup!,
            receiverGroup: punctualOwner.state.activePunctualShadowReceiverGroup!,
          } : undefined,
          punctualDirect: punctualOwner.state.activePunctualFrame?.lightingMode === 'punctual-direct' ? {
            pipeline: punctualOwner.state.activePunctualFrame.selection.pipeline, sceneGroup: punctualOwner.state.activePunctualFrame.selection.sceneBindGroup,
          } : undefined,
          directionalShadowGroup: directionalShadowController.enabled ? directionalShadowController.state?.bindGroup : undefined,
          compact: compactActive ? clusterOwner.state.activeWorkgroupCompactState : undefined,
          cluster: clusterActive ? clusterOwner.state.activeClusterState : undefined,
          pipelineFor: pipelineForDrawItem, bindGeometry: bindViewerGeometryVertexBuffers, bindSsao: bindViewerSsao,
          drawSkinPnt: deformationFrame!.drawSkinPnt, drawMorphSkin: deformationFrame!.drawMorphSkin,
        };
      },
      encodePostprocess: encoder => encodeViewerPostprocess(encoder, () => {}),
    });
    if (directFrame === 'discarded') {
      syncViewerEdgeAaStatus('Edge-AA frame discarded; recording the direct tone-map fallback next frame.');
      scheduleViewerFrame();
      return;
    }
  } catch (error) {
    deformationFrame?.abort();
    const message = error instanceof Error ? error.message : String(error);
    if (activeSceneOwner.state.activeSceneHasSkin || activeSceneOwner.state.activeSceneHasMorphTargets) {
      const failedMorph = activeSceneOwner.state.activeSceneHasMorphTargets;
      clearCurrentModel();
      if (failedMorph) gpuMorphStatus.textContent = `Morphing stopped; no source-geometry fallback was drawn: ${message}`;
      else gpuSkinningStatus.textContent = `Skinning stopped; no rigid fallback was drawn: ${message}`;
      setStatus(failedMorph
        ? `GPU morph frame failed; scene cleared to avoid showing undeformed source geometry: ${message}`
        : `GPU skinning frame failed; scene cleared to avoid showing bind pose: ${message}`, 'error');
      scheduleViewerFrame();
      return;
    }
    setStatus(`WebGPU render failed: ${message}`, 'error');
    return;
  }
  scheduleViewerFrame();
}

async function loadGLB(file: File, requestId = ++requestSequence): Promise<void> {
  const allowGeneratedTangents = experimentalTangentGeneration.checked;
  let sceneBuild: ReturnType<typeof createViewerSceneBuildTransaction> | undefined;
  let csmMaskTextureBindings = new Map<number, TerraTexture>();
  let csmMaskWhiteFallback: TerraTexture | undefined;
  clearCurrentModel();
  setStatus(`Loading ${file.name}…`);
  try {
    const request = await prepareViewerSceneRequest({
      file, initialize: initializePromise, isCurrent: () => requestId === requestSequence,
      prepareGlb: async bytes => (await normalizeBrowserGlb(new Uint8Array(bytes),256*1024*1024)).buffer,
      readGpuContext: () => terra?.state === 'active' && coreOwner.resources?.layouts.material && coreOwner.resources?.layouts.model
        ? { device: terra.device, materialLayout: coreOwner.resources?.layouts.material, modelLayout: coreOwner.resources?.layouts.model } : undefined,
      readImportOptions: device => ({
        gpuMorphEnabled: gpuMorphToggle.checked, gpuSkinningEnabled: gpuSkinningToggle.checked,
        textureTransformEnabled: textureTransformToggle.checked, pbrUv1Enabled: pbrUv1Toggle.checked,
        normalOcclusionUvEnabled: normalOcclusionUvToggle.checked,
        maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
      }),
      readSceneLoadOptions: imported => ({
        parsed: imported.parsed, gltfDocument: imported.gltfDocument, hasAnimations: imported.hasAnimations,
        sceneHasSkins: imported.sceneHasSkins, sceneHasMorphTargets: imported.sceneHasMorphTargets,
        unlitDescriptors: imported.unlitDescriptors,
        textureTransformEnabled: textureTransformToggle.checked, pbrUv1Enabled: pbrUv1Toggle.checked,
        normalOcclusionUvEnabled: normalOcclusionUvToggle.checked,
        normalOcclusionPipelineReady: pipelineOwner?.state.normalOcclusion !== undefined,
        normalOcclusionPipelineUnavailableReason: pipelineOwner?.state.normalOcclusionUnavailableReason ?? '', pbrUv1PipelineReady: pipelineOwner?.state.pbrUv1 !== undefined,
        pbrUv1PipelineUnavailableReason: pipelineOwner?.state.pbrUv1UnavailableReason ?? '',
      }),
    });
    if (request.state === 'stale') return;
    const { fileBytes, imported, sceneLoad, gpu } = request;
    const { device } = gpu;
    const { parsedContainer, gltfDocument, hasUnlitMaterials, unlitDescriptors, lodDescriptors,
      sceneHasSkins, sceneHasMorphTargets, sceneHasMorphSkin, parsed } = imported;
    const { sceneHasPbrUv1, sceneHasNormalOcclusionUv, firstClip, bounds, usedPrimitives } = sceneLoad;
    const build = await prepareViewerSceneBuild({
      request, allowGeneratedTangents, normalOcclusionMaterialLayout: coreOwner.resources?.normalOcclusionMaterialLayout,
      pntPipelinesReady: Boolean(pipelineOwner?.state.skinningPnt?.[0] && pipelineOwner?.state.skinningPnt?.[1] &&
        pipelineOwner?.state.skinningPnt?.[2] && pipelineOwner?.state.skinningPnt?.[3]),
      getFrustumPlanes: () => cameraUniformController.state.activeFrustumPlanes ?? INITIAL_CULLING_PLANES,
      isCurrentRequest: () => requestId === requestSequence,
      acquireDeviceBuildQueue,
      ensureUnlitPipelines: async () => {
        if (hasUnlitMaterials && !unlitPipelineVariants) unlitPipelineVariants = await createViewerUnlitPipelineVariants(device);
      },
      onDeformation: plan => {
        deformationOwner.state.activeMorphSkinPntCsmScenePlan = plan.morphSkinCsmScenePlan;
        deformationOwner.state.activeMorphSkinPntCsmDirectionalPlan = plan.morphSkinCsmDirectionalPlan;
        deformationOwner.state.activeMorphSkinPntCsmMaterialPlan = plan.morphSkinCsmMaterialPlan;
      },
    });
    if (build.state === 'stale') return;
    sceneBuild = build.transaction;
    const generatedTangentPrimitiveCount = build.generatedTangentPrimitiveCount;
    csmMaskTextureBindings = sceneBuild.maskTextureBindings;
    csmMaskWhiteFallback = sceneBuild.whiteFallback;
    const commit = commitViewerSceneBuild({
      transaction: sceneBuild, request, deformation: build.deformation,
      drawOwner, deformationOwner, sceneOwner: activeSceneOwner, clusterOwner,
      isCurrent: () => requestId === requestSequence,
      discardPublishedDraw: items => { if (drawOwner.drawItems === items) clearCurrentModel(); },
      applyFeaturesAndPicker: (morphAutoFitWarning, pendingDrawItems) => {
        gpuMorphToggle.disabled = sceneHasMorphTargets;
        pickingController.picker = undefined;
        alphaAwarePickingToggle.disabled = true;
        const alphaPicker = prepareViewerSceneAlphaPicker({
          drawItems: pendingDrawItems, materials: lodDescriptors,
          document: gltfDocument as unknown as GltfImageDocument & GltfMaterialDocument,
          binary: parsedContainer.bin, sceneHasSkins, sceneHasMorphTargets, sceneHasAnimation: activeSceneOwner.state.activeSceneHasAnimation,
        });
        if (alphaPicker.state === 'ready') {
          pickingController.picker = alphaPicker.picker;
          alphaAwarePickingToggle.disabled = false;
        } else {
          alphaAwarePickingToggle.checked = false;
          if (alphaPicker.state === 'unsupported') {
            pickResult.dataset.state = 'unsupported';
            pickResult.textContent = 'Alpha-aware picker unavailable for this scene: ' + alphaPicker.reason;
          }
        }
        applyViewerSceneFeatureGates({
          sceneHasSkins, sceneHasMorphTargets, sceneHasPbrUv1: activeSceneOwner.state.activeSceneHasPbrUv1,
          sceneHasNormalOcclusionUv: activeSceneOwner.state.activeSceneHasNormalOcclusionUv, sceneHasUnlitMaterials: activeSceneOwner.state.activeSceneHasUnlitMaterials,
          morphHasAnimation: deformationOwner.state.activeMorphHasAnimation, morphAutoFitWarning,
          skinningPnCount: deformationOwner.state.activeSkinningDeformers.length, skinningPntCount: deformationOwner.state.activeSkinningPntDeformers.length,
          morphSkinCount: deformationOwner.state.activeMorphSkinPntInstances.length, morphDeformerCount: deformationOwner.state.activeMorphDeformers.length,
          gpuSkinningToggle, gpuSkinningStatus, gpuMorphStatus, attributeAwareLodToggle, attributeAwareLodStatus,
          ssaoToggle, shadowToggle, specularIblToggle, specularIblStatus, csmToggle, hizToggle, hizStatus,
          pbrUv1Toggle, pbrUv1Status, normalOcclusionUvToggle, normalOcclusionUvStatus,
          punctualLightToggle, punctualLightStatus, pickResult,
          releaseSsao: releaseViewerSsao,
          disableDirectional: () => { directionalShadowController.enabled = false; releaseViewerDirectionalShadow(); },
          clearSpecular: dispose => {
            if (dispose) {
              cancelViewerSpecularRequest();
              specularController.clearEnvironment();
            }
            specularController.state.activeSpecularForFrame = undefined;
          },
          releaseCsm: () => { void releaseViewerCsmCasters(); },
        });
      },
      afterClusterActivation: clusterActivation => {
        if (clusterActivation.hiz) {
          hizToggle.disabled = clusterActivation.hiz.disabled;
          if (clusterActivation.hiz.clearChecked) hizToggle.checked = false;
          hizStatus.textContent = clusterActivation.hiz.status;
        }
        clusterOwner.state.clusterModeEnabled = false;
        clusterOwner.state.workgroupCompactModeEnabled = false;
        animationController.activate(firstClip, deformationOwner.state.activeMorphHasAnimation);
        activeSceneOwner.activateBounds(bounds);
        updateOrbitControlsStatus();
        activeSceneOwner.updateVisibility(drawOwner.instances);
        hint.hidden = true;
        updateAnimationControls();
        updateDrawModeControls();
        uploadSceneUniforms();
      },
    });
    if (commit.state === 'stale') return;
    const shadowPreparation = await prepareViewerSceneShadows({
      fileBytes, parsed, gltfDocument: gltfDocument as GltfTextureTransformDocument, bounds, requestId,
      isCurrent: () => requestId === requestSequence,
      hasClip: firstClip !== undefined, sceneHasMorphSkin, sceneHasSkins, sceneHasMorphTargets,
      sceneHasPbrUv1, sceneHasNormalOcclusionUv, morphSkinCsmScenePlan: deformationOwner.state.activeMorphSkinPntCsmScenePlan,
      maskTextures: csmMaskTextureBindings, whiteFallback: csmMaskWhiteFallback,
      morphCsmPipelinesReady: () => Boolean(csmOwner.state.csmMorphPntCasterPipeline && csmOwner.state.csmMorphPntPipelines),
      prepareDirectional: prepareViewerDirectionalShadow, prepareCsm: prepareViewerCsmScene,
      setDirectionalUnavailable: reason => { directionalShadowController.unavailable = reason; shadowStatus.textContent = reason; },
      setCsmUnavailable: reason => { csmOwner.state.csmUnavailableReason = reason; csmStatus.textContent = reason; },
    });
    if (shadowPreparation === 'stale') return;
    const punctualDocumentExtensions = gltfDocument.extensions && typeof gltfDocument.extensions === 'object'
      ? gltfDocument.extensions as Record<string, unknown> : undefined;
    await activateViewerPunctualScene({
      hasExtension: punctualDocumentExtensions?.KHR_lights_punctual !== undefined,
      device, fileBytes, sceneIndex: parsed.scene.sceneIndex, drawItems: drawOwner.drawItems, materialLayout: coreOwner.resources?.layouts.material, modelLayout: coreOwner.resources?.layouts.model, format: HDR_COLOR_FORMAT,
      sceneHasUnlitMaterials: activeSceneOwner.state.activeSceneHasUnlitMaterials,
      isCurrentRequest: () => requestId === requestSequence,
      isCurrentDevice: () => terra?.device === device && terra.state === 'active',
      installOwners: (owners, mirrored) => punctualOwner.install({
        ...owners, scene: parsed.scene,
        nodeCount: Array.isArray(gltfDocument.nodes) ? gltfDocument.nodes.length : 0, mirrored,
      }),
      releaseShadow: releaseViewerPunctualShadowIntegration,
      lightToggle: punctualLightToggle, lightStatus: punctualLightStatus,
      shadowToggle: punctualShadowToggle, shadowSource: punctualShadowSource, shadowStatus: punctualShadowStatus,
    });
    if (requestId !== requestSequence) return;
    const report = formatViewerSceneLoadReport({
      fileName: file.name, primitives: usedPrimitives, materialCount: parsed.materials.length,
      animationCount: parsed.animations.length, instanceCount: drawOwner.instances.length,
      visibleInstanceCount: activeSceneOwner.state.visibleInstanceCount, skippedSingularInstanceCount: activeSceneOwner.state.skippedSingularInstanceCount,
      transparentDrawCount: drawOwner.drawItems.filter(item => item.material.alphaMode === 'BLEND').length,
      transparencyLimitations: TRANSPARENCY_LIMITATIONS, generatedTangentPrimitiveCount,
      sceneHasSkins, sceneHasMorphTargets, activeMorphHasAnimation: deformationOwner.state.activeMorphHasAnimation, hasClip: firstClip !== undefined,
      skinningPnCount: deformationOwner.state.activeSkinningDeformers.length, skinningPntCount: deformationOwner.state.activeSkinningPntDeformers.length,
      morphDeformerCount: deformationOwner.state.activeMorphDeformers.length, skinBudget: deformationOwner.state.activeSkinningBudget,
      clusterAvailable: clusterOwner.state.activeClusterState !== undefined,
      compactAdditionalBufferBytes: clusterOwner.state.activeWorkgroupCompactState?.additionalBufferBytes,
      clusterUnavailableReason: clusterOwner.state.clusterUnavailableReason, compactUnavailableReason: clusterOwner.state.workgroupCompactUnavailableReason,
      bounds, csmBatch: csmSceneController.batch, csmUnavailableReason: csmOwner.state.csmUnavailableReason,
    });
    details.textContent = report.details;
    setStatus(report.status, 'ready');
  } catch (error) {
    sceneBuild?.rollback();
    if (requestId !== requestSequence) return;
    clearCurrentModel();
    setStatus(`Could not display ${file.name}: ${error instanceof Error ? error.message : String(error)}`, 'error');
  }
}

const releaseGltfPackageControls = bindViewerGltfPackageControls({
  input: gltfPackageInput,
  scene: gltfPackageScene,
  loadButton: gltfPackageLoad,
  status: gltfPackageStatus,
  meshoptDecoder: browserModelCodecs.meshoptDecoder,
  nextRequest: () => ++requestSequence,
  isCurrent: requestId => requestId === requestSequence,
  clearCurrentModel,
  setStatus,
  loadGLB,
});

const releaseGeneratedFixtureBindings = bindViewerGeneratedFixtures({
  buttons: {
    textureTransform: textureTransformSample, pbrTextureTransform: pbrTextureTransformSample,
    pbrUv1: pbrUv1Sample, normalOcclusionUv: normalOcclusionUvSample,
    alphaPicking: alphaPickingFixture, attributeAwareLod: attributeAwareLodFixture,
    skinning: gpuSkinningFixture, skinningShowcase: gpuSkinningShowcase, skinningColor: gpuSkinningColorFixture,
    skinningPnt: gpuSkinningPntNormalMapFixture, morphSkinPnt: gpuMorphSkinPntFixture,
    morph: gpuMorphFixture, morphColor: gpuMorphColorFixture,
    punctual: document.querySelector('#load-punctual-lights-sample'),
    animatedPunctual: document.querySelector('#load-punctual-light-animation-sample'),
    emissiveStrength: document.querySelector('#load-emissive-strength-sample'),
  },
  toggles: {
    textureTransform: textureTransformToggle, pbrUv1: pbrUv1Toggle, normalOcclusionUv: normalOcclusionUvToggle,
    alphaPicking: alphaAwarePickingToggle, skinning: gpuSkinningToggle, morph: gpuMorphToggle,
  },
  skinningStatus: gpuSkinningStatus, morphStatus: gpuMorphStatus,
  invalidatePicking: () => pickingController.invalidate(),
  nextRequest: () => ++requestSequence, isCurrentRequest: requestId => requestId === requestSequence,
  clearCurrentModel, setStatus, loadGLB,
});

const releaseNetworkSampleBindings = bindViewerNetworkSamples({
  samples: [
    { button: document.querySelector<HTMLButtonElement>('#load-sample'), url: "/terra-test.glb", filename: "terra-test.glb", loadingText: "Loading sample…", errorPrefix: "Could not load sample: " },
    { button: document.querySelector<HTMLButtonElement>('#load-instance-sample'), url: "/terra-test-instances.glb", filename: "terra-test-instances.glb", loadingText: "Loading instance sample…", errorPrefix: "Could not load instance sample: " },
    { button: mipmapTextureSampleElement, url: "/terra-test-mipmap.glb", filename: "terra-test-mipmap.glb", loadingText: "Loading mipmap texture sample…", errorPrefix: "Could not load mipmap texture sample: " },
    { button: textureSampleElement, url: "/terra-test-texture.glb", filename: "terra-test-texture.glb", loadingText: "Loading texture sample…", errorPrefix: "Could not load texture sample: " },
    { button: document.querySelector<HTMLButtonElement>('#load-normal-sample'), url: "/terra-test-normal.glb", filename: "terra-test-normal.glb", loadingText: "Loading normal-map sample…", errorPrefix: "Could not load normal-map sample: " },
    { button: alphaMaskSample, url: "/terra-test-alpha-mask.glb", filename: "terra-test-alpha-mask.glb", loadingText: "Loading alpha MASK sample…", errorPrefix: "Could not load alpha MASK sample: " },
    { button: blendAnimationSample, url: "/terra-test-blend-animation.glb", filename: "terra-test-blend-animation.glb", loadingText: "Loading animated BLEND sample…", errorPrefix: "Could not load animated BLEND sample: " },
    { button: generatedTangentSample, url: "/terra-test-normal-generated-tangent.glb", filename: "terra-test-normal-generated-tangent.glb", loadingText: "Loading generated-tangent normal sample…", errorPrefix: "Could not load generated-tangent sample: " },
    { button: document.querySelector<HTMLButtonElement>('#load-emissive-sample'), url: "/terra-test-emissive.glb", filename: "terra-test-emissive.glb", loadingText: "Loading emissive sample…", errorPrefix: "Could not load emissive sample: " },
    { button: document.querySelector<HTMLButtonElement>('#load-metalrough-sample'), url: "/terra-test-metalrough.glb", filename: "terra-test-metalrough.glb", loadingText: "Loading metallic-roughness sample…", errorPrefix: "Could not load metallic-roughness sample: " },
    { button: animatedTextureClusterSampleElement, url: "/terra-test-animated-texture-cluster.glb", filename: "terra-test-animated-texture-cluster.glb", loadingText: "Loading animated-texture cluster sample…", errorPrefix: "Could not load animated-texture cluster sample: " },
    { button: document.querySelector<HTMLButtonElement>('#load-animated-texture-sample'), url: "/terra-test-animated-texture.glb", filename: "terra-test-animated-texture.glb", loadingText: "Loading animated texture sample…", errorPrefix: "Could not load animated texture sample: " },
    { button: document.querySelector<HTMLButtonElement>('#load-animation-sample'), url: "/terra-test-animation.glb", filename: "terra-test-animation.glb", loadingText: "Loading animation sample…", errorPrefix: "Could not load animation sample: " },
  ],
  nextRequest: () => ++requestSequence, isCurrentRequest: requestId => requestId === requestSequence,
  clearCurrentModel, setStatus, loadGLB, fetch: url => fetch(url),
});

fileInput.addEventListener('change', () => {
  const file = fileInput.files?.[0];
  if (!file) return;
  void loadGLB(file);
});













normalOcclusionUvToggle.addEventListener('change', () => {
  normalOcclusionUvStatus.textContent = normalOcclusionUvToggle.checked
    ? 'Enabled · the next load will accept supported static OPAQUE normal/occlusion transforms.'
    : 'Disabled · transformed normal/occlusion textures are rejected.';
});































bloomToggle.addEventListener('change', () => { void setTextureBloomEnabled(bloomToggle.checked); });
edgeAaToggle.addEventListener('change', postprocessOwner.setEdgeAaEnabled);

shadowToggle.addEventListener('change', updateViewerShadowState);
csmToggle.addEventListener('change', updateViewerShadowState);
csmPcfCross5Toggle.addEventListener('change', csmSelection.onCross5Change);
csmSplitBlendToggle.addEventListener('change', csmSelection.onSplitChange);
alphaAwarePickingToggle.addEventListener('change', () => {
  pickingController.invalidate();
});



attributeAwareLodPixelTolerance.addEventListener('input', () => {
  attributeAwareLodPixelToleranceValue.value = attributeAwareLodPixelTolerance.value;
  attributeAwareLodPixelToleranceValue.textContent = attributeAwareLodPixelTolerance.value;
  resetViewerAttributeAwareLodHistory();
});
attributeAwareLodHysteresisToggle.addEventListener('change', () => {
  resetViewerAttributeAwareLodHistory();
});
attributeAwareLodToggle.addEventListener('change', () => {
  if (!attributeAwareLodToggle.checked) {
    releaseViewerAttributeAwareLod();
    attributeAwareLodStatus.textContent = 'Disabled; source geometry.';
    return;
  }
  const reason = viewerLodBlockReason();
  if (reason) {
    attributeAwareLodStatus.textContent = reason;
    return;
  }
  void ensureViewerAttributeAwareLod();
});
gpuSkinningToggle.addEventListener('change', () => {
  gpuSkinningStatus.textContent = gpuSkinningToggle.checked
    ? 'Enabled · load a supported skinned OPAQUE GLB or the generated fixture.'
    : 'Disabled · skinned GLBs are rejected.';
});





gpuMorphToggle.addEventListener('change', () => {
  gpuMorphStatus.textContent = gpuMorphToggle.checked
    ? 'Enabled · load a supported unskinned OPAQUE morph GLB or the generated fixture.'
    : 'Disabled · morph-target GLBs are rejected.';
});



// Invalidate pending async shadow setup when any viewer control changes its request or mode gates.
document.addEventListener('change', () => invalidateViewerPunctualShadowRequest(), true);

punctualLightToggle.addEventListener('change', () => {
  invalidateViewerPunctualShadowRequest();
  if (!punctualLightToggle.checked) {
    punctualOwner.state.activePunctualFrame = undefined;
    punctualLightStatus.textContent = 'Disabled · existing direct-light path.';
  } else {
    punctualLightStatus.textContent = 'Preparing imported direct-light selection…';
  }
});

punctualShadowToggle.addEventListener('change', () => {
  punctualOwner.state.activePunctualShadowFrame = undefined;
  punctualOwner.state.activePunctualShadowPlan = undefined;
  punctualOwner.state.activePunctualShadowPipeline = undefined;
  punctualOwner.state.activePunctualShadowSceneGroup = undefined;
  punctualOwner.state.activePunctualShadowReceiverGroup = undefined;
  punctualShadowStatus.textContent = punctualShadowToggle.checked
    ? 'Preparing the selected source shadow frame…'
    : 'Disabled · imported point and spot lights remain unshadowed.';
});

punctualShadowSource.addEventListener('change', () => {
  punctualOwner.state.activePunctualShadowFrame = undefined;
  punctualOwner.state.activePunctualShadowPlan = undefined;
  punctualOwner.state.activePunctualShadowPipeline = undefined;
  punctualOwner.state.activePunctualShadowSceneGroup = undefined;
  punctualOwner.state.activePunctualShadowReceiverGroup = undefined;
  if (punctualShadowToggle.checked) punctualShadowStatus.textContent = 'Preparing the selected source shadow frame…';
});

ssaoToggle.addEventListener('change', () => {
  if (!ssaoToggle.checked) {
    releaseViewerSsao();
    updateSsaoStatus();
  } else {
    updateSsaoStatus();
    void ensureViewerSsao();
  }
});

specularIblToggle.addEventListener('change', () => {
  if (!specularIblToggle.checked) {
    cancelViewerSpecularRequest();
    diffuseHdrYaw.value = String(diffuseEnvironmentController.state.viewerDiffuseEnvironmentYaw);
    specularController.clearEnvironment();
    specularController.failureMessage = undefined;
    updateSpecularIblStatus();
    return;
  }
  specularController.failureMessage = undefined;
  if (!specularController.worker || !pipelineOwner?.state.specular) {
    specularIblToggle.checked = false;
    specularIblStatus.textContent = 'Unavailable; baseline rendering remains active.';
    return;
  }
  if (!diffuseEnvironmentController.state.viewerDiffuseHdrBytes) {
    updateSpecularIblStatus('Load or generate a Radiance HDR environment before enabling specular IBL.');
    return;
  }
  if (specularController.state.activeSpecularEnvironment?.sourceRevision === specularController.state.specularEnvironmentRevision) {
    updateSpecularIblStatus();
    return;
  }
  void prepareViewerSpecularEnvironment(
    diffuseEnvironmentController.state.viewerDiffuseHdrBytes,
    diffuseEnvironmentController.state.viewerDiffuseEnvironmentSourceName,
    specularController.state.specularEnvironmentRevision,
    diffuseEnvironmentController.state.viewerDiffuseEnvironmentYaw,
  );
});

diffuseIblToggle.addEventListener('change', () => {
  const previous = diffuseIblEnabled;
  try {
    diffuseIblEnabled = diffuseIblToggle.checked;
    writeDiffuseIblUniforms();
    updateDiffuseIblUi();
  } catch (error) {
    diffuseIblEnabled = previous;
    diffuseIblToggle.checked = previous;
    diffuseIblStatus.textContent = 'Could not update diffuse IBL toggle: ' +
      (error instanceof Error ? error.message : String(error)) + '.';
  }
});

diffuseHdrFile.addEventListener('change', () => {
  const file = diffuseHdrFile.files?.[0];
  if (file) void loadLocalDiffuseHdr(file);
});

diffuseHdrFixture.addEventListener('click', () => {
  const requestId = ++diffuseEnvironmentController.state.diffuseHdrRequestSequence;
  diffuseHdrStatus.textContent = 'Projecting generated local RGBE fixture…';
  try {
    applyLocalDiffuseHdr(generatedDiffuseHdrFixture(), 'generated fixture', requestId);
  } catch (error) {
    diffuseHdrStatus.textContent = 'Fixture load failed: ' +
      (error instanceof Error ? error.message : String(error)) + ' · kept ' + diffuseEnvironmentController.state.viewerDiffuseEnvironmentLabel + '.';
  }
});

diffuseHdrReset.addEventListener('click', resetDiffuseHdrEnvironment);
diffuseHdrYaw.addEventListener('change', reprojectDiffuseEnvironmentForYaw);

hizToggle.addEventListener('change', () => {
  hizStatus.textContent = hizToggle.checked
    ? 'Requested · checking the current scene and preparing bounded resources.'
    : 'Disabled · source direct rendering.';
});

const releaseDrawModeBindings = clusterOwner.bindControls(drawModeUi);

animationController.bind();

const orbitControlBindings = bindViewerOrbitControls(canvas, {
  enabled: () => orbitControlsToggle.checked,
  hasModel: () => activeSceneOwner.state.modelBounds !== undefined,
  camera: viewerOrbitCamera,
  onChange: () => { pickingController.invalidate(); uploadSceneUniforms(); },
  onWheelChange: updateOrbitControlsStatus,
});
resetOrbitPointer = orbitControlBindings.reset;
const releaseOrbitControlBindings = orbitControlBindings.dispose;
orbitControlsToggle.addEventListener('change', () => {
  resetOrbitPointer();
  updateOrbitControlsStatus();
  uploadSceneUniforms();
});
resetView.addEventListener('click', () => {
  resetViewerAttributeAwareLodHistory(true);
  let morphFitApplied = false;
  let morphFitReason: string | undefined;
  if (deformationOwner.state.activeMorphDeformers.length > 0 && deformationOwner.state.activeMorphAutoFit) {
    const request = deformationOwner.state.activeMorphAutoFit.resetFit(animationController.state.animationElapsedSeconds);
    morphFitApplied = request.applied;
    morphFitReason = request.reason;
    if (request.applied) {
      activeSceneOwner.state.modelBounds = {
        center: [request.fit.center[0]!, request.fit.center[1]!, request.fit.center[2]!],
        radius: request.fit.radius,
        min: new Float64Array(request.fit.bounds.min),
        max: new Float64Array(request.fit.bounds.max),
      };
    }
  }
  pickingController.invalidate();
  viewerOrbitCamera.reset();
  uploadSceneUniforms();
  updateOrbitControlsStatus();
  if (deformationOwner.state.activeMorphDeformers.length > 0) {
    setStatus(morphFitApplied
      ? 'View reset using bounds for the current morph weights.'
      : `Morph bounds are unavailable; reset kept the last valid camera fit${morphFitReason ? `: ${morphFitReason}` : '.'}`,
      'ready');
  }
});
updateOrbitControlsStatus();
const releaseCanvasClickBinding = bindCanvasClickWithoutDrag(canvas, pickCanvasPointer, { movementThreshold: 5 });
const releaseScenePointer = scenePointer.attach(canvas);

const initializePromise = initializeRenderer();

window.addEventListener('beforeunload', () => {
  viewerLifetime.close();
  csmSelection.dispose();
  pipelineOwner?.dispose();
  requestSequence += 1;
  releaseViewerPunctualLightIntegration('Disabled · viewer is closing.');
  releaseViewerSkinning();
  releaseViewerMorphing();
  postprocessOwner.dispose();
  releaseViewerSpecularState();
  releaseCanvasClickBinding();
  releaseScenePointer();
  releaseOrbitControlBindings();
  releaseGltfPackageControls();
  releaseGeneratedFixtureBindings();
  releaseNetworkSampleBindings();
  releaseDrawModeBindings();
  releaseViewerAttributeAwareLod();
  releaseTextureBloom();
  const directionalRetirement = directionalShadowController.dispose();
  const maskTextureRetirement = csmOwner.dispose();
  const geometryRetirement = Promise.allSettled([viewerHiZCoordinator.dispose(), viewerHiZLodController.retirement]);
  cancelAnimationFrame(animationFrame);
  void clusterOwner.retire(geometryRetirement);
  void drawOwner.retire(maskTextureRetirement, geometryRetirement);
  const allRetirements = Promise.allSettled([geometryRetirement, maskTextureRetirement, directionalRetirement, punctualOwner.state.punctualShadowRetirement, punctualShadowController.dispose()]);
  const coreRetirement = coreOwner.retire(allRetirements);
  const targetsRetirement = renderTargetController.retire(Promise.allSettled([allRetirements, bloomController.retirement]));
  void Promise.allSettled([coreRetirement, targetsRetirement]).then(() => terra?.destroy());
});
