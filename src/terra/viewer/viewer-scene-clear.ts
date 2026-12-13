/** Dependencies of the viewer's scene-clear transaction. Callbacks operate on the
 * current scene synchronously; retireDrawResources captures its resources before
 * clearing the references and must use the supplied retirement fences. */
export interface ViewerSceneClearContext {
  releasePunctual(): void;
  clearHiZReferences(): void;
  releaseSkinning(): void;
  releaseMorphing(): void;
  releaseCsmCasters(): Promise<unknown> | undefined;
  readonly csmRendererUnavailableReason: string | undefined;
  setCsmUnavailableReason(reason: string): void;
  readonly hasSkinningPipeline: boolean;
  readonly hasSsaoPipeline: boolean;
  readonly specularAvailableWithoutScene: boolean;
  releaseAttributeAwareLod(): void;
  clearSceneFeatures(): void;
  readonly hasNormalOcclusionPipeline: boolean;
  readonly hasPbrUv1Pipeline: boolean;
  resetCamera(): void;
  resetLodHistory(): void;
  resetPointer(): void;
  releaseSsao(): void;
  releaseDirectionalShadow(): void;
  setDirectionalShadowUnavailable(reason: string): void;
  releaseClusters(): void;
  releaseWorkgroupCompaction(): void;
  clearPicking(): void;
  readonly hiZRetirement: Promise<unknown> | undefined;
  retireDrawResources(maskFence: Promise<unknown> | undefined, geometryFence: Promise<unknown> | undefined): void;
  clearSceneReferences(): void;
  resetDrawMode(): void;
  resetAnimation(): void;
  resetBounds(): void;
  updateOrbitStatus(): void;
  resetCounts(): void;
  updateSsaoStatus(): void;
  controls: {
    hizToggle: HTMLInputElement; hizStatus: HTMLElement;
    csmToggle: HTMLInputElement; csmStatus: HTMLElement;
    gpuMorphToggle: HTMLInputElement; gpuMorphStatus: HTMLElement;
    gpuSkinningToggle: HTMLInputElement; ssaoToggle: HTMLInputElement;
    shadowToggle: HTMLInputElement; specularIblToggle: HTMLInputElement;
    normalOcclusionUvToggle: HTMLInputElement; normalOcclusionUvStatus: HTMLElement;
    pbrUv1Toggle: HTMLInputElement; pbrUv1Status: HTMLElement;
    attributeAwareLodToggle: HTMLInputElement; attributeAwareLodStatus: HTMLElement;
    shadowStatus: HTMLElement; alphaAwarePickingToggle: HTMLInputElement;
    pickResult: HTMLElement; details: HTMLElement; hint: HTMLElement;
  };
}

/** Release one active scene while preserving the existing retirement ordering. */
export function clearViewerScene(context: ViewerSceneClearContext): void {
  const c = context.controls;
  context.releasePunctual();
  c.hizToggle.checked = false;
  c.hizToggle.disabled = true;
  c.hizStatus.textContent = 'Disabled · load a static OPAQUE clustered scene to enable Hi-Z.';
  context.clearHiZReferences();
  context.releaseSkinning();
  context.releaseMorphing();
  const maskFence = context.releaseCsmCasters();
  c.csmToggle.checked = false;
  c.csmToggle.disabled = true;
  const csmReason = context.csmRendererUnavailableReason ||
    'Load a static scene with supported OPAQUE geometry to prepare CSM.';
  context.setCsmUnavailableReason(csmReason);
  c.csmStatus.textContent = csmReason;
  c.gpuMorphToggle.disabled = false;
  c.gpuMorphStatus.textContent = c.gpuMorphToggle.checked
    ? 'Enabled · load a supported morph-target GLB or the generated fixture.'
    : 'Disabled · morph-target GLBs are rejected.';
  c.gpuSkinningToggle.disabled = !context.hasSkinningPipeline;
  c.ssaoToggle.disabled = !context.hasSsaoPipeline;
  c.shadowToggle.disabled = true;
  c.specularIblToggle.disabled = !context.specularAvailableWithoutScene;
  context.releaseAttributeAwareLod();
  context.clearSceneFeatures();
  c.normalOcclusionUvToggle.disabled = !context.hasNormalOcclusionPipeline;
  c.normalOcclusionUvStatus.textContent = c.normalOcclusionUvToggle.checked
    ? 'Enabled · the next load will accept supported static OPAQUE normal/occlusion transforms.'
    : 'Disabled · transformed normal/occlusion textures are rejected.';
  c.pbrUv1Toggle.disabled = !context.hasPbrUv1Pipeline;
  c.pbrUv1Status.textContent = c.pbrUv1Toggle.checked
    ? 'Enabled · the next load will accept supported static OPAQUE MR/emissive TEXCOORD_1 materials.'
    : 'Disabled · TEXCOORD_1 MR/emissive materials are rejected.';
  context.resetCamera();
  context.resetLodHistory();
  context.resetPointer();
  c.attributeAwareLodToggle.disabled = true;
  c.attributeAwareLodToggle.checked = false;
  c.attributeAwareLodStatus.textContent = 'Disabled; source geometry.';
  context.releaseSsao();
  context.releaseDirectionalShadow();
  const shadowReason = 'Load a static scene containing OPAQUE geometry to prepare shadows.';
  context.setDirectionalShadowUnavailable(shadowReason);
  c.shadowStatus.textContent = shadowReason;
  context.releaseClusters();
  context.clearHiZReferences();
  context.releaseWorkgroupCompaction();
  context.clearPicking();
  c.alphaAwarePickingToggle.disabled = true;
  context.retireDrawResources(maskFence, context.hiZRetirement);
  context.clearSceneReferences();
  c.pickResult.dataset.state = 'idle';
  c.pickResult.textContent = 'Choose a .glb file, then click or tap the canvas to pick a surface.';
  context.resetDrawMode();
  context.resetAnimation();
  context.resetBounds();
  context.updateOrbitStatus();
  context.resetCounts();
  c.details.textContent = '';
  c.hint.hidden = false;
  context.updateSsaoStatus();
}
