export interface ViewerSceneFeatureGateInput {
  readonly sceneHasSkins: boolean;
  readonly sceneHasMorphTargets: boolean;
  readonly sceneHasPbrUv1: boolean;
  readonly sceneHasNormalOcclusionUv: boolean;
  readonly sceneHasUnlitMaterials: boolean;
  readonly morphHasAnimation: boolean;
  readonly morphAutoFitWarning?: string;
  readonly skinningPnCount: number;
  readonly skinningPntCount: number;
  readonly morphSkinCount: number;
  readonly morphDeformerCount: number;
  readonly gpuSkinningToggle: HTMLInputElement;
  readonly gpuSkinningStatus: HTMLElement;
  readonly gpuMorphStatus: HTMLElement;
  readonly attributeAwareLodToggle: HTMLInputElement;
  readonly attributeAwareLodStatus: HTMLElement;
  readonly ssaoToggle: HTMLInputElement;
  readonly shadowToggle: HTMLInputElement;
  readonly specularIblToggle: HTMLInputElement;
  readonly specularIblStatus: HTMLElement;
  readonly csmToggle: HTMLInputElement;
  readonly hizToggle: HTMLInputElement;
  readonly hizStatus: HTMLElement;
  readonly pbrUv1Toggle: HTMLInputElement;
  readonly pbrUv1Status: HTMLElement;
  readonly normalOcclusionUvToggle: HTMLInputElement;
  readonly normalOcclusionUvStatus: HTMLElement;
  readonly punctualLightToggle: HTMLInputElement;
  readonly punctualLightStatus: HTMLElement;
  readonly pickResult: HTMLElement;
  readonly releaseSsao: () => void;
  /** Disables active directional state and retires its owner. */
  readonly disableDirectional: () => void;
  /** Clears active specular frame, optionally also cancels and disposes the environment. */
  readonly clearSpecular: (disposeEnvironment: boolean) => void;
  readonly releaseCsm: () => void;
}

/** Apply the selected scene's existing compatibility gates; no resources are allocated. */
export function applyViewerSceneFeatureGates(ctx: ViewerSceneFeatureGateInput): void {
  const { sceneHasSkins, sceneHasMorphTargets, sceneHasPbrUv1, sceneHasNormalOcclusionUv } = ctx;
  ctx.gpuSkinningToggle.disabled = sceneHasSkins;
  if (sceneHasSkins || sceneHasMorphTargets) {
    ctx.attributeAwareLodToggle.checked = false;
    ctx.attributeAwareLodToggle.disabled = true;
    ctx.ssaoToggle.checked = false;
    ctx.ssaoToggle.disabled = true;
    ctx.releaseSsao();
    ctx.shadowToggle.checked = false;
    ctx.shadowToggle.disabled = true;
    ctx.disableDirectional();
    ctx.specularIblToggle.checked = false;
    ctx.specularIblToggle.disabled = true;
    if (sceneHasSkins) {
      if (ctx.morphSkinCount > 0) {
        ctx.gpuMorphStatus.textContent = 'Active · morph weights are evaluated with the same clip/time as the skin pose; one fail-closed indirect P/N/T draw.';
      }
      ctx.gpuSkinningStatus.textContent = ctx.morphSkinCount > 0
        ? `Active · ${ctx.morphSkinCount} shared-encoder morph→skin P/N/T draw; clip 0 drives weights and TRS on one timeline. ` +
          'One selected instance/primitive, OPAQUE, UV0 normal map, 64 MiB CPU / 128 MiB GPU scene caps; fail-closed on any invalid vertex. ' +
          'UV transforms, morph TANGENT deltas, skin+model negative/mixed parity, LOD, shadows, SSAO and picking are unsupported.'
        : `Active · ${ctx.skinningPnCount} P/N + ${ctx.skinningPntCount} P/N/T normal-map primitive instances; ` +
          '64 MiB CPU / 128 MiB GPU scene caps. Normal-map path supports OPAQUE, TEXCOORD_0, identity texture transform; ' +
          'morph+skin is available only through its separate two-toggle sample path.';
    } else {
      ctx.gpuMorphStatus.textContent = `Active · ${ctx.morphDeformerCount} fail-closed primitive draw; ${ctx.morphHasAnimation ? 'weights animation playing' : 'static weights'}.` +
        (ctx.morphAutoFitWarning ? ` Reset-view morph fit unavailable; keeping source fit (${ctx.morphAutoFitWarning}).` :
          ' Reset view fits current morph bounds on demand; animation does not move the camera automatically.');
    }
    ctx.pickResult.textContent = sceneHasMorphTargets
      ? 'CPU picking is unavailable for deformed morph or morph+skin geometry.'
      : 'CPU picking is unavailable for deformed skin geometry.';
    ctx.pickResult.dataset.state = 'idle';
  } else if (sceneHasPbrUv1 || sceneHasNormalOcclusionUv) {
    ctx.attributeAwareLodToggle.checked = false;
    ctx.attributeAwareLodToggle.disabled = true;
    ctx.ssaoToggle.checked = false;
    ctx.ssaoToggle.disabled = true;
    ctx.releaseSsao();
    ctx.shadowToggle.checked = false;
    ctx.shadowToggle.disabled = true;
    ctx.disableDirectional();
    ctx.specularIblToggle.checked = false;
    ctx.specularIblToggle.disabled = true;
    ctx.clearSpecular(true);
    ctx.csmToggle.checked = false;
    ctx.csmToggle.disabled = true;
    ctx.releaseCsm();
    ctx.hizToggle.checked = false;
    ctx.hizToggle.disabled = true;
    ctx.hizStatus.textContent = sceneHasNormalOcclusionUv
      ? 'Unavailable · 224-byte normal/occlusion UV scenes require direct rendering.'
      : 'Unavailable · TEXCOORD_1 PBR scenes require direct rendering.';
    ctx.pickResult.dataset.state = 'idle';
    ctx.pickResult.textContent = 'Click or tap a surface to pick this static scene.';
    ctx.pbrUv1Toggle.disabled = true;
    ctx.pbrUv1Status.textContent = sceneHasPbrUv1
      ? 'Active · MR/emissive use independent TEXCOORD_1 rows; direct OPAQUE only. Toggle applies on the next load.'
      : (ctx.pbrUv1Toggle.checked ? 'Enabled · applies on next load.' : 'Disabled · TEXCOORD_1 MR/emissive materials are rejected.');
    ctx.normalOcclusionUvToggle.disabled = true;
    ctx.normalOcclusionUvStatus.textContent = sceneHasNormalOcclusionUv
      ? 'Active · independent normal/occlusion transforms use 224-byte material uniforms; direct OPAQUE only.'
      : (ctx.normalOcclusionUvToggle.checked ? 'Enabled · applies on next load.' : 'Disabled · transformed normal/occlusion textures are rejected.');
  } else if (ctx.sceneHasUnlitMaterials) {
    ctx.specularIblToggle.checked = false;
    ctx.clearSpecular(false);
    ctx.specularIblToggle.disabled = true;
    ctx.specularIblStatus.textContent = 'Unavailable · this scene contains KHR_materials_unlit; unlit draws do not use specular IBL.';
    ctx.punctualLightToggle.checked = false;
    ctx.punctualLightToggle.disabled = true;
    ctx.punctualLightStatus.textContent = 'Unavailable · imported direct PBR is disabled for scenes containing KHR_materials_unlit.';
  } else {
    ctx.gpuSkinningStatus.textContent = ctx.gpuSkinningToggle.checked
      ? 'Enabled · awaiting a supported skinned GLB.'
      : 'Disabled · skinned GLBs are rejected.';
    ctx.pickResult.dataset.state = 'idle';
    ctx.pickResult.textContent = 'Click or tap a surface to pick this static scene.';
  }
  ctx.attributeAwareLodToggle.disabled = sceneHasSkins || sceneHasMorphTargets || sceneHasPbrUv1 || sceneHasNormalOcclusionUv;
  ctx.attributeAwareLodStatus.textContent = sceneHasSkins || sceneHasMorphTargets
    ? (sceneHasMorphTargets ? 'Unavailable for GPU-morphed scenes; source geometry selection is not used.'
      : 'Unavailable for GPU-skinned scenes; source geometry selection is not used.')
    : sceneHasPbrUv1 || sceneHasNormalOcclusionUv
      ? 'Unavailable for this UV material path; direct rendering is required.'
      : 'Disabled; source geometry.';
}
