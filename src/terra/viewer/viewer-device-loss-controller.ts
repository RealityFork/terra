/** Minimal controls needed by the loss handler, independent of DOM globals. */
export interface ViewerDeviceLossControls {
  readonly edgeAa: { checked: boolean; disabled: boolean };
  readonly edgeAaStatus: { textContent: string | null };
  readonly specular: { checked: boolean; disabled: boolean };
  readonly specularStatus: { textContent: string | null };
  readonly lod: { checked: boolean; disabled: boolean };
  readonly lodStatus: { textContent: string | null };
  readonly hiz: { checked: boolean; disabled: boolean };
  readonly hizStatus: { textContent: string | null };
  readonly normalOcclusion: { checked: boolean; disabled: boolean };
  readonly normalOcclusionStatus: { textContent: string | null };
  readonly morph: { checked: boolean; disabled: boolean };
  readonly morphStatus: { textContent: string | null };
  readonly csmPcf: { checked: boolean; disabled: boolean };
  readonly csm: { checked: boolean; disabled: boolean };
  readonly csmStatus: { textContent: string | null };
}

/**
 * The viewer detaches captured resources synchronously so a later replacement
 * cannot be destroyed by an old loss callback. Returned release closures must
 * refer only to those captured resources, not mutable viewer globals.
 */
export interface ViewerDeviceLossContext {
  readonly controls: ViewerDeviceLossControls;
  isCurrentDevice(device: GPUDevice): boolean;
  invalidateFrameAndRequests(): void;
  releaseEdgeAa(): void;
  releaseSpecular(): void;
  /** Cancels LOD/Hi-Z and returns its borrowed-geometry retirement. */
  retireLodAndHiZ(): Promise<unknown>;
  /** Detach cluster/compact resources and return their eventual release. */
  detachCullResources(): () => void;
  /** Cancel punctual requests and return their resource retirement. */
  retirePunctual(): Promise<unknown>;
  releaseSkinningAndMorph(): void;
  clearNormalOcclusion(): void;
  releaseSsaoBloomAndDirectionalShadow(): void;
  /** Detach CSM mask resources and return the texture-borrow retirement. */
  retireCsmMask(): Promise<unknown>;
  /** Detach draw/texture/instance ownership and return its eventual release. */
  detachSceneResources(): () => void;
  releaseCsm(): void;
  /** Detach shared frame buffers/textures; returned closure owns only old resources. */
  detachFrameResources(): () => void;
  syncCsmPcfStatus(): void;
  updateDrawModeControls(): void;
  setStatus(message: string): void;
}

function attempt(operation: () => void): void {
  try { operation(); } catch { /* Independent resources must still be released. */ }
}

function retire(operation: () => Promise<unknown>): Promise<unknown> {
  try { return operation(); } catch (error) { return Promise.reject(error); }
}
function detach(operation: () => () => void): () => void {
  try { return operation(); } catch { return () => {}; }
}

/**
 * Install one identity-gated loss callback. UI and references are invalidated
 * synchronously; borrowed GPU resources retire only after every relevant owner.
 */
export function installViewerDeviceLossHandler(device: GPUDevice, context: ViewerDeviceLossContext): void {
  void device.lost.then(info => {
    if (!context.isCurrentDevice(device)) return;
    attempt(context.invalidateFrameAndRequests);
    const ui = context.controls;
    attempt(context.releaseEdgeAa);
    ui.edgeAa.checked = false; ui.edgeAa.disabled = true;
    ui.edgeAaStatus.textContent = 'Unavailable after WebGPU device loss; direct tone-map path was active.';
    attempt(context.releaseSpecular);
    ui.specular.checked = false; ui.specular.disabled = true;
    ui.specularStatus.textContent = 'Disabled after WebGPU device loss; baseline rendering requires a page reload.';

    const hizRetirement = retire(context.retireLodAndHiZ);
    const releaseCull = detach(context.detachCullResources);
    ui.lod.checked = false; ui.lod.disabled = true;
    ui.lodStatus.textContent = 'Disabled after WebGPU device loss; source geometry.';
    ui.hiz.checked = false; ui.hiz.disabled = true;
    ui.hizStatus.textContent = 'Unavailable after WebGPU device loss.';
    const punctualRetirement = retire(context.retirePunctual);
    attempt(context.releaseSkinningAndMorph);
    attempt(context.clearNormalOcclusion);
    ui.normalOcclusion.checked = false; ui.normalOcclusion.disabled = true;
    ui.normalOcclusionStatus.textContent = 'Unavailable after WebGPU device loss; reload the page to retry.';
    ui.morph.checked = false; ui.morph.disabled = true;
    ui.morphStatus.textContent = 'Unavailable after WebGPU device loss; reload the page to try GPU morphing again.';
    attempt(context.releaseSsaoBloomAndDirectionalShadow);
    const maskRetirement = retire(context.retireCsmMask);
    const releaseScene = detach(context.detachSceneResources);
    attempt(context.releaseCsm);
    ui.csmPcf.checked = false; ui.csmPcf.disabled = true;
    attempt(context.syncCsmPcfStatus);
    ui.csm.checked = false; ui.csm.disabled = true;
    ui.csmStatus.textContent = 'Unavailable after WebGPU device loss.';
    const releaseFrame = detach(context.detachFrameResources);
    attempt(context.updateDrawModeControls);
    context.setStatus(`WebGPU device was lost (${info.reason}): ${info.message}. Reload the page to try again.`);

    void Promise.allSettled([hizRetirement, maskRetirement, punctualRetirement]).then(() => {
      attempt(releaseCull);
      attempt(releaseScene);
      attempt(releaseFrame);
    });
  }).catch(() => { /* The device loss promise is normally resolved by WebGPU. */ });
}
