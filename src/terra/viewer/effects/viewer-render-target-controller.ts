import type { ViewerEdgeAaController } from './viewer-edge-aa-controller.ts';

export interface ViewerRenderTargetSnapshot {
  readonly device?: GPUDevice;
  readonly width: number;
  readonly height: number;
  readonly hdrColorTexture?: GPUTexture;
  readonly depthTexture?: GPUTexture;
  readonly edgeAa?: ViewerEdgeAaController;
  readonly ssaoActiveOrInitializing: boolean;
  readonly ssaoRequested: boolean;
}
export interface ViewerRenderTargetContext {
  read(): ViewerRenderTargetSnapshot;
  /** Resize the viewer's canvas/device; returns whether dimensions changed. */
  resizeDevice(width: number, height: number, pixelRatio: number): boolean;
  canvasBounds(): { readonly width: number; readonly height: number };
  pixelRatio(): number;
  invalidatePicking(): void;
  releaseSsao(): void;
  ensureSsao(): void;
  makeToneMapBindGroup(view: GPUTextureView): GPUBindGroup;
  /** Publishes a complete pair and updates last-canvas dimensions. */
  publishTargets?(hdr: GPUTexture, depth: GPUTexture, toneMapGroup: GPUBindGroup, width: number, height: number): void;
  /** Takes ownership of previous HDR retirement, including any bloom borrow. */
  resizeBloom(width: number, height: number, hdr: GPUTexture, previousHdr?: GPUTexture): void;
  syncEdgeAaStatus(prefix?: string): void;
  uploadSceneUniforms(): void;
}
export interface ViewerRenderTargetController {
  resizeCanvas(): void;
  updateRenderTargets(): void;
  resizeEdgeAa(): void;
  /** Invalidate pending resize completion after toggle, loss or teardown. */
  invalidateEdgeAaResize(): void;
  readonly state: ViewerRenderTargetOwnedState;
  retire(borrowers?: Promise<unknown>): Promise<void>;
}
export interface ViewerRenderTargetOwnedState {
  hdrColorTexture?: GPUTexture;
  depthTexture?: GPUTexture;
  toneMapBindGroup?: GPUBindGroup;
  width: number;
  height: number;
}

/** Transactionally stages canvas targets while bloom retains the previous HDR source. */
export function createViewerRenderTargetController(context: ViewerRenderTargetContext): ViewerRenderTargetController {
  let edgeAaRevision = 0;
  const state: ViewerRenderTargetOwnedState = { width: 0, height: 0 };
  const depthRetirements = new Set<Promise<unknown>>();
  const resizeEdgeAa = () => {
    const state = context.read();
    const controller = state.edgeAa;
    if (!controller) return;
    const request = ++edgeAaRevision;
    const wasEnabled = controller.enabled;
    if (wasEnabled) context.syncEdgeAaStatus('Preparing resized LDR edge-AA resources · direct tone-map fallback this frame.');
    const isCurrent = () => {
      const current = context.read();
      return request === edgeAaRevision && controller === current.edgeAa && state.device === current.device &&
        state.width === current.width && state.height === current.height && wasEnabled;
    };
    try {
      void controller.resize(state.width, state.height).then(ready => {
        if (!isCurrent()) return;
        context.syncEdgeAaStatus(ready ? undefined : 'Requested, using direct tone-map fallback.');
      }).catch((error: unknown) => {
        if (!isCurrent()) return;
        context.syncEdgeAaStatus('Resize failed; using direct tone-map fallback: ' + (error instanceof Error ? error.message : String(error)));
      });
    } catch (error) {
      if (isCurrent()) context.syncEdgeAaStatus('Resize failed; using direct tone-map fallback: ' + (error instanceof Error ? error.message : String(error)));
    }
  };

  const updateRenderTargets = () => {
    const state = context.read();
    const device = state.device;
    if (!device) return;
    if (state.ssaoActiveOrInitializing) context.releaseSsao();
    let hdr: GPUTexture | undefined, depth: GPUTexture | undefined;
    let group: GPUBindGroup;
    try {
      hdr = device.createTexture({ label: 'Terra viewer linear HDR color buffer', size: [state.width, state.height],
        format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
      depth = device.createTexture({ label: 'Terra viewer depth buffer', size: [state.width, state.height],
        format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT });
      group = context.makeToneMapBindGroup(hdr.createView());
      const now = context.read();
      if (now.device !== device || now.width !== state.width || now.height !== state.height) {
        hdr.destroy(); depth.destroy(); return;
      }
      context.publishTargets?.(hdr, depth, group, state.width, state.height);
    } catch (error) {
      try { hdr?.destroy(); } catch {}
      try { depth?.destroy(); } catch {}
      throw error;
    }
    const oldHdr = owned.hdrColorTexture;
    const oldDepth = owned.depthTexture;
    owned.hdrColorTexture = hdr; owned.depthTexture = depth; owned.toneMapBindGroup = group;
    owned.width = state.width; owned.height = state.height;
    if (oldDepth) {
      const release = () => { try { oldDepth.destroy(); } catch { /* Device may be lost. */ } };
      try {
        const operation = device.queue.onSubmittedWorkDone().then(release, release);
        depthRetirements.add(operation);
        void operation.then(() => depthRetirements.delete(operation));
      } catch { release(); }
    }
    context.resizeBloom(state.width, state.height, hdr, oldHdr);
    resizeEdgeAa();
    if (context.read().ssaoRequested) context.ensureSsao();
  };

  const owned = state;
  return {
    state: owned,
    retire(borrowers = Promise.resolve()) {
      edgeAaRevision += 1;
      const hdr = owned.hdrColorTexture, depth = owned.depthTexture;
      owned.hdrColorTexture = undefined; owned.depthTexture = undefined; owned.toneMapBindGroup = undefined;
      owned.width = 0; owned.height = 0;
      let fence: Promise<unknown>;
      try { fence = context.read().device?.queue.onSubmittedWorkDone() ?? Promise.resolve(); } catch { fence = Promise.resolve(); }
      return Promise.allSettled([borrowers, fence, ...depthRetirements]).then(() => {
        try { hdr?.destroy(); } catch { /* device loss */ }
        try { depth?.destroy(); } catch { /* device loss */ }
      });
    },
    updateRenderTargets, resizeEdgeAa,
    invalidateEdgeAaResize() { edgeAaRevision += 1; },
    resizeCanvas() {
      const state = context.read();
      if (!state.device) return;
      const rect = context.canvasBounds();
      const ratio = Math.min(context.pixelRatio() || 1, 2);
      const changed = context.resizeDevice(rect.width, rect.height, ratio);
      if (changed) context.invalidatePicking();
      if (changed || !owned.depthTexture || !owned.hdrColorTexture) {
        updateRenderTargets();
        context.uploadSceneUniforms();
      }
    },
  };
}
