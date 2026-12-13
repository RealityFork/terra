import { createTerraTextureBloom, type TerraTextureBloom } from '../../postprocess/bloom-texture.ts';
import { shouldRetryViewerBloomSetupAfterResize } from './viewer-bloom-retry.ts';

export interface ViewerBloomControllerContext {
  read(): {
    readonly requested: boolean;
    readonly device?: GPUDevice;
    readonly deviceActive: boolean;
    readonly hdrTexture?: GPUTexture;
    readonly width: number;
    readonly height: number;
  };
  awaitReady(): Promise<unknown>;
  makeToneMapBindGroup(view: GPUTextureView): GPUBindGroup;
  setStatus(message: string): void;
  disable(): void;
}

/** Owns the active bloom resource and invalidates late setup or resize completions. */
export function createViewerBloomController(
  context: ViewerBloomControllerContext,
  createBloom: typeof createTerraTextureBloom = createTerraTextureBloom,
) {
  let textureBloom: TerraTextureBloom | undefined;
  let toneMapBindGroup: GPUBindGroup | undefined;
  let requestSequence = 0;
  let resizeSequence = 0;
  const pending = new Set<Promise<unknown>>();
  function track<T>(operation: Promise<T>): Promise<T> {
    pending.add(operation);
    void operation.then(() => pending.delete(operation), () => pending.delete(operation));
    return operation;
  }

  function release(): void {
    requestSequence += 1;
    resizeSequence += 1;
    const previous = textureBloom;
    textureBloom = undefined;
    toneMapBindGroup = undefined;
    try { previous?.dispose(); } catch (error) {
      context.setStatus('Bloom cleanup reported: ' + (error instanceof Error ? error.message : String(error)));
    }
  }

  async function setEnabledImpl(enabled: boolean, sourceRetryAttempt = 0): Promise<void> {
    const request = ++requestSequence;
    if (!enabled) {
      release();
      context.setStatus('Disabled · original tone-map path.');
      return;
    }
    context.setStatus('Creating experimental rgba16float bloom resources…');
    let candidate: TerraTextureBloom | undefined;
    let sourceAtStart: GPUTexture | undefined;
    let widthAtStart = 0;
    let heightAtStart = 0;
    let deviceAtStart: GPUDevice | undefined;
    try {
      await context.awaitReady();
      let state = context.read();
      if (request !== requestSequence || !state.requested) return;
      if (!state.device || !state.hdrTexture) throw new Error('WebGPU render target is not ready.');
      sourceAtStart = state.hdrTexture;
      widthAtStart = state.width;
      heightAtStart = state.height;
      deviceAtStart = state.device;
      candidate = await createBloom(deviceAtStart, widthAtStart, heightAtStart, sourceAtStart);
      state = context.read();
      if (request !== requestSequence || !state.requested || !state.device ||
          state.device !== deviceAtStart || !state.deviceActive) {
        candidate.dispose();
        candidate = undefined;
        return;
      }
      if (state.hdrTexture !== sourceAtStart || state.width !== widthAtStart || state.height !== heightAtStart) {
        candidate.dispose();
        candidate = undefined;
        if (sourceRetryAttempt < 1) {
          void setEnabled(true, sourceRetryAttempt + 1);
          return;
        }
        throw new Error('Render target changed repeatedly while creating bloom resources.');
      }
      const candidateToneMapGroup = context.makeToneMapBindGroup(candidate.outputView);
      textureBloom?.dispose();
      textureBloom = candidate;
      candidate = undefined;
      toneMapBindGroup = candidateToneMapGroup;
      context.setStatus('Enabled · rgba16float bloom before tone mapping.');
    } catch (error) {
      if (request !== requestSequence) {
        try { candidate?.dispose(); } catch { /* continue handling the newer toggle */ }
        return;
      }
      try { candidate?.dispose(); } catch { /* preserve the setup error below */ }
      const state = context.read();
      const sourceChanged = sourceAtStart !== undefined &&
        (state.hdrTexture !== sourceAtStart || state.width !== widthAtStart || state.height !== heightAtStart);
      const retryAfterResize = shouldRetryViewerBloomSetupAfterResize(
        sourceRetryAttempt, sourceChanged, request === requestSequence, state.requested,
        state.device !== undefined && state.device === deviceAtStart && state.deviceActive,
      );
      if (retryAfterResize) {
        void setEnabled(true, sourceRetryAttempt + 1);
        return;
      }
      release();
      context.disable();
      context.setStatus('Could not enable bloom: ' +
        (error instanceof Error ? error.message : String(error)) + ' · original tone-map path restored.');
    }
  }

  function setEnabled(enabled: boolean, sourceRetryAttempt = 0): Promise<void> {
    return track(setEnabledImpl(enabled, sourceRetryAttempt));
  }

  /** The prior HDR source remains borrowed until bloom's resize completes. */
  function resize(width: number, height: number, source: GPUTexture, previousSource?: GPUTexture): void {
    const resizingBloom = textureBloom;
    const priorBorrows = [...pending];
    const retirePrevious = () => {
      if (!previousSource) return;
      let fence: Promise<unknown>;
      try { fence = context.read().device?.queue.onSubmittedWorkDone() ?? Promise.resolve(); } catch { fence = Promise.resolve(); }
      void track(Promise.allSettled([...priorBorrows, fence]).then(() => { try { previousSource.destroy(); } catch { /* device loss */ } }));
    };
    if (resizingBloom) {
      const request = ++resizeSequence;
      toneMapBindGroup = undefined;
      void track(resizingBloom.resize(width, height, source).then(() => {
        retirePrevious();
        if (request !== resizeSequence || textureBloom !== resizingBloom) return;
        try {
          toneMapBindGroup = context.makeToneMapBindGroup(resizingBloom.outputView);
        } catch (error) {
          release();
          context.disable();
          context.setStatus('Bloom disabled after render-target resize failed: ' +
            (error instanceof Error ? error.message : String(error)));
        }
      }).catch((error: unknown) => {
        retirePrevious();
        if (request !== resizeSequence || textureBloom !== resizingBloom) return;
        release();
        context.disable();
        context.setStatus('Bloom disabled after render-target resize failed: ' +
          (error instanceof Error ? error.message : String(error)));
      }));
    } else {
      retirePrevious();
      toneMapBindGroup = undefined;
    }
  }

  return {
    release, setEnabled, resize,
    get retirement() {
      return (async () => { while (pending.size) await Promise.allSettled([...pending]); })();
    },
    get resource() { return textureBloom; },
    get toneMapBindGroup() { return toneMapBindGroup; },
  };
}
