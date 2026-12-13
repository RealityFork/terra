import {
  encodeViewerHiZFrameOrDirectFallback,
  type ViewerHiZFrameTransactionInput,
  type ViewerHiZFrameTransactionResult,
} from './viewer-hiz-frame-transaction.ts';
import type { ViewerHiZViewerDrawItemLike } from './viewer-hiz-draw-bindings.ts';
import {
  ViewerHiZDiagnosticsUiState,
  type ViewerHiZDiagnosticsUiSnapshot,
} from './viewer-hiz-diagnostics-ui-state.ts';
import {
  evaluateViewerHiZViewerGate,
  type ViewerHiZViewerGateInput,
  type ViewerHiZViewerBlockReason,
} from './viewer-hiz-viewer-gate.ts';
import type { ViewerHiZStaticFrameChain } from './viewer-hiz-static-frame-chain.ts';

export type ViewerHiZActivationMode = 'direct' | 'building' | 'hiz';

export interface ViewerHiZActivationSnapshot {
  readonly mode: ViewerHiZActivationMode;
  readonly generation: number;
  readonly reasons: readonly ViewerHiZViewerBlockReason[];
  readonly error?: string;
  readonly diagnostics: ViewerHiZDiagnosticsUiSnapshot;
}

export interface ViewerHiZActivationRequest {
  /** Stable identity for the loaded scene; use the same identity for all frames. */
  readonly sceneIdentity: object;
  readonly device: GPUDevice;
  /** Gate values other than chain dimensions/readiness, which this coordinator owns. */
  readonly gate: Omit<ViewerHiZViewerGateInput, 'chainReady' | 'chainWidth' | 'chainHeight'>;
  readonly buildChain: (
    device: GPUDevice,
    width: number,
    height: number,
    signal: AbortSignal,
  ) => Promise<ViewerHiZStaticFrameChain>;
}

export interface ViewerHiZActivationOptions {
  /** Prevent large resize requests from allocating unbounded depth/pyramid resources. */
  readonly maxWidth?: number;
  readonly maxHeight?: number;
  /** Maximum pixel count used for a chain, independent of adapter capabilities. */
  readonly maxPixels?: number;
  readonly diagnostics?: ViewerHiZDiagnosticsUiState;
}

export interface ViewerHiZActivationCoordinator {
  /** Reconcile current scene/viewport/gate and start at most one matching async build. */
  update(request: ViewerHiZActivationRequest): ViewerHiZActivationSnapshot;
  /** Re-attempt a failed build for the most recent eligible request. */
  retry(): ViewerHiZActivationSnapshot;
  /** Uses Hi-Z transaction when current and eligible; otherwise submits direct work in a fresh encoder. */
  encodeFrame<TDrawItem extends ViewerHiZViewerDrawItemLike>(
    input: Omit<ViewerHiZFrameTransactionInput<TDrawItem>, 'chain'>,
  ): Promise<ViewerHiZFrameTransactionResult>;
  snapshot(): ViewerHiZActivationSnapshot;
  /** Retire current and previously superseded builds without disabling future updates. */
  retire(): Promise<void>;
  dispose(): Promise<void>;
}

interface ScopeKey {
  readonly sceneIdentity: object;
  readonly device: GPUDevice;
  readonly width: number;
  readonly height: number;
}

interface PendingBuild {
  readonly generation: number;
  readonly key: ScopeKey;
  readonly controller: AbortController;
}

const DEFAULT_MAX_WIDTH = 4096;
const DEFAULT_MAX_HEIGHT = 4096;
const DEFAULT_MAX_PIXELS = 16 * 1024 * 1024;

function sameKey(left: ScopeKey | undefined, right: ScopeKey): boolean {
  return !!left && left.sceneIdentity === right.sceneIdentity && left.device === right.device &&
    left.width === right.width && left.height === right.height;
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function makeKey(request: ViewerHiZActivationRequest): ScopeKey {
  return {
    sceneIdentity: request.sceneIdentity,
    device: request.device,
    width: request.gate.canvasWidth,
    height: request.gate.canvasHeight,
  };
}

function validateOptions(options: ViewerHiZActivationOptions): Required<Omit<ViewerHiZActivationOptions, 'diagnostics'>> {
  const maxWidth = options.maxWidth ?? DEFAULT_MAX_WIDTH;
  const maxHeight = options.maxHeight ?? DEFAULT_MAX_HEIGHT;
  const maxPixels = options.maxPixels ?? DEFAULT_MAX_PIXELS;
  if (!Number.isSafeInteger(maxWidth) || maxWidth <= 0 ||
      !Number.isSafeInteger(maxHeight) || maxHeight <= 0 ||
      !Number.isSafeInteger(maxPixels) || maxPixels <= 0) {
    throw new RangeError('Hi-Z activation width, height, and pixel limits must be positive safe integers');
  }
  return { maxWidth, maxHeight, maxPixels };
}

/**
 * Scene/viewport-owned Hi-Z activation state. It never edits viewer state. The
 * caller supplies the scene identity, current gate facts and a builder for the
 * bounded static frame chain. Async results are committed only for the latest
 * scene/device/viewport generation; obsolete candidates are disposed.
 */
export function createViewerHiZActivationCoordinator(
  options: ViewerHiZActivationOptions = {},
): ViewerHiZActivationCoordinator {
  const limits = validateOptions(options);
  const diagnostics = options.diagnostics ?? new ViewerHiZDiagnosticsUiState();
  let generation = 1;
  let disposed = false;
  let active: { readonly key: ScopeKey; readonly chain: ViewerHiZStaticFrameChain } | undefined;
  let pending: PendingBuild | undefined;
  let pendingPromise: Promise<void> | undefined;
  let failedKey: ScopeKey | undefined;
  let lastError: string | undefined;
  let latestRequest: ViewerHiZActivationRequest | undefined;
  let latestGateReasons: readonly ViewerHiZViewerBlockReason[] = Object.freeze(['not-requested']);
  let currentMode: ViewerHiZActivationMode = 'direct';
  const disposalJobs = new Set<Promise<void>>();
  const buildJobs = new Set<Promise<void>>();
  const observedDevices = new WeakSet<GPUDevice>();
  const lostDevices = new WeakSet<GPUDevice>();
  let disposePromise: Promise<void> | undefined;

  const bumpGeneration = (): void => {
    generation += 1;
    diagnostics.resetGeneration();
  };

  const disposeChain = (chain: ViewerHiZStaticFrameChain): void => {
    let job: Promise<void>;
    try {
      job = Promise.resolve(chain.dispose());
    } catch (error) {
      job = Promise.reject(error);
    }
    disposalJobs.add(job);
    void job.finally(() => disposalJobs.delete(job)).catch(() => undefined);
  };

  const retireCurrent = (): void => {
    pending?.controller.abort();
    pending = undefined;
    pendingPromise = undefined;
    failedKey = undefined;
    lastError = undefined;
    if (active) {
      const old = active.chain;
      active = undefined;
      disposeChain(old);
    }
  };

  const snapshot = (): ViewerHiZActivationSnapshot => Object.freeze({
    mode: currentMode,
    generation,
    reasons: latestGateReasons,
    ...(lastError === undefined ? {} : { error: lastError }),
    diagnostics: diagnostics.snapshot(),
  });

  const directSnapshot = (
    reasons: readonly ViewerHiZViewerBlockReason[],
    error?: string,
  ): ViewerHiZActivationSnapshot => {
    currentMode = 'direct';
    latestGateReasons = Object.freeze([...reasons]);
    lastError = error;
    return snapshot();
  };

  const observeDeviceLoss = (device: GPUDevice): void => {
    if (observedDevices.has(device) || !device.lost || typeof WeakRef === 'undefined') return;
    observedDevices.add(device);
    const weakSelf = new WeakRef(coordinator);
    void device.lost.then(() => {
      weakSelf.deref()?.onDeviceLost(device);
    }).catch(() => {
      weakSelf.deref()?.onDeviceLost(device);
    });
  };

  const build = (request: ViewerHiZActivationRequest, key: ScopeKey): void => {
    const record: PendingBuild = { generation, key, controller: new AbortController() };
    pending = record;
    currentMode = 'building';
    latestGateReasons = Object.freeze([]);
    lastError = undefined;
    const buildPromise = (async () => {
      let candidate: ViewerHiZStaticFrameChain | undefined;
      try {
        // Let an already-resolved device.lost handler invalidate this request before allocations start.
        await Promise.resolve();
        if (pending !== record || record.controller.signal.aborted || lostDevices.has(request.device)) {
          if (pending === record) {
            pending = undefined;
            pendingPromise = undefined;
            currentMode = 'direct';
            latestGateReasons = Object.freeze(['chain-unavailable']);
          }
          return;
        }
        candidate = await request.buildChain(
          request.device,
          key.width,
          key.height,
          record.controller.signal,
        );
        const stillCurrent = !disposed && pending === record && generation === record.generation &&
          latestRequest !== undefined && sameKey(makeKey(latestRequest), key) &&
          latestGateReasons.length === 0;
        if (!stillCurrent || record.controller.signal.aborted) {
          disposeChain(candidate);
          if (pending === record) {
            pending = undefined;
            pendingPromise = undefined;
            currentMode = 'direct';
          }
          return;
        }
        if (candidate.width !== key.width || candidate.height !== key.height) {
          disposeChain(candidate);
          pending = undefined;
          failedKey = key;
          currentMode = 'direct';
          latestGateReasons = Object.freeze(['chain-unavailable']);
          lastError = 'builder returned a chain with the wrong viewport dimensions';
          return;
        }
        active = { key, chain: candidate };
        candidate = undefined;
        pending = undefined;
        pendingPromise = undefined;
        currentMode = 'hiz';
      } catch (error) {
        if (candidate) disposeChain(candidate);
        if (pending === record && generation === record.generation && !disposed) {
          pending = undefined;
          pendingPromise = undefined;
          failedKey = key;
          currentMode = 'direct';
          latestGateReasons = Object.freeze(['chain-unavailable']);
          lastError = messageOf(error);
        }
      } finally {
        if (pending === record && (record.controller.signal.aborted || disposed)) {
          pending = undefined;
          pendingPromise = undefined;
        }
      }
    })();
    pendingPromise = buildPromise;
    buildJobs.add(buildPromise);
    void buildPromise.finally(() => buildJobs.delete(buildPromise)).catch(() => undefined);
  };

  const coordinator: ViewerHiZActivationCoordinator & { onDeviceLost(device: GPUDevice): void } = {
    update(request) {
      if (disposed) throw new Error('Hi-Z activation coordinator is disposed');
      if (!request || !request.device || !request.sceneIdentity || typeof request.buildChain !== 'function') {
        throw new TypeError('scene identity, device and buildChain are required');
      }
      latestRequest = request;
      observeDeviceLoss(request.device);
      const key = makeKey(request);
      if (lostDevices.has(request.device)) {
        if (active || pending || failedKey) {
          bumpGeneration();
          retireCurrent();
        }
        return directSnapshot(Object.freeze(['chain-unavailable']), 'GPU device was lost');
      }
      const widthValid = Number.isSafeInteger(key.width) && key.width > 0 && key.width <= limits.maxWidth;
      const heightValid = Number.isSafeInteger(key.height) && key.height > 0 && key.height <= limits.maxHeight;
      const pixelCount = key.width * key.height;
      const pixelValid = Number.isSafeInteger(pixelCount) && pixelCount <= limits.maxPixels;
      if (!widthValid || !heightValid || !pixelValid) {
        if (active || pending || failedKey) {
          bumpGeneration();
          retireCurrent();
        }
        return directSnapshot(Object.freeze(['invalid-viewport']));
      }

      const changedScope = !sameKey(active?.key ?? pending?.key, key) &&
        !(failedKey && sameKey(failedKey, key));
      if (changedScope) {
        bumpGeneration();
        retireCurrent();
      }

      const evaluated = evaluateViewerHiZViewerGate({
        ...request.gate,
        chainReady: true,
        chainWidth: key.width,
        chainHeight: key.height,
      });
      if (!evaluated.enabled) {
        // Keep a matching ready chain for a one-frame camera snapshot mismatch,
        // but cancel builds and retire resources for any persistent eligibility blocker.
        const cameraOnly = evaluated.reasons.length === 1 &&
          evaluated.reasons[0] === 'camera-snapshot-mismatch';
        if (cameraOnly && pending) {
          bumpGeneration();
          retireCurrent();
        } else if (!cameraOnly && (active || pending || failedKey)) {
          bumpGeneration();
          retireCurrent();
        }
        return directSnapshot(evaluated.reasons);
      }

      latestGateReasons = Object.freeze([]);
      if (active && sameKey(active.key, key)) {
        currentMode = 'hiz';
        lastError = undefined;
        return snapshot();
      }
      if (pending && sameKey(pending.key, key)) {
        currentMode = 'building';
        return snapshot();
      }
      if (failedKey && sameKey(failedKey, key)) {
        return directSnapshot(Object.freeze(['chain-unavailable']), lastError);
      }
      build(request, key);
      return snapshot();
    },

    retry() {
      if (disposed) throw new Error('Hi-Z activation coordinator is disposed');
      if (!latestRequest) throw new Error('no previous Hi-Z activation request');
      if (failedKey) {
        failedKey = undefined;
        lastError = undefined;
      }
      return this.update(latestRequest);
    },

    async encodeFrame<TDrawItem extends ViewerHiZViewerDrawItemLike>(input: Omit<ViewerHiZFrameTransactionInput<TDrawItem>, 'chain'>) {
      if (disposed) {
        const encoder = input.device.createCommandEncoder({ label: 'Terra viewer direct fallback frame' });
        input.recordDirect(encoder);
        input.device.queue.submit([encoder.finish()]);
        return Object.freeze({ mode: 'direct-fallback', reason: 'Hi-Z coordinator disposed' });
      }
      const latest = latestRequest;
      if (!latest || !active || currentMode !== 'hiz') {
        const encoder = input.device.createCommandEncoder({ label: 'Terra viewer direct fallback frame' });
        input.recordDirect(encoder);
        input.device.queue.submit([encoder.finish()]);
        return Object.freeze({ mode: 'direct-fallback', reason: lastError ?? 'Hi-Z chain is not ready' });
      }
      const gate = evaluateViewerHiZViewerGate({
        ...latest.gate,
        chainReady: true,
        chainWidth: active.chain.width,
        chainHeight: active.chain.height,
      });
      if (!gate.enabled || latest.device !== input.device || !sameKey(active.key, makeKey(latest))) {
        const encoder = input.device.createCommandEncoder({ label: 'Terra viewer direct fallback frame' });
        input.recordDirect(encoder);
        input.device.queue.submit([encoder.finish()]);
        return Object.freeze({
          mode: 'direct-fallback',
          reason: 'Hi-Z gate blocked: ' + (gate.reasons.join(', ') || 'scene/device/viewport mismatch'),
        });
      }
      const transactionInput: ViewerHiZFrameTransactionInput<TDrawItem> = {
        ...input,
        chain: active.chain,
      };
      return encodeViewerHiZFrameOrDirectFallback(transactionInput);
    },

    snapshot() {
      return Object.freeze({
        mode: currentMode,
        generation,
        reasons: latestGateReasons,
        ...(lastError === undefined ? {} : { error: lastError }),
        diagnostics: diagnostics.snapshot(),
      });
    },

    retire() {
      const builds = [...buildJobs];
      bumpGeneration();
      retireCurrent();
      latestRequest = undefined;
      currentMode = 'direct';
      latestGateReasons = Object.freeze(['chain-unavailable']);
      const disposals = [...disposalJobs];
      return (async () => {
        await Promise.allSettled(builds);
        await Promise.allSettled([...disposals, ...disposalJobs]);
      })();
    },

    dispose() {
      if (disposePromise) return disposePromise;
      const builds = [...buildJobs];
      disposed = true;
      bumpGeneration();
      retireCurrent();
      latestRequest = undefined;
      currentMode = 'direct';
      latestGateReasons = Object.freeze(['chain-unavailable']);
      lastError = undefined;
      const pendingJobs = [...disposalJobs, ...builds];
      disposePromise = (async () => {
        await Promise.allSettled(pendingJobs);
        await Promise.allSettled([...disposalJobs]);
      })();
      return disposePromise;
    },

    onDeviceLost(device) {
      lostDevices.add(device);
      if (disposed || latestRequest?.device !== device) return;
      bumpGeneration();
      retireCurrent();
      latestRequest = undefined;
      currentMode = 'direct';
      latestGateReasons = Object.freeze(['chain-unavailable']);
      lastError = 'GPU device was lost';
    },
  };

  return coordinator;
}
