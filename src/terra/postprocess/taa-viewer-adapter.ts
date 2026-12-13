/**
 * Narrow ownership and history-validity seam for an optional viewer TAA-like
 * path. This adapter does not render color, depth, or motion and is not wired
 * into the viewer. The caller must supply linear Float32 RGBA current color,
 * positive view depth (zero background, COPY_SRC enabled), and backward motion
 * in previous-frame pixels, each as GPU storage buffers on the controller's
 * GPUDevice and sized for the current extent. WebGPU buffers do not expose a
 * verifiable device identity or element format, so this remains a caller
 * contract.
 *
 * Set eligible=true only when the caller has produced all three compatible
 * inputs for a supported static opaque frame. Skinned/morph motion, alpha
 * coverage, transparency, unsupported render modes, camera jitter, and
 * incomplete/missing inputs must fail open to current color and invalidate
 * history. This is glue around the bounded TAA-like resolve, not full TAA.
 */
import type {
  TerraTaaHistoryGpuController,
  TerraTaaHistoryStatus,
  TerraTaaFrameBuffers,
} from './taa-history-gpu.ts';

export type TerraTaaViewerResetReason =
  | 'camera-cut'
  | 'scene-replaced'
  | 'resize'
  | 'mode-change'
  | 'unsupported-frame'
  | 'manual';

export interface TerraTaaViewerFrameOptions {
  /** Explicit opt-in for a frame whose color/depth/motion are all compatible. */
  readonly eligible: boolean;
  /** Reset history before resolving this frame, e.g. for a camera cut. */
  readonly resetReason?: TerraTaaViewerResetReason;
}

export interface TerraTaaViewerFrameResult {
  /**
   * On success, aliases the controller-owned ping-pong output and is overwritten
   * every other successful frame. Enqueue its consumer before the next two
   * submissions and do not destroy it. On bypass, this is the caller-owned
   * currentColor input.
   */
  readonly outputColor: GPUBuffer;
  readonly historyUsed: boolean;
  readonly frameIndex: number;
  readonly bypassed: boolean;
  readonly reason?: 'unsupported-frame' | 'controller-bypass' | 'disposed';
  readonly resetReason?: TerraTaaViewerResetReason;
}

export interface TerraTaaViewerAdapter {
  readonly status: TerraTaaHistoryStatus;
  readonly width: number;
  readonly height: number;
  readonly historyValid: boolean;
  readonly lastResetReason: TerraTaaViewerResetReason | undefined;
  readonly error: unknown;
  submitFrame(buffers: TerraTaaFrameBuffers, options: TerraTaaViewerFrameOptions): TerraTaaViewerFrameResult;
  resetHistory(reason: TerraTaaViewerResetReason): void;
  resize(width: number, height: number): Promise<boolean>;
  dispose(): Promise<void>;
}

/**
 * Wrap an existing history controller and transfer disposal ownership to the
 * returned adapter. Resize operations are tracked so dispose waits for any
 * already-started resize before releasing the controller.
 */
export function adaptTerraTaaHistoryForViewer(
  controller: TerraTaaHistoryGpuController,
): TerraTaaViewerAdapter {
  if (!controller || typeof controller.submitFrame !== 'function' ||
      typeof controller.resize !== 'function' || typeof controller.dispose !== 'function') {
    throw new TypeError('a TAA history GPU controller is required');
  }
  let disposed = false;
  let disposePromise: Promise<void> | undefined;
  let frameIndex = 0;
  let resetReason: TerraTaaViewerResetReason | undefined;
  let failure: unknown;
  const pendingResize = new Set<Promise<boolean>>();

  const invalidate = (reason: TerraTaaViewerResetReason): void => {
    resetReason = reason;
    try { controller.reset(); }
    catch (error) { failure = error; }
  };

  return {
    get status() { return disposed ? 'disposed' : controller.status; },
    get width() { return controller.width; },
    get height() { return controller.height; },
    get historyValid() { return !disposed && controller.historyValid; },
    get lastResetReason() { return resetReason; },
    get error() { return failure ?? controller.error; },

    submitFrame(buffers, options) {
      const index = frameIndex++;
      if (!buffers || !buffers.currentColor) {
        throw new TypeError('currentColor is required for TAA fail-open output');
      }
      if (disposed) {
        return Object.freeze({
          outputColor: buffers.currentColor,
          historyUsed: false,
          frameIndex: index,
          bypassed: true,
          reason: 'disposed',
          ...(resetReason ? { resetReason } : {}),
        });
      }
      if (!options || typeof options.eligible !== 'boolean') {
        throw new TypeError('frame options must explicitly provide eligible');
      }
      if (!options.eligible) {
        invalidate(options.resetReason ?? 'unsupported-frame');
        return Object.freeze({
          outputColor: buffers.currentColor,
          historyUsed: false,
          frameIndex: index,
          bypassed: true,
          reason: 'unsupported-frame',
          resetReason,
        });
      }
      const appliedResetReason = options.resetReason;
      if (appliedResetReason) invalidate(appliedResetReason);
      try {
        const result = controller.submitFrame(buffers);
        if (result.bypassed) {
          failure = controller.error;
          return Object.freeze({
            outputColor: buffers.currentColor,
            historyUsed: false,
            frameIndex: index,
            bypassed: true,
            reason: 'controller-bypass',
            ...(resetReason ? { resetReason } : {}),
          });
        }
        failure = undefined;
        return Object.freeze({
          outputColor: result.outputColor,
          historyUsed: result.historyUsed,
          frameIndex: index,
          bypassed: false,
          ...(appliedResetReason ? { resetReason: appliedResetReason } : {}),
        });
      } catch (error) {
        failure = error;
        invalidate('unsupported-frame');
        return Object.freeze({
          outputColor: buffers.currentColor,
          historyUsed: false,
          frameIndex: index,
          bypassed: true,
          reason: 'controller-bypass',
          resetReason,
        });
      }
    },

    resetHistory(reason) {
      if (disposed) throw new Error('TAA viewer adapter is disposed');
      invalidate(reason);
    },

    resize(width, height) {
      if (disposed) return Promise.resolve(false);
      const operation = controller.resize(width, height).then(result => {
        if (result && !disposed) {
          resetReason = 'resize';
          failure = undefined;
        } else if (!result && !disposed) {
          failure = controller.error;
        }
        return result;
      }).catch(error => {
        if (!disposed) failure = error;
        return false;
      });
      pendingResize.add(operation);
      void operation.finally(() => pendingResize.delete(operation));
      return operation;
    },

    dispose() {
      if (disposePromise) return disposePromise;
      if (disposed) return Promise.resolve();
      disposed = true;
      disposePromise = (async () => {
        await Promise.allSettled([...pendingResize]);
        await controller.dispose();
      })();
      return disposePromise;
    },
  };
}
