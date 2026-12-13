import {
  createEdgeAaTextureResourceController,
  type EdgeAaTextureResources,
  type EdgeAaTextureResourcesConfig,
} from '../../postprocess/edge-aa-texture-resources.ts';
import type { EdgeAaOptions } from '../../postprocess/edge-aa.ts';

export type ViewerEdgeAaStatus = 'disabled' | 'preparing' | 'ready' | 'fallback' | 'device-lost' | 'disposed';

export class ViewerEdgeAaFrameInvalidatedError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerEdgeAaFrameInvalidatedError';
  }
}

export interface ViewerEdgeAaFramePlan {
  /** Tone-map directly here, then call encodeAfterToneMap before queue submission. */
  readonly toneMapTargetView: GPUTextureView;
  readonly appliesEdgeAa: boolean;
  /** Returns false only for a direct-path plan. If an AA plan was invalidated, throws; discard that encoder rather than submitting a partial frame. */
  encodeAfterToneMap(encoder: GPUCommandEncoder): boolean;
}

export interface ViewerEdgeAaController {
  readonly enabled: boolean;
  readonly status: ViewerEdgeAaStatus;
  readonly error: unknown;
  readonly width: number;
  readonly height: number;
  isReadyFor(width: number, height: number): boolean;
  setEnabled(enabled: boolean): Promise<boolean>;
  /** Call on drawing-buffer resize. Failure leaves the requested size on direct tone-map fallback. */
  resize(width: number, height: number): Promise<boolean>;
  updateOptions(options: EdgeAaOptions): void;
  /** Select a matching tone-map target and post-tone-map step as one synchronous frame decision. */
  beginFrame(width: number, height: number, canvasView: GPUTextureView): ViewerEdgeAaFramePlan;
  dispose(): void;
}

export type ViewerEdgeAaResourceFactory = (
  device: GPUDevice,
  config: EdgeAaTextureResourcesConfig,
) => EdgeAaTextureResources;

export interface ViewerEdgeAaControllerOptions {
  readonly resourceFactory?: ViewerEdgeAaResourceFactory;
}

/**
 * Opt-in integration seam for the texture-backed AA pass.
 *
 * The owner supplies the viewer's non-sRGB unorm canvas format for both source
 * and output. Tone mapping currently writes sRGB-encoded LDR values into that
 * non-sRGB intermediate, so colorSpace must be 'srgb'. Alpha is preserved by
 * the pass; it only smooths neighborhoods whose center and four cardinal
 * neighbors pass alphaThreshold. When disabled, preparing, resized-but-not-ready,
 * faulted, or lost, beginFrame selects the caller's direct canvas tone-map path.
 *
 * This class owns the reusable intermediate and AA pass through the resource
 * controller. It does not own the device, HDR texture, canvas, pipeline, or bind
 * groups. The caller records tone-map first, then encodeAfterToneMap in the same
 * encoder, and submits once. Consume a frame plan synchronously without yielding
 * between selecting its target and recording its postpass. If the selected AA
 * target is invalidated before the postpass, the frame plan throws; discard that
 * encoder and record the direct tone-map path instead of submitting a partial frame.
 * Recreate the controller for a replacement device.
 */
export function createViewerEdgeAaController(
  device: GPUDevice,
  config: EdgeAaTextureResourcesConfig,
  options: ViewerEdgeAaControllerOptions = {},
): ViewerEdgeAaController {
  if (config.colorSpace !== 'srgb') {
    throw new Error('viewer tone-map output must be declared srgb encoded for texture edge AA');
  }
  if (config.sourceFormat !== config.outputFormat) {
    throw new Error('viewer tone-map intermediate and canvas output formats must match');
  }
  const factory = options.resourceFactory ?? createEdgeAaTextureResourceController;
  const resources = factory(device, config);
  let enabled = false;
  let disposed = false;
  let requestedWidth = config.width;
  let requestedHeight = config.height;
  let requestId = 0;
  let failure: unknown;
  let faulted = false;

  const usable = (): void => {
    if (disposed) throw new Error('viewer edge AA controller is disposed');
  };

  const status = (): ViewerEdgeAaStatus => {
    if (disposed) return 'disposed';
    if (resources.deviceLost) return 'device-lost';
    if (!enabled) return 'disabled';
    if (faulted || failure !== undefined) return 'fallback';
    return resources.isReadyFor(requestedWidth, requestedHeight) ? 'ready' : 'preparing';
  };

  const resize = async (width: number, height: number): Promise<boolean> => {
    usable();
    const id = ++requestId;
    requestedWidth = width;
    requestedHeight = height;
    failure = undefined;
    faulted = false;
    if (!enabled) return resources.isReadyFor(width, height);
    if (resources.isReadyFor(width, height)) return true;
    try {
      const ready = await resources.resize(width, height);
      if (disposed || id !== requestId) return false;
      if (!ready) return false;
      return resources.isReadyFor(width, height);
    } catch (error) {
      if (!disposed && id === requestId) failure = error;
      return false;
    }
  };

  const controller: ViewerEdgeAaController = {
    get enabled() { return enabled; },
    get status() { return status(); },
    get error() { return failure ?? resources.cleanupError; },
    get width() { return requestedWidth; },
    get height() { return requestedHeight; },
    isReadyFor(width, height) { return resources.isReadyFor(width, height); },
    async setEnabled(next) {
      usable();
      if (!next) {
        enabled = false;
        requestId += 1;
        failure = undefined;
        faulted = false;
        return false;
      }
      enabled = true;
      return resize(requestedWidth, requestedHeight);
    },
    resize,
    updateOptions(next) {
      usable();
      try {
        resources.updateOptions(next);
        failure = undefined;
        faulted = false;
      } catch (error) {
        failure = error;
        faulted = true;
        throw error;
      }
    },
    beginFrame(width, height, canvasView) {
      usable();
      const shouldApply = enabled && !faulted && failure === undefined &&
        !resources.deviceLost && resources.isReadyFor(width, height) &&
        resources.sourceView !== undefined;
      if (!shouldApply) {
        return {
          toneMapTargetView: canvasView,
          appliesEdgeAa: false,
          encodeAfterToneMap() { return false; },
        };
      }
      const targetView = resources.sourceView!;
      return {
        toneMapTargetView: targetView,
        appliesEdgeAa: true,
        encodeAfterToneMap(encoder) {
          if (disposed || resources.deviceLost || !resources.isReadyFor(width, height) ||
              resources.sourceView !== targetView) {
            throw new ViewerEdgeAaFrameInvalidatedError('selected edge AA frame plan was invalidated; discard its command encoder and record a direct tone-map frame');
          }
          try {
            resources.encode(encoder, canvasView, width, height);
            return true;
          } catch (error) {
            failure = error;
            faulted = true;
            throw error;
          }
        },
      };
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      enabled = false;
      requestId += 1;
      resources.dispose();
    },
  };
  return controller;
}
