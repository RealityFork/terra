import type { ViewerHiZPassTiming } from './viewer-hiz-pass-timing.ts';
import { createViewerHiZPyramid, planViewerHiZPyramid, type ViewerHiZPyramid, type ViewerHiZPyramidOptions } from './viewer-hiz-pyramid.ts';
import {
  createViewerHiZStaticClusterOrchestrator,
  type ViewerHiZStaticCluster,
  type ViewerHiZStaticClusterOrchestrator,
  type ViewerHiZStaticClusterOrchestratorOptions,
  type ViewerHiZClusterFrame,
} from './viewer-hiz-cluster-orchestrator.ts';
import {
  createViewerHiZDepthPrepass,
  planViewerHiZDepthPrepass,
  type ViewerHiZDepthFrame,
  type ViewerHiZDepthPrepass,
  type ViewerHiZDepthPrepassOptions,
  type ViewerHiZStaticDepthDraw,
} from './viewer-hiz-depth-prepass.ts';
import { planViewerHiZFrameSlotBudget } from './viewer-hiz-frame-slots.ts';

const DEFAULT_MAX_CHAIN_BYTES = 128 * 1024 * 1024;
const DEFAULT_FRAMES_IN_FLIGHT = 2;

function snapshotClipFromWorld(source: ArrayLike<number>): Float32Array {
  if (source === null || source === undefined || typeof source.length !== 'number' || source.length !== 16) {
    throw new ViewerHiZStaticFrameChainError('clipFromWorld must contain 16 components');
  }
  const result = new Float32Array(16);
  for (let index = 0; index < 16; index += 1) {
    const value = Number(source[index]);
    const rounded = Math.fround(value);
    if (!Number.isFinite(value) || !Number.isFinite(rounded)) {
      throw new ViewerHiZStaticFrameChainError('clipFromWorld must be finite Float32-representable values');
    }
    result[index] = rounded;
  }
  return result;
}

export class ViewerHiZStaticFrameChainError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerHiZStaticFrameChainError';
  }
}

export interface ViewerHiZStaticFrameChainOptions {
  readonly waitForRetirement?: () => Promise<void>;
  readonly width: number;
  readonly height: number;
  readonly maxDrawCount?: number;
  readonly maxClusterCount?: number;
  readonly maxFramesInFlight?: number;
  /** Total logical CPU+GPU bytes for fresh depth, pyramid buffers, and frame-slot buffers. */
  readonly maxTotalChainBytes?: number;
  readonly maxTotalDepthBytes?: number;
  readonly maxTotalPyramidBytes?: number;
  readonly maxTotalFrameBytes?: number;
  readonly vertexStrideBytes?: number;
  readonly pyramid?: ViewerHiZPyramidOptions;
  readonly orchestrator?: Omit<ViewerHiZStaticClusterOrchestratorOptions, 'maxFramesInFlight' | 'maxClusterCount' | 'maxTotalFrameBytes'>;
}

export interface ViewerHiZStaticFrame {
  readonly slotIndex: number;
  readonly commandsBuffer: GPUBuffer;
  readonly projectionResults: ViewerHiZClusterFrame['projectionResults'];
  /** Submits the exact encoder that received fresh depth, pyramid, predicate, and indirect dispatches. */
  submit(): Promise<void>;
  /** Discards this encoder and fences writes before releasing both frame slots. */
  discard(): Promise<void>;
}

export interface ViewerHiZStaticFrameChain {
  readonly width: number;
  readonly height: number;
  readonly frameSlotCount: number;
  readonly totalBytes: number;
  readonly depthTexture: GPUTexture;
  /** Current-frame order: fresh depth prepass → pyramid → predicate → indirect arguments. */
  encode(
    encoder: GPUCommandEncoder,
    clipFromWorld: ArrayLike<number>,
    currentOpaqueDepthDraws: readonly ViewerHiZStaticDepthDraw[],
    timing?: ViewerHiZPassTiming,
  ): ViewerHiZStaticFrame;
  /** Recreate this chain on viewport resize or when static instance world transforms change. */
  dispose(): Promise<void>;
}

/**
 * Bundles fresh depth production, Hi-Z generation, and indirect culling so the
 * call order cannot accidentally use yesterday's depth. This initial contract
 * is for static opaque world transforms and direct indexed draw paths only.
 *
 * MASK/BLEND geometry is omitted from the prepass. Callers must take the
 * uncullled direct path if the scene includes skin/morph, active shadows/SSAO,
 * non-direct draw paths, changed world transforms, or any setup/encode error.
 * If encode() throws after recording partial commands, discard that encoder and
 * use a fresh encoder for the direct fallback; never submit the partial chain.
 * The camera may move each frame: the same current clip matrix is copied to
 * both depth uniforms and bounds projection, and the depth attachment is
 * cleared and fully rewritten before every pyramid encode. Recreate the chain
 * after resize; the pyramid binds the depth view for its lifetime.
 */
export async function createViewerHiZStaticFrameChain(
  device: GPUDevice,
  clusters: readonly ViewerHiZStaticCluster[],
  initialClipFromWorld: ArrayLike<number>,
  options: ViewerHiZStaticFrameChainOptions,
): Promise<ViewerHiZStaticFrameChain> {
  if (!device || typeof device !== 'object') throw new ViewerHiZStaticFrameChainError('device is required');
  if (!Array.isArray(clusters) || clusters.length === 0) {
    throw new ViewerHiZStaticFrameChainError('clusters must be a non-empty array');
  }
  if (!options || typeof options !== 'object') throw new ViewerHiZStaticFrameChainError('options are required');

  const width = options.width;
  const height = options.height;
  const maxFramesInFlight = options.maxFramesInFlight ?? DEFAULT_FRAMES_IN_FLIGHT;
  const maxTotalChainBytes = options.maxTotalChainBytes ?? DEFAULT_MAX_CHAIN_BYTES;
  if (!Number.isSafeInteger(maxTotalChainBytes) || maxTotalChainBytes <= 0) {
    throw new ViewerHiZStaticFrameChainError('maxTotalChainBytes must be a positive safe integer');
  }

  let depthPlan;
  let pyramidPlan;
  let frameSlotPlan;
  try {
    depthPlan = planViewerHiZDepthPrepass(width, height, {
      maxDrawCount: options.maxDrawCount,
      maxFramesInFlight,
      maxTotalBytes: options.maxTotalDepthBytes,
    }, device.limits);
    pyramidPlan = planViewerHiZPyramid(width, height, {
      maxDimension: device.limits.maxTextureDimension2D,
      maxBufferSize: device.limits.maxBufferSize,
      maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
      maxTotalBytes: options.maxTotalPyramidBytes ?? options.pyramid?.maxTotalBytes,
    });
    frameSlotPlan = planViewerHiZFrameSlotBudget(
      clusters.length,
      pyramidPlan.levels.length,
      maxFramesInFlight,
      options.maxTotalFrameBytes ?? 64 * 1024 * 1024,
    );
  } catch (error) {
    throw new ViewerHiZStaticFrameChainError(error instanceof Error ? error.message : String(error));
  }
  const totalBytes = depthPlan.totalBytes + pyramidPlan.totalBytes + frameSlotPlan.totalBytes;
  if (!Number.isSafeInteger(totalBytes) || totalBytes > maxTotalChainBytes) {
    throw new ViewerHiZStaticFrameChainError('depth, pyramid, and frame slots exceed maxTotalChainBytes');
  }

  const depthOptions: ViewerHiZDepthPrepassOptions = {
    waitForRetirement: options.waitForRetirement,
    width,
    height,
    maxDrawCount: depthPlan.maxDrawCount,
    maxFramesInFlight,
    maxTotalBytes: options.maxTotalDepthBytes,
    vertexStrideBytes: options.vertexStrideBytes,
  };
  let depthPrepass: ViewerHiZDepthPrepass | undefined;
  let pyramid: ViewerHiZPyramid | undefined;
  let orchestrator: ViewerHiZStaticClusterOrchestrator | undefined;
  try {
    depthPrepass = await createViewerHiZDepthPrepass(device, depthOptions);
    pyramid = await createViewerHiZPyramid(
      device,
      width,
      height,
      depthPrepass.depthView,
      { maxTotalBytes: options.maxTotalPyramidBytes ?? options.pyramid?.maxTotalBytes },
    );
    orchestrator = await createViewerHiZStaticClusterOrchestrator(
      device,
      pyramid,
      clusters,
      initialClipFromWorld,
      {
        ...options.orchestrator,
        waitForRetirement: options.waitForRetirement,
        maxClusterCount: options.maxClusterCount,
        maxFramesInFlight,
        maxTotalFrameBytes: options.maxTotalFrameBytes ?? 64 * 1024 * 1024,
      },
    );
  } catch (error) {
    orchestrator?.dispose();
    pyramid?.dispose();
    depthPrepass?.dispose();
    throw new ViewerHiZStaticFrameChainError(error instanceof Error ? error.message : String(error));
  }

  let disposed = false;
  const frameHandles = new Set<ViewerHiZStaticFrame>();
  const activeCompletions = new Set<Promise<void>>();
  const track = (promise: Promise<void>): Promise<void> => {
    activeCompletions.add(promise);
    void promise.finally(() => activeCompletions.delete(promise)).catch(() => undefined);
    return promise;
  };
  const chain: ViewerHiZStaticFrameChain = {
    width,
    height,
    frameSlotCount: maxFramesInFlight,
    totalBytes,
    depthTexture: depthPrepass.depthTexture,
    encode(encoder, clipFromWorld, currentOpaqueDepthDraws, timing) {
      if (disposed) throw new ViewerHiZStaticFrameChainError('frame chain is disposed');
      let depthFrame: ViewerHiZDepthFrame | undefined;
      try {
        // Snapshot once to Float32: both rasterized depth and CPU projection use identical camera values.
        const currentClipFromWorld = snapshotClipFromWorld(clipFromWorld);
        // Freshly clear and render before the pyramid reads this texture.
        depthFrame = depthPrepass!.encode(encoder, currentClipFromWorld, currentOpaqueDepthDraws, timing?.('depth'));
        const cullFrame = orchestrator!.encode(encoder, currentClipFromWorld, timing);
        let consumed = false;
        let frame!: ViewerHiZStaticFrame;
        const release = (submit: boolean): Promise<void> => {
          if (consumed) throw new ViewerHiZStaticFrameChainError('frame has already been submitted or discarded');
          consumed = true;
          let cullCompletion: Promise<void>;
          try {
            cullCompletion = submit ? cullFrame.submit() : cullFrame.discard();
          } catch (error) {
            const depthCompletion = depthFrame!.discard();
            const cleanup = track(depthCompletion);
            frameHandles.delete(frame);
            void cleanup.catch(() => undefined);
            throw error;
          }
          const completion = Promise.all([
            cullCompletion,
            depthFrame!.releaseAfter(cullCompletion),
          ]).then(() => undefined);
          frameHandles.delete(frame);
          return track(completion);
        };
        frame = Object.freeze({
          slotIndex: cullFrame.slotIndex,
          commandsBuffer: cullFrame.commandsBuffer,
          projectionResults: cullFrame.projectionResults,
          submit: () => release(true),
          discard: () => release(false),
        });
        frameHandles.add(frame);
        return frame;
      } catch (error) {
        if (depthFrame) void depthFrame.discard().catch(() => undefined);
        throw new ViewerHiZStaticFrameChainError(error instanceof Error ? error.message : String(error));
      }
    },
    async dispose() {
      if (disposed) return;
      disposed = true;
      const pending: Promise<void>[] = [];
      for (const frame of [...frameHandles]) {
        try {
          pending.push(frame.discard());
        } catch {
          // A consumed frame is already tracked by activeCompletions.
        }
      }
      pending.push(...activeCompletions);
      await Promise.allSettled(pending);
      orchestrator!.dispose();
      pyramid!.dispose();
      depthPrepass!.dispose();
    },
  };
  return Object.freeze(chain);
}
