import type { ViewerHiZPassTiming } from './viewer-hiz-pass-timing.ts';
import { createViewerHiZOcclusionPass, type ViewerHiZOcclusionOptions, type ViewerHiZScreenBounds } from './viewer-hiz-occlusion.ts';
import { createViewerHiZIndirectDrawFilter, type ViewerHiZClusterDraw, type ViewerHiZIndirectDrawFilterOptions } from './viewer-hiz-indirect.ts';
import { projectViewerHiZAabb, projectedViewerHiZCandidate, type ViewerHiZProjectedBounds, type ViewerHiZWorldAabb } from './viewer-hiz-projection.ts';
import { ViewerHiZFrameSlotPool, planViewerHiZFrameSlotBudget } from './viewer-hiz-frame-slots.ts';
import type { ViewerHiZPyramid } from './viewer-hiz-pyramid.ts';

export interface ViewerHiZStaticCluster {
  readonly bounds: ViewerHiZWorldAabb;
  readonly draw: ViewerHiZClusterDraw;
}

export interface ViewerHiZStaticClusterOrchestratorOptions
  extends Pick<ViewerHiZOcclusionOptions, 'depthBias'> {
  readonly waitForRetirement?: () => Promise<void>;
  readonly jitterMarginPixels?: number;
  readonly maxClusterCount?: number;
  readonly maxOcclusionBytes?: number;
  readonly maxIndirectBytes?: number;
  /** Number of simultaneously encoded/submitted frames with isolated GPU buffers. */
  readonly maxFramesInFlight?: number;
  /** Aggregate GPU bytes owned by all frame slots (pyramid is caller-owned). */
  readonly maxTotalFrameBytes?: number;
}

export class ViewerHiZClusterOrchestratorError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerHiZClusterOrchestratorError';
  }
}

export interface ViewerHiZClusterFrame {
  readonly slotIndex: number;
  readonly commandsBuffer: GPUBuffer;
  readonly projectionResults: readonly ViewerHiZProjectedBounds[];
  /** Finish and submit the encoder passed to encode(); caller cannot release another frame's slot. */
  submit(): Promise<void>;
  /** Discard this frame without submitting its encoder; queued writeBuffer operations are fenced. */
  discard(): Promise<void>;
}

export interface ViewerHiZStaticClusterOrchestrator {
  readonly clusterCount: number;
  readonly frameSlotCount: number;
  readonly inFlightFrameCount: number;
  readonly indirectFirstInstanceFeatureAvailable: boolean;
  readonly usesZeroFirstInstance: true;
  readonly lastProjectionResults: readonly ViewerHiZProjectedBounds[];
  /**
   * The pyramid and its GPU buffers are borrowed from the caller, must belong
   * to the same device, and must remain alive until this orchestrator is disposed.
   */
  readonly pyramidLifetime: 'borrowed-until-orchestrator-dispose';
  /**
   * Encodes pyramid generation, GPU predicate, and indirect-argument filtering
   * in that order using a dedicated bounded frame slot. The caller must have
   * rendered this frame's source depth earlier in this same encoder. Draw from
   * the returned frame.commandsBuffer and submit via frame.submit(). A slot
   * cannot be reused before that queue submission completes (or frame.discard()).
   */
  encode(encoder: GPUCommandEncoder, clipFromWorld: ArrayLike<number>, timing?: ViewerHiZPassTiming): ViewerHiZClusterFrame;
  dispose(): void;
}

interface FrameSlot {
  readonly occlusion: Awaited<ReturnType<typeof createViewerHiZOcclusionPass>>;
  readonly indirect: Awaited<ReturnType<typeof createViewerHiZIndirectDrawFilter>>;
}

const DEFAULT_FRAME_SLOT_COUNT = 2;
const MAX_FRAME_SLOT_COUNT = 4;
const DEFAULT_TOTAL_FRAME_BYTES = 64 * 1024 * 1024;
function projectClusters(
  clusters: readonly ViewerHiZStaticCluster[],
  matrix: ArrayLike<number>,
  width: number,
  height: number,
  jitter: number,
): { readonly results: readonly ViewerHiZProjectedBounds[]; readonly candidates: readonly (ViewerHiZScreenBounds | null)[] } {
  const results = clusters.map((cluster) => projectViewerHiZAabb(cluster.bounds, matrix, {
    viewportWidth: width,
    viewportHeight: height,
    jitterMarginPixels: jitter,
  }));
  return {
    results: Object.freeze(results),
    candidates: Object.freeze(results.map(projectedViewerHiZCandidate)),
  };
}

/**
 * Standalone static-cluster orchestration from current clip matrix to GPU
 * indirect commands. Each outstanding frame owns separate query, result,
 * uniform, metadata, and indirect buffers; only the pyramid levels are shared.
 * It performs no depth rendering, cluster preparation, or viewer integration.
 */
export async function createViewerHiZStaticClusterOrchestrator(
  device: GPUDevice,
  pyramid: ViewerHiZPyramid,
  clusters: readonly ViewerHiZStaticCluster[],
  initialClipFromWorld: ArrayLike<number>,
  options: ViewerHiZStaticClusterOrchestratorOptions = {},
): Promise<ViewerHiZStaticClusterOrchestrator> {
  if (!device || typeof device !== 'object') throw new ViewerHiZClusterOrchestratorError('device is required');
  if (!pyramid || typeof pyramid !== 'object') throw new ViewerHiZClusterOrchestratorError('pyramid is required');
  if (!Array.isArray(clusters) || clusters.length === 0) {
    throw new ViewerHiZClusterOrchestratorError('clusters must be a non-empty array');
  }
  if (!options || typeof options !== 'object') throw new ViewerHiZClusterOrchestratorError('options must be an object');
  const maxClusterCount = options.maxClusterCount ?? 65_536;
  if (!Number.isSafeInteger(maxClusterCount) || maxClusterCount <= 0 || clusters.length > maxClusterCount) {
    throw new ViewerHiZClusterOrchestratorError('cluster count exceeds maxClusterCount');
  }
  const slotCount = options.maxFramesInFlight ?? DEFAULT_FRAME_SLOT_COUNT;
  if (!Number.isSafeInteger(slotCount) || slotCount < 1 || slotCount > MAX_FRAME_SLOT_COUNT) {
    throw new ViewerHiZClusterOrchestratorError(`maxFramesInFlight must be an integer in [1, ${MAX_FRAME_SLOT_COUNT}]`);
  }
  const totalByteCap = options.maxTotalFrameBytes ?? DEFAULT_TOTAL_FRAME_BYTES;
  if (!Number.isSafeInteger(totalByteCap) || totalByteCap <= 0) {
    throw new ViewerHiZClusterOrchestratorError('maxTotalFrameBytes must be a positive safe integer');
  }
  const jitter = options.jitterMarginPixels ?? 0;
  if (!Number.isFinite(jitter) || jitter < 0) {
    throw new ViewerHiZClusterOrchestratorError('jitterMarginPixels must be finite and nonnegative');
  }
  if (pyramid.width <= 0 || pyramid.height <= 0 || !Number.isSafeInteger(pyramid.width) ||
      !Number.isSafeInteger(pyramid.height) || !Array.isArray(pyramid.levels) || pyramid.levels.length === 0) {
    throw new ViewerHiZClusterOrchestratorError('pyramid dimensions or levels are invalid');
  }

  const staticClusters = Object.freeze(clusters.map((cluster, index) => {
    if (!cluster || typeof cluster !== 'object' || !cluster.bounds || !cluster.draw) {
      throw new ViewerHiZClusterOrchestratorError(`cluster ${index} must provide bounds and a draw range`);
    }
    return Object.freeze({
      bounds: Object.freeze({
        min: new Float64Array([cluster.bounds.min[0], cluster.bounds.min[1], cluster.bounds.min[2]]),
        max: new Float64Array([cluster.bounds.max[0], cluster.bounds.max[1], cluster.bounds.max[2]]),
      }),
      draw: Object.freeze({ ...cluster.draw }),
    });
  }));
  try {
    planViewerHiZFrameSlotBudget(staticClusters.length, pyramid.levels.length, slotCount, totalByteCap);
  } catch (error) {
    throw new ViewerHiZClusterOrchestratorError(error instanceof Error ? error.message : String(error));
  }
  const initial = projectClusters(staticClusters, initialClipFromWorld, pyramid.width, pyramid.height, jitter);
  const lossState = { lost: false };
  const weakLossState = new WeakRef(lossState);
  void device.lost.then(() => {
    const state = weakLossState.deref();
    if (state) state.lost = true;
  }).catch(() => undefined);
  const slots: FrameSlot[] = [];
  try {
    for (let index = 0; index < slotCount; index += 1) {
      if (lossState.lost) throw new ViewerHiZClusterOrchestratorError('device lost during Hi-Z frame-slot setup');
      const occlusion = await createViewerHiZOcclusionPass(
        device,
        pyramid,
        initial.candidates,
        {
          depthBias: options.depthBias,
          maxCandidateCount: maxClusterCount,
          maxTotalBytes: options.maxOcclusionBytes,
        },
      );
      if (lossState.lost) {
        occlusion.dispose();
        throw new ViewerHiZClusterOrchestratorError('device lost during Hi-Z frame-slot setup');
      }
      try {
        const indirect = await createViewerHiZIndirectDrawFilter(
          device,
          occlusion.resultBuffer,
          staticClusters.map(({ draw }) => draw),
          {
            maxClusterCount,
            maxTotalBytes: options.maxIndirectBytes,
          },
        );
        if (lossState.lost) {
          indirect.dispose();
          occlusion.dispose();
          throw new ViewerHiZClusterOrchestratorError('device lost during Hi-Z frame-slot setup');
        }
        slots.push({ occlusion, indirect });
      } catch (error) {
        occlusion.dispose();
        throw error;
      }
    }
  } catch (error) {
    for (const slot of slots) {
      slot.indirect.dispose();
      slot.occlusion.dispose();
    }
    throw error;
  }

  const framePool = new ViewerHiZFrameSlotPool(slotCount, (slotIndex) => {
    const slot = slots[slotIndex]!;
    slot.indirect.dispose();
    slot.occlusion.dispose();
  });
  let disposed = false;
  let latestProjectionResults = initial.results;
  const featureAvailable = slots[0]!.indirect.indirectFirstInstanceFeatureAvailable;
  const queueFence = (): Promise<void> => {
    try { return options.waitForRetirement?.() ?? device.queue.onSubmittedWorkDone(); }
    catch (error) { return Promise.reject(error); }
  };
  const releaseAfterFence = (
    lease: { releaseAfter(completion: PromiseLike<unknown>): Promise<void> },
    fence: PromiseLike<unknown>,
  ): Promise<void> => lease.releaseAfter(fence).catch((error: unknown) => {
    disposed = true;
    throw error;
  });

  const orchestrator: ViewerHiZStaticClusterOrchestrator = {
    clusterCount: staticClusters.length,
    frameSlotCount: slotCount,
    get inFlightFrameCount() { return framePool.inUseCount; },
    indirectFirstInstanceFeatureAvailable: featureAvailable,
    usesZeroFirstInstance: true,
    pyramidLifetime: 'borrowed-until-orchestrator-dispose',
    get lastProjectionResults() { return latestProjectionResults; },
    encode(encoder, clipFromWorld, timing): ViewerHiZClusterFrame {
      if (disposed) throw new ViewerHiZClusterOrchestratorError('cannot encode a disposed cluster orchestrator');
      if (!encoder || typeof encoder !== 'object') throw new ViewerHiZClusterOrchestratorError('encoder is required');
      const lease = framePool.acquire();
      if (!lease) throw new ViewerHiZClusterOrchestratorError('all Hi-Z frame slots are in flight; wait for a frame fence');
      const slot = slots[lease.slotIndex]!;
      let projected: ReturnType<typeof projectClusters>;
      try {
        projected = projectClusters(staticClusters, clipFromWorld, pyramid.width, pyramid.height, jitter);
      } catch (error) {
        lease.releaseUnused();
        throw error;
      }
      latestProjectionResults = projected.results;
      try {
        pyramid.encode(encoder, timing?.('pyramid'));
        slot.occlusion.encode(encoder, projected.candidates, timing?.('occlusion'));
        slot.indirect.encode(encoder, timing?.('indirect'));
      } catch (error) {
        void releaseAfterFence(lease, queueFence()).catch(() => undefined);
        throw error;
      }

      let consumed = false;
      const assertUsable = (): void => {
        if (disposed) throw new ViewerHiZClusterOrchestratorError('frame is invalid after orchestrator disposal');
        if (consumed) throw new ViewerHiZClusterOrchestratorError('frame has already been submitted or discarded');
      };
      const submitFrame = (): Promise<void> => {
        assertUsable();
        consumed = true;
        try {
          device.queue.submit([encoder.finish()]);
        } catch (submitError) {
          return releaseAfterFence(lease, queueFence()).then(
            () => { throw submitError; },
            () => { throw submitError; },
          );
        }
        return releaseAfterFence(lease, queueFence());
      };
      return Object.freeze({
        slotIndex: lease.slotIndex,
        commandsBuffer: slot.indirect.commandsBuffer,
        projectionResults: projected.results,
        submit(): Promise<void> {
          return submitFrame();
        },
        discard(): Promise<void> {
          assertUsable();
          consumed = true;
          return releaseAfterFence(lease, queueFence());
        },
      });
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      framePool.dispose();
    },
  };
  const weakOrchestrator = new WeakRef(orchestrator);
  void device.lost.then(() => weakOrchestrator.deref()?.dispose()).catch(() => undefined);
  return orchestrator;
}
