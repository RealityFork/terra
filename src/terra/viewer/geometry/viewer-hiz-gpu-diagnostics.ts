/**
 * Bounded asynchronous diagnostics for Hi-Z indexed-indirect cluster commands.
 * Encodes one COPY_SRC snapshot in the caller's command encoder. Collection is
 * started only after the caller submits that encoder; no readback is awaited by
 * the frame. If all readback slots are occupied, encode() returns undefined.
 *
 * This counts nonzero indirect instanceCount records as visible commands and
 * sums the GPU-read indexCount * instanceCount / 3 as submitted triangles. An
 * optional per-command LOD-level snapshot groups those actual totals by the
 * caller's current selection order; it does not guess counts from CPU geometry.
 * It assumes triangle-list indexed indirect records with the standard 20-byte
 * WebGPU layout produced by viewer-hiz-indirect.ts.
 */

export const VIEWER_HIZ_DIAGNOSTIC_INDIRECT_STRIDE_BYTES = 20;
const DEFAULT_MAX_TOTAL_READBACK_BYTES = 8 * 1024 * 1024;
const MAX_READBACK_SLOTS = 4;

export class ViewerHiZDiagnosticsError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerHiZDiagnosticsError';
  }
}

export interface ViewerHiZGpuDiagnosticLodLevelSample {
  readonly levelIndex: number;
  readonly commandCount: number;
  readonly visibleCommandCount: number;
  readonly culledCommandCount: number;
  /** Actual GPU indirect indexCount × instanceCount / 3, grouped by the caller's per-command LOD selection. */
  readonly submittedTriangleCount: number;
}

export interface ViewerHiZGpuDiagnosticSample {
  readonly captureId: number;
  readonly clusterCount: number;
  readonly visibleClusterCount: number;
  readonly culledClusterCount: number;
  /** Actual total from GPU indirect arguments, including each command's instanceCount. */
  readonly submittedTriangleCount: number;
  /** Present when encode() received the current frame's LOD level for each command. */
  readonly lodLevels?: readonly ViewerHiZGpuDiagnosticLodLevelSample[];
  /** CPU elapsed time waiting for the queue fence and mapping/parsing; not GPU duration. */
  readonly readbackMs: number;
}

export interface ViewerHiZGpuDiagnosticTicket {
  /**
   * Call after the command encoder containing the copy has been submitted.
   * The supplied completion should be a queue fence created after that submit.
   */
  collectAfterSubmission(queueCompletion: PromiseLike<unknown>): Promise<ViewerHiZGpuDiagnosticSample>;
  /** Release a capture whose command encoder will be discarded, not submitted. */
  discard(): void;
}

export interface ViewerHiZGpuDiagnosticsOptions {
  /** Fixed record count for this diagnostics instance. */
  readonly clusterCount: number;
  /** Aggregate readback-buffer cap across all slots. */
  readonly maxTotalReadbackBytes?: number;
  /** Number of concurrent readbacks; at most four. */
  readonly maxReadbackSlots?: number;
}

export interface ViewerHiZGpuDiagnostics {
  readonly clusterCount: number;
  readonly readbackSlotCount: number;
  readonly droppedCaptureCount: number;
  /**
   * Copy this frame's indirect arguments after the culling/filter dispatch in
   * the same command encoder. Returns undefined when every slot is busy.
   */
  encode(
    encoder: GPUCommandEncoder,
    indirectCommands: GPUBuffer,
    /** Current frame's LOD level per indirect record, in command order. */
    lodLevelIndices?: ArrayLike<number>,
  ): ViewerHiZGpuDiagnosticTicket | undefined;
  dispose(): void;
}

type SlotState = 'free' | 'encoded' | 'reading' | 'disposed';
interface ReadbackSlot {
  readonly buffer: GPUBuffer;
  state: SlotState;
  generation: number;
}

function destroyQuietly(buffer: GPUBuffer): void {
  try { buffer.destroy(); } catch { /* cleanup should continue for other slots */ }
}

function parseCommands(
  bytes: ArrayBuffer,
  clusterCount: number,
  captureId: number,
  readbackMs: number,
  lodLevelIndices?: Uint8Array,
): ViewerHiZGpuDiagnosticSample {
  const view = new DataView(bytes);
  let visibleClusterCount = 0;
  let submittedTriangleCount = 0;
  const lodTotals = lodLevelIndices ? new Map<number, {
    commandCount: number;
    visibleCommandCount: number;
    submittedTriangleCount: number;
  }>() : undefined;
  for (let cluster = 0; cluster < clusterCount; cluster += 1) {
    const offset = cluster * VIEWER_HIZ_DIAGNOSTIC_INDIRECT_STRIDE_BYTES;
    const indexCount = view.getUint32(offset, true);
    const instanceCount = view.getUint32(offset + 4, true);
    if (indexCount % 3 !== 0) {
      throw new ViewerHiZDiagnosticsError(`indirect record ${cluster} indexCount is not a triangle-list count`);
    }
    if (instanceCount > 0) visibleClusterCount += 1;
    const triangles = (indexCount / 3) * instanceCount;
    submittedTriangleCount += triangles;
    if (!Number.isSafeInteger(submittedTriangleCount)) {
      throw new ViewerHiZDiagnosticsError('submitted triangle total exceeds safe integer range');
    }
    if (lodTotals && lodLevelIndices) {
      const levelIndex = lodLevelIndices[cluster]!;
      let level = lodTotals.get(levelIndex);
      if (!level) {
        level = { commandCount: 0, visibleCommandCount: 0, submittedTriangleCount: 0 };
        lodTotals.set(levelIndex, level);
      }
      level.commandCount += 1;
      if (instanceCount > 0) level.visibleCommandCount += 1;
      level.submittedTriangleCount += triangles;
      if (!Number.isSafeInteger(level.submittedTriangleCount)) {
        throw new ViewerHiZDiagnosticsError('per-LOD submitted triangle total exceeds safe integer range');
      }
    }
  }
  const lodLevels = lodTotals
    ? Object.freeze([...lodTotals.entries()]
      .sort(([left], [right]) => left - right)
      .map(([levelIndex, level]) => Object.freeze({
        levelIndex,
        commandCount: level.commandCount,
        visibleCommandCount: level.visibleCommandCount,
        culledCommandCount: level.commandCount - level.visibleCommandCount,
        submittedTriangleCount: level.submittedTriangleCount,
      })))
    : undefined;
  return Object.freeze({
    captureId,
    clusterCount,
    visibleClusterCount,
    culledClusterCount: clusterCount - visibleClusterCount,
    submittedTriangleCount,
    ...(lodLevels ? { lodLevels } : {}),
    readbackMs,
  });
}

export async function createViewerHiZGpuDiagnostics(
  device: GPUDevice,
  options: ViewerHiZGpuDiagnosticsOptions,
): Promise<ViewerHiZGpuDiagnostics> {
  if (!device || typeof device !== 'object') throw new ViewerHiZDiagnosticsError('device is required');
  if (!options || typeof options !== 'object') throw new ViewerHiZDiagnosticsError('options are required');
  const clusterCount = options.clusterCount;
  if (!Number.isSafeInteger(clusterCount) || clusterCount <= 0) {
    throw new ViewerHiZDiagnosticsError('clusterCount must be a positive safe integer');
  }
  const slotsCount = options.maxReadbackSlots ?? 2;
  if (!Number.isSafeInteger(slotsCount) || slotsCount < 1 || slotsCount > MAX_READBACK_SLOTS) {
    throw new ViewerHiZDiagnosticsError(`maxReadbackSlots must be an integer in [1, ${MAX_READBACK_SLOTS}]`);
  }
  const maxTotalBytes = options.maxTotalReadbackBytes ?? DEFAULT_MAX_TOTAL_READBACK_BYTES;
  if (!Number.isSafeInteger(maxTotalBytes) || maxTotalBytes <= 0) {
    throw new ViewerHiZDiagnosticsError('maxTotalReadbackBytes must be a positive safe integer');
  }
  const copyBytes = clusterCount * VIEWER_HIZ_DIAGNOSTIC_INDIRECT_STRIDE_BYTES;
  const totalBytes = copyBytes * slotsCount;
  if (!Number.isSafeInteger(copyBytes) || !Number.isSafeInteger(totalBytes) || totalBytes > maxTotalBytes) {
    throw new ViewerHiZDiagnosticsError('Hi-Z diagnostic readback exceeds maxTotalReadbackBytes');
  }
  if (copyBytes > device.limits.maxBufferSize) {
    throw new ViewerHiZDiagnosticsError('Hi-Z diagnostic readback exceeds device buffer limits');
  }

  const loss = { lost: false };
  const weakLoss = new WeakRef(loss);
  void device.lost.then(() => {
    const state = weakLoss.deref();
    if (state) state.lost = true;
  }).catch(() => undefined);

  const buffers: GPUBuffer[] = [];
  let validationOpen = false;
  let memoryOpen = false;
  const closeScopes = (): Promise<(GPUError | null)[]> => {
    const pending: Promise<GPUError | null>[] = [];
    if (validationOpen) {
      validationOpen = false;
      pending.push(device.popErrorScope());
    }
    if (memoryOpen) {
      memoryOpen = false;
      pending.push(device.popErrorScope());
    }
    return Promise.all(pending);
  };

  try {
    device.pushErrorScope('out-of-memory');
    memoryOpen = true;
    device.pushErrorScope('validation');
    validationOpen = true;
    for (let index = 0; index < slotsCount; index += 1) {
      if (loss.lost) throw new ViewerHiZDiagnosticsError('device lost during Hi-Z diagnostic setup');
      buffers.push(device.createBuffer({
        label: `Viewer Hi-Z asynchronous diagnostic readback ${index}`,
        size: copyBytes,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      }));
    }
    const errors = await closeScopes();
    const scopeError = errors.find(error => error !== null);
    if (scopeError) throw new ViewerHiZDiagnosticsError('Hi-Z diagnostic buffer setup failed: ' + scopeError.message);
    if (loss.lost) throw new ViewerHiZDiagnosticsError('device lost during Hi-Z diagnostic setup');
  } catch (error) {
    if (validationOpen || memoryOpen) await Promise.allSettled([closeScopes()]);
    for (const buffer of buffers) destroyQuietly(buffer);
    if (error instanceof ViewerHiZDiagnosticsError) throw error;
    throw new ViewerHiZDiagnosticsError('Could not create Hi-Z diagnostic readbacks: ' +
      (error instanceof Error ? error.message : String(error)));
  }

  const slots: ReadbackSlot[] = buffers.map(buffer => ({ buffer, state: 'free', generation: 0 }));
  let disposed = false;
  let droppedCaptureCount = 0;
  let nextCaptureId = 1;

  const result: ViewerHiZGpuDiagnostics = {
    clusterCount,
    readbackSlotCount: slotsCount,
    get droppedCaptureCount() { return droppedCaptureCount; },
    encode(encoder, indirectCommands, lodLevelInput) {
      if (disposed || loss.lost) throw new ViewerHiZDiagnosticsError('Hi-Z diagnostics are disposed or device-lost');
      if (!encoder || typeof encoder !== 'object') throw new ViewerHiZDiagnosticsError('encoder is required');
      if (!indirectCommands || typeof indirectCommands !== 'object' ||
          indirectCommands.size < copyBytes ||
          (indirectCommands.usage & GPUBufferUsage.COPY_SRC) === 0 ||
          (indirectCommands.usage & GPUBufferUsage.INDIRECT) === 0) {
        throw new ViewerHiZDiagnosticsError('indirectCommands must be a sufficiently large COPY_SRC|INDIRECT buffer');
      }
      let lodLevelIndices: Uint8Array | undefined;
      if (lodLevelInput !== undefined) {
        if (!lodLevelInput || lodLevelInput.length !== clusterCount) {
          throw new ViewerHiZDiagnosticsError('lodLevelIndices must contain one level for each indirect record');
        }
        lodLevelIndices = new Uint8Array(clusterCount);
        for (let index = 0; index < clusterCount; index += 1) {
          const levelIndex = lodLevelInput[index];
          if (!Number.isSafeInteger(levelIndex) || levelIndex! < 0 || levelIndex! > 31) {
            throw new ViewerHiZDiagnosticsError('lodLevelIndices entries must be integers in [0, 31]');
          }
          lodLevelIndices[index] = levelIndex!;
        }
      }
      const slot = slots.find(candidate => candidate.state === 'free');
      if (!slot) {
        droppedCaptureCount += 1;
        return undefined;
      }
      slot.state = 'encoded';
      slot.generation += 1;
      const generation = slot.generation;
      const captureId = nextCaptureId++;
      try {
        encoder.copyBufferToBuffer(indirectCommands, 0, slot.buffer, 0, copyBytes);
      } catch (error) {
        slot.state = 'free';
        throw new ViewerHiZDiagnosticsError('Could not encode Hi-Z diagnostic copy: ' +
          (error instanceof Error ? error.message : String(error)));
      }
      let consumed = false;
      const assertCurrent = (): void => {
        if (disposed || loss.lost || slot.generation !== generation || slot.state !== 'encoded' || consumed) {
          throw new ViewerHiZDiagnosticsError('Hi-Z diagnostic ticket is stale, consumed, or device-lost');
        }
      };
      return Object.freeze({
        collectAfterSubmission(queueCompletion: PromiseLike<unknown>): Promise<ViewerHiZGpuDiagnosticSample> {
          assertCurrent();
          if (!queueCompletion || typeof queueCompletion.then !== 'function') {
            throw new ViewerHiZDiagnosticsError('queueCompletion must be a promise-like queue fence');
          }
          consumed = true;
          slot.state = 'reading';
          const startedAt = performance.now();
          return Promise.resolve(queueCompletion)
            .then(() => {
              if (disposed || loss.lost) throw new ViewerHiZDiagnosticsError('device lost or diagnostics disposed before readback');
              return slot.buffer.mapAsync(GPUMapMode.READ);
            })
            .then(() => {
              const mapped = slot.buffer.getMappedRange();
              const copy = mapped.slice(0, copyBytes);
              const readbackMs = performance.now() - startedAt;
              return parseCommands(copy, clusterCount, captureId, readbackMs, lodLevelIndices);
            })
            .finally(() => {
              try { slot.buffer.unmap(); } catch { /* may never have mapped */ }
              slot.state = disposed || loss.lost ? 'disposed' : 'free';
            });
        },
        discard(): void {
          assertCurrent();
          consumed = true;
          slot.state = disposed || loss.lost ? 'disposed' : 'free';
        },
      });
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      for (const slot of slots) {
        slot.state = 'disposed';
        destroyQuietly(slot.buffer);
      }
    },
  };
  const weakResult = new WeakRef(result);
  void device.lost.then(() => weakResult.deref()?.dispose()).catch(() => undefined);
  return result;
}
