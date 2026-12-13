/**
 * Bounded, opt-in timestamp diagnostics for the GI frame coordinator.
 *
 * Four compute pass durations are reported in nanoseconds. A small fixed ring
 * asynchronously maps resolved query values; frame submission never waits for
 * mapping. Results may be pending, unavailable, stale, or dropped when the ring
 * is full. Measurements describe only the four GPU compute passes, not CPU
 * preparation, queue latency, presentation, or frame rate.
 */
export const TERRA_PATCH_GI_GPU_DIAGNOSTIC_PASS_LABELS = Object.freeze([
  'solve',
  'temporal',
  'spatial',
  'interpolation',
] as const);

export interface TerraPatchGiGpuDiagnosticsOptions {
  /** Fixed readback ring size. Defaults to 3, maximum 4. */
  readonly readbackSlots?: number;
  /** Results older than this many later submitted GI frames are reported stale. */
  readonly maxAgeFrames?: number;
}

export type TerraPatchGiGpuDiagnosticsFrameStatus =
  | { readonly status: 'pending'; readonly frameIndex: number }
  | { readonly status: 'unavailable'; readonly reason: string }
  | { readonly status: 'dropped'; readonly reason: string };

export type TerraPatchGiGpuDiagnosticsPollResult =
  | {
      readonly status: 'available';
      readonly frameIndex: number;
      readonly unit: 'nanoseconds';
      readonly passes: readonly {
        readonly label: typeof TERRA_PATCH_GI_GPU_DIAGNOSTIC_PASS_LABELS[number];
        readonly durationNanoseconds: number;
      }[];
    }
  | { readonly status: 'stale'; readonly frameIndex: number; readonly ageFrames: number }
  | { readonly status: 'unavailable'; readonly frameIndex: number; readonly reason: string };

export interface TerraPatchGiGpuDiagnostics {
  readonly enabled: boolean;
  readonly unavailableReason?: string;
  readonly readbackSlots: number;
  reserve(frameIndex: number): TerraPatchGiGpuDiagnosticsReservation | TerraPatchGiGpuDiagnosticsFrameStatus;
  timestampWrites(
    reservation: TerraPatchGiGpuDiagnosticsReservation,
    passIndex: number,
  ): GPUComputePassTimestampWrites;
  encodeResolve(reservation: TerraPatchGiGpuDiagnosticsReservation, encoder: GPUCommandEncoder): void;
  submitted(reservation: TerraPatchGiGpuDiagnosticsReservation): void;
  cancel(reservation: TerraPatchGiGpuDiagnosticsReservation): void;
  poll(currentFrameIndex: number): readonly TerraPatchGiGpuDiagnosticsPollResult[];
  dispose(): void;
}

export interface TerraPatchGiGpuDiagnosticsReservation {
  readonly frameIndex: number;
  readonly slotIndex: number;
  readonly token: number;
}

export class TerraPatchGiGpuDiagnosticsError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'TerraPatchGiGpuDiagnosticsError';
  }
}

const QUERY_RESOLVE = 0x0200;
const COPY_SRC = 0x04;
const COPY_DST = 0x08;
const MAP_READ = 0x01;
const QUERY_COUNT = TERRA_PATCH_GI_GPU_DIAGNOSTIC_PASS_LABELS.length * 2;
const SLOT_BYTES = QUERY_COUNT * 8;
const DEFAULT_SLOTS = 3;
const MAX_SLOTS = 4;
const DEFAULT_MAX_AGE = 4;

type SlotState = 'free' | 'reserved' | 'mapping' | 'ready';

interface Slot {
  readonly querySet: GPUQuerySet;
  readonly resolveBuffer: GPUBuffer;
  readonly readbackBuffer: GPUBuffer;
  state: SlotState;
  token: number;
  frameIndex: number;
  staleReported: boolean;
  result?: TerraPatchGiGpuDiagnosticsPollResult;
}

function validateOptions(options: TerraPatchGiGpuDiagnosticsOptions): {
  readonly readbackSlots: number;
  readonly maxAgeFrames: number;
} {
  const readbackSlots = options.readbackSlots ?? DEFAULT_SLOTS;
  const maxAgeFrames = options.maxAgeFrames ?? DEFAULT_MAX_AGE;
  if (!Number.isSafeInteger(readbackSlots) || readbackSlots < 1 || readbackSlots > MAX_SLOTS) {
    throw new TerraPatchGiGpuDiagnosticsError('readbackSlots must be an integer in [1, 4]');
  }
  if (!Number.isSafeInteger(maxAgeFrames) || maxAgeFrames < 0 || maxAgeFrames > 120) {
    throw new TerraPatchGiGpuDiagnosticsError('maxAgeFrames must be an integer in [0, 120]');
  }
  return { readbackSlots, maxAgeFrames };
}

function unavailableImplementation(
  slots: number,
  reason: string,
): TerraPatchGiGpuDiagnostics {
  return {
    enabled: false,
    unavailableReason: reason,
    readbackSlots: slots,
    reserve() { return { status: 'unavailable', reason }; },
    timestampWrites() { throw new TerraPatchGiGpuDiagnosticsError('timestamp diagnostics are unavailable'); },
    encodeResolve() { throw new TerraPatchGiGpuDiagnosticsError('timestamp diagnostics are unavailable'); },
    submitted() { throw new TerraPatchGiGpuDiagnosticsError('timestamp diagnostics are unavailable'); },
    cancel() {},
    poll() { return []; },
    dispose() {},
  };
}

/**
 * Create a fixed-size timestamp ring. Failure to support or allocate diagnostic
 * resources returns an unavailable collector; it does not block GI operation.
 * Scope pops are initiated synchronously in LIFO order before their promises are
 * awaited, so setup can safely run alongside other device factories.
 */
export async function createTerraPatchGiGpuDiagnostics(
  device: GPUDevice,
  options: TerraPatchGiGpuDiagnosticsOptions = {},
): Promise<TerraPatchGiGpuDiagnostics> {
  if (!device || !options) throw new TerraPatchGiGpuDiagnosticsError('device and options are required');
  const checked = validateOptions(options);
  if (!device.features?.has('timestamp-query')) {
    return unavailableImplementation(checked.readbackSlots, 'timestamp-query is unsupported or was not enabled on the device');
  }
  const slots: Slot[] = [];
  let constructionError: unknown;
  try {
    device.pushErrorScope('out-of-memory');
  } catch (error) {
    return unavailableImplementation(checked.readbackSlots,
      'could not open timestamp setup out-of-memory scope: ' +
      (error instanceof Error ? error.message : String(error)));
  }
  try {
    device.pushErrorScope('validation');
  } catch (error) {
    const outOfMemory = device.popErrorScope();
    try { await outOfMemory; } catch { /* preserve the push failure */ }
    return unavailableImplementation(checked.readbackSlots, 'could not open timestamp setup error scopes: ' +
      (error instanceof Error ? error.message : String(error)));
  }
  try {
    for (let index = 0; index < checked.readbackSlots; index += 1) {
      const querySet = device.createQuerySet({
        label: 'Terra GI diagnostic queries ' + index,
        type: 'timestamp',
        count: QUERY_COUNT,
      });
      let resolveBuffer: GPUBuffer | undefined;
      let readbackBuffer: GPUBuffer | undefined;
      try {
        resolveBuffer = device.createBuffer({
          label: 'Terra GI diagnostic resolve ' + index,
          size: SLOT_BYTES,
          usage: QUERY_RESOLVE | COPY_SRC,
        });
        readbackBuffer = device.createBuffer({
          label: 'Terra GI diagnostic readback ' + index,
          size: SLOT_BYTES,
          usage: COPY_DST | MAP_READ,
        });
        slots.push({
          querySet, resolveBuffer, readbackBuffer, state: 'free', token: 0,
          frameIndex: -1, staleReported: false,
        });
      } catch (error) {
        try { readbackBuffer?.destroy(); } catch { /* cleanup */ }
        try { resolveBuffer?.destroy(); } catch { /* cleanup */ }
        try { querySet.destroy(); } catch { /* cleanup */ }
        throw error;
      }
    }
  } catch (error) {
    constructionError = error;
  }
  const validationPromise = device.popErrorScope();
  const outOfMemoryPromise = device.popErrorScope();
  let validationError: GPUError | null;
  let outOfMemoryError: GPUError | null;
  try {
    [validationError, outOfMemoryError] = await Promise.all([validationPromise, outOfMemoryPromise]);
  } catch (error) {
    constructionError ??= error;
    validationError = null;
    outOfMemoryError = null;
  }
  const setupError = constructionError ?? validationError ?? outOfMemoryError;
  if (setupError) {
    for (const slot of slots) {
      try { slot.readbackBuffer.destroy(); } catch { /* cleanup */ }
      try { slot.resolveBuffer.destroy(); } catch { /* cleanup */ }
      try { slot.querySet.destroy(); } catch { /* cleanup */ }
    }
    return unavailableImplementation(checked.readbackSlots,
      'timestamp diagnostic resources unavailable: ' + (setupError instanceof Error ? setupError.message : String(setupError)));
  }

  let disposed = false;
  let lost = false;
  let nextToken = 1;
  void device.lost.then(() => { lost = true; }).catch(() => { lost = true; });

  const findSlot = (reservation: TerraPatchGiGpuDiagnosticsReservation): Slot => {
    const slot = slots[reservation.slotIndex];
    if (!slot || slot.token !== reservation.token || slot.frameIndex !== reservation.frameIndex) {
      throw new TerraPatchGiGpuDiagnosticsError('timestamp reservation is stale or does not belong to this collector');
    }
    return slot;
  };

  const free = (slot: Slot): void => {
    if (slot.readbackBuffer.mapState === 'mapped') {
      try { slot.readbackBuffer.unmap(); } catch { /* device loss */ }
    }
    slot.state = 'free';
    slot.frameIndex = -1;
    slot.staleReported = false;
    slot.result = undefined;
  };

  return {
    enabled: true,
    readbackSlots: slots.length,
    reserve(frameIndex) {
      if (disposed) return { status: 'unavailable', reason: 'timestamp diagnostics are disposed' };
      if (lost) return { status: 'unavailable', reason: 'device was lost' };
      if (!Number.isSafeInteger(frameIndex) || frameIndex < 0) {
        throw new TerraPatchGiGpuDiagnosticsError('frameIndex must be a nonnegative safe integer');
      }
      const index = slots.findIndex(slot => slot.state === 'free');
      if (index < 0) return { status: 'dropped', reason: 'timestamp readback ring is full' };
      const slot = slots[index]!;
      const token = nextToken++;
      slot.state = 'reserved';
      slot.token = token;
      slot.frameIndex = frameIndex;
      slot.staleReported = false;
      slot.result = undefined;
      return Object.freeze({ frameIndex, slotIndex: index, token });
    },
    timestampWrites(reservation, passIndex) {
      if (disposed) throw new TerraPatchGiGpuDiagnosticsError('timestamp diagnostics are disposed');
      const slot = findSlot(reservation);
      if (slot.state !== 'reserved' || !Number.isSafeInteger(passIndex) ||
          passIndex < 0 || passIndex >= TERRA_PATCH_GI_GPU_DIAGNOSTIC_PASS_LABELS.length) {
        throw new TerraPatchGiGpuDiagnosticsError('timestamp pass index is outside the reserved frame');
      }
      return {
        querySet: slot.querySet,
        beginningOfPassWriteIndex: passIndex * 2,
        endOfPassWriteIndex: passIndex * 2 + 1,
      };
    },
    encodeResolve(reservation, encoder) {
      if (disposed) throw new TerraPatchGiGpuDiagnosticsError('timestamp diagnostics are disposed');
      const slot = findSlot(reservation);
      if (slot.state !== 'reserved') throw new TerraPatchGiGpuDiagnosticsError('timestamp reservation was already submitted');
      encoder.resolveQuerySet(slot.querySet, 0, QUERY_COUNT, slot.resolveBuffer, 0);
      encoder.copyBufferToBuffer(slot.resolveBuffer, 0, slot.readbackBuffer, 0, SLOT_BYTES);
    },
    submitted(reservation) {
      const slot = findSlot(reservation);
      if (slot.state !== 'reserved') throw new TerraPatchGiGpuDiagnosticsError('timestamp reservation was already submitted');
      if (disposed || lost) {
        free(slot);
        return;
      }
      slot.state = 'mapping';
      const unavailable = (error: unknown): void => {
        if (disposed || lost) {
          free(slot);
          return;
        }
        slot.result = {
          status: 'unavailable',
          frameIndex: slot.frameIndex,
          reason: 'timestamp readback failed: ' + (error instanceof Error ? error.message : String(error)),
        };
        slot.state = 'ready';
      };
      try {
        void slot.readbackBuffer.mapAsync(GPUMapMode.READ, 0, SLOT_BYTES).then(() => {
          if (disposed || lost) {
            free(slot);
            return;
          }
          const ticks = new BigUint64Array(slot.readbackBuffer.getMappedRange(0, SLOT_BYTES));
          const passes: { label: typeof TERRA_PATCH_GI_GPU_DIAGNOSTIC_PASS_LABELS[number]; durationNanoseconds: number }[] = [];
          for (let passIndex = 0; passIndex < TERRA_PATCH_GI_GPU_DIAGNOSTIC_PASS_LABELS.length; passIndex += 1) {
            const start = ticks[passIndex * 2]!;
            const end = ticks[passIndex * 2 + 1]!;
            if (end < start || end - start > BigInt(Number.MAX_SAFE_INTEGER)) {
              slot.result = {
                status: 'unavailable',
                frameIndex: slot.frameIndex,
                reason: 'timestamp wrapped, reset, or exceeded safe nanosecond precision',
              };
              slot.readbackBuffer.unmap();
              slot.state = 'ready';
              return;
            }
            passes.push(Object.freeze({
              label: TERRA_PATCH_GI_GPU_DIAGNOSTIC_PASS_LABELS[passIndex]!,
              durationNanoseconds: Number(end - start),
            }));
          }
          slot.result = Object.freeze({
            status: 'available',
            frameIndex: slot.frameIndex,
            unit: 'nanoseconds',
            passes: Object.freeze(passes),
          });
          slot.readbackBuffer.unmap();
          slot.state = 'ready';
        }).catch(unavailable);
      } catch (error) {
        unavailable(error);
      }
    },
    cancel(reservation) {
      const slot = findSlot(reservation);
      if (slot.state === 'reserved') free(slot);
    },
    poll(currentFrameIndex) {
      if (!Number.isSafeInteger(currentFrameIndex) || currentFrameIndex < 0) {
        throw new TerraPatchGiGpuDiagnosticsError('currentFrameIndex must be a nonnegative safe integer');
      }
      const results: TerraPatchGiGpuDiagnosticsPollResult[] = [];
      for (const slot of slots) {
        if (slot.state === 'free' || slot.state === 'reserved') continue;
        if (lost && slot.state === 'mapping' && !slot.staleReported) {
          results.push(Object.freeze({
            status: 'unavailable',
            frameIndex: slot.frameIndex,
            reason: 'device was lost during timestamp readback',
          }));
          slot.staleReported = true;
          continue;
        }
        const ageFrames = currentFrameIndex - slot.frameIndex;
        if (ageFrames > checked.maxAgeFrames && !slot.staleReported) {
          results.push(Object.freeze({ status: 'stale', frameIndex: slot.frameIndex, ageFrames }));
          slot.staleReported = true;
          if (slot.state === 'ready') free(slot);
          continue;
        }
        if (slot.state === 'ready') {
          if (slot.staleReported) {
            free(slot);
            continue;
          }
          if (slot.result) results.push(slot.result);
          free(slot);
        }
      }
      return results;
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      for (const slot of slots) {
        try { if (slot.readbackBuffer.mapState === 'mapped') slot.readbackBuffer.unmap(); } catch { /* cleanup */ }
        try { slot.readbackBuffer.destroy(); } catch { /* cleanup */ }
        try { slot.resolveBuffer.destroy(); } catch { /* cleanup */ }
        try { slot.querySet.destroy(); } catch { /* cleanup */ }
      }
    },
  };
}
