/**
 * Opt-in WebGPU pass timestamp collection.
 *
 * This reports GPU timestamp deltas in nanoseconds for passes that were encoded
 * with returned timestampWrites. It does not measure CPU frame time, present
 * latency, or FPS. WebGPU adapters expose timestamp-query only when the feature
 * is supported; applications must request it when creating the device. When
 * the feature is absent or disabled this API reports unavailable (N/A).
 *
 * A fixed query budget bounds work and storage. resolveAndReadAsync appends
 * query resolve/copy commands, submits the supplied encoder, and asynchronously
 * maps a staging buffer. Do not await this in a frame-critical path.
 */
export type GpuTimingStatus = 'supported' | 'unavailable' | 'lost' | 'disposed';

export interface GpuTimingOptions {
  /** Maximum timestamped passes per resolve/readback batch. Defaults to 16. */
  readonly maxPasses?: number;
}

export interface GpuPassTiming {
  readonly label: string;
  readonly durationNanoseconds: number;
}

export type GpuTimingResult =
  | { readonly status: 'available'; readonly unit: 'nanoseconds'; readonly passes: readonly GpuPassTiming[] }
  | { readonly status: 'unavailable'; readonly reason: string };

export interface GpuTimingProfiler {
  readonly status: GpuTimingStatus;
  readonly maxPasses: number;
  /** Reserve a timestamp pair for a pass. Returns undefined when unavailable or budget exhausted. */
  reservePass(label: string): GPURenderPassTimestampWrites | GPUComputePassTimestampWrites | undefined;
  /** Resolve the current batch, submit its encoder, and asynchronously map results. */
  resolveAndReadAsync(encoder: GPUCommandEncoder): Promise<GpuTimingResult>;
  /** Clear the current batch. Allowed only before it is submitted. */
  resetBatch(): void;
  dispose(): void;
}

export class GpuTimingError extends Error {
  constructor(message: string) { super(message); this.name = 'GpuTimingError'; }
}

const QUERY_RESOLVE = 0x0200;
const COPY_SRC = 0x04;
const COPY_DST = 0x08;
const MAP_READ = 0x01;

function validateMaxPasses(value: number | undefined): number {
  const maxPasses = value ?? 16;
  if (!Number.isSafeInteger(maxPasses) || maxPasses < 1 || maxPasses > 256) {
    throw new GpuTimingError('maxPasses must be a safe integer between 1 and 256');
  }
  return maxPasses;
}

class WebGpuTimestampProfiler implements GpuTimingProfiler {
  readonly maxPasses: number;
  private readonly querySet: GPUQuerySet;
  private readonly resolveBuffer: GPUBuffer;
  private readonly readBuffer: GPUBuffer;
  private readonly labels: string[] = [];
  private state: GpuTimingStatus = 'supported';
  private inFlight = false;
  private batchSubmitted = false;

  constructor(private readonly device: GPUDevice, maxPasses: number) {
    this.maxPasses = maxPasses;
    const querySet = device.createQuerySet({ type: 'timestamp', count: maxPasses * 2, label: 'Terra GPU timestamp queries' });
    const byteLength = maxPasses * 2 * 8;
    let resolveBuffer: GPUBuffer | undefined;
    let readBuffer: GPUBuffer | undefined;
    try {
      resolveBuffer = device.createBuffer({
        label: 'Terra GPU timestamp resolve buffer',
        size: byteLength,
        usage: QUERY_RESOLVE | COPY_SRC,
      });
      readBuffer = device.createBuffer({
        label: 'Terra GPU timestamp async readback buffer',
        size: byteLength,
        usage: COPY_DST | MAP_READ,
      });
    } catch (error) {
      readBuffer?.destroy();
      resolveBuffer?.destroy();
      querySet.destroy();
      throw error;
    }
    this.querySet = querySet;
    this.resolveBuffer = resolveBuffer;
    this.readBuffer = readBuffer;
    void device.lost.then(() => {
      if (this.state === 'supported') this.state = 'lost';
    }).catch(() => {
      if (this.state === 'supported') this.state = 'lost';
    });
  }

  get status(): GpuTimingStatus { return this.state; }

  reservePass(label: string): GPURenderPassTimestampWrites | GPUComputePassTimestampWrites | undefined {
    this.assertSupported('reserve timestamps');
    if (this.batchSubmitted) throw new GpuTimingError('timestamp batch has already been submitted; reset it before reserving more passes');
    if (typeof label !== 'string' || label.trim().length === 0) throw new GpuTimingError('pass label must be non-empty');
    if (this.labels.length >= this.maxPasses) return undefined;
    const index = this.labels.length;
    this.labels.push(label);
    return {
      querySet: this.querySet,
      beginningOfPassWriteIndex: index * 2,
      endOfPassWriteIndex: index * 2 + 1,
    };
  }

  async resolveAndReadAsync(encoder: GPUCommandEncoder): Promise<GpuTimingResult> {
    if (this.state === 'unavailable') return { status: 'unavailable', reason: 'timestamp-query is unavailable on this device' };
    if (this.state === 'lost') return { status: 'unavailable', reason: 'device was lost before timestamp readback' };
    if (this.state === 'disposed') return { status: 'unavailable', reason: 'timestamp profiler is disposed' };
    if (this.inFlight) throw new GpuTimingError('timestamp readback is already in flight');
    if (this.batchSubmitted) throw new GpuTimingError('timestamp batch has already been submitted; reset it before resolving again');
    if (this.labels.length === 0) return { status: 'available', unit: 'nanoseconds', passes: [] };

    this.inFlight = true;
    this.batchSubmitted = true;
    const queryCount = this.labels.length * 2;
    const byteLength = queryCount * 8;
    let errorScopeOpen = false;
    try {
      this.device.pushErrorScope('validation');
      errorScopeOpen = true;
      encoder.resolveQuerySet(this.querySet, 0, queryCount, this.resolveBuffer, 0);
      encoder.copyBufferToBuffer(this.resolveBuffer, 0, this.readBuffer, 0, byteLength);
      const validationPromise = this.device.popErrorScope();
      errorScopeOpen = false;
      const validationError = await validationPromise;
      if (validationError) throw new GpuTimingError(`timestamp resolve validation failed: ${validationError.message}`);
      const unavailableBeforeSubmit = this.readbackUnavailableReason();
      if (unavailableBeforeSubmit !== undefined) return { status: 'unavailable', reason: unavailableBeforeSubmit };
      this.device.queue.submit([encoder.finish()]);
      await this.readBuffer.mapAsync(MAP_READ, 0, byteLength);
      const unavailableReason = this.readbackUnavailableReason();
      if (unavailableReason !== undefined) {
        if (this.readBuffer.mapState === 'mapped') this.readBuffer.unmap();
        return { status: 'unavailable', reason: unavailableReason };
      }
      const ticks = new BigUint64Array(this.readBuffer.getMappedRange(0, byteLength));
      const passes: GpuPassTiming[] = [];
      for (let index = 0; index < this.labels.length; index += 1) {
        const label = this.labels[index]!;
        const start = ticks[index * 2]!;
        const end = ticks[index * 2 + 1]!;
        if (end < start) {
          this.readBuffer.unmap();
          return { status: 'unavailable', reason: `timestamp reset or negative delta detected for "${label}"` };
        }
        const durationNanoseconds = Number(end - start);
        if (!Number.isSafeInteger(durationNanoseconds)) throw new GpuTimingError(`timestamp duration for "${label}" exceeds safe integer nanoseconds`);
        passes.push({ label, durationNanoseconds });
      }
      this.readBuffer.unmap();
      return { status: 'available', unit: 'nanoseconds', passes };
    } catch (error) {
      if (errorScopeOpen) {
        errorScopeOpen = false;
        try { await this.device.popErrorScope(); } catch { /* Preserve the original failure. */ }
      }
      if (this.readBuffer.mapState === 'mapped') this.readBuffer.unmap();
      const unavailableReason = this.readbackUnavailableReason();
      if (unavailableReason !== undefined) return { status: 'unavailable', reason: unavailableReason };
      throw error instanceof GpuTimingError ? error : new GpuTimingError(error instanceof Error ? error.message : String(error));
    } finally {
      this.inFlight = false;
    }
  }

  resetBatch(): void {
    this.assertSupported('reset timestamp batch');
    if (this.inFlight) throw new GpuTimingError('cannot reset while timestamp readback is in flight');
    this.labels.length = 0;
    this.batchSubmitted = false;
  }

  dispose(): void {
    if (this.state === 'disposed') return;
    this.state = 'disposed';
    this.querySet.destroy();
    this.resolveBuffer.destroy();
    this.readBuffer.destroy();
    this.labels.length = 0;
  }

  private readbackUnavailableReason(): string | undefined {
    if (this.state === 'lost') return 'device was lost during timestamp readback';
    if (this.state === 'disposed') return 'timestamp profiler was disposed during readback';
    return undefined;
  }

  private assertSupported(action: string): void {
    if (this.state !== 'supported') throw new GpuTimingError(`cannot ${action}: timestamp profiler is ${this.state}`);
  }
}

class UnavailableTimestampProfiler implements GpuTimingProfiler {
  readonly maxPasses: number;
  private disposed = false;

  constructor(maxPasses: number, private readonly reason: string) { this.maxPasses = maxPasses; }
  get status(): GpuTimingStatus { return this.disposed ? 'disposed' : 'unavailable'; }
  reservePass(_label: string): undefined { return undefined; }
  async resolveAndReadAsync(_encoder: GPUCommandEncoder): Promise<GpuTimingResult> {
    return { status: 'unavailable', reason: this.disposed ? 'timestamp profiler is disposed' : this.reason };
  }
  resetBatch(): void {
    if (this.disposed) throw new GpuTimingError('timestamp profiler is disposed');
  }
  dispose(): void { this.disposed = true; }
}

/** Create an opt-in timestamp profiler. A missing/disabled feature produces N/A without GPU allocations. */
export async function createGpuTimingProfiler(
  device: GPUDevice,
  options: GpuTimingOptions = {},
): Promise<GpuTimingProfiler> {
  const maxPasses = validateMaxPasses(options.maxPasses);
  if (!device.features.has('timestamp-query')) {
    return new UnavailableTimestampProfiler(maxPasses, 'timestamp-query feature is not enabled on this device');
  }
  device.pushErrorScope('out-of-memory');
  device.pushErrorScope('validation');
  let profiler: WebGpuTimestampProfiler | undefined;
  let constructionError: unknown;
  try {
    profiler = new WebGpuTimestampProfiler(device, maxPasses);
  } catch (error) {
    constructionError = error;
  }

  const validationResult = device.popErrorScope();
  const outOfMemoryResult = device.popErrorScope();
  let validationError: GPUError | null;
  let outOfMemoryError: GPUError | null;
  try {
    [validationError, outOfMemoryError] = await Promise.all([validationResult, outOfMemoryResult]);
  } catch (error) {
    profiler?.dispose();
    throw new GpuTimingError('failed to inspect timestamp resource creation: ' + (error instanceof Error ? error.message : String(error)));
  }

  if (constructionError !== undefined) {
    profiler?.dispose();
    throw constructionError instanceof GpuTimingError
      ? constructionError
      : new GpuTimingError('timestamp resource creation failed: ' + (constructionError instanceof Error ? constructionError.message : String(constructionError)));
  }
  const creationError = validationError ?? outOfMemoryError;
  if (creationError) {
    profiler?.dispose();
    throw new GpuTimingError('timestamp resource creation ' + (validationError ? 'validation' : 'out-of-memory') + ' failed: ' + creationError.message);
  }
  return profiler!;
}
