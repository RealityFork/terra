import {
  createTerraTemporalGpuPass,
  type TerraTemporalGpuBuffers,
  type TerraTemporalGpuPass,
} from './gi-temporal-accumulation-gpu.ts';
import type { TerraTemporalAccumulationOptions } from './gi-temporal-accumulation.ts';

const STORAGE = 0x80;
const COPY_SRC = 0x04;
const COPY_DST = 0x08;

export type TerraTemporalHistoryCurrentBuffers = Pick<
  TerraTemporalGpuBuffers,
  'currentRadiance' | 'currentDepth' | 'currentNormals' | 'historyUv'
>;

export interface TerraTemporalHistoryGpuConfig {
  readonly width: number;
  readonly height: number;
  /** Caller-owned current-frame buffers. Keep alive until dispose() resolves. */
  readonly buffers: TerraTemporalHistoryCurrentBuffers;
  readonly options?: TerraTemporalAccumulationOptions;
}

interface HistoryBank {
  readonly radiance: GPUBuffer;
  readonly depth: GPUBuffer;
  readonly normals: GPUBuffer;
}

interface GpuState {
  readonly banks: readonly [HistoryBank, HistoryBank];
  readonly passes: readonly [TerraTemporalGpuPass, TerraTemporalGpuPass];
  readonly radianceBytes: number;
  readonly depthBytes: number;
  readonly normalsBytes: number;
}

export class TerraTemporalHistoryGpuError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'TerraTemporalHistoryGpuError';
  }
}

function validateConfig(config: TerraTemporalHistoryGpuConfig): void {
  if (!config || typeof config !== 'object') throw new TerraTemporalHistoryGpuError('config must be an object');
  if (!Number.isSafeInteger(config.width) || config.width < 1 ||
      !Number.isSafeInteger(config.height) || config.height < 1) {
    throw new TerraTemporalHistoryGpuError('width and height must be positive safe integers');
  }
  const pixels = config.width * config.height;
  if (!Number.isSafeInteger(pixels) || pixels > 4_194_304) {
    throw new TerraTemporalHistoryGpuError('pixel count exceeds 4194304');
  }
  const required: readonly [keyof TerraTemporalHistoryCurrentBuffers, number, number][] = [
    ['currentRadiance', pixels * 16, STORAGE],
    ['currentDepth', pixels * 4, STORAGE | COPY_SRC],
    ['currentNormals', pixels * 16, STORAGE | COPY_SRC],
    ['historyUv', pixels * 8, STORAGE],
  ];
  for (const [name, size, usage] of required) {
    const buffer = config.buffers?.[name];
    if (!buffer || !Number.isSafeInteger(buffer.size) || buffer.size < size) {
      throw new TerraTemporalHistoryGpuError(name + ' must contain at least ' + size + ' bytes');
    }
    if ((buffer.usage & usage) !== usage) {
      const requiredUsage = (usage & COPY_SRC) !== 0 ? 'STORAGE and COPY_SRC' : 'STORAGE';
      throw new TerraTemporalHistoryGpuError(name + ' must have ' + requiredUsage + ' usage');
    }
  }
}

async function makeBank(device: GPUDevice, width: number, height: number, suffix: string): Promise<HistoryBank> {
  const pixels = width * height;
  const created: GPUBuffer[] = [];
  let validationScope = false;
  let memoryScope = false;
  let result: HistoryBank | undefined;
  let operationError: unknown;
  try {
    device.pushErrorScope('out-of-memory');
    memoryScope = true;
    device.pushErrorScope('validation');
    validationScope = true;
    const radiance = device.createBuffer({
      label: 'Terra temporal history ' + suffix + ' radiance',
      size: pixels * 16,
      usage: STORAGE | COPY_DST,
    });
    created.push(radiance);
    const depth = device.createBuffer({
      label: 'Terra temporal history ' + suffix + ' depth',
      size: pixels * 4,
      usage: STORAGE | COPY_DST,
    });
    created.push(depth);
    const normals = device.createBuffer({
      label: 'Terra temporal history ' + suffix + ' normals',
      size: pixels * 16,
      usage: STORAGE | COPY_DST,
    });
    created.push(normals);
    result = { radiance, depth, normals };
  } catch (error) {
    operationError = error;
  }

  const failures: unknown[] = [];
  const pendingScopes: Promise<GPUError | null>[] = [];
  if (validationScope) {
    try { pendingScopes.push(device.popErrorScope()); } catch (error) { failures.push(error); }
  }
  if (memoryScope) {
    try { pendingScopes.push(device.popErrorScope()); } catch (error) { failures.push(error); }
  }
  for (const result of await Promise.allSettled(pendingScopes)) {
    if (result.status === 'rejected') failures.push(result.reason);
    else if (result.value) failures.push(result.value);
  }
  if (operationError !== undefined || failures.length || !result) {
    for (const buffer of created) { try { buffer.destroy(); } catch { /* preserve setup failure */ } }
    const detail = failures.map((error) => error instanceof Error ? error.message : String(error)).join('; ');
    throw new TerraTemporalHistoryGpuError(
      'could not allocate temporal history bank' + (detail ? ': ' + detail : ''),
      { cause: operationError ?? failures[0] },
    );
  }
  return result;
}

async function createState(device: GPUDevice, config: TerraTemporalHistoryGpuConfig): Promise<GpuState> {
  validateConfig(config);
  const pixels = config.width * config.height;
  const banks: HistoryBank[] = [];
  const passes: TerraTemporalGpuPass[] = [];
  try {
    banks.push(await makeBank(device, config.width, config.height, 'A'));
    banks.push(await makeBank(device, config.width, config.height, 'B'));
    const makePassConfig = (bank: HistoryBank) => ({
      width: config.width,
      height: config.height,
      historyWidth: config.width,
      historyHeight: config.height,
      buffers: {
        currentRadiance: config.buffers.currentRadiance,
        currentDepth: config.buffers.currentDepth,
        currentNormals: config.buffers.currentNormals,
        historyRadiance: bank.radiance,
        historyDepth: bank.depth,
        historyNormals: bank.normals,
        historyUv: config.buffers.historyUv,
      },
      options: config.options,
      historyValid: false,
    });
    passes.push(await createTerraTemporalGpuPass(device, makePassConfig(banks[0]!)));
    passes.push(await createTerraTemporalGpuPass(device, makePassConfig(banks[1]!)));
    return {
      banks: [banks[0]!, banks[1]!],
      passes: [passes[0]!, passes[1]!],
      radianceBytes: pixels * 16,
      depthBytes: pixels * 4,
      normalsBytes: pixels * 16,
    };
  } catch (error) {
    for (const pass of passes) { try { pass.dispose(); } catch { /* preserve setup failure */ } }
    for (const bank of banks) {
      for (const buffer of [bank.radiance, bank.depth, bank.normals]) {
        try { buffer.destroy(); } catch { /* preserve setup failure */ }
      }
    }
    throw error instanceof TerraTemporalHistoryGpuError
      ? error
      : new TerraTemporalHistoryGpuError(
        'could not create temporal history GPU state: ' + (error instanceof Error ? error.message : String(error)),
        { cause: error },
      );
  }
}

function destroyState(state: GpuState): void {
  const failures: string[] = [];
  for (const pass of state.passes) {
    try { pass.dispose(); } catch (error) {
      failures.push(error instanceof Error ? error.message : String(error));
    }
  }
  for (const bank of state.banks) {
    for (const buffer of [bank.radiance, bank.depth, bank.normals]) {
      try { buffer.destroy(); } catch (error) {
        failures.push(error instanceof Error ? error.message : String(error));
      }
    }
  }
  if (failures.length) throw new TerraTemporalHistoryGpuError('temporal history cleanup failed: ' + failures.join('; '));
}

/**
 * GPU-resident temporal history ping-pong. Each submitFrame() records the filter
 * and copies filtered radiance plus current depth/normals into the other history
 * bank, then submits that command buffer. No history is uploaded or read back.
 *
 * Caller owns the current buffers. They must be STORAGE; currentDepth and
 * currentNormals also need COPY_SRC because they are copied into history, and
 * all must stay alive until dispose() resolves. Caller-written current data and motion UV must be queued
 * before submitFrame(). History UV maps current pixels into the previous frame.
 * Only normalized history UVs are supplied; reprojection/validation quality is
 * determined by the caller's motion data and the underlying depth/normal test.
 *
 * submitFrame calls must be serialized in queue order. The returned output buffer
 * is helper-owned, alternates between two pass-owned buffers, and is overwritten
 * when the same pass is submitted again (every other frame). Enqueue any GPU
 * consumer before that buffer's next use; do not destroy it.
 * reset() drops validity without clearing allocations. resize() rebuilds resources
 * for the new extent, invalidates earlier returned output buffers, and resets
 * history. Dispose only after the last returned output is no longer needed. Cross-device and externally destroyed buffer use
 * cannot be detected reliably by this wrapper.
 */
export interface TerraTemporalHistoryGpu {
  readonly width: number;
  readonly height: number;
  readonly historyValid: boolean;
  readonly available: boolean;
  /** Submits one filter+history-copy command buffer and returns its GPU output. */
  submitFrame(options?: TerraTemporalAccumulationOptions): GPUBuffer;
  /** The next frame will ignore prior history; no buffer clear or readback. */
  reset(): void;
  /** Recreates ping-pong resources after queued work drains and resets history. */
  resize(config: TerraTemporalHistoryGpuConfig): Promise<void>;
  /** Stops use, waits queued work, then destroys helper-owned resources. */
  dispose(): Promise<void>;
}

export async function createTerraTemporalHistoryGpu(
  device: GPUDevice,
  config: TerraTemporalHistoryGpuConfig,
): Promise<TerraTemporalHistoryGpu> {
  validateConfig(config);
  let state = await createState(device, config);
  let currentConfig = config;
  let options = config.options ?? {};
  let activeBank = 0;
  let historyValid = false;
  let disposed = false;
  let lost = false;
  let resizing = false;
  let resizeOperation: Promise<void> | undefined;
  let disposeOperation: Promise<void> | undefined;

  void device.lost.then(() => { lost = true; });

  const ensureAvailable = (): void => {
    if (disposed) throw new TerraTemporalHistoryGpuError('temporal history GPU helper is disposed');
    if (lost) throw new TerraTemporalHistoryGpuError('temporal history GPU helper is unavailable after device loss');
  };
  const resize = (nextConfig: TerraTemporalHistoryGpuConfig): Promise<void> => {
    ensureAvailable();
    if (resizing) return Promise.reject(new TerraTemporalHistoryGpuError('resize is already in progress'));
    validateConfig(nextConfig);
    resizing = true;
    const operation = (async () => {
      let replacement: GpuState | undefined;
      try {
        const nextState = await createState(device, nextConfig);
        replacement = nextState;
        if (disposed || lost) {
          destroyState(nextState);
          replacement = undefined;
          ensureAvailable();
        }
        await device.queue.onSubmittedWorkDone();
        if (disposed || lost) {
          destroyState(nextState);
          replacement = undefined;
          ensureAvailable();
        }
        const previous = state;
        state = nextState;
        replacement = undefined;
        currentConfig = nextConfig;
        options = nextConfig.options ?? {};
        activeBank = 0;
        historyValid = false;
        destroyState(previous);
      } catch (error) {
        if (replacement) { try { destroyState(replacement); } catch { /* preserve resize failure */ } }
        throw error instanceof TerraTemporalHistoryGpuError
          ? error
          : new TerraTemporalHistoryGpuError(
            'could not resize temporal history GPU helper: ' + (error instanceof Error ? error.message : String(error)),
            { cause: error },
          );
      } finally {
        resizing = false;
      }
    })();
    resizeOperation = operation;
    void operation.finally(() => {
      if (resizeOperation === operation) resizeOperation = undefined;
    }).catch(() => { /* original promise remains observable */ });
    return operation;
  };
  const dispose = (): Promise<void> => {
    if (disposeOperation) return disposeOperation;
    disposed = true;
    disposeOperation = (async () => {
      try { await resizeOperation; } catch { /* teardown continues after a failed resize */ }
      try { await device.queue.onSubmittedWorkDone(); } catch { /* device loss still requires cleanup */ }
      const toDestroy = state;
      state = undefined as unknown as GpuState;
      destroyState(toDestroy);
    })();
    return disposeOperation;
  };

  return {
    get width() { return currentConfig.width; },
    get height() { return currentConfig.height; },
    get historyValid() { return historyValid; },
    get available() { return !disposed && !lost; },
    submitFrame(nextOptions): GPUBuffer {
      ensureAvailable();
      if (resizing) throw new TerraTemporalHistoryGpuError('cannot submit while resize is in progress');
      const pass = state.passes[activeBank]!;
      const selectedOptions = nextOptions ?? options;
      pass.update(selectedOptions, historyValid);
      const encoder = device.createCommandEncoder({ label: 'Terra temporal history frame' });
      pass.encode(encoder);
      const writeBank = 1 - activeBank;
      const source = pass.outputBuffer;
      const target = state.banks[writeBank]!;
      encoder.copyBufferToBuffer(source, 0, target.radiance, 0, state.radianceBytes);
      encoder.copyBufferToBuffer(currentConfig.buffers.currentDepth, 0, target.depth, 0, state.depthBytes);
      encoder.copyBufferToBuffer(currentConfig.buffers.currentNormals, 0, target.normals, 0, state.normalsBytes);
      try {
        device.queue.submit([encoder.finish()]);
      } catch (error) {
        historyValid = false;
        throw new TerraTemporalHistoryGpuError(
          'could not submit temporal history frame: ' + (error instanceof Error ? error.message : String(error)),
          { cause: error },
        );
      }
      activeBank = writeBank;
      historyValid = true;
      options = selectedOptions;
      return source;
    },
    reset(): void {
      ensureAvailable();
      if (resizing) throw new TerraTemporalHistoryGpuError('cannot reset while resize is in progress');
      activeBank = 0;
      historyValid = false;
    },
    resize,
    dispose,
  };
}
