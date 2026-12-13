/**
 * Bounded controller for ping-pong history used by the standalone TAA-like resolve.
 * Not a production TAA system; no quality or performance claims.
 *
 * It owns two RGBA history/output buffers, two depth buffers, and one uniform.
 * Inputs are borrowed. A returned output slot is overwritten every other
 * successful frame; enqueue its consumer before submitting the next two
 * controller frames. submitFrame queues its compute pass synchronously, keeping
 * parameter writes, history copies, and frame order on one GPU queue.
 * reset marks history invalid; resize builds a candidate pair, queue-fences,
 * swaps atomically, and resets history. Each set is capped at 40 MiB; a resize
 * can transiently retain active plus candidate storage up to 80 MiB. Caller
 * currentDepth must have COPY_SRC. Input buffers must be distinct and must
 * belong to the same GPUDevice used to create this controller; that ownership
 * cannot be verified from the WebGPU buffer interface.
 */
import {
  TERRA_TAA_MAX_PIXELS,
  TERRA_TAA_PARAMS_BYTES,
  TERRA_TAA_RESOLVE_WGSL,
  TerraTaaResolveError,
  validateTerraTaaResolveOptions,
  type TerraTaaGpuLimits,
  type TerraTaaResolveOptions,
} from './taa-resolve.ts';

const STORAGE = 0x80;
const COPY_SRC = 0x04;
const COPY_DST = 0x08;
const UNIFORM = 0x40;
export const TERRA_TAA_HISTORY_MAX_SET_BYTES = TERRA_TAA_MAX_PIXELS * 40;

export type TerraTaaHistoryStatus = 'ready' | 'resizing' | 'device-lost' | 'disposed';

export interface TerraTaaHistoryControllerConfig {
  readonly width: number;
  readonly height: number;
  readonly historyWeight?: number;
  readonly relativeDepthThreshold?: number;
  readonly neighborhoodExpansion?: number;
}
export interface TerraTaaFrameBuffers {
  readonly currentColor: GPUBuffer;
  readonly currentDepth: GPUBuffer;
  readonly motion: GPUBuffer;
}
export interface TerraTaaHistoryFrameResult {
  readonly outputColor: GPUBuffer;
  readonly historyUsed: boolean;
  readonly frameIndex: number;
  readonly bypassed: boolean;
}
export interface TerraTaaHistoryGpuController {
  readonly status: TerraTaaHistoryStatus;
  readonly historyValid: boolean;
  readonly width: number;
  readonly height: number;
  readonly ownedBytes: number;
  readonly error: unknown;
  submitFrame(buffers: TerraTaaFrameBuffers): TerraTaaHistoryFrameResult;
  reset(): void;
  resize(width: number, height: number): Promise<boolean>;
  dispose(): Promise<void>;
}
interface Slot { readonly color: GPUBuffer; readonly depth: GPUBuffer }
interface Resources {
  readonly width: number;
  readonly height: number;
  readonly pixels: number;
  readonly slots: readonly [Slot, Slot];
}
interface LossCell { lost: boolean; disposed: boolean; resources?: Resources; pending?: Resources; params?: GPUBuffer }

function releaseResources(resources: Resources | undefined): void {
  if (!resources) return;
  for (const slot of resources.slots) {
    try { slot.color.destroy(); } catch { /* loss/already destroyed */ }
    try { slot.depth.destroy(); } catch { /* loss/already destroyed */ }
  }
}
function watchLoss(lost: Promise<GPUDeviceLostInfo>, cell: LossCell): void {
  void lost.then(() => {
    cell.lost = true;
    releaseResources(cell.resources);
    cell.resources = undefined;
    releaseResources(cell.pending);
    cell.pending = undefined;
    try { cell.params?.destroy(); } catch { /* device loss */ }
    cell.params = undefined;
  });
}
function validateConfig(config: TerraTaaHistoryControllerConfig, limits: TerraTaaGpuLimits) {
  const options: TerraTaaResolveOptions = {
    width: config.width, height: config.height,
    historyWidth: config.width, historyHeight: config.height, historyValid: false,
    historyWeight: config.historyWeight,
    relativeDepthThreshold: config.relativeDepthThreshold,
    neighborhoodExpansion: config.neighborhoodExpansion,
  };
  const resolved = validateTerraTaaResolveOptions(options);
  for (const [name, value] of Object.entries(limits)) {
    if (!Number.isSafeInteger(value) || value < 1) throw new TerraTaaResolveError(name + ' must be a positive safe integer');
  }
  const slotBytes = resolved.pixelCount * 20;
  if (slotBytes * 2 > TERRA_TAA_HISTORY_MAX_SET_BYTES) {
    throw new TerraTaaResolveError('ping-pong history exceeds its 40-bytes-per-pixel owned-memory limit');
  }
  if (slotBytes > limits.maxBufferSize || slotBytes > limits.maxStorageBufferBindingSize) {
    throw new TerraTaaResolveError('history buffers exceed device buffer/storage binding limits');
  }
  if (Math.max(resolved.workgroupsX, resolved.workgroupsY) > limits.maxComputeWorkgroupsPerDimension) {
    throw new TerraTaaResolveError('dispatch exceeds maxComputeWorkgroupsPerDimension');
  }
  if (limits.maxStorageBuffersPerShaderStage < 6) {
    throw new TerraTaaResolveError('device must allow six storage buffers per compute stage');
  }
  if (limits.maxUniformBufferBindingSize < TERRA_TAA_PARAMS_BYTES) {
    throw new TerraTaaResolveError('TAA params exceed maxUniformBufferBindingSize');
  }
  return resolved;
}

async function makeResources(
  device: GPUDevice,
  width: number,
  height: number,
  limits: TerraTaaGpuLimits,
  onCandidate?: (resources: Resources | undefined) => void,
): Promise<Resources> {
  const valid = validateConfig({ width, height }, limits);
  const colors: GPUBuffer[] = [];
  const depths: GPUBuffer[] = [];
  let opened = 0;
  let operationError: unknown;
  try {
    device.pushErrorScope('validation'); opened++;
    device.pushErrorScope('out-of-memory'); opened++;
    for (let i = 0; i < 2; i++) {
      colors.push(device.createBuffer({
        label: 'TAA history color ' + i, size: valid.pixelCount * 16, usage: STORAGE | COPY_SRC,
      }));
      depths.push(device.createBuffer({
        label: 'TAA history depth ' + i, size: valid.pixelCount * 4, usage: STORAGE | COPY_DST,
      }));
    }
  } catch (error) {
    operationError = error;
  }
  const candidate: Resources | undefined = operationError === undefined && colors.length === 2 && depths.length === 2
    ? {
        width, height, pixels: valid.pixelCount,
        slots: [
          { color: colors[0]!, depth: depths[0]! },
          { color: colors[1]!, depth: depths[1]! },
        ],
      }
    : undefined;
  if (candidate) onCandidate?.(candidate);

  const pops: Promise<GPUError | null>[] = [];
  while (opened) {
    opened--;
    try { pops.push(device.popErrorScope()); } catch (error) { pops.push(Promise.reject(error)); }
  }
  const errors: unknown[] = [];
  for (const result of await Promise.allSettled(pops)) {
    if (result.status === 'rejected') errors.push(result.reason);
    else if (result.value) errors.push(result.value);
  }
  if (operationError !== undefined || errors.length || !candidate) {
    for (const buffer of colors) { try { buffer.destroy(); } catch { /* cleanup */ } }
    for (const buffer of depths) { try { buffer.destroy(); } catch { /* cleanup */ } }
    if (candidate) onCandidate?.(undefined);
    const causes = [...(operationError === undefined ? [] : [operationError]), ...errors];
    throw new Error('TAA history allocation failed: ' + causes.map(e => e instanceof Error ? e.message : String(e)).join('; '), { cause: causes[0] });
  }
  return candidate;
}

class Controller implements TerraTaaHistoryGpuController {
  private validHistory = false;
  private writeIndex = 0;
  private disposed = false;
  private fence = false;
  private generation = 0;
  private frame = 0;
  private failure: unknown;
  private resizeQueue: Promise<void> = Promise.resolve();
  private disposePromise: Promise<void> | undefined;

  private constructor(
    private readonly device: GPUDevice,
    private readonly limits: TerraTaaGpuLimits,
    private readonly cell: LossCell,
    private resources: Resources,
    private readonly pipeline: GPUComputePipeline,
    private readonly params: GPUBuffer,
    private readonly weight: number,
    private readonly depthThreshold: number,
    private readonly expansion: number,
  ) { cell.resources = resources; }

  static async create(device: GPUDevice, config: TerraTaaHistoryControllerConfig): Promise<Controller> {
    const limits: TerraTaaGpuLimits = {
      maxBufferSize: device.limits.maxBufferSize,
      maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
      maxUniformBufferBindingSize: device.limits.maxUniformBufferBindingSize,
      maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
      maxStorageBuffersPerShaderStage: device.limits.maxStorageBuffersPerShaderStage,
    };
    const values = validateConfig(config, limits);
    const cell: LossCell = { lost: false, disposed: false };
    watchLoss(device.lost, cell);
    let resources: Resources | undefined;
    let params: GPUBuffer | undefined;
    try {
      resources = await makeResources(device, config.width, config.height, limits);
      if (cell.lost) throw new Error('device lost during TAA history allocation');
      const module = device.createShaderModule({ label: 'TAA resolve', code: TERRA_TAA_RESOLVE_WGSL });
      const info = await module.getCompilationInfo();
      const diagnostics = info.messages.filter(message => message.type === 'error');
      if (diagnostics.length) throw new Error('TAA WGSL compilation failed: ' + diagnostics.map(x => x.message).join('; '));

      let opened = 0;
      let operationError: unknown;
      let pipeline: GPUComputePipeline | undefined;
      try {
        device.pushErrorScope('validation'); opened++;
        device.pushErrorScope('out-of-memory'); opened++;
        pipeline = device.createComputePipeline({
          label: 'TAA resolve pipeline',
          layout: 'auto',
          compute: { module, entryPoint: 'main' },
        });
        params = device.createBuffer({
          label: 'TAA resolve parameters', size: TERRA_TAA_PARAMS_BYTES, usage: UNIFORM | COPY_DST,
        });
      } catch (error) { operationError = error; }
      const pops: Promise<GPUError | null>[] = [];
      while (opened) {
        opened--;
        try { pops.push(device.popErrorScope()); } catch (error) { pops.push(Promise.reject(error)); }
      }
      const errors: unknown[] = [];
      for (const result of await Promise.allSettled(pops)) {
        if (result.status === 'rejected') errors.push(result.reason);
        else if (result.value) errors.push(result.value);
      }
      if (operationError !== undefined || errors.length || !pipeline || !params) {
        const causes = [...(operationError === undefined ? [] : [operationError]), ...errors];
        throw new Error('TAA pipeline setup failed: ' + causes.map(e => e instanceof Error ? e.message : String(e)).join('; '), { cause: causes[0] });
      }
      if (cell.lost) throw new Error('device lost during TAA pipeline setup');
      cell.params = params;
      return new Controller(
        device, limits, cell, resources, pipeline, params,
        values.historyWeight, values.relativeDepthThreshold, values.neighborhoodExpansion,
      );
    } catch (error) {
      releaseResources(resources);
      try { params?.destroy(); } catch { /* cleanup */ }
      throw error;
    }
  }

  get status(): TerraTaaHistoryStatus {
    if (this.disposed || this.cell.disposed) return 'disposed';
    if (this.cell.lost) return 'device-lost';
    return this.fence ? 'resizing' : 'ready';
  }
  get historyValid(): boolean { return this.validHistory && this.status === 'ready'; }
  get width(): number { return this.resources.width; }
  get height(): number { return this.resources.height; }
  /** Active and allocated candidate history storage; borrowed frame buffers are excluded. */
  get ownedBytes(): number {
    return ((this.cell.resources?.pixels ?? 0) + (this.cell.pending?.pixels ?? 0)) * 40;
  }
  get error(): unknown { return this.failure; }

  submitFrame(input: TerraTaaFrameBuffers): TerraTaaHistoryFrameResult {
    const frameIndex = this.frame++;
    if (this.status !== 'ready') {
      return Object.freeze({ outputColor: input.currentColor, historyUsed: false, frameIndex, bypassed: true });
    }
    try {
      this.validateInputs(input);
      const writeIndex = this.writeIndex;
      const readIndex = 1 - writeIndex;
      const previous = this.resources.slots[readIndex]!;
      const next = this.resources.slots[writeIndex]!;
      const bindGroup = this.device.createBindGroup({
        label: 'TAA frame ' + frameIndex,
        layout: this.pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: input.currentColor, size: this.resources.pixels * 16 } },
          { binding: 1, resource: { buffer: input.currentDepth, size: this.resources.pixels * 4 } },
          { binding: 2, resource: { buffer: input.motion, size: this.resources.pixels * 8 } },
          { binding: 3, resource: { buffer: previous.color, size: this.resources.pixels * 16 } },
          { binding: 4, resource: { buffer: previous.depth, size: this.resources.pixels * 4 } },
          { binding: 5, resource: { buffer: next.color, size: this.resources.pixels * 16 } },
          { binding: 6, resource: { buffer: this.params, size: TERRA_TAA_PARAMS_BYTES } },
        ],
      });
      const bytes = new ArrayBuffer(TERRA_TAA_PARAMS_BYTES);
      const view = new DataView(bytes);
      view.setUint32(0, this.resources.width, true);
      view.setUint32(4, this.resources.height, true);
      view.setUint32(8, this.resources.width, true);
      view.setUint32(12, this.resources.height, true);
      const usedHistory = this.validHistory;
      view.setUint32(16, usedHistory ? 1 : 0, true);
      view.setFloat32(20, this.weight, true);
      view.setFloat32(24, this.depthThreshold, true);
      view.setFloat32(28, this.expansion, true);
      this.device.queue.writeBuffer(this.params, 0, new Uint8Array(bytes));
      const encoder = this.device.createCommandEncoder({ label: 'TAA frame ' + frameIndex });
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(Math.ceil(this.resources.width / 8), Math.ceil(this.resources.height / 8));
      pass.end();
      encoder.copyBufferToBuffer(input.currentDepth, 0, next.depth, 0, this.resources.pixels * 4);
      this.device.queue.submit([encoder.finish()]);
      this.writeIndex = readIndex;
      this.validHistory = true;
      this.failure = undefined;
      return Object.freeze({ outputColor: next.color, historyUsed: usedHistory, frameIndex, bypassed: false });
    } catch (error) {
      this.validHistory = false;
      this.failure = error;
      return Object.freeze({ outputColor: input.currentColor, historyUsed: false, frameIndex, bypassed: true });
    }
  }

  reset(): void {
    if (this.status === 'disposed') throw new Error('TAA history controller is disposed');
    this.validHistory = false;
  }

  resize(width: number, height: number): Promise<boolean> {
    if (this.status === 'disposed') return Promise.reject(new Error('TAA history controller is disposed'));
    if (this.cell.lost) return Promise.resolve(false);
    const token = ++this.generation;
    const operation = this.resizeQueue.then(
      () => this.resizeInternal(token, width, height),
      () => this.resizeInternal(token, width, height),
    );
    this.resizeQueue = operation.then(() => undefined, () => undefined);
    return operation;
  }

  private async resizeInternal(token: number, width: number, height: number): Promise<boolean> {
    if (!this.isCurrent(token)) return false;
    try {
      validateConfig({
        width, height, historyWeight: this.weight,
        relativeDepthThreshold: this.depthThreshold, neighborhoodExpansion: this.expansion,
      }, this.limits);
    } catch (error) {
      if (this.isCurrent(token)) this.failure = error;
      return false;
    }
    if (width === this.resources.width && height === this.resources.height) {
      this.validHistory = false;
      this.failure = undefined;
      return true;
    }
    let candidate: Resources;
    try {
      candidate = await makeResources(this.device, width, height, this.limits, value => {
        this.cell.pending = value;
      });
    } catch (error) {
      this.cell.pending = undefined;
      if (this.isCurrent(token)) this.failure = error;
      return false;
    }
    if (!this.isCurrent(token)) {
      releaseResources(candidate);
      if (this.cell.pending === candidate) this.cell.pending = undefined;
      return false;
    }

    this.fence = true;
    try { await this.device.queue.onSubmittedWorkDone(); }
    catch (error) {
      releaseResources(candidate);
      if (this.cell.pending === candidate) this.cell.pending = undefined;
      this.fence = false;
      if (this.isCurrent(token)) this.failure = error;
      return false;
    }
    if (!this.isCurrent(token)) {
      releaseResources(candidate);
      if (this.cell.pending === candidate) this.cell.pending = undefined;
      this.fence = false;
      return false;
    }
    const old = this.resources;
    this.resources = candidate;
    this.cell.resources = candidate;
    if (this.cell.pending === candidate) this.cell.pending = undefined;
    this.writeIndex = 0;
    this.validHistory = false;
    this.fence = false;
    this.failure = undefined;
    releaseResources(old);
    return true;
  }

  dispose(): Promise<void> {
    if (this.disposePromise) return this.disposePromise;
    if (this.cell.disposed) return Promise.resolve();
    this.disposed = true;
    this.cell.disposed = true;
    this.generation++;
    this.validHistory = false;
    this.disposePromise = (async () => {
      try { await this.resizeQueue; } catch { /* resize failure is reported separately */ }
      try { await this.device.queue.onSubmittedWorkDone(); } catch { /* still release on loss */ }
      releaseResources(this.resources);
      releaseResources(this.cell.pending);
      this.cell.pending = undefined;
      this.cell.resources = undefined;
      try { this.params.destroy(); } catch { /* cleanup */ }
      this.cell.params = undefined;
    })();
    return this.disposePromise;
  }

  private validateInputs(input: TerraTaaFrameBuffers): void {
    if (input === null || typeof input !== 'object') throw new TerraTaaResolveError('frame buffers must be an object');
    const needs: readonly [keyof TerraTaaFrameBuffers, number, number][] = [
      ['currentColor', this.resources.pixels * 16, STORAGE],
      ['currentDepth', this.resources.pixels * 4, STORAGE | COPY_SRC],
      ['motion', this.resources.pixels * 8, STORAGE],
    ];
    if (input.currentColor === input.currentDepth ||
        input.currentColor === input.motion ||
        input.currentDepth === input.motion) {
      throw new TerraTaaResolveError('currentColor, currentDepth, and motion must be distinct GPU buffers');
    }
    for (const slot of this.resources.slots) {
      if (input.currentColor === slot.color || input.currentDepth === slot.depth ||
          input.motion === slot.color || input.motion === slot.depth ||
          input.currentColor === slot.depth || input.currentDepth === slot.color) {
        throw new TerraTaaResolveError('frame inputs must not alias controller-owned history/output buffers');
      }
    }
    for (const [name, bytes, usage] of needs) {
      const buffer = input[name];
      if (!buffer || !Number.isSafeInteger(buffer.size) || buffer.size < bytes) {
        throw new TerraTaaResolveError(name + ' must contain at least ' + bytes + ' bytes');
      }
      if ((buffer.usage & usage) !== usage) throw new TerraTaaResolveError(name + ' lacks required STORAGE/COPY_SRC usage');
      if (bytes > this.limits.maxBufferSize || bytes > this.limits.maxStorageBufferBindingSize) {
        throw new TerraTaaResolveError(name + ' exceeds device buffer/storage binding limits');
      }
    }
  }

  private isCurrent(token: number): boolean {
    return !this.disposed && !this.cell.disposed && !this.cell.lost && token === this.generation;
  }
}

export async function createTerraTaaHistoryGpuController(
  device: GPUDevice,
  config: TerraTaaHistoryControllerConfig,
): Promise<TerraTaaHistoryGpuController> {
  return Controller.create(device, config);
}
