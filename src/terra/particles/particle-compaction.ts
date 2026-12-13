/** Standalone GPU experiment: compact active 48-byte particle slots for indirect instanced draws. */
const STORAGE = 0x80;
const COPY_SRC = 0x04;
const COPY_DST = 0x08;
const UNIFORM = 0x40;
const INDIRECT = 0x100;
const WORKGROUP_SIZE = 64;
const PARTICLE_BYTES = 48;
const DRAW_ARGS_BYTES = 16;

function observeParticleDeviceLoss(lost: Promise<GPUDeviceLostInfo>): () => boolean {
  let deviceLost = false;
  const markLost = (): void => { deviceLost = true; };
  void lost.then(markLost, markLost);
  return () => deviceLost;
}

export class TerraParticleCompactionError extends Error {
  constructor(message: string) { super(message); this.name = 'TerraParticleCompactionError'; }
}

export interface TerraParticleCompactor {
  readonly capacity: number;
  /**
   * Compactor-owned read-only storage output: capacity u32 source slot indices.
   * Only the first instanceCount entries from the indirect args are valid.
   * Atomic append order is unspecified and may vary between runs.
   */
  readonly compactedSlots: GPUBuffer;
  /** Compactor-owned indirect args buffer for drawIndirect(…, 0): six quad vertices and active instance count. */
  readonly indirectArgsBuffer: GPUBuffer;
  /**
   * On this compactor's device queue, clear counters, compact active slots, and
   * finalize indirect args. To consume simulation changes, submit simulation.step()
   * first on this same GPUDevice, then compact(), then submit the draw.
   */
  compact(): void;
  /** Submits a reset: following indirect draws have zero vertices and instances until compact() runs. */
  reset(): void;
  /**
   * Destroys only compactor-owned buffers. Dispose the compactor before destroying
   * its caller-owned source state buffer.
   */
  dispose(): void;
}

const WGSL = `
struct Particle { position: vec4<f32>, velocity: vec4<f32>, age: f32, lifetime: f32, isActive: u32, emissionId: u32 };
struct ParticleArray { values: array<Particle> };
struct SlotArray { values: array<u32> };
struct Counter { value: atomic<u32> };
struct DrawArgs { vertexCount: u32, instanceCount: u32, firstVertex: u32, firstInstance: u32 };
struct Params { capacity: u32, pad0: u32, pad1: u32, pad2: u32 };
@group(0) @binding(0) var<storage, read> particles: ParticleArray;
@group(0) @binding(1) var<storage, read_write> slots: SlotArray;
@group(0) @binding(2) var<storage, read_write> counter: Counter;
@group(0) @binding(3) var<storage, read_write> drawArgs: DrawArgs;
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(64)
fn compactActive(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  if (index >= params.capacity) { return; }
  if (particles.values[index].isActive != 0u) {
    let destination = atomicAdd(&counter.value, 1u);
    if (destination < params.capacity) { slots.values[destination] = index; }
  }
}

@compute @workgroup_size(1)
fn writeDrawArgs() {
  drawArgs.vertexCount = 6u;
  drawArgs.instanceCount = min(atomicLoad(&counter.value), params.capacity);
  drawArgs.firstVertex = 0u;
  drawArgs.firstInstance = 0u;
}
`;

export interface TerraParticleCompactionLimits {
  readonly maxBufferSize: number;
  readonly maxStorageBufferBindingSize: number;
  readonly maxComputeWorkgroupsPerDimension: number;
}

export function validateTerraParticleCompactionCapacity(
  capacity: number,
  limits?: TerraParticleCompactionLimits,
): { readonly particleBytes: number; readonly slotBytes: number; readonly workgroups: number } {
  if (!Number.isSafeInteger(capacity) || capacity < 1 || capacity > 0xffffffff) {
    throw new TerraParticleCompactionError('capacity must be a positive u32 integer');
  }
  const particleBytes = capacity * PARTICLE_BYTES;
  const slotBytes = capacity * 4;
  const workgroups = Math.ceil(capacity / WORKGROUP_SIZE);
  if (!Number.isSafeInteger(particleBytes) || particleBytes > 0xffffffff || !Number.isSafeInteger(slotBytes)) {
    throw new TerraParticleCompactionError('capacity exceeds WebGPU buffer size limits');
  }
  if (limits) {
    if (particleBytes > limits.maxStorageBufferBindingSize || slotBytes > limits.maxStorageBufferBindingSize) {
      throw new TerraParticleCompactionError('capacity exceeds maxStorageBufferBindingSize');
    }
    if (particleBytes > limits.maxBufferSize || slotBytes > limits.maxBufferSize) {
      throw new TerraParticleCompactionError('capacity exceeds maxBufferSize');
    }
    if (workgroups > limits.maxComputeWorkgroupsPerDimension) {
      throw new TerraParticleCompactionError('capacity exceeds maxComputeWorkgroupsPerDimension');
    }
  }
  return { particleBytes, slotBytes, workgroups };
}

async function scoped<T>(device: GPUDevice, action: () => T): Promise<T> {
  device.pushErrorScope('out-of-memory');
  try {
    device.pushErrorScope('validation');
  } catch (error) {
    await device.popErrorScope();
    throw error;
  }
  let result!: T;
  let thrown: unknown;
  let didThrow = false;
  try { result = action(); } catch (error) { didThrow = true; thrown = error; }
  const validation = device.popErrorScope();
  const oom = device.popErrorScope();
  const [validationError, oomError] = await Promise.all([validation, oom]);
  if (didThrow) throw thrown;
  if (validationError) throw new TerraParticleCompactionError(`GPU validation failed: ${validationError.message}`);
  if (oomError) throw new TerraParticleCompactionError(`GPU allocation failed: ${oomError.message}`);
  return result;
}

/**
 * Create a compactor bound to a caller-owned particle state buffer.
 *
 * Preconditions: sourceState must have STORAGE usage, use the 48-byte Particle
 * layout documented by TerraParticleSimulation, and belong to this same device.
 * It must contain at least capacity records; a larger buffer is allowed, but only
 * the prefix [0, capacity) is bound and compacted. Keep sourceState alive until
 * this factory promise resolves and then until the compactor is disposed; a caller
 * cannot dispose a consumer while its creation is pending. Recommended shutdown
 * order is compactor.dispose() followed by simulation.dispose().
 *
 * GPUBuffer exposes neither device identity nor destroyed state, so this factory
 * cannot preflight those conditions. A cross-device buffer is rejected by WebGPU
 * bind-group validation; a prematurely destroyed source can fail later GPU work.
 */
export async function createTerraParticleCompactor(
  device: GPUDevice,
  sourceState: GPUBuffer,
  capacity: number,
): Promise<TerraParticleCompactor> {
  const sizes = validateTerraParticleCompactionCapacity(capacity, {
    maxBufferSize: device.limits.maxBufferSize,
    maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
    maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
  });
  if ((sourceState.usage & STORAGE) === 0) {
    throw new TerraParticleCompactionError('source particle state requires STORAGE usage');
  }
  if (sourceState.size < sizes.particleBytes) {
    throw new TerraParticleCompactionError(`source particle state must be at least ${sizes.particleBytes} bytes`);
  }

  const isDeviceLost = observeParticleDeviceLoss(device.lost);
  const assertDeviceAvailable = (): void => {
    if (isDeviceLost()) throw new TerraParticleCompactionError('GPU device was lost during compactor setup');
  };

  let compactedSlots: GPUBuffer | undefined;
  let counter: GPUBuffer | undefined;
  let indirectArgsBuffer: GPUBuffer | undefined;
  let params: GPUBuffer | undefined;
  let compactPipeline: GPUComputePipeline | undefined;
  let finalizePipeline: GPUComputePipeline | undefined;
  let bindGroupLayout: GPUBindGroupLayout | undefined;
  let pipelineLayout: GPUPipelineLayout | undefined;
  let bindGroup: GPUBindGroup | undefined;
  let module: GPUShaderModule | undefined;
  try {
    module = await scoped(device, () => {
      compactedSlots = device.createBuffer({
        label: 'particle active slot indices',
        size: sizes.slotBytes,
        usage: STORAGE | COPY_SRC | COPY_DST,
      });
      counter = device.createBuffer({
        label: 'particle active slot count',
        size: 4,
        usage: STORAGE | COPY_SRC | COPY_DST,
      });
      indirectArgsBuffer = device.createBuffer({
        label: 'particle indirect draw arguments',
        size: DRAW_ARGS_BYTES,
        usage: STORAGE | INDIRECT | COPY_SRC | COPY_DST,
      });
      params = device.createBuffer({ label: 'particle compaction params', size: 16, usage: UNIFORM | COPY_DST });
      const data = new Uint32Array([capacity, 0, 0, 0]);
      device.queue.writeBuffer(params, 0, data);
      return device.createShaderModule({ label: 'particle active-slot compaction WGSL', code: WGSL });
    });
    assertDeviceAvailable();
    const info = await module.getCompilationInfo();
    assertDeviceAvailable();
    const errors = info.messages.filter((entry) => entry.type === 'error');
    if (errors.length) throw new TerraParticleCompactionError(
      `particle compaction WGSL failed: ${errors.map((entry) => `line ${entry.lineNum}: ${entry.message}`).join('; ')}`,
    );

    await scoped(device, () => {
      bindGroupLayout = device.createBindGroupLayout({ entries: [
        { binding: 0, visibility: 4, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: 4, buffer: { type: 'storage' } },
        { binding: 2, visibility: 4, buffer: { type: 'storage' } },
        { binding: 3, visibility: 4, buffer: { type: 'storage' } },
        { binding: 4, visibility: 4, buffer: { type: 'uniform' } },
      ] });
      pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
      compactPipeline = device.createComputePipeline({
        label: 'compact active particle slots',
        layout: pipelineLayout,
        compute: { module: module!, entryPoint: 'compactActive' },
      });
      finalizePipeline = device.createComputePipeline({
        label: 'write particle indirect draw count',
        layout: pipelineLayout,
        compute: { module: module!, entryPoint: 'writeDrawArgs' },
      });
      bindGroup = device.createBindGroup({
        layout: bindGroupLayout,
        entries: [
          { binding: 0, resource: { buffer: sourceState, offset: 0, size: sizes.particleBytes } },
          { binding: 1, resource: { buffer: compactedSlots! } },
          { binding: 2, resource: { buffer: counter! } },
          { binding: 3, resource: { buffer: indirectArgsBuffer! } },
          { binding: 4, resource: { buffer: params! } },
        ],
      });
    });
    assertDeviceAvailable();
  } catch (error) {
    compactedSlots?.destroy();
    counter?.destroy();
    indirectArgsBuffer?.destroy();
    params?.destroy();
    if (error instanceof TerraParticleCompactionError) throw error;
    throw new TerraParticleCompactionError(
      `particle compactor initialization failed: ${error instanceof Error ? error.message : String(error)}`,
    );
  }
  if (!compactedSlots || !counter || !indirectArgsBuffer || !params || !compactPipeline || !finalizePipeline || !bindGroupLayout || !pipelineLayout || !bindGroup) {
    compactedSlots?.destroy();
    counter?.destroy();
    indirectArgsBuffer?.destroy();
    params?.destroy();
    throw new TerraParticleCompactionError('particle compactor resources were not initialized');
  }

  let disposed = false;
  const ensureUsable = (): void => {
    if (disposed) throw new TerraParticleCompactionError('particle compactor has been disposed');
    if (isDeviceLost()) throw new TerraParticleCompactionError('particle compactor device has been lost');
  };
  const submitReset = (): void => {
    ensureUsable();
    const encoder = device.createCommandEncoder({ label: 'reset particle compaction output' });
    encoder.clearBuffer(counter!, 0, 4);
    encoder.clearBuffer(indirectArgsBuffer!, 0, DRAW_ARGS_BYTES);
    device.queue.submit([encoder.finish()]);
  };

  return {
    capacity,
    compactedSlots,
    indirectArgsBuffer,
    compact(): void {
      ensureUsable();
      const encoder = device.createCommandEncoder({ label: 'compact active particle slots for indirect draw' });
      encoder.clearBuffer(counter!, 0, 4);
      encoder.clearBuffer(indirectArgsBuffer!, 0, DRAW_ARGS_BYTES);
      const compactPass = encoder.beginComputePass({ label: 'append active particle slot indices' });
      compactPass.setPipeline(compactPipeline!);
      compactPass.setBindGroup(0, bindGroup!);
      compactPass.dispatchWorkgroups(sizes.workgroups);
      compactPass.end();
      const argsPass = encoder.beginComputePass({ label: 'finalize indirect particle draw arguments' });
      argsPass.setPipeline(finalizePipeline!);
      argsPass.setBindGroup(0, bindGroup!);
      argsPass.dispatchWorkgroups(1);
      argsPass.end();
      device.queue.submit([encoder.finish()]);
    },
    reset(): void { submitReset(); },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      compactedSlots!.destroy();
      counter!.destroy();
      indirectArgsBuffer!.destroy();
      params!.destroy();
    },
  };
}
