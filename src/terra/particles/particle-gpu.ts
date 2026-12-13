/** Bounded standalone WebGPU particle simulation experiment. */
import {
  createTerraParticleEmitterGpuSampler,
  type TerraParticleEmitterGpuSampler,
} from './particle-emitter-gpu.ts';

const STORAGE = 0x80;
const COPY_SRC = 0x04;
const COPY_DST = 0x08;
const UNIFORM = 0x40;
const WORKGROUP_SIZE = 64;
const PARTICLE_BYTES = 48;

function observeParticleDeviceLoss(lost: Promise<GPUDeviceLostInfo>): () => boolean {
  let deviceLost = false;
  const markLost = (): void => { deviceLost = true; };
  void lost.then(markLost, markLost);
  return () => deviceLost;
}

export class TerraParticleError extends Error {
  constructor(message: string) { super(message); this.name = 'TerraParticleError'; }
}

export interface TerraParticle {
  readonly position: readonly [number, number, number];
  readonly velocity: readonly [number, number, number];
  readonly age: number;
  readonly lifetime: number;
  readonly active: boolean;
  readonly emissionId: number;
}

export interface TerraParticleLimits {
  readonly maxBufferSize: number;
  readonly maxStorageBufferBindingSize: number;
  readonly maxComputeWorkgroupsPerDimension: number;
}
export interface TerraParticleEncodedStep {
  /** Commit ring cursor/sequence after the shared command buffer was accepted by queue.submit(). */
  commit(): void;
  /** Cancel local reservation when encoding/queue submission fails synchronously. The encoder must then be abandoned. */
  cancel(): void;
}

export interface TerraParticleSimulation {
  readonly capacity: number;
  /**
   * Simulation-owned GPU state buffer for render pipelines. Layout is one 48-byte
   * WGSL Particle per slot: position vec4 at byte 0, velocity vec4 at 16,
   * age f32 at 32, lifetime f32 at 36, isActive u32 at 40, emissionId u32 at 44.
   * It has STORAGE|COPY_SRC|COPY_DST usage. The renderer binds it as read-only
   * storage in its vertex stage; it is not consumed through setVertexBuffer().
   * Callers may bind/read it but must not destroy it while the simulation or any
   * consumer (such as a compactor) may still use it. Dispose those consumers first.
   * step() submits compute before returning; later commands submitted to this
   * device queue observe the updated state.
   */
  readonly stateBuffer: GPUBuffer;
  /**
   * Submits one fixed-step compute dispatch on the simulation's device queue.
   * A later compactor/render submission observes this step only when it uses the
   * same GPUDevice queue. spawnCount is rejected when out of range, never truncated.
   */
  step(dt: number, spawnCount: number): void;
  /**
   * Encode one update into a caller-owned encoder. At most one outstanding encoded
   * step per simulation is allowed. Commit the returned token only after queue.submit
   * returns successfully; cancel it if encoding/submission throws and abandon that
   * encoder. The encoder and simulation must use the same device, which is not checked.
   * Parameter writes are queue operations; canceled encoders must never be submitted.
   */
  encodeStep(encoder: GPUCommandEncoder, dt: number, spawnCount: number): TerraParticleEncodedStep;
  /**
   * Copies state into a caller-owned buffer. The encoder and destination must
   * belong to the same GPUDevice as this simulation; this method cannot inspect
   * resource device identity, so cross-device misuse surfaces as WebGPU validation.
   */
  copyState(encoder: GPUCommandEncoder, destination: GPUBuffer): void;
  /** Destroys simulation-owned buffers; first dispose consumers bound to stateBuffer. */
  dispose(): void;
}

export interface TerraParticleEmitterSimulation extends TerraParticleSimulation {
  readonly emitterBatchCapacity: number;
  /** Advances the same ring as step(), but replaces exactly this batch with GPU emitter samples. */
  stepWithEmitter(dt: number, spawnCount: number): void;
  /** Encode the emitter sampling and update passes into a caller-owned encoder. */
  encodeStepWithEmitter(encoder: GPUCommandEncoder, dt: number, spawnCount: number): TerraParticleEncodedStep;
}

const WGSL = `
struct Particle { position: vec4<f32>, velocity: vec4<f32>, age: f32, lifetime: f32, isActive: u32, emissionId: u32 };
struct Params { capacity: u32, seed: u32, cursor: u32, spawnCount: u32, sequence: u32, dt: f32, pad0: u32, pad1: u32 };
struct ParticleArray { values: array<Particle> };
struct EmitterSample { position: vec4<f32>, velocity: vec4<f32>, speed: f32, lifetime: f32, emissionId: u32, pad: u32 };
struct EmitterSampleArray { values: array<EmitterSample> };
@group(0) @binding(0) var<storage, read_write> particles: ParticleArray;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read> emitterSamples: EmitterSampleArray;

fn hash32(input: u32) -> u32 {
  var x = input;
  x = x ^ (x >> 16u);
  x = x * 0x7feb352du;
  x = x ^ (x >> 15u);
  x = x * 0x846ca68bu;
  return x ^ (x >> 16u);
}
fn random01(id: u32, lane: u32) -> f32 {
  let bits = hash32(params.seed ^ hash32(id + lane * 0x9e3779b9u));
  return f32(bits >> 8u) / 16777216.0;
}
fn spawnParticle(index: u32, emissionId: u32) -> Particle {
  let a = random01(emissionId, 0u);
  let b = random01(emissionId, 1u);
  let c = random01(emissionId, 2u);
  let d = random01(emissionId, 3u);
  let e = random01(emissionId, 4u);
  let f = random01(emissionId, 5u);
  return Particle(
    vec4<f32>(a * 2.0 - 1.0, b * 2.0 - 1.0, c * 2.0 - 1.0, 1.0),
    vec4<f32>(d * 2.0 - 1.0, e * 2.0 + 0.25, f * 2.0 - 1.0, 0.0),
    0.0, 0.25 + random01(emissionId, 6u) * 1.5, 1u, emissionId
  );
}

fn updateParticle(index: u32, useEmitter: bool, emitterSample: EmitterSample) {
  if (index >= params.capacity) { return; }
  var p = particles.values[index];
  if (p.isActive != 0u) {
    p.age = p.age + params.dt;
    if (p.age >= p.lifetime) { p.isActive = 0u; }
    else {
      p.position = vec4<f32>(p.position.xyz + p.velocity.xyz * params.dt, 1.0);
    }
  }
  let spawnOrdinal = (index + params.capacity - params.cursor) % params.capacity;
  if (spawnOrdinal < params.spawnCount) {
    if (useEmitter) {
      p = Particle(
        emitterSample.position,
        emitterSample.velocity,
        0.0,
        emitterSample.lifetime,
        1u,
        emitterSample.emissionId,
      );
    } else {
      p = spawnParticle(index, params.sequence + spawnOrdinal);
    }
  }
  particles.values[index] = p;
}

@compute @workgroup_size(64)
fn update(@builtin(global_invocation_id) gid: vec3<u32>) {
  let emptySample = EmitterSample(vec4<f32>(0.0), vec4<f32>(0.0), 0.0, 0.0, 0u, 0u);
  updateParticle(gid.x, false, emptySample);
}

@compute @workgroup_size(64)
fn updateWithEmitter(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  if (index >= params.capacity) { return; }
  let spawnOrdinal = (index + params.capacity - params.cursor) % params.capacity;
  var sample = EmitterSample(vec4<f32>(0.0), vec4<f32>(0.0), 0.0, 0.0, 0u, 0u);
  if (spawnOrdinal < params.spawnCount) {
    sample = emitterSamples.values[spawnOrdinal];
  }
  updateParticle(index, true, sample);
}
`;

export function validateTerraParticleConfig(capacity: number, seed: number, limits?: TerraParticleLimits): number {
  if (!Number.isSafeInteger(capacity) || capacity < 1 || capacity > 0xffffffff) {
    throw new TerraParticleError('capacity must be a positive u32 integer');
  }
  if (!Number.isSafeInteger(seed) || seed < 0 || seed > 0xffffffff) {
    throw new TerraParticleError('seed must be an unsigned 32-bit integer');
  }
  const bytes = capacity * PARTICLE_BYTES;
  if (!Number.isSafeInteger(bytes) || bytes > 0xffffffff) throw new TerraParticleError('particle buffer exceeds WebGPU u32 byte size');
  if (limits) {
    if (bytes > limits.maxBufferSize) throw new TerraParticleError('particle capacity exceeds device maxBufferSize');
    if (bytes > limits.maxStorageBufferBindingSize) throw new TerraParticleError('particle capacity exceeds device maxStorageBufferBindingSize');
    if (Math.ceil(capacity / WORKGROUP_SIZE) > limits.maxComputeWorkgroupsPerDimension) {
      throw new TerraParticleError('particle capacity exceeds maxComputeWorkgroupsPerDimension');
    }
  }
  return bytes;
}

/**
 * Return the spawn-batch ordinal assigned to one ring slot, if that slot is
 * overwritten by this batch. This mirrors the O(1) WGSL ring calculation.
 */
export function terraParticleSpawnOrdinal(
  index: number,
  capacity: number,
  cursor: number,
  spawnCount: number,
): number | undefined {
  if (!Number.isSafeInteger(capacity) || capacity < 1 || capacity > 0xffffffff ||
      !Number.isSafeInteger(index) || index < 0 || index >= capacity ||
      !Number.isSafeInteger(cursor) || cursor < 0 || cursor >= capacity ||
      !Number.isSafeInteger(spawnCount) || spawnCount < 0 || spawnCount > capacity) {
    throw new TerraParticleError('invalid ring spawn arguments: capacity must fit u32 and slot/batch values must be in range');
  }
  const ordinal = (index + capacity - cursor) % capacity;
  return ordinal < spawnCount ? ordinal : undefined;
}

export function validateTerraParticleStep(dt: number, spawnCount: number, capacity: number): { dt: number; spawnCount: number } {
  const safeDt = Math.fround(dt);
  if (!Number.isFinite(dt) || !Number.isFinite(safeDt) || dt < 0 || dt > 0.25) {
    throw new TerraParticleError('dt must be finite and in [0, 0.25] seconds');
  }
  if (!Number.isSafeInteger(spawnCount) || spawnCount < 0 || spawnCount > capacity) {
    throw new TerraParticleError('spawnCount must be an integer in [0, capacity]');
  }
  return { dt: safeDt, spawnCount };
}

async function runParticleScopedWork<T>(device: GPUDevice, action: () => T): Promise<T> {
  device.pushErrorScope('out-of-memory');
  try {
    device.pushErrorScope('validation');
  } catch (error) {
    const oomPromise = device.popErrorScope();
    await oomPromise;
    throw error;
  }

  let value: T | undefined;
  let actionError: unknown;
  try {
    value = action();
  } catch (error) {
    actionError = error;
  }

  // Pop both scopes synchronously before awaiting either result. Error scopes are
  // device-global stacks, so leaving one open across an await can capture errors
  // from a concurrent particle factory call.
  const validationPromise = device.popErrorScope();
  const oomPromise = device.popErrorScope();
  const [validationError, oomError] = await Promise.all([validationPromise, oomPromise]);
  if (actionError !== undefined) throw actionError;
  if (validationError) throw new TerraParticleError(`particle resource validation failed: ${validationError.message}`);
  if (oomError) throw new TerraParticleError(`particle GPU allocation failed: ${oomError.message}`);
  return value as T;
}

type TerraParticleSimulationInternal = TerraParticleSimulation & {
  stepWithEmitter(dt: number, spawnCount: number): void;
  encodeStepWithEmitter(encoder: GPUCommandEncoder, dt: number, spawnCount: number): TerraParticleEncodedStep;
};

async function createTerraParticleSimulationInternal(
  device: GPUDevice,
  capacity: number,
  seed: number,
  emitterSampler?: TerraParticleEmitterGpuSampler,
): Promise<TerraParticleSimulationInternal> {
  const byteSize = validateTerraParticleConfig(capacity, seed, {
    maxBufferSize: device.limits.maxBufferSize,
    maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
    maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
  });
  let particles: GPUBuffer | undefined;
  let params: GPUBuffer | undefined;
  let pipeline: GPUComputePipeline | undefined;
  let bindGroup: GPUBindGroup | undefined;
  let emitterPipeline: GPUComputePipeline | undefined;
  let emitterBindGroup: GPUBindGroup | undefined;
  let module: GPUShaderModule | undefined;
  const isDeviceLost = observeParticleDeviceLoss(device.lost);
  const assertDeviceAvailable = (): void => {
    if (isDeviceLost()) throw new TerraParticleError('GPU device was lost during particle initialization');
  };
  try {
    module = await runParticleScopedWork(device, () => {
      particles = device.createBuffer({
        label: 'bounded terra particles',
        size: byteSize,
        usage: STORAGE | COPY_SRC | COPY_DST,
        mappedAtCreation: true,
      });
      new Uint8Array(particles.getMappedRange()).fill(0);
      particles.unmap();
      params = device.createBuffer({ label: 'terra particle step params', size: 32, usage: UNIFORM | COPY_DST });
      return device.createShaderModule({ label: 'standalone seeded particle compute', code: WGSL });
    });
    assertDeviceAvailable();

    // Compilation info is asynchronous; no device error scope remains open here.
    const compilation = await module.getCompilationInfo();
    assertDeviceAvailable();
    const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
    if (shaderErrors.length > 0) {
      throw new TerraParticleError(
        'particle WGSL compilation failed: ' +
        shaderErrors.map((message) => `line ${message.lineNum}: ${message.message}`).join('; '),
      );
    }

    await runParticleScopedWork(device, () => {
      pipeline = device.createComputePipeline({
        label: 'standalone particle update',
        layout: 'auto',
        compute: { module: module!, entryPoint: 'update' },
      });
      bindGroup = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: particles! } }, { binding: 1, resource: { buffer: params! } },
      ] });
      if (emitterSampler) {
        emitterPipeline = device.createComputePipeline({
          label: 'particle update from GPU emitter samples',
          layout: 'auto',
          compute: { module: module!, entryPoint: 'updateWithEmitter' },
        });
        emitterBindGroup = device.createBindGroup({
          layout: emitterPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: particles! } },
            { binding: 1, resource: { buffer: params! } },
            { binding: 2, resource: { buffer: emitterSampler.sampleBuffer } },
          ],
        });
      }
    });
    assertDeviceAvailable();
    if (!pipeline || !bindGroup || (emitterSampler && (!emitterPipeline || !emitterBindGroup))) {
      throw new TerraParticleError('particle pipeline or bind group creation failed');
    }
  } catch (error) {
    particles?.destroy();
    params?.destroy();
    if (error instanceof TerraParticleError) throw error;
    throw new TerraParticleError(
      `particle GPU initialization failed: ${error instanceof Error ? error.message : String(error)}`,
    );
  }
  if (!particles || !params || !pipeline || !bindGroup ||
      (emitterSampler && (!emitterPipeline || !emitterBindGroup))) {
    particles?.destroy();
    params?.destroy();
    throw new TerraParticleError('particle resources were not initialized');
  }
  const stateBuffer = particles;
  const parameterBuffer = params;
  const computePipeline = pipeline;
  const computeBindGroup = bindGroup;
  const emitterComputePipeline = emitterPipeline;
  const emitterComputeBindGroup = emitterBindGroup;
  let cursor = 0;
  let sequence = 0;
  let disposed = false;
  let pendingReservation: object | undefined;

  const encodeStepInternal = (
    encoder: GPUCommandEncoder,
    dt: number,
    spawnCount: number,
    withEmitter: boolean,
  ): TerraParticleEncodedStep => {
    if (disposed) throw new TerraParticleError('particle simulation has been disposed');
    if (isDeviceLost()) throw new TerraParticleError('particle simulation device has been lost');
    if (pendingReservation) throw new TerraParticleError('particle simulation already has an encoded step pending');
    if (withEmitter && (!emitterSampler || !emitterComputePipeline || !emitterComputeBindGroup)) {
      throw new TerraParticleError('this particle simulation was not created with a GPU emitter');
    }
    if (withEmitter && spawnCount > emitterSampler!.count) {
      throw new TerraParticleError('spawnCount exceeds the configured GPU emitter batch capacity');
    }
    const checked = validateTerraParticleStep(dt, spawnCount, capacity);
    const values = new ArrayBuffer(32);
    const view = new DataView(values);
    view.setUint32(0, capacity, true); view.setUint32(4, seed, true);
    view.setUint32(8, cursor, true); view.setUint32(12, checked.spawnCount, true);
    view.setUint32(16, sequence, true); view.setFloat32(20, checked.dt, true);

    const reservation = {};
    pendingReservation = reservation;
    try {
      if (withEmitter && checked.spawnCount > 0) {
        emitterSampler!.encodeSamples(encoder, sequence, checked.spawnCount);
      }
      // These are queue writes, not encoder commands. Scene batching uses a private
      // parameter buffer per simulation and submits the encoder immediately after
      // encoding all emitters; an aborted caller must abandon that encoder.
      device.queue.writeBuffer(parameterBuffer, 0, values);
      const pass = encoder.beginComputePass({
        label: withEmitter ? 'update particles from GPU emitter samples' : 'update particles and emit deterministic batch',
      });
      pass.setPipeline(withEmitter ? emitterComputePipeline! : computePipeline);
      pass.setBindGroup(0, withEmitter ? emitterComputeBindGroup! : computeBindGroup);
      pass.dispatchWorkgroups(Math.ceil(capacity / WORKGROUP_SIZE));
      pass.end();
    } catch (error) {
      pendingReservation = undefined;
      throw error;
    }

    let settled = false;
    return {
      commit(): void {
        if (settled) throw new TerraParticleError('encoded particle step token is already settled');
        if (pendingReservation !== reservation || disposed) {
          throw new TerraParticleError('encoded particle step reservation is no longer valid');
        }
        cursor = (cursor + checked.spawnCount) % capacity;
        sequence = (sequence + checked.spawnCount) >>> 0;
        pendingReservation = undefined;
        settled = true;
      },
      cancel(): void {
        if (settled) return;
        if (pendingReservation === reservation) pendingReservation = undefined;
        settled = true;
      },
    };
  };

  const submitOne = (encoder: GPUCommandEncoder, token: TerraParticleEncodedStep): void => {
    try {
      device.queue.submit([encoder.finish()]);
      token.commit();
    } catch (error) {
      token.cancel();
      throw error;
    }
  };

  return {
    capacity,
    stateBuffer,
    step(dt, spawnCount): void {
      const encoder = device.createCommandEncoder({ label: 'terra particle step' });
      const token = encodeStepInternal(encoder, dt, spawnCount, false);
      submitOne(encoder, token);
    },
    encodeStep(encoder, dt, spawnCount): TerraParticleEncodedStep {
      return encodeStepInternal(encoder, dt, spawnCount, false);
    },
    stepWithEmitter(dt, spawnCount): void {
      const encoder = device.createCommandEncoder({ label: 'terra particle GPU emitter step' });
      const token = encodeStepInternal(encoder, dt, spawnCount, true);
      submitOne(encoder, token);
    },
    encodeStepWithEmitter(encoder, dt, spawnCount): TerraParticleEncodedStep {
      return encodeStepInternal(encoder, dt, spawnCount, true);
    },
    copyState(encoder, destination): void {
      if (disposed) throw new TerraParticleError('particle simulation has been disposed');
      if (isDeviceLost()) throw new TerraParticleError('particle simulation device has been lost');
      if ((destination.usage & COPY_DST) === 0) {
        throw new TerraParticleError('state copy destination must have COPY_DST usage');
      }
      if (destination.size < byteSize) {
        throw new TerraParticleError(`state copy destination size must be at least ${byteSize} bytes`);
      }
      encoder.copyBufferToBuffer(stateBuffer, 0, destination, 0, byteSize);
    },
    dispose(): void {
      if (disposed) return;
      if (pendingReservation) throw new TerraParticleError('cancel or commit the encoded particle step before disposing');
      disposed = true; stateBuffer.destroy(); parameterBuffer.destroy();
    },
  };
}

export async function createTerraParticleSimulation(
  device: GPUDevice,
  capacity: number,
  seed: number,
): Promise<TerraParticleSimulation> {
  return createTerraParticleSimulationInternal(device, capacity, seed);
}

/**
 * Creates a particle simulation with a persistent GPU emitter source.
 * The emitter buffer is bounded to maxBatchCount records and stays GPU-resident.
 * stepWithEmitter submits emitter generation before the consuming simulation pass
 * in a single command buffer; no frame-loop readback or queue wait is performed.
 */
export async function createTerraParticleEmitterSimulation(
  device: GPUDevice,
  capacity: number,
  seed: number,
  emitterConfig: unknown,
  maxBatchCount = capacity,
): Promise<TerraParticleEmitterSimulation> {
  if (!Number.isSafeInteger(maxBatchCount) || maxBatchCount < 1 || maxBatchCount > capacity) {
    throw new TerraParticleError('maxBatchCount must be an integer in [1, particle capacity]');
  }
  validateTerraParticleConfig(capacity, seed, {
    maxBufferSize: device.limits.maxBufferSize,
    maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
    maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
  });
  const sampler = await createTerraParticleEmitterGpuSampler(device, emitterConfig, 0, maxBatchCount);
  try {
    const simulation = await createTerraParticleSimulationInternal(device, capacity, seed, sampler);
    return {
      capacity: simulation.capacity,
      stateBuffer: simulation.stateBuffer,
      emitterBatchCapacity: maxBatchCount,
      step: (dt, spawnCount) => simulation.step(dt, spawnCount),
      encodeStep: (encoder, dt, spawnCount) => simulation.encodeStep(encoder, dt, spawnCount),
      stepWithEmitter: (dt, spawnCount) => simulation.stepWithEmitter(dt, spawnCount),
      encodeStepWithEmitter: (encoder, dt, spawnCount) => simulation.encodeStepWithEmitter(encoder, dt, spawnCount),
      copyState: (encoder, destination) => simulation.copyState(encoder, destination),
      dispose(): void {
        simulation.dispose();
        sampler.dispose();
      },
    };
  } catch (error) {
    sampler.dispose();
    throw error;
  }
}

/** CPU-side byte decoder used by diagnostics; the browser oracle is implemented independently. */
export function decodeTerraParticles(bytes: ArrayBuffer, capacity: number): TerraParticle[] {
  if (bytes.byteLength !== capacity * PARTICLE_BYTES) throw new TerraParticleError('readback size does not match capacity');
  const view = new DataView(bytes);
  const result: TerraParticle[] = [];
  for (let i = 0; i < capacity; i += 1) {
    const o = i * PARTICLE_BYTES;
    result.push({
      position: [view.getFloat32(o, true), view.getFloat32(o + 4, true), view.getFloat32(o + 8, true)],
      velocity: [view.getFloat32(o + 16, true), view.getFloat32(o + 20, true), view.getFloat32(o + 24, true)],
      age: view.getFloat32(o + 32, true), lifetime: view.getFloat32(o + 36, true),
      active: view.getUint32(o + 40, true) !== 0, emissionId: view.getUint32(o + 44, true),
    });
  }
  return result;
}
