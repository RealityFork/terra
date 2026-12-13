/** Standalone compute prototype matching the CPU emitter's point/sphere/cone sampling contract. */
import {
  validateTerraParticleEmitterConfig,
  type TerraParticleEmitterConfig,
} from './particle-emitter-config.ts';

const STORAGE = 0x80;
const COPY_SRC = 0x04;
const COPY_DST = 0x08;
const UNIFORM = 0x40;
const WORKGROUP_SIZE = 64;
const SAMPLE_BYTES = 48;
const PARAM_BYTES = 80;

function observeParticleDeviceLoss(lost: Promise<GPUDeviceLostInfo>): () => boolean {
  let deviceLost = false;
  const markLost = (): void => { deviceLost = true; };
  void lost.then(markLost, markLost);
  return () => deviceLost;
}

export class TerraParticleEmitterGpuError extends Error {
  constructor(message: string) { super(message); this.name = 'TerraParticleEmitterGpuError'; }
}

export interface TerraParticleEmitterGpuSampler {
  readonly config: TerraParticleEmitterConfig;
  readonly firstEmissionId: number;
  /** Maximum number of samples in the persistent output buffer. */
  readonly count: number;
  /** Simulation-owned STORAGE|COPY_SRC output; each 48-byte record is position, velocity, speed, lifetime, emissionId. */
  readonly sampleBuffer: GPUBuffer;
  /**
   * Encodes a dynamic batch into a caller-owned encoder on this sampler's device.
   * Encode at most one batch per encoder because the parameter buffer is shared.
   * The consumer pass must follow this compute pass in that encoder.
   */
  encodeSamples(encoder: GPUCommandEncoder, firstEmissionId: number, count: number): void;
  /** Submits the sampler's original fixed batch on its device queue. */
  dispatch(): void;
  dispose(): void;
}

const WGSL = `
struct Params {
  header: vec4<u32>,       // seed, shape tag (0 point, 1 sphere, 2 cone), count, first emission id
  origin: vec4<f32>,
  shapeParams: vec4<f32>, // radius, cone half-angle, speed min, speed max
  direction: vec4<f32>,
  lifetimeParams: vec4<f32>,
};
struct Sample { position: vec4<f32>, velocity: vec4<f32>, speed: f32, lifetime: f32, emissionId: u32, pad: u32 };
struct SampleArray { values: array<Sample> };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> samples: SampleArray;

fn nextRandom(state: ptr<function, u32>) -> f32 {
  var x = *state;
  x = x ^ (x << 13u);
  x = x ^ (x >> 17u);
  x = x ^ (x << 5u);
  *state = x;
  return f32(x) / 4294967296.0;
}

fn sampleSphereDirection(state: ptr<function, u32>) -> vec3<f32> {
  let z = nextRandom(state) * 2.0 - 1.0;
  let angle = nextRandom(state) * 6.283185307179586;
  let planar = sqrt(max(0.0, 1.0 - z * z));
  return vec3<f32>(planar * cos(angle), planar * sin(angle), z);
}

@compute @workgroup_size(64)
fn sampleEmitter(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  if (index >= params.header.z) { return; }
  let emissionId = params.header.w + index;
  var state = params.header.x ^ ((emissionId + 1u) * 0x9e3779b9u);
  if (state == 0u) { state = 0x6d2b79f5u; }

  var position = params.origin.xyz;
  var direction = params.direction.xyz;
  if (params.header.y == 1u) {
    direction = sampleSphereDirection(&state);
    let radialDistance = params.shapeParams.x * pow(nextRandom(&state), 1.0 / 3.0);
    position = position + direction * radialDistance;
  } else if (params.header.y == 2u) {
    let cosTheta = 1.0 - nextRandom(&state) * (1.0 - cos(params.shapeParams.y));
    let sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    let azimuth = nextRandom(&state) * 6.283185307179586;
    let axis = params.direction.xyz;
    let reference = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(axis.z) < 0.999);
    let tangent = normalize(cross(reference, axis));
    let bitangent = cross(axis, tangent);
    let tangentScale = cos(azimuth) * sinTheta;
    let bitangentScale = sin(azimuth) * sinTheta;
    direction = normalize(axis * cosTheta + tangent * tangentScale + bitangent * bitangentScale);

    let diskRadius = params.shapeParams.x * sqrt(nextRandom(&state));
    let diskAngle = nextRandom(&state) * 6.283185307179586;
    position = position
      + tangent * (diskRadius * cos(diskAngle))
      + bitangent * (diskRadius * sin(diskAngle));
  }

  let speed = params.shapeParams.z + nextRandom(&state) * (params.shapeParams.w - params.shapeParams.z);
  let lifetime = params.lifetimeParams.x + nextRandom(&state) * (params.lifetimeParams.y - params.lifetimeParams.x);
  samples.values[index] = Sample(
    vec4<f32>(position, 1.0),
    vec4<f32>(direction * speed, 0.0),
    speed,
    lifetime,
    emissionId,
    0u,
  );
}
`;

function packParams(
  config: TerraParticleEmitterConfig,
  firstEmissionId: number,
  count: number,
): ArrayBuffer {
  const bytes = new ArrayBuffer(PARAM_BYTES);
  const u32 = new Uint32Array(bytes);
  const f32 = new Float32Array(bytes);
  const shapeTag = config.shape === 'point' ? 0 : config.shape === 'sphere' ? 1 : 2;
  u32[0] = config.seed;
  u32[1] = shapeTag;
  u32[2] = count;
  u32[3] = firstEmissionId;
  f32[4] = config.origin[0];
  f32[5] = config.origin[1];
  f32[6] = config.origin[2];
  f32[7] = 0;
  f32[8] = config.radius;
  f32[9] = config.shape === 'cone' ? config.coneAngleRadians : 0;
  f32[10] = config.speed.min;
  f32[11] = config.speed.max;
  const direction = config.shape === 'sphere' ? [0, 0, 0] : config.direction;
  f32[12] = direction[0];
  f32[13] = direction[1];
  f32[14] = direction[2];
  f32[15] = 0;
  f32[16] = config.lifetime.min;
  f32[17] = config.lifetime.max;
  f32[18] = 0;
  f32[19] = 0;
  return bytes;
}

/** Creates a bounded GPU batch sampler; no readback is performed by dispatch(). */
export async function createTerraParticleEmitterGpuSampler(
  device: GPUDevice,
  rawConfig: unknown,
  firstEmissionId: number,
  count: number,
): Promise<TerraParticleEmitterGpuSampler> {
  const config = validateTerraParticleEmitterConfig(rawConfig);
  if (!Number.isSafeInteger(firstEmissionId) || firstEmissionId < 0 || firstEmissionId > 0xffff_ffff) {
    throw new TerraParticleEmitterGpuError('firstEmissionId must be an unsigned 32-bit integer');
  }
  if (!Number.isSafeInteger(count) || count < 1 || count > 0xffff_ffff) {
    throw new TerraParticleEmitterGpuError('count must be a positive u32 integer');
  }
  const outputBytes = count * SAMPLE_BYTES;
  const workgroups = Math.ceil(count / WORKGROUP_SIZE);
  if (!Number.isSafeInteger(outputBytes) || outputBytes > device.limits.maxBufferSize ||
      outputBytes > device.limits.maxStorageBufferBindingSize) {
    throw new TerraParticleEmitterGpuError('sample output exceeds device buffer/storage binding limits');
  }
  if (workgroups > device.limits.maxComputeWorkgroupsPerDimension) {
    throw new TerraParticleEmitterGpuError('sample count exceeds maxComputeWorkgroupsPerDimension');
  }

  let params: GPUBuffer | undefined;
  let sampleBuffer: GPUBuffer | undefined;
  let pipeline: GPUComputePipeline | undefined;
  let bindGroup: GPUBindGroup | undefined;
  const isDeviceLost = observeParticleDeviceLoss(device.lost);
  try {
    device.pushErrorScope('out-of-memory');
    try {
      device.pushErrorScope('validation');
    } catch (error) {
      const outOfMemoryPromise = device.popErrorScope();
      await outOfMemoryPromise;
      throw error;
    }
    let allocationThrown: unknown;
    let allocationDidThrow = false;
    try {
      params = device.createBuffer({ label: 'CPU/GPU emitter fixture params', size: PARAM_BYTES, usage: UNIFORM | COPY_DST });
      sampleBuffer = device.createBuffer({
        label: 'CPU/GPU emitter fixture samples',
        size: outputBytes,
        usage: STORAGE | COPY_SRC,
      });
      device.queue.writeBuffer(params, 0, packParams(config, firstEmissionId, count));
    } catch (error) {
      allocationDidThrow = true;
      allocationThrown = error;
    }
    const allocationValidationPromise = device.popErrorScope();
    const allocationOutOfMemoryPromise = device.popErrorScope();
    const [allocationValidation, allocationOutOfMemory] = await Promise.all([
      allocationValidationPromise,
      allocationOutOfMemoryPromise,
    ]);
    if (allocationDidThrow) throw allocationThrown;
    if (allocationValidation) {
      throw new TerraParticleEmitterGpuError(`emitter buffer validation failed: ${allocationValidation.message}`);
    }
    if (allocationOutOfMemory) {
      throw new TerraParticleEmitterGpuError(`emitter buffer allocation failed: ${allocationOutOfMemory.message}`);
    }
    if (isDeviceLost()) throw new TerraParticleEmitterGpuError('GPU device was lost during emitter setup');
    if (!params || !sampleBuffer) throw new TerraParticleEmitterGpuError('emitter buffers were not initialized');
    const paramsBuffer = params;
    const samplesBuffer = sampleBuffer;

    const module = device.createShaderModule({ label: 'deterministic particle emitter sampling WGSL', code: WGSL });
    const compilation = await module.getCompilationInfo();
    if (isDeviceLost()) throw new TerraParticleEmitterGpuError('GPU device was lost during emitter shader compilation');
    const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
    if (shaderErrors.length) {
      throw new TerraParticleEmitterGpuError(
        `emitter WGSL compilation failed: ${shaderErrors.map((entry) => `line ${entry.lineNum}: ${entry.message}`).join('; ')}`,
      );
    }

    device.pushErrorScope('out-of-memory');
    try {
      device.pushErrorScope('validation');
    } catch (error) {
      const outOfMemoryPromise = device.popErrorScope();
      await outOfMemoryPromise;
      throw error;
    }
    let pipelineThrown: unknown;
    let pipelineDidThrow = false;
    try {
      pipeline = device.createComputePipeline({
        label: 'deterministic emitter sample kernel',
        layout: 'auto',
        compute: { module, entryPoint: 'sampleEmitter' },
      });
      bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: paramsBuffer } },
          { binding: 1, resource: { buffer: samplesBuffer } },
        ],
      });
    } catch (error) {
      pipelineDidThrow = true;
      pipelineThrown = error;
    }
    const pipelineValidationPromise = device.popErrorScope();
    const pipelineOutOfMemoryPromise = device.popErrorScope();
    const [pipelineValidation, pipelineOutOfMemory] = await Promise.all([
      pipelineValidationPromise,
      pipelineOutOfMemoryPromise,
    ]);
    if (pipelineDidThrow) throw pipelineThrown;
    if (pipelineValidation) {
      throw new TerraParticleEmitterGpuError(`emitter pipeline validation failed: ${pipelineValidation.message}`);
    }
    if (pipelineOutOfMemory) {
      throw new TerraParticleEmitterGpuError(`emitter pipeline allocation failed: ${pipelineOutOfMemory.message}`);
    }
    if (isDeviceLost()) throw new TerraParticleEmitterGpuError('GPU device was lost during emitter pipeline creation');
  } catch (error) {
    sampleBuffer?.destroy();
    params?.destroy();
    if (error instanceof TerraParticleEmitterGpuError) throw error;
    throw new TerraParticleEmitterGpuError(
      `GPU emitter setup failed: ${error instanceof Error ? error.message : String(error)}`,
    );
  }
  if (!params || !sampleBuffer || !pipeline || !bindGroup) {
    sampleBuffer?.destroy();
    params?.destroy();
    throw new TerraParticleEmitterGpuError('GPU emitter resources were not initialized');
  }

  let disposed = false;
  const encodeSamples = (encoder: GPUCommandEncoder, batchFirstEmissionId: number, batchCount: number): void => {
    if (disposed) throw new TerraParticleEmitterGpuError('GPU emitter sampler has been disposed');
    if (isDeviceLost()) throw new TerraParticleEmitterGpuError('GPU emitter sampler is unavailable because its device was lost');
    if (!Number.isSafeInteger(batchFirstEmissionId) || batchFirstEmissionId < 0 || batchFirstEmissionId > 0xffff_ffff) {
      throw new TerraParticleEmitterGpuError('firstEmissionId must be an unsigned 32-bit integer');
    }
    if (!Number.isSafeInteger(batchCount) || batchCount < 1 || batchCount > count) {
      throw new TerraParticleEmitterGpuError('batch count must be in [1, sampler capacity]');
    }
    device.queue.writeBuffer(params!, 0, packParams(config, batchFirstEmissionId, batchCount));
    const pass = encoder.beginComputePass({ label: 'generate seeded emitter samples' });
    pass.setPipeline(pipeline!);
    pass.setBindGroup(0, bindGroup!);
    pass.dispatchWorkgroups(Math.ceil(batchCount / WORKGROUP_SIZE));
    pass.end();
  };

  return {
    config,
    firstEmissionId,
    count,
    sampleBuffer,
    encodeSamples,
    dispatch(): void {
      if (disposed) throw new TerraParticleEmitterGpuError('GPU emitter sampler has been disposed');
      if (isDeviceLost()) throw new TerraParticleEmitterGpuError('GPU emitter sampler is unavailable because its device was lost');
      const encoder = device.createCommandEncoder({ label: 'sample deterministic particle emitter batch' });
      encodeSamples(encoder, firstEmissionId, count);
      device.queue.submit([encoder.finish()]);
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      sampleBuffer!.destroy();
      params!.destroy();
    },
  };
}
