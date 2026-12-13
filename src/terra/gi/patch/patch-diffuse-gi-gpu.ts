/**
 * Reusable GPU pass for bounded one-bounce diffuse patch transport.
 *
 * Call encode(patches, triangles) with caller-owned scene data and explicit
 * visibility blockers. Inputs are validated, packed and queued before the
 * dispatch. The output stays in an owned storage buffer; this API never maps
 * or reads it back. Consume the returned buffer in queue order before issuing
 * another encode if the consumer needs this frame's result.
 */
import {
  TERRA_PATCH_DIFFUSE_GI_WGSL,
  TERRA_PATCH_GI_MAX_PATCHES,
  TERRA_PATCH_GI_MAX_TRIANGLES,
  TERRA_PATCH_GI_MAX_SAMPLES_PER_RECEIVER,
  TERRA_PATCH_GI_MAX_TOTAL_SAMPLES,
  TERRA_PATCH_GI_PATCH_STRIDE_FLOATS,
  TERRA_PATCH_GI_TRIANGLE_STRIDE_FLOATS,
  packTerraPatchGiPatches,
  packTerraPatchGiTriangles,
  validateTerraPatchGiInput,
  type TerraDiffusePatch,
  type TerraGiTriangle,
} from './patch-diffuse-gi.ts';
import { TERRA_PATCH_DIFFUSE_GI_SAMPLED_WGSL } from './patch-diffuse-gi-sampled-wgsl.ts';

const FLOAT_BYTES = Float32Array.BYTES_PER_ELEMENT;
const PARAMS_BYTES = 16;
const WORKGROUP_SIZE = 64;
const PATCH_BYTES = TERRA_PATCH_GI_PATCH_STRIDE_FLOATS * FLOAT_BYTES;
const TRIANGLE_BYTES = TERRA_PATCH_GI_TRIANGLE_STRIDE_FLOATS * FLOAT_BYTES;

export interface TerraPatchGiGpuLimits {
  readonly maxBufferSize: number;
  readonly maxStorageBufferBindingSize: number;
  readonly maxUniformBufferBindingSize: number;
  readonly maxComputeWorkgroupsPerDimension: number;
  readonly maxStorageBuffersPerShaderStage: number;
}

export interface TerraPatchGiGpuCapacity {
  readonly patchCapacity: number;
  readonly triangleCapacity: number;
  readonly patchBufferBytes: number;
  readonly triangleBufferBytes: number;
  readonly outputBufferBytes: number;
  readonly workgroupsX: number;
}

export class TerraPatchGiGpuError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'TerraPatchGiGpuError';
  }
}

export function validateTerraPatchGiGpuCapacity(
  patchCapacity: number,
  triangleCapacity: number,
  limits?: TerraPatchGiGpuLimits,
): TerraPatchGiGpuCapacity {
  if (!Number.isSafeInteger(patchCapacity) || patchCapacity < 1 || patchCapacity > TERRA_PATCH_GI_MAX_PATCHES) {
    throw new TerraPatchGiGpuError('patchCapacity must be in [1, ' + TERRA_PATCH_GI_MAX_PATCHES + ']');
  }
  if (!Number.isSafeInteger(triangleCapacity) || triangleCapacity < 0 || triangleCapacity > TERRA_PATCH_GI_MAX_TRIANGLES) {
    throw new TerraPatchGiGpuError('triangleCapacity must be in [0, ' + TERRA_PATCH_GI_MAX_TRIANGLES + ']');
  }
  const patchBufferBytes = patchCapacity * PATCH_BYTES;
  // WGSL runtime arrays cannot have zero length, even when triangleCount is zero.
  const triangleBufferBytes = Math.max(1, triangleCapacity) * TRIANGLE_BYTES;
  const outputBufferBytes = patchCapacity * 16;
  const workgroupsX = Math.ceil(patchCapacity / WORKGROUP_SIZE);
  if (limits) {
    const storageBytes = Math.max(patchBufferBytes, triangleBufferBytes, outputBufferBytes);
    if (storageBytes > limits.maxBufferSize) throw new TerraPatchGiGpuError('GI buffers exceed device maxBufferSize');
    if (storageBytes > limits.maxStorageBufferBindingSize) {
      throw new TerraPatchGiGpuError('GI storage binding exceeds device maxStorageBufferBindingSize');
    }
    if (PARAMS_BYTES > limits.maxBufferSize) throw new TerraPatchGiGpuError('GI params exceed device maxBufferSize');
    if (PARAMS_BYTES > limits.maxUniformBufferBindingSize) {
      throw new TerraPatchGiGpuError('GI params exceed device maxUniformBufferBindingSize');
    }
    if (workgroupsX > limits.maxComputeWorkgroupsPerDimension) {
      throw new TerraPatchGiGpuError('GI dispatch exceeds device maxComputeWorkgroupsPerDimension');
    }
    if (limits.maxStorageBuffersPerShaderStage < 3) {
      throw new TerraPatchGiGpuError('GI compute pass requires three storage buffers per shader stage');
    }
  }
  return { patchCapacity, triangleCapacity, patchBufferBytes, triangleBufferBytes, outputBufferBytes, workgroupsX };
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

async function withCreationScopes<T>(device: GPUDevice, label: string, operation: () => T): Promise<T> {
  let validation = false;
  let oom = false;
  let failed = false;
  let cause: unknown;
  let value!: T;
  const errors: unknown[] = [];
  try {
    device.pushErrorScope('validation');
    validation = true;
    device.pushErrorScope('out-of-memory');
    oom = true;
    value = operation();
  } catch (error) {
    failed = true;
    cause = error;
  }
  const pending: Promise<GPUError | null>[] = [];
  if (oom) {
    try { pending.push(device.popErrorScope()); } catch (error) { errors.push(error); }
  }
  if (validation) {
    try { pending.push(device.popErrorScope()); } catch (error) { errors.push(error); }
  }
  for (const result of await Promise.allSettled(pending)) {
    if (result.status === 'rejected') errors.push(result.reason);
    else if (result.value) errors.push(result.value);
  }
  if (failed || errors.length) {
    const details = errors.length ? ': ' + errors.map(messageOf).join('; ') : '';
    throw new TerraPatchGiGpuError(label + ' failed' + details, { cause: failed ? cause : errors[0] });
  }
  return value;
}

function destroyAll(buffers: readonly GPUBuffer[]): void {
  for (const buffer of buffers) {
    try { buffer.destroy(); } catch { /* best-effort cleanup, including device loss */ }
  }
}

export interface TerraPatchDiffuseGiGpuPass {
  readonly outputBuffer: GPUBuffer;
  readonly capacity: TerraPatchGiGpuCapacity;
  readonly disposed: boolean;
  readonly deviceLost: boolean;
  /** Validate/queue new patches and explicit blockers, submit one dispatch, return the owned output buffer. */
  encode(patches: readonly TerraDiffusePatch[], triangles: readonly TerraGiTriangle[]): GPUBuffer;
  dispose(): void;
}

export async function createTerraPatchDiffuseGiGpuPass(
  device: GPUDevice,
  patchCapacity: number,
  triangleCapacity: number,
): Promise<TerraPatchDiffuseGiGpuPass> {
  const limits: TerraPatchGiGpuLimits = {
    maxBufferSize: device.limits.maxBufferSize,
    maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
    maxUniformBufferBindingSize: device.limits.maxUniformBufferBindingSize,
    maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
    maxStorageBuffersPerShaderStage: device.limits.maxStorageBuffersPerShaderStage,
  };
  const capacity = validateTerraPatchGiGpuCapacity(patchCapacity, triangleCapacity, limits);
  const buffers: GPUBuffer[] = [];
  let lost = false;
  let lossMessage = '';
  void device.lost.then((info) => {
    lost = true;
    lossMessage = info.message || 'device lost';
    destroyAll(buffers);
  });

  try {
    const initial = await withCreationScopes(device, 'GI shader module and buffer allocation', () => {
      const patchBuffer = device.createBuffer({
        label: 'Terra patch GI patch records',
        size: capacity.patchBufferBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      buffers.push(patchBuffer);
      const triangleBuffer = device.createBuffer({
        label: 'Terra patch GI visibility triangles',
        size: capacity.triangleBufferBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      buffers.push(triangleBuffer);
      const outputBuffer = device.createBuffer({
        label: 'Terra patch GI outgoing radiance',
        size: capacity.outputBufferBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      buffers.push(outputBuffer);
      const paramsBuffer = device.createBuffer({
        label: 'Terra patch GI counts',
        size: PARAMS_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      buffers.push(paramsBuffer);
      const module = device.createShaderModule({
        label: 'Terra bounded one-bounce patch GI WGSL',
        code: TERRA_PATCH_DIFFUSE_GI_WGSL,
      });
      return { patchBuffer, triangleBuffer, outputBuffer, paramsBuffer, module };
    });
    const compilation = await initial.module.getCompilationInfo();
    const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
    if (shaderErrors.length > 0) {
      throw new TerraPatchGiGpuError('GI WGSL compilation failed: ' + shaderErrors.map((item) => item.message).join('; '));
    }
    if (lost) throw new TerraPatchGiGpuError('GI device was lost during initialization: ' + lossMessage);
    const setup = await withCreationScopes(device, 'GI pipeline and bind group creation', () => {
      const pipeline = device.createComputePipeline({
        label: 'Terra one-bounce patch GI pipeline',
        layout: 'auto',
        compute: { module: initial.module, entryPoint: 'main' },
      });
      const bindGroup = device.createBindGroup({
        label: 'Terra patch GI buffers and counts',
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: initial.patchBuffer } },
          { binding: 1, resource: { buffer: initial.triangleBuffer } },
          { binding: 2, resource: { buffer: initial.outputBuffer } },
          { binding: 3, resource: { buffer: initial.paramsBuffer } },
        ],
      });
      return { pipeline, bindGroup };
    });
    if (lost) throw new TerraPatchGiGpuError('GI device was lost during initialization: ' + lossMessage);

    let disposed = false;
    const assertActive = (): void => {
      if (disposed) throw new TerraPatchGiGpuError('GI GPU pass is disposed');
      if (lost) throw new TerraPatchGiGpuError('GI GPU device is lost: ' + lossMessage);
    };
    const pass: TerraPatchDiffuseGiGpuPass = {
      outputBuffer: initial.outputBuffer,
      capacity,
      get disposed() { return disposed; },
      get deviceLost() { return lost; },
      encode(patches, triangles): GPUBuffer {
        assertActive();
        // This validates user arrays, records and dense array shapes before any queue write.
        const checked = validateTerraPatchGiInput(patches, triangles);
        if (checked.patches.length > capacity.patchCapacity) {
          throw new TerraPatchGiGpuError('patch count exceeds allocated patchCapacity');
        }
        if (checked.triangles.length > capacity.triangleCapacity) {
          throw new TerraPatchGiGpuError('triangle count exceeds allocated triangleCapacity');
        }
        const packedPatches = packTerraPatchGiPatches(checked.patches);
        const packedTriangles = packTerraPatchGiTriangles(checked.triangles);
        const params = new Uint32Array([checked.patches.length, checked.triangles.length, 0, 0]);
        try {
          device.queue.writeBuffer(initial.patchBuffer, 0, new Uint8Array(
            packedPatches.buffer as ArrayBuffer, packedPatches.byteOffset, packedPatches.byteLength,
          ));
          device.queue.writeBuffer(initial.triangleBuffer, 0, new Uint8Array(
            packedTriangles.buffer as ArrayBuffer, packedTriangles.byteOffset, packedTriangles.byteLength,
          ));
          device.queue.writeBuffer(initial.paramsBuffer, 0, params);
          const encoder = device.createCommandEncoder({ label: 'Terra patch GI dispatch' });
          const compute = encoder.beginComputePass({ label: 'Terra one-bounce patch GI' });
          compute.setPipeline(setup.pipeline);
          compute.setBindGroup(0, setup.bindGroup);
          compute.dispatchWorkgroups(Math.ceil(checked.patches.length / WORKGROUP_SIZE));
          compute.end();
          device.queue.submit([encoder.finish()]);
          return initial.outputBuffer;
        } catch (error) {
          pass.dispose();
          throw new TerraPatchGiGpuError('GI input upload or dispatch failed; owned buffers were released', { cause: error });
        }
      },
      dispose(): void {
        if (disposed) return;
        disposed = true;
        destroyAll(buffers);
      },
    };
    return pass;
  } catch (error) {
    destroyAll(buffers);
    if (error instanceof TerraPatchGiGpuError) throw error;
    throw new TerraPatchGiGpuError('Could not initialize GI GPU pass: ' + messageOf(error), { cause: error });
  }
}

export interface TerraPatchDiffuseGiSampledGpuPass {
  readonly outputBuffer: GPUBuffer;
  readonly capacity: TerraPatchGiGpuCapacity;
  readonly disposed: boolean;
  readonly deviceLost: boolean;
  /**
   * Uniformly samples non-self source patches with replacement, then estimates their full sum.
   * For a per-call output snapshot, enqueue the consumer copy before calling encode again;
   * the returned outputBuffer is reused by later submissions.
   */
  encode(
    patches: readonly TerraDiffusePatch[],
    triangles: readonly TerraGiTriangle[],
    options: { readonly samplesPerReceiver: number; readonly seed: number },
  ): GPUBuffer;
  dispose(): void;
}

/**
 * Bounded stochastic variant of the one-bounce patch solver. Each output uses
 * deterministic seeded uniform sampling with replacement over all other
 * patches. The product of sample count and patch count is capped; output stays
 * in an owned GPU buffer and is never read back here. The seed is explicit so
 * callers can invalidate temporal history whenever inputs or sampling
 * configuration changes.
 */
export async function createTerraPatchDiffuseGiSampledGpuPass(
  device: GPUDevice,
  patchCapacity: number,
  triangleCapacity: number,
): Promise<TerraPatchDiffuseGiSampledGpuPass> {
  const limits: TerraPatchGiGpuLimits = {
    maxBufferSize: device.limits.maxBufferSize,
    maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
    maxUniformBufferBindingSize: device.limits.maxUniformBufferBindingSize,
    maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
    maxStorageBuffersPerShaderStage: device.limits.maxStorageBuffersPerShaderStage,
  };
  const capacity = validateTerraPatchGiGpuCapacity(patchCapacity, triangleCapacity, limits);
  const buffers: GPUBuffer[] = [];
  let lost = false;
  let lossMessage = '';
  void device.lost.then((info) => {
    lost = true;
    lossMessage = info.message || 'device lost';
    destroyAll(buffers);
  });

  try {
    const initial = await withCreationScopes(device, 'sampled GI shader module and buffer allocation', () => {
      const patchBuffer = device.createBuffer({
        label: 'Terra sampled patch GI patch records',
        size: capacity.patchBufferBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      buffers.push(patchBuffer);
      const triangleBuffer = device.createBuffer({
        label: 'Terra sampled patch GI visibility triangles',
        size: capacity.triangleBufferBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      buffers.push(triangleBuffer);
      const outputBuffer = device.createBuffer({
        label: 'Terra sampled patch GI outgoing radiance',
        size: capacity.outputBufferBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      buffers.push(outputBuffer);
      const paramsBuffer = device.createBuffer({
        label: 'Terra sampled patch GI counts and seed',
        size: PARAMS_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      buffers.push(paramsBuffer);
      const module = device.createShaderModule({
        label: 'Terra bounded sampled one-bounce patch GI WGSL',
        code: TERRA_PATCH_DIFFUSE_GI_SAMPLED_WGSL,
      });
      return { patchBuffer, triangleBuffer, outputBuffer, paramsBuffer, module };
    });
    const compilation = await initial.module.getCompilationInfo();
    const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
    if (shaderErrors.length > 0) {
      throw new TerraPatchGiGpuError(
        'sampled GI WGSL compilation failed: ' + shaderErrors.map((item) => item.message).join('; '),
      );
    }
    if (lost) throw new TerraPatchGiGpuError('sampled GI device was lost during initialization: ' + lossMessage);
    const setup = await withCreationScopes(device, 'sampled GI pipeline and bind group creation', () => {
      const pipeline = device.createComputePipeline({
        label: 'Terra sampled one-bounce patch GI pipeline',
        layout: 'auto',
        compute: { module: initial.module, entryPoint: 'main' },
      });
      const bindGroup = device.createBindGroup({
        label: 'Terra sampled patch GI buffers and params',
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: initial.patchBuffer } },
          { binding: 1, resource: { buffer: initial.triangleBuffer } },
          { binding: 2, resource: { buffer: initial.outputBuffer } },
          { binding: 3, resource: { buffer: initial.paramsBuffer } },
        ],
      });
      return { pipeline, bindGroup };
    });
    if (lost) throw new TerraPatchGiGpuError('sampled GI device was lost during initialization: ' + lossMessage);

    let disposed = false;
    const assertActive = (): void => {
      if (disposed) throw new TerraPatchGiGpuError('sampled GI GPU pass is disposed');
      if (lost) throw new TerraPatchGiGpuError('sampled GI GPU device is lost: ' + lossMessage);
    };
    const pass: TerraPatchDiffuseGiSampledGpuPass = {
      outputBuffer: initial.outputBuffer,
      capacity,
      get disposed() { return disposed; },
      get deviceLost() { return lost; },
      encode(patches, triangles, options): GPUBuffer {
        assertActive();
        const checked = validateTerraPatchGiInput(patches, triangles);
        if (checked.patches.length > capacity.patchCapacity) {
          throw new TerraPatchGiGpuError('patch count exceeds allocated patchCapacity');
        }
        if (checked.triangles.length > capacity.triangleCapacity) {
          throw new TerraPatchGiGpuError('triangle count exceeds allocated triangleCapacity');
        }
        if (!Number.isSafeInteger(options?.samplesPerReceiver) ||
            options.samplesPerReceiver < 1 ||
            options.samplesPerReceiver > TERRA_PATCH_GI_MAX_SAMPLES_PER_RECEIVER) {
          throw new TerraPatchGiGpuError(
            'samplesPerReceiver must be in [1, ' + TERRA_PATCH_GI_MAX_SAMPLES_PER_RECEIVER + ']',
          );
        }
        if (!Number.isSafeInteger(options?.seed) || options.seed < 0 || options.seed > 0xffffffff) {
          throw new TerraPatchGiGpuError('seed must be an unsigned 32-bit integer');
        }
        if (checked.patches.length * options.samplesPerReceiver > TERRA_PATCH_GI_MAX_TOTAL_SAMPLES) {
          throw new TerraPatchGiGpuError('patchCount * samplesPerReceiver exceeds the total sample cap');
        }
        const packedPatches = packTerraPatchGiPatches(checked.patches);
        const packedTriangles = packTerraPatchGiTriangles(checked.triangles);
        const params = new Uint32Array([
          checked.patches.length, checked.triangles.length, options.samplesPerReceiver, options.seed,
        ]);
        try {
          device.queue.writeBuffer(initial.patchBuffer, 0, new Uint8Array(
            packedPatches.buffer as ArrayBuffer, packedPatches.byteOffset, packedPatches.byteLength,
          ));
          device.queue.writeBuffer(initial.triangleBuffer, 0, new Uint8Array(
            packedTriangles.buffer as ArrayBuffer, packedTriangles.byteOffset, packedTriangles.byteLength,
          ));
          device.queue.writeBuffer(initial.paramsBuffer, 0, params);
          const encoder = device.createCommandEncoder({ label: 'Terra sampled patch GI dispatch' });
          const compute = encoder.beginComputePass({ label: 'Terra one-bounce sampled patch GI' });
          compute.setPipeline(setup.pipeline);
          compute.setBindGroup(0, setup.bindGroup);
          compute.dispatchWorkgroups(Math.ceil(checked.patches.length / WORKGROUP_SIZE));
          compute.end();
          device.queue.submit([encoder.finish()]);
          return initial.outputBuffer;
        } catch (error) {
          pass.dispose();
          throw new TerraPatchGiGpuError(
            'sampled GI input upload or dispatch failed; owned buffers were released',
            { cause: error },
          );
        }
      },
      dispose(): void {
        if (disposed) return;
        disposed = true;
        destroyAll(buffers);
      },
    };
    return pass;
  } catch (error) {
    destroyAll(buffers);
    if (error instanceof TerraPatchGiGpuError) throw error;
    throw new TerraPatchGiGpuError('Could not initialize sampled GI GPU pass: ' + messageOf(error), { cause: error });
  }
}
