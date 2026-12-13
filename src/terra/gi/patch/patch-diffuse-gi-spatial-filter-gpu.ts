import {
  validateTerraPatchGiGpuCapacity,
  TerraPatchGiGpuError,
  type TerraPatchGiGpuCapacity,
  type TerraPatchGiGpuLimits,
} from './patch-diffuse-gi-gpu.ts';
import {
  TERRA_PATCH_GI_MAX_PATCHES,
  TERRA_PATCH_GI_MAX_TRIANGLES,
  packTerraPatchGiPatches,
  packTerraPatchGiTriangles,
  validateTerraPatchGiInput,
  type TerraDiffusePatch,
  type TerraGiTriangle,
} from './patch-diffuse-gi.ts';
import {
  TERRA_PATCH_GI_SPATIAL_MAX_RADIANCE,
  TerraPatchGiSpatialFilterError,
  type TerraPatchGiSpatialFilterOptions,
} from './patch-diffuse-gi-spatial-filter.ts';
import { TERRA_PATCH_DIFFUSE_GI_SPATIAL_FILTER_WGSL } from './patch-diffuse-gi-spatial-filter-wgsl.ts';

const PARAMS_BYTES = 16;
const WORKGROUP_SIZE = 64;
const RGBA_BYTES = 16;
const TRIANGLE_BYTES = 48;

export class TerraPatchGiSpatialGpuError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'TerraPatchGiSpatialGpuError';
  }
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

async function withScopes<T>(device: GPUDevice, label: string, operation: () => T): Promise<T> {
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
    throw new TerraPatchGiSpatialGpuError(
      label + ' failed' + (errors.length ? ': ' + errors.map(messageOf).join('; ') : ''),
      { cause: failed ? cause : errors[0] },
    );
  }
  return value;
}

function destroyAll(buffers: readonly GPUBuffer[]): void {
  for (const buffer of buffers) {
    try { buffer.destroy(); } catch { /* best effort during rollback and loss */ }
  }
}

export interface TerraPatchGiSpatialGpuPass {
  /** Caller-owned storage buffer with one rgba32f-like vec4<f32> per patch. */
  readonly inputRadianceBuffer: GPUBuffer;
  readonly maxInputRadiance: number;
  /** Owned reusable filtered vec4<f32> output buffer. */
  readonly outputBuffer: GPUBuffer;
  readonly capacity: TerraPatchGiGpuCapacity;
  readonly disposed: boolean;
  readonly deviceLost: boolean;
  /** Queue one spatial pass. Copy output before the next encode if a snapshot is needed. */
  encode(
    patches: readonly TerraDiffusePatch[],
    triangles: readonly TerraGiTriangle[],
    options: TerraPatchGiSpatialFilterOptions,
  ): GPUBuffer;
  dispose(): void;
}

/**
 * GPU spatial filtering over a caller-owned rgba32f storage buffer. The buffer
 * layout matches the sampled GI pass output (one vec4 per patch, alpha=1 for
 * present values). Missing records use alpha=0. The caller must provide finite
 * nonnegative RGB and alpha exactly 0 or 1; this helper cannot validate GPU
 * contents without reading them back. Valid RGB is capped at
 * TERRA_PATCH_GI_SPATIAL_MAX_RADIANCE, the maximum one-bounce sum with the
 * current patch cap. This pass does no per-frame CPU readback.
 */
export async function createTerraPatchGiSpatialGpuPass(
  device: GPUDevice,
  patchCapacity: number,
  triangleCapacity: number,
  inputRadianceBuffer: GPUBuffer,
): Promise<TerraPatchGiSpatialGpuPass> {
  if (!inputRadianceBuffer ||
      (inputRadianceBuffer.usage & GPUBufferUsage.STORAGE) === 0 ||
      inputRadianceBuffer.size < patchCapacity * RGBA_BYTES) {
    throw new TerraPatchGiSpatialGpuError('inputRadianceBuffer must have STORAGE usage and space for patchCapacity vec4 values');
  }
  const limits: TerraPatchGiGpuLimits = {
    maxBufferSize: device.limits.maxBufferSize,
    maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
    maxUniformBufferBindingSize: device.limits.maxUniformBufferBindingSize,
    maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
    maxStorageBuffersPerShaderStage: device.limits.maxStorageBuffersPerShaderStage,
  };
  const capacity = validateTerraPatchGiGpuCapacity(patchCapacity, triangleCapacity, limits);
  if (limits.maxStorageBuffersPerShaderStage < 4) {
    throw new TerraPatchGiSpatialGpuError('spatial GI filtering requires four storage buffers per shader stage');
  }
  if (capacity.patchCapacity > TERRA_PATCH_GI_MAX_PATCHES || capacity.triangleCapacity > TERRA_PATCH_GI_MAX_TRIANGLES) {
    throw new TerraPatchGiSpatialGpuError('spatial filter capacity exceeds its fixed scene caps');
  }

  const buffers: GPUBuffer[] = [];
  let lost = false;
  let lossMessage = '';
  void device.lost.then((info) => {
    lost = true;
    lossMessage = info.message || 'device lost';
    destroyAll(buffers);
  });

  try {
    const initial = await withScopes(device, 'spatial GI shader and buffer allocation', () => {
      const patchBuffer = device.createBuffer({
        label: 'Terra GI spatial filter patch geometry',
        size: capacity.patchBufferBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      buffers.push(patchBuffer);
      const triangleBuffer = device.createBuffer({
        label: 'Terra GI spatial filter blockers',
        size: capacity.triangleBufferBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      buffers.push(triangleBuffer);
      const outputBuffer = device.createBuffer({
        label: 'Terra GI spatial filtered radiance',
        size: capacity.outputBufferBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      buffers.push(outputBuffer);
      const paramsBuffer = device.createBuffer({
        label: 'Terra GI spatial filter parameters',
        size: PARAMS_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      buffers.push(paramsBuffer);
      const module = device.createShaderModule({
        label: 'Terra blocker-aware patch GI spatial filter WGSL',
        code: TERRA_PATCH_DIFFUSE_GI_SPATIAL_FILTER_WGSL,
      });
      return { patchBuffer, triangleBuffer, outputBuffer, paramsBuffer, module };
    });
    const compilation = await initial.module.getCompilationInfo();
    const errors = compilation.messages.filter((message) => message.type === 'error');
    if (errors.length) {
      throw new TerraPatchGiSpatialGpuError('spatial filter WGSL compilation failed: ' + errors.map(x => x.message).join('; '));
    }
    if (lost) throw new TerraPatchGiSpatialGpuError('device lost during spatial filter setup: ' + lossMessage);
    const setup = await withScopes(device, 'spatial GI pipeline and bind group creation', () => {
      const pipeline = device.createComputePipeline({
        label: 'Terra blocker-aware patch GI spatial filter pipeline',
        layout: 'auto',
        compute: { module: initial.module, entryPoint: 'main' },
      });
      const bindGroup = device.createBindGroup({
        label: 'Terra spatial filter input and geometry buffers',
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: initial.patchBuffer } },
          { binding: 1, resource: { buffer: inputRadianceBuffer, size: capacity.outputBufferBytes } },
          { binding: 2, resource: { buffer: initial.triangleBuffer } },
          { binding: 3, resource: { buffer: initial.outputBuffer } },
          { binding: 4, resource: { buffer: initial.paramsBuffer } },
        ],
      });
      return { pipeline, bindGroup };
    });
    if (lost) throw new TerraPatchGiSpatialGpuError('device lost during spatial filter setup: ' + lossMessage);

    let disposed = false;
    const assertActive = (): void => {
      if (disposed) throw new TerraPatchGiSpatialGpuError('spatial GI GPU pass is disposed');
      if (lost) throw new TerraPatchGiSpatialGpuError('spatial GI GPU device is lost: ' + lossMessage);
    };
    const pass: TerraPatchGiSpatialGpuPass = {
      inputRadianceBuffer,
      maxInputRadiance: TERRA_PATCH_GI_SPATIAL_MAX_RADIANCE,
      outputBuffer: initial.outputBuffer,
      capacity,
      get disposed() { return disposed; },
      get deviceLost() { return lost; },
      encode(patches, triangles, options): GPUBuffer {
        assertActive();
        let checked;
        try {
          checked = validateTerraPatchGiInput(patches, triangles);
        } catch (error) {
          throw new TerraPatchGiSpatialGpuError(messageOf(error), { cause: error });
        }
        if (checked.patches.length > capacity.patchCapacity) {
          throw new TerraPatchGiSpatialGpuError('patch count exceeds allocated patchCapacity');
        }
        if (checked.triangles.length > capacity.triangleCapacity) {
          throw new TerraPatchGiSpatialGpuError('triangle count exceeds allocated triangleCapacity');
        }
        const requestedRadius = options?.radius;
        if (!Number.isFinite(requestedRadius) || requestedRadius <= 0 || requestedRadius > 1e4) {
          throw new TerraPatchGiSpatialGpuError('radius must be finite and in (0, 10000]');
        }
        const radius = Math.fround(requestedRadius);
        if (!Number.isFinite(radius) || radius <= 0) {
          throw new TerraPatchGiSpatialGpuError('radius must remain finite and positive after Float32 rounding');
        }
        const requestedNormalDot = options?.minNormalDot ?? 0.85;
        if (!Number.isFinite(requestedNormalDot) || requestedNormalDot < -1 || requestedNormalDot >= 1) {
          throw new TerraPatchGiSpatialGpuError('minNormalDot must be finite and in [-1, 1)');
        }
        const minNormalDot = Math.fround(requestedNormalDot);
        if (!Number.isFinite(minNormalDot) || minNormalDot < -1 || minNormalDot >= 1) {
          throw new TerraPatchGiSpatialGpuError('minNormalDot must remain in [-1, 1) after Float32 rounding');
        }
        const packedPatches = packTerraPatchGiPatches(checked.patches);
        const packedTriangles = packTerraPatchGiTriangles(checked.triangles);
        const paramsBytes = new ArrayBuffer(PARAMS_BYTES);
        const view = new DataView(paramsBytes);
        view.setUint32(0, checked.patches.length, true);
        view.setUint32(4, checked.triangles.length, true);
        view.setFloat32(8, radius, true);
        view.setFloat32(12, minNormalDot, true);
        try {
          device.queue.writeBuffer(initial.patchBuffer, 0, new Uint8Array(
            packedPatches.buffer as ArrayBuffer, packedPatches.byteOffset, packedPatches.byteLength,
          ));
          device.queue.writeBuffer(initial.triangleBuffer, 0, new Uint8Array(
            packedTriangles.buffer as ArrayBuffer, packedTriangles.byteOffset, packedTriangles.byteLength,
          ));
          device.queue.writeBuffer(initial.paramsBuffer, 0, paramsBytes);
          const encoder = device.createCommandEncoder({ label: 'Terra GI spatial filter dispatch' });
          const compute = encoder.beginComputePass({ label: 'Terra blocker-aware spatial GI filter' });
          compute.setPipeline(setup.pipeline);
          compute.setBindGroup(0, setup.bindGroup);
          compute.dispatchWorkgroups(Math.ceil(checked.patches.length / WORKGROUP_SIZE));
          compute.end();
          device.queue.submit([encoder.finish()]);
          return initial.outputBuffer;
        } catch (error) {
          pass.dispose();
          throw new TerraPatchGiSpatialGpuError('spatial filter upload or dispatch failed; owned buffers released', { cause: error });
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
    if (error instanceof TerraPatchGiSpatialGpuError || error instanceof TerraPatchGiGpuError) {
      throw error;
    }
    if (error instanceof TerraPatchGiSpatialFilterError) {
      throw new TerraPatchGiSpatialGpuError(error.message, { cause: error });
    }
    throw new TerraPatchGiSpatialGpuError('could not initialize spatial GI GPU pass: ' + messageOf(error), { cause: error });
  }
}
