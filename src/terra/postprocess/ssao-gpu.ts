/**
 * Reusable upload-and-dispatch wrapper for the Terra SSAO compute kernel.
 *
 * Input depth is tightly packed Float32 WebGPU forward-Z normalized depth [0,1].
 * Input normals are tightly packed view-space xyz Float32 values. Geometry normals
 * must be non-zero; zero normals are allowed for background pixels. This helper
 * uploads those arrays into owned storage buffers, packs normals as vec4 for WGSL,
 * submits one compute dispatch, and leaves the result in outputBuffer. It never
 * maps/readbacks output. The helper owns its buffers, not the GPUDevice.
 */
import {
  TERRA_SSAO_MAX_PIXELS,
  computeSsaoReference,
  validateSsaoInput,
  type SsaoInput,
  type SsaoOptions,
} from './ssao.ts';
import { terraSsaoComputeShader } from './ssao-shader.ts';

const WORKGROUP_SIZE = 8;
const UNIFORM_BYTES = 144;
const FLOAT_BYTES = 4;

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

async function withGpuErrorScopes<T>(
  device: GPUDevice,
  label: string,
  operation: () => T,
): Promise<T> {
  let validationScopePushed = false;
  let outOfMemoryScopePushed = false;
  let result!: T;
  let operationFailed = false;
  let operationError: unknown;
  const scopeErrors: unknown[] = [];

  try {
    device.pushErrorScope('validation');
    validationScopePushed = true;
    device.pushErrorScope('out-of-memory');
    outOfMemoryScopePushed = true;
    result = operation();
  } catch (error) {
    operationFailed = true;
    operationError = error;
  }

  const pendingScopeResults: Promise<GPUError | null>[] = [];
  if (outOfMemoryScopePushed) {
    try {
      pendingScopeResults.push(device.popErrorScope());
    } catch (error) {
      scopeErrors.push(error);
    }
  }
  if (validationScopePushed) {
    try {
      pendingScopeResults.push(device.popErrorScope());
    } catch (error) {
      scopeErrors.push(error);
    }
  }
  for (const result of await Promise.allSettled(pendingScopeResults)) {
    if (result.status === 'rejected') scopeErrors.push(result.reason);
    else if (result.value) scopeErrors.push(result.value);
  }

  if (operationFailed) {
    const details = scopeErrors.length > 0
      ? ` Captured GPU scope errors: ${scopeErrors.map(errorMessage).join('; ')}.`
      : '';
    throw new Error(`${label} failed.${details}`, { cause: operationError });
  }
  if (scopeErrors.length > 0) {
    const details = scopeErrors.map(errorMessage).join('; ');
    throw new Error(`${label} failed: ${details}`, { cause: scopeErrors[0] });
  }
  return result;
}

function destroyBuffers(buffers: readonly GPUBuffer[], cause: unknown, label: string): never {
  const cleanupErrors: unknown[] = [];
  for (const buffer of buffers) {
    try {
      buffer.destroy();
    } catch (error) {
      cleanupErrors.push(error);
    }
  }
  const details = cleanupErrors.length > 0
    ? ` Cleanup also failed: ${cleanupErrors.map(errorMessage).join('; ')}.`
    : '';
  throw new Error(`${label}.${details}`, { cause });
}

export interface SsaoGpuLimits {
  readonly maxBufferSize: number;
  readonly maxStorageBufferBindingSize: number;
  readonly maxUniformBufferBindingSize: number;
  readonly maxComputeWorkgroupsPerDimension: number;
  readonly maxStorageBuffersPerShaderStage: number;
}

export interface SsaoGpuSizePlan {
  readonly pixelCount: number;
  readonly depthBytes: number;
  readonly normalBytes: number;
  readonly outputBytes: number;
  readonly workgroupsX: number;
  readonly workgroupsY: number;
}

/** Pure size/limit checks, exported for callers and Node-side tests. */
export function validateSsaoGpuSize(
  width: number,
  height: number,
  limits: SsaoGpuLimits,
): SsaoGpuSizePlan {
  if (!Number.isSafeInteger(width) || width < 1 || !Number.isSafeInteger(height) || height < 1) {
    throw new RangeError('SSAO GPU width and height must be positive safe integers.');
  }
  const pixelCount = width * height;
  if (!Number.isSafeInteger(pixelCount) || pixelCount > TERRA_SSAO_MAX_PIXELS) {
    throw new RangeError(`SSAO GPU pixel count exceeds limit ${TERRA_SSAO_MAX_PIXELS}.`);
  }
  const depthBytes = pixelCount * FLOAT_BYTES;
  const normalBytes = pixelCount * 4 * FLOAT_BYTES;
  const outputBytes = depthBytes;
  const workgroupsX = Math.ceil(width / WORKGROUP_SIZE);
  const workgroupsY = Math.ceil(height / WORKGROUP_SIZE);
  if (Math.max(depthBytes, normalBytes, outputBytes) > limits.maxBufferSize) {
    throw new RangeError('SSAO GPU buffers exceed device maxBufferSize.');
  }
  if (Math.max(depthBytes, normalBytes, outputBytes) > limits.maxStorageBufferBindingSize) {
    throw new RangeError('SSAO GPU storage input/output exceeds maxStorageBufferBindingSize.');
  }
  if (UNIFORM_BYTES > limits.maxUniformBufferBindingSize) {
    throw new RangeError('SSAO GPU uniforms exceed maxUniformBufferBindingSize.');
  }
  if (Math.max(workgroupsX, workgroupsY) > limits.maxComputeWorkgroupsPerDimension) {
    throw new RangeError('SSAO GPU dispatch exceeds maxComputeWorkgroupsPerDimension.');
  }
  if (limits.maxStorageBuffersPerShaderStage < 3) {
    throw new RangeError('SSAO GPU requires three storage buffers in the compute stage.');
  }
  return { pixelCount, depthBytes, normalBytes, outputBytes, workgroupsX, workgroupsY };
}

function packF32Matrix(matrix: ArrayLike<number>, label: string): Float32Array {
  const packed = new Float32Array(16);
  for (let index = 0; index < 16; index += 1) {
    const source = matrix[index]!;
    const value = Math.fround(source);
    if (!Number.isFinite(value) || (source !== 0 && value === 0)) {
      throw new RangeError(`SSAO GPU ${label}[${index}] is not representable as a nonzero Float32 value.`);
    }
    packed[index] = value;
  }
  return packed;
}

function validateSsaoGpuF32(
  input: SsaoInput,
  options: SsaoOptions,
): { readonly projection: Float32Array; readonly inverseProjection: Float32Array; readonly radius: number; readonly bias: number } {
  const projection = packF32Matrix(input.projection, 'projection');
  const inverseProjection = packF32Matrix(input.inverseProjection, 'inverseProjection');
  for (const [left, right] of [[projection, inverseProjection], [inverseProjection, projection]] as const) {
    for (let column = 0; column < 4; column += 1) {
      for (let row = 0; row < 4; row += 1) {
        let product = 0;
        for (let k = 0; k < 4; k += 1) {
          product += left[k * 4 + row]! * right[column * 4 + k]!;
        }
        const expected = row === column ? 1 : 0;
        if (!Number.isFinite(product) || Math.abs(product - expected) > 2e-3) {
          throw new RangeError('SSAO projection and inverseProjection must remain inverse after Float32 packing.');
        }
      }
    }
  }

  const radius = Math.fround(options.radius);
  const bias = Math.fround(options.bias);
  if (!Number.isFinite(radius) || radius <= 0) {
    throw new RangeError('SSAO GPU radius must remain positive and finite after Float32 packing.');
  }
  if (!Number.isFinite(bias) || (options.bias > 0 && bias === 0) || bias < 0 || bias >= radius) {
    throw new RangeError('SSAO GPU bias must remain finite, non-negative, and smaller than radius after Float32 packing.');
  }
  return { projection, inverseProjection, radius, bias };
}

export class SsaoGpuPass {
  readonly width: number;
  readonly height: number;
  readonly outputBuffer: GPUBuffer;
  readonly size: SsaoGpuSizePlan;
  private disposed = false;
  private readonly depthBuffer: GPUBuffer;
  private readonly normalBuffer: GPUBuffer;
  private readonly uniformBuffer: GPUBuffer;
  private readonly pipeline: GPUComputePipeline;
  private readonly bindGroup: GPUBindGroup;
  private readonly device: GPUDevice;

  private constructor(
    device: GPUDevice,
    width: number,
    height: number,
    size: SsaoGpuSizePlan,
    pipeline: GPUComputePipeline,
    bindGroup: GPUBindGroup,
    buffers: readonly GPUBuffer[],
  ) {
    this.device = device;
    this.width = width;
    this.height = height;
    this.size = size;
    this.pipeline = pipeline;
    this.bindGroup = bindGroup;
    this.depthBuffer = buffers[0]!;
    this.normalBuffer = buffers[1]!;
    this.outputBuffer = buffers[2]!;
    this.uniformBuffer = buffers[3]!;
    this.buffers = buffers;
  }

  private readonly buffers: readonly GPUBuffer[];

  static async create(device: GPUDevice, width: number, height: number): Promise<SsaoGpuPass> {
    const limits: SsaoGpuLimits = {
      maxBufferSize: device.limits.maxBufferSize,
      maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
      maxUniformBufferBindingSize: device.limits.maxUniformBufferBindingSize,
      maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
      maxStorageBuffersPerShaderStage: device.limits.maxStorageBuffersPerShaderStage,
    };
    const size = validateSsaoGpuSize(width, height, limits);
    const module = device.createShaderModule({ label: 'Terra SSAO compute shader', code: terraSsaoComputeShader });
    const compilation = await module.getCompilationInfo();
    const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
    if (shaderErrors.length > 0) {
      throw new Error('SSAO WGSL compilation failed: ' + shaderErrors.map((message) => message.message).join('\n'));
    }

    const pipeline = await withGpuErrorScopes(device, 'SSAO pipeline creation', () =>
      device.createComputePipeline({
        label: 'Terra SSAO 8-tap compute pipeline',
        layout: 'auto',
        compute: { module, entryPoint: 'main' },
      }),
    );

    const buffers: GPUBuffer[] = [];
    try {
      const bindGroup = await withGpuErrorScopes(device, 'SSAO buffer and bind group creation', () => {
        const depthBuffer = device.createBuffer({
          label: 'Terra SSAO depth storage',
          size: size.depthBytes,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        buffers.push(depthBuffer);
        const normalBuffer = device.createBuffer({
          label: 'Terra SSAO view-normal vec4 storage',
          size: size.normalBytes,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        buffers.push(normalBuffer);
        const outputBuffer = device.createBuffer({
          label: 'Terra SSAO visibility output',
          size: size.outputBytes,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
        });
        buffers.push(outputBuffer);
        const uniformBuffer = device.createBuffer({
          label: 'Terra SSAO matrices and parameters',
          size: UNIFORM_BYTES,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        buffers.push(uniformBuffer);
        return device.createBindGroup({
          label: 'Terra SSAO frame buffers',
          layout: pipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uniformBuffer } },
            { binding: 1, resource: { buffer: depthBuffer } },
            { binding: 2, resource: { buffer: normalBuffer } },
            { binding: 3, resource: { buffer: outputBuffer } },
          ],
        });
      });
      return new SsaoGpuPass(device, width, height, size, pipeline, bindGroup, buffers);
    } catch (error) {
      destroyBuffers(buffers, error, 'SSAO resource creation failed; partial buffers were released');
    }
  }

  /**
   * Validates, uploads, encodes, and submits one frame. outputBuffer is one
   * shared GPU buffer reused by every encode. Enqueue any GPU consumer immediately
   * after this call and before the next encode if it needs this frame's result;
   * queue order pairs each frame's writes with its dispatch. No readback occurs.
   * Device loss and recovery are the caller's responsibility.
   */
  encode(input: SsaoInput, options: SsaoOptions): GPUBuffer {
    if (this.disposed) throw new Error('SSAO GPU pass has been disposed.');
    validateSsaoInput(input, options);
    if (input.width !== this.width || input.height !== this.height) {
      throw new RangeError('SSAO input dimensions do not match the GPU pass allocation.');
    }
    const f32 = validateSsaoGpuF32(input, options);
    const depthUpload = input.depth.buffer instanceof ArrayBuffer
      ? input.depth
      : new Float32Array(input.depth);

    const packedNormals = new Float32Array(this.size.pixelCount * 4);
    for (let pixel = 0; pixel < this.size.pixelCount; pixel += 1) {
      const source = pixel * 3;
      const target = pixel * 4;
      packedNormals[target] = input.normals[source]!;
      packedNormals[target + 1] = input.normals[source + 1]!;
      packedNormals[target + 2] = input.normals[source + 2]!;
      packedNormals[target + 3] = 0;
    }
    const uniforms = new Float32Array(36);
    uniforms.set(f32.projection, 0);
    uniforms.set(f32.inverseProjection, 16);
    uniforms.set([this.width, this.height, f32.radius, f32.bias], 32);

    try {
      this.device.queue.writeBuffer(
        this.depthBuffer, 0, depthUpload.buffer as ArrayBuffer, depthUpload.byteOffset, depthUpload.byteLength,
      );
      this.device.queue.writeBuffer(this.normalBuffer, 0, packedNormals.buffer as ArrayBuffer, packedNormals.byteOffset, packedNormals.byteLength);
      this.device.queue.writeBuffer(this.uniformBuffer, 0, uniforms.buffer as ArrayBuffer, uniforms.byteOffset, uniforms.byteLength);
      const encoder = this.device.createCommandEncoder({ label: 'Terra SSAO dispatch' });
      const pass = encoder.beginComputePass({ label: 'Terra SSAO 8-tap pass' });
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, this.bindGroup);
      pass.dispatchWorkgroups(this.size.workgroupsX, this.size.workgroupsY);
      pass.end();
      this.device.queue.submit([encoder.finish()]);
      return this.outputBuffer;
    } catch (error) {
      this.dispose();
      throw new Error('SSAO GPU dispatch failed; owned buffers were released.', { cause: error });
    }
  }

  get isDisposed(): boolean { return this.disposed; }
  get ownedBufferCount(): number { return this.disposed ? 0 : this.buffers.length; }

  /** Release all buffers owned by this pass. Safe to call more than once. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const buffer of this.buffers) buffer.destroy();
  }
}

/** CPU oracle for tests/diagnostics; this is never called by encode(). */
export function computeSsaoGpuInputReference(input: SsaoInput, options: SsaoOptions): Float32Array {
  return computeSsaoReference(input, options);
}
