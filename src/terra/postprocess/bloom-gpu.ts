import {
  TERRA_BLOOM_WGSL,
  validateTerraBloom,
  type TerraBloomLimits,
  type TerraBloomOptions,
} from './bloom.ts';

const STORAGE = 0x80;
const COPY_SRC = 0x04;
const COPY_DST = 0x08;
const UNIFORM = 0x40;
const WORKGROUP_SIZE = 8;
const MAX_DIMENSION = 4096;
export type TerraBloomGpuFormat = 'rgba32float';

export interface TerraBloomGpuConfig {
  readonly width: number;
  readonly height: number;
  readonly inputFormat: TerraBloomGpuFormat;
  readonly outputFormat: TerraBloomGpuFormat;
  readonly inputBuffer: GPUBuffer;
  readonly options: TerraBloomOptions;
}

export class TerraBloomGpuError extends Error {
  constructor(message: string, cause?: unknown) {
    super(message, cause === undefined ? undefined : { cause });
    this.name = 'TerraBloomGpuError';
  }
}

export interface TerraBloomGpuResources {
  readonly width: number;
  readonly height: number;
  readonly inputFormat: TerraBloomGpuFormat;
  readonly outputFormat: TerraBloomGpuFormat;
  readonly inputByteLength: number;
  readonly outputByteLength: number;
  readonly glowByteLength: number;
  /** Helper-owned linear RGBA32F output; suitable for a later tone-map pass. */
  readonly outputBuffer: GPUBuffer;
  /** Helper-owned half-resolution RGBA32F glow output, exposed for diagnostics/tests. */
  readonly glowBuffer: GPUBuffer;
  /** Queue-writes parameters; submit any earlier encoded command buffers before updating. */
  updateOptions(options: TerraBloomOptions): void;
  /** Encodes downsample, horizontal blur, vertical blur, then linear composite. */
  encode(encoder: GPUCommandEncoder): void;
  /** Idempotently destroys helper-owned buffers. The input buffer and device remain caller-owned. */
  dispose(): void;
}

function asBloomLimits(device: GPUDevice): TerraBloomLimits {
  return {
    maxBufferSize: device.limits.maxBufferSize,
    maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
    maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
  };
}

function validateConfig(device: GPUDevice, config: TerraBloomGpuConfig): {
  width: number; height: number; halfWidth: number; halfHeight: number; bytes: number; halfBytes: number;
} {
  if (config === null || typeof config !== 'object') throw new TerraBloomGpuError('config must be an object');
  if (config.inputFormat !== 'rgba32float' || config.outputFormat !== 'rgba32float') {
    throw new TerraBloomGpuError('inputFormat and outputFormat must both be rgba32float');
  }
  const { width, height, inputBuffer } = config;
  if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) ||
      width < 2 || height < 2 || width > MAX_DIMENSION || height > MAX_DIMENSION ||
      width % 2 !== 0 || height % 2 !== 0) {
    throw new TerraBloomGpuError(`dimensions must be even integers in [2,${MAX_DIMENSION}]`);
  }
  // Reuse the CPU reference's option/data-contract validation with a tiny
  // valid image; only the actual GPU allocation sizes are checked below.
  try {
    validateTerraBloom(new Float32Array(16), 2, 2, config.options, asBloomLimits(device));
  } catch (error) {
    throw new TerraBloomGpuError(error instanceof Error ? error.message : String(error));
  }
  if (device.limits.maxStorageBuffersPerShaderStage < 3) {
    throw new TerraBloomGpuError('device requires at least three storage buffers per compute stage');
  }
  const bytes = width * height * 16;
  const halfWidth = width / 2, halfHeight = height / 2;
  const halfBytes = halfWidth * halfHeight * 16;
  const limits = asBloomLimits(device);
  if (bytes > limits.maxBufferSize || bytes > limits.maxStorageBufferBindingSize ||
      halfBytes > limits.maxBufferSize || halfBytes > limits.maxStorageBufferBindingSize) {
    throw new TerraBloomGpuError('bloom buffers exceed device maxBufferSize or maxStorageBufferBindingSize');
  }
  if (Math.ceil(width / WORKGROUP_SIZE) > limits.maxComputeWorkgroupsPerDimension ||
      Math.ceil(height / WORKGROUP_SIZE) > limits.maxComputeWorkgroupsPerDimension) {
    throw new TerraBloomGpuError('bloom dispatch exceeds maxComputeWorkgroupsPerDimension');
  }
  if (inputBuffer === null || typeof inputBuffer !== 'object' ||
      !Number.isSafeInteger(inputBuffer.size) || inputBuffer.size < bytes) {
    throw new TerraBloomGpuError(`inputBuffer must contain at least ${bytes} bytes of RGBA32F data`);
  }
  if ((inputBuffer.usage & STORAGE) === 0) {
    throw new TerraBloomGpuError('inputBuffer must have STORAGE usage');
  }
  return { width, height, halfWidth, halfHeight, bytes, halfBytes };
}

function errorMessage(error: unknown): string {
  if (error instanceof Error) return error.message;
  if (error !== null && typeof error === 'object' && 'message' in error && typeof error.message === 'string') {
    return error.message;
  }
  return String(error);
}

async function withBloomGpuErrorScopes<T>(device: GPUDevice, operation: () => T): Promise<T> {
  let validationScopePushed = false;
  let outOfMemoryScopePushed = false;
  let operationFailed = false;
  let operationError: unknown;
  let result!: T;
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

  const pending: Promise<GPUError | null>[] = [];
  if (outOfMemoryScopePushed) {
    try { pending.push(device.popErrorScope()); } catch (error) { scopeErrors.push(error); }
  }
  if (validationScopePushed) {
    try { pending.push(device.popErrorScope()); } catch (error) { scopeErrors.push(error); }
  }
  for (const result of await Promise.allSettled(pending)) {
    if (result.status === 'rejected') scopeErrors.push(result.reason);
    else if (result.value) scopeErrors.push(result.value);
  }

  if (operationFailed) {
    const details = scopeErrors.length > 0
      ? ` Captured GPU scope errors: ${scopeErrors.map(errorMessage).join('; ')}.`
      : '';
    throw new Error(`WebGPU bloom setup failed: ${errorMessage(operationError)}.${details}`, { cause: operationError });
  }
  if (scopeErrors.length > 0) {
    throw new Error(`WebGPU bloom setup failed: ${scopeErrors.map(errorMessage).join('; ')}`, { cause: scopeErrors[0] });
  }
  return result;
}

function destroyBloomBuffers(buffers: readonly GPUBuffer[]): unknown[] {
  const errors: unknown[] = [];
  for (const buffer of buffers) {
    try { buffer.destroy(); } catch (error) { errors.push(error); }
  }
  return errors;
}

function parameterBytes(width: number, height: number, options: TerraBloomOptions): Uint8Array<ArrayBuffer> {
  const bytes = new Uint8Array(new ArrayBuffer(32));
  const view = new DataView(bytes.buffer);
  view.setUint32(0, width, true);
  view.setUint32(4, height, true);
  view.setUint32(8, width / 2, true);
  view.setUint32(12, height / 2, true);
  view.setFloat32(16, options.threshold, true);
  view.setFloat32(20, options.knee, true);
  view.setUint32(24, options.radius, true);
  view.setFloat32(28, options.intensity, true);
  return bytes;
}

export async function createTerraBloomGpuResources(
  device: GPUDevice,
  config: TerraBloomGpuConfig,
): Promise<TerraBloomGpuResources> {
  const dimensions = validateConfig(device, config);
  const { width, height, halfWidth, halfHeight, bytes, halfBytes } = dimensions;
  const owned: GPUBuffer[] = [];
  let disposed = false;
  const createBuffer = (label: string, size: number, usage: number): GPUBuffer => {
    const buffer = device.createBuffer({ label, size, usage });
    owned.push(buffer);
    return buffer;
  };
  try {
    const [low, horizontal, glow, output, params] = await withBloomGpuErrorScopes(device, () => {
      const low = createBuffer('Terra bloom threshold downsample RGBA32F', halfBytes, STORAGE);
      const horizontal = createBuffer('Terra bloom horizontal blur RGBA32F', halfBytes, STORAGE);
      const glow = createBuffer('Terra bloom vertical blur RGBA32F', halfBytes, STORAGE | COPY_SRC);
      const output = createBuffer('Terra bloom linear composite RGBA32F', bytes, STORAGE | COPY_SRC);
      const params = createBuffer('Terra bloom parameters', 32, UNIFORM | COPY_DST);
      device.queue.writeBuffer(params, 0, parameterBytes(width, height, config.options));
      return [low, horizontal, glow, output, params] as const;
    });

    const module = device.createShaderModule({ label: 'Terra bloom WGSL', code: TERRA_BLOOM_WGSL });
    const entries = ['downsample', 'blurX', 'blurY', 'composite'] as const;
    const pipelines = await Promise.all(entries.map((entryPoint) => device.createComputePipelineAsync({
      label: `Terra bloom ${entryPoint}`,
      layout: 'auto',
      compute: { module, entryPoint },
    })));
    const bindGroup = (
      pipeline: GPUComputePipeline,
      input: GPUBuffer,
      target: GPUBuffer,
      glowInput?: GPUBuffer,
    ): GPUBindGroup => device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: input } },
        { binding: 1, resource: { buffer: target } },
        { binding: 2, resource: { buffer: params } },
        ...(glowInput ? [{ binding: 3, resource: { buffer: glowInput } }] : []),
      ],
    });
    const groups = await withBloomGpuErrorScopes(device, () => [
      bindGroup(pipelines[0]!, config.inputBuffer, low),
      bindGroup(pipelines[1]!, low, horizontal),
      bindGroup(pipelines[2]!, horizontal, glow),
      bindGroup(pipelines[3]!, config.inputBuffer, output, glow),
    ] as const);
    return {
      width, height,
      inputFormat: config.inputFormat,
      outputFormat: config.outputFormat,
      inputByteLength: bytes,
      outputByteLength: bytes,
      glowByteLength: halfBytes,
      outputBuffer: output,
      glowBuffer: glow,
      updateOptions(nextOptions): void {
        if (disposed) throw new TerraBloomGpuError('bloom resources have been disposed');
        try {
          validateTerraBloom(new Float32Array(16), 2, 2, nextOptions, asBloomLimits(device));
        } catch (error) {
          throw new TerraBloomGpuError(error instanceof Error ? error.message : String(error));
        }
        device.queue.writeBuffer(params, 0, parameterBytes(width, height, nextOptions));
      },
      encode(encoder): void {
        if (disposed) throw new TerraBloomGpuError('bloom resources have been disposed');
        if (encoder === null || typeof encoder !== 'object') throw new TerraBloomGpuError('encoder must be an object');
        const dispatches: readonly [number, number][] = [
          [Math.ceil(halfWidth / WORKGROUP_SIZE), Math.ceil(halfHeight / WORKGROUP_SIZE)],
          [Math.ceil(halfWidth / WORKGROUP_SIZE), Math.ceil(halfHeight / WORKGROUP_SIZE)],
          [Math.ceil(halfWidth / WORKGROUP_SIZE), Math.ceil(halfHeight / WORKGROUP_SIZE)],
          [Math.ceil(width / WORKGROUP_SIZE), Math.ceil(height / WORKGROUP_SIZE)],
        ];
        for (let index = 0; index < pipelines.length; index += 1) {
          const pass = encoder.beginComputePass({ label: `Terra bloom ${entries[index]}` });
          pass.setPipeline(pipelines[index]!);
          pass.setBindGroup(0, groups[index]!);
          pass.dispatchWorkgroups(dispatches[index]![0], dispatches[index]![1]);
          pass.end();
        }
      },
      dispose(): void {
        if (disposed) return;
        disposed = true;
        const cleanupErrors = destroyBloomBuffers(owned);
        if (cleanupErrors.length > 0) {
          throw new TerraBloomGpuError(`Bloom resource cleanup failed: ${cleanupErrors.map(errorMessage).join('; ')}`, cleanupErrors[0]);
        }
      },
    };
  } catch (error) {
    const cleanupErrors = destroyBloomBuffers(owned);
    const cleanupDetails = cleanupErrors.length > 0
      ? ` Cleanup also failed: ${cleanupErrors.map(errorMessage).join('; ')}.`
      : '';
    const cause = error instanceof Error && 'cause' in error ? error.cause : error;
    if (error instanceof TerraBloomGpuError) {
      throw new TerraBloomGpuError(`${error.message}${cleanupDetails}`, cause);
    }
    throw new TerraBloomGpuError(`${errorMessage(error)}${cleanupDetails}`, cause);
  }
}
