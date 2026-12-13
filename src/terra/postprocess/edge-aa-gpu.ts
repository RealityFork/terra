import { EDGE_AA_MAX_PIXELS, EDGE_AA_WGSL, type EdgeAaColorSpace, type EdgeAaOptions } from './edge-aa.ts';

export const EDGE_AA_GPU_RGBA_STRIDE_BYTES = 16;
export const EDGE_AA_GPU_PARAMS_BYTES = 32;
export interface EdgeAaGpuConfig { readonly width: number; readonly height: number; readonly colorSpace: EdgeAaColorSpace; readonly options?: EdgeAaOptions; }
export interface EdgeAaGpuValidatedConfig {
  readonly width: number; readonly height: number; readonly pixelCount: number; readonly bufferBytes: number;
  readonly workgroupsX: number; readonly workgroupsY: number; readonly colorSpace: EdgeAaColorSpace;
  readonly strength: number; readonly edgeThreshold: number; readonly alphaThreshold: number;
}
export interface EdgeAaGpuLimits {
  readonly maxBufferSize: number; readonly maxUniformBufferBindingSize: number; readonly maxStorageBufferBindingSize: number;
  readonly maxComputeWorkgroupsPerDimension: number; readonly maxStorageBuffersPerShaderStage: number;
}
export class EdgeAaGpuError extends Error {
  constructor(message: string, options?: ErrorOptions) { super(message, options); this.name = 'EdgeAaGpuError'; }
}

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

  const popPromises: Promise<GPUError | null>[] = [];
  if (outOfMemoryScopePushed) {
    try {
      popPromises.push(device.popErrorScope());
    } catch (error) {
      scopeErrors.push(error);
    }
  }
  if (validationScopePushed) {
    try {
      popPromises.push(device.popErrorScope());
    } catch (error) {
      scopeErrors.push(error);
    }
  }
  const popResults = await Promise.allSettled(popPromises);
  for (const result of popResults) {
    if (result.status === 'rejected') scopeErrors.push(result.reason);
    else if (result.value) scopeErrors.push(result.value);
  }

  if (operationFailed) {
    const details = scopeErrors.length > 0
      ? ` Captured GPU scope errors: ${scopeErrors.map(errorMessage).join('; ')}.`
      : '';
    throw new EdgeAaGpuError(`${label} failed.${details}`, { cause: operationError });
  }
  if (scopeErrors.length > 0) {
    throw new EdgeAaGpuError(
      `${label} failed: ${scopeErrors.map(errorMessage).join('; ')}`,
      { cause: scopeErrors[0] },
    );
  }
  return result;
}

function cleanupBuffers(buffers: readonly GPUBuffer[]): unknown[] {
  const errors: unknown[] = [];
  for (const buffer of buffers) {
    try {
      buffer.destroy();
    } catch (error) {
      errors.push(error);
    }
  }
  return errors;
}
export function validateEdgeAaGpuConfig(config: EdgeAaGpuConfig, limits?: EdgeAaGpuLimits): EdgeAaGpuValidatedConfig {
  if (!Number.isSafeInteger(config.width) || config.width < 1 || !Number.isSafeInteger(config.height) || config.height < 1) throw new EdgeAaGpuError('width and height must be positive safe integers');
  if (config.colorSpace !== 'linear' && config.colorSpace !== 'srgb') throw new EdgeAaGpuError('colorSpace must be explicitly linear or srgb');
  const pixelCount = config.width * config.height;
  if (!Number.isSafeInteger(pixelCount) || pixelCount > EDGE_AA_MAX_PIXELS) throw new EdgeAaGpuError('pixel count exceeds limit ' + EDGE_AA_MAX_PIXELS);
  const bufferBytes = pixelCount * EDGE_AA_GPU_RGBA_STRIDE_BYTES;
  const workgroupsX = Math.ceil(config.width / 8), workgroupsY = Math.ceil(config.height / 8);
  const strength = config.options?.strength ?? 0.25;
  const edgeThreshold = config.options?.edgeThreshold ?? 0.045;
  const alphaThreshold = config.options?.alphaThreshold ?? 0.999;
  if (!Number.isFinite(strength) || strength < 0 || strength > 0.5) throw new EdgeAaGpuError('strength must be in [0, 0.5]');
  if (!Number.isFinite(edgeThreshold) || edgeThreshold < 0 || edgeThreshold > 1) throw new EdgeAaGpuError('edgeThreshold must be in [0, 1]');
  if (!Number.isFinite(alphaThreshold) || alphaThreshold < 0 || alphaThreshold > 1) throw new EdgeAaGpuError('alphaThreshold must be in [0, 1]');
  if (limits) {
    if (limits.maxBufferSize < Math.max(bufferBytes, EDGE_AA_GPU_PARAMS_BYTES)) throw new EdgeAaGpuError('buffer size exceeds device maxBufferSize');
    if (limits.maxUniformBufferBindingSize < EDGE_AA_GPU_PARAMS_BYTES) throw new EdgeAaGpuError('parameter uniform exceeds device maxUniformBufferBindingSize');
    if (limits.maxStorageBufferBindingSize < bufferBytes) throw new EdgeAaGpuError('RGBA storage binding exceeds device maxStorageBufferBindingSize');
    if (limits.maxComputeWorkgroupsPerDimension < Math.max(workgroupsX, workgroupsY)) throw new EdgeAaGpuError('dispatch exceeds device maxComputeWorkgroupsPerDimension');
    if (limits.maxStorageBuffersPerShaderStage < 2) throw new EdgeAaGpuError('device requires at least two storage buffers per compute stage');
  }
  return { width: config.width, height: config.height, pixelCount, bufferBytes, workgroupsX, workgroupsY, colorSpace: config.colorSpace, strength, edgeThreshold, alphaThreshold };
}
export function validateEdgeAaLdrPixels(pixels: Float32Array, pixelCount: number): void {
  if (!(pixels instanceof Float32Array) || pixels.length !== pixelCount * 4) throw new EdgeAaGpuError('input must be a tightly packed Float32 RGBA array of the configured dimensions');
  for (let i = 0; i < pixels.length; i += 1) {
    if (!Number.isFinite(pixels[i]!) || pixels[i]! < 0 || pixels[i]! > 1) throw new EdgeAaGpuError('input component ' + i + ' must be finite and in [0, 1]');
  }
}
export interface EdgeAaGpuPass {
  readonly inputBuffer: GPUBuffer;
  readonly outputBuffer: GPUBuffer;
  readonly width: number;
  readonly height: number;
  readonly colorSpace: EdgeAaColorSpace;
  /** Upload validated tone-mapped LDR RGBA32F data; GPU tone mapping may write directly to inputBuffer. */
  uploadLdrPixels(pixels: Float32Array): void;
  /** Record this pass after tone mapping in the same command encoder. No readback occurs. */
  encodeAfterToneMap(encoder: GPUCommandEncoder): void;
  updateOptions(options: EdgeAaOptions): void;
  readonly disposed: boolean;
  dispose(): void;
}
/**
 * Allocate independent RGBA32F GPU input/output storage buffers and a compute pass.
 * Caller supplies tone-mapped [0,1] LDR input before encoding. GPU producers may
 * write inputBuffer directly, but must honor the same finite [0,1] contract. Output
 * is never mapped/read by this helper. Dimensions and color space are fixed for the
 * pass lifetime; create a new pass after resize.
 */
export async function createEdgeAaGpuPass(device: GPUDevice, config: EdgeAaGpuConfig): Promise<EdgeAaGpuPass> {
  const validated = validateEdgeAaGpuConfig(config, {
    maxBufferSize: device.limits.maxBufferSize,
    maxUniformBufferBindingSize: device.limits.maxUniformBufferBindingSize,
    maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
    maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
    maxStorageBuffersPerShaderStage: device.limits.maxStorageBuffersPerShaderStage,
  });
  const buffers: GPUBuffer[] = [];
  let setup: {
    inputBuffer: GPUBuffer;
    outputBuffer: GPUBuffer;
    paramsBuffer: GPUBuffer;
    pipeline: GPUComputePipeline;
    bindGroup: GPUBindGroup;
  };
  try {
    const initial = await withGpuErrorScopes(device, 'Edge AA buffer and shader creation', () => {
      const inputBuffer = device.createBuffer({ label: 'edge AA tone-mapped RGBA32F input', size: validated.bufferBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
      buffers.push(inputBuffer);
      const outputBuffer = device.createBuffer({ label: 'edge AA RGBA32F output', size: validated.bufferBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      buffers.push(outputBuffer);
      const paramsBuffer = device.createBuffer({ label: 'edge AA parameters', size: EDGE_AA_GPU_PARAMS_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      buffers.push(paramsBuffer);
      const module = device.createShaderModule({ label: 'edge AA compute shader', code: EDGE_AA_WGSL });
      return { inputBuffer, outputBuffer, paramsBuffer, module };
    });

    // Compilation is asynchronous, so no device error scope may remain open here.
    const compilation = await initial.module.getCompilationInfo();
    const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
    if (shaderErrors.length) {
      throw new EdgeAaGpuError('WGSL compilation failed: ' + shaderErrors.map((message) => message.message).join('\\n'));
    }

    setup = await withGpuErrorScopes(device, 'Edge AA pipeline and bind group creation', () => {
      const pipeline = device.createComputePipeline({
        label: 'edge AA compute pipeline',
        layout: 'auto',
        compute: { module: initial.module, entryPoint: 'main' },
      });
      const bindGroup = device.createBindGroup({
        label: 'edge AA input/output bindings',
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: initial.inputBuffer } },
          { binding: 1, resource: { buffer: initial.outputBuffer } },
          { binding: 2, resource: { buffer: initial.paramsBuffer } },
        ],
      });
      const bytes = new ArrayBuffer(EDGE_AA_GPU_PARAMS_BYTES), view = new DataView(bytes);
      view.setUint32(0, validated.width, true);
      view.setUint32(4, validated.height, true);
      view.setFloat32(8, validated.strength, true);
      view.setFloat32(12, validated.edgeThreshold, true);
      view.setFloat32(16, validated.alphaThreshold, true);
      view.setUint32(20, validated.colorSpace === 'srgb' ? 1 : 0, true);
      device.queue.writeBuffer(initial.paramsBuffer, 0, new Uint8Array(bytes));
      return {
        inputBuffer: initial.inputBuffer,
        outputBuffer: initial.outputBuffer,
        paramsBuffer: initial.paramsBuffer,
        pipeline,
        bindGroup,
      };
    });
  } catch (error) {
    const cleanupErrors = cleanupBuffers(buffers);
    const cleanupDetail = cleanupErrors.length > 0
      ? ` Cleanup also failed: ${cleanupErrors.map(errorMessage).join('; ')}.`
      : '';
    if (error instanceof EdgeAaGpuError) {
      if (cleanupDetail) throw new EdgeAaGpuError(error.message + cleanupDetail, { cause: error.cause ?? error });
      throw error;
    }
    throw new EdgeAaGpuError(
      'Could not create edge AA GPU pass: ' + errorMessage(error) + cleanupDetail,
      { cause: error },
    );
  }

  const { inputBuffer, outputBuffer, paramsBuffer, pipeline, bindGroup } = setup;
  const writeOptions = (options: EdgeAaOptions): void => {
    const checked = validateEdgeAaGpuConfig({ ...config, options });
    const bytes = new ArrayBuffer(EDGE_AA_GPU_PARAMS_BYTES), view = new DataView(bytes);
    view.setUint32(0, validated.width, true);
    view.setUint32(4, validated.height, true);
    view.setFloat32(8, checked.strength, true);
    view.setFloat32(12, checked.edgeThreshold, true);
    view.setFloat32(16, checked.alphaThreshold, true);
    view.setUint32(20, validated.colorSpace === 'srgb' ? 1 : 0, true);
    device.queue.writeBuffer(paramsBuffer, 0, new Uint8Array(bytes));
  };
  let disposed = false;
  const assertActive = (): void => { if (disposed) throw new EdgeAaGpuError('edge AA GPU pass is disposed'); };
  return {
    inputBuffer, outputBuffer, width: validated.width, height: validated.height, colorSpace: validated.colorSpace,
    get disposed() { return disposed; },
    uploadLdrPixels(pixels: Float32Array): void {
      assertActive();
      validateEdgeAaLdrPixels(pixels, validated.pixelCount);
      device.queue.writeBuffer(inputBuffer, 0, new Uint8Array(pixels.buffer as ArrayBuffer, pixels.byteOffset, pixels.byteLength));
    },
    encodeAfterToneMap(encoder: GPUCommandEncoder): void {
      assertActive();
      const pass = encoder.beginComputePass({ label: 'edge AA after tone mapping' });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(validated.workgroupsX, validated.workgroupsY);
      pass.end();
    },
    updateOptions(options: EdgeAaOptions): void { assertActive(); writeOptions(options); },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      cleanupBuffers(buffers);
    },
  };
}