import { terraBloomCpu, type TerraBloomOptions } from './bloom.ts';
import { createTerraBloomGpuResources, type TerraBloomGpuResources } from './bloom-gpu.ts';
import { createEdgeAaGpuPass, type EdgeAaGpuPass } from './edge-aa-gpu.ts';
import { edgeAaCpu, type EdgeAaOptions } from './edge-aa.ts';

export const POSTPROCESS_CHAIN_HDR_FORMAT = 'linear-rgba32float' as const;
export const POSTPROCESS_CHAIN_LDR_FORMAT = 'linear-ldr-rgba32float' as const;
export const POSTPROCESS_CHAIN_TONEMAP = 'reinhard' as const;
export const POSTPROCESS_CHAIN_PARAMS_BYTES = 16;
const STORAGE = 0x80;
const COPY_DST = 0x08;
const COPY_SRC = 0x04;
const UNIFORM = 0x40;
const WORKGROUP_SIZE = 8;

export interface TerraPostprocessChainConfig {
  readonly width: number;
  readonly height: number;
  /** Explicit HDR input contract: linear-light RGB RGBA32F. */
  readonly inputFormat: typeof POSTPROCESS_CHAIN_HDR_FORMAT;
  /** The chain contains one explicit simple Reinhard display transform. */
  readonly toneMap: typeof POSTPROCESS_CHAIN_TONEMAP;
  readonly bloom?: TerraBloomOptions | false;
  readonly edgeAa?: EdgeAaOptions | false;
}
export interface TerraPostprocessChainLimits {
  readonly maxBufferSize: number;
  readonly maxUniformBufferBindingSize: number;
  readonly maxStorageBufferBindingSize: number;
  readonly maxComputeWorkgroupsPerDimension: number;
  readonly maxStorageBuffersPerShaderStage: number;
}
export interface TerraPostprocessChainValidatedConfig {
  readonly width: number; readonly height: number; readonly pixelCount: number; readonly bufferBytes: number;
  readonly workgroupsX: number; readonly workgroupsY: number;
}
export class TerraPostprocessChainError extends Error {
  constructor(message: string) { super(message); this.name = 'TerraPostprocessChainError'; }
}

function cleanupPostprocessResources(
  aa: EdgeAaGpuPass | undefined,
  bloom: TerraBloomGpuResources | undefined,
  buffers: readonly GPUBuffer[],
): string[] {
  const failures: string[] = [];
  const attempt = (label: string, cleanup: (() => void) | undefined): void => {
    if (!cleanup) return;
    try { cleanup(); } catch (error) {
      failures.push(label + ': ' + (error instanceof Error ? error.message : String(error)));
    }
  };
  attempt('edge-AA dispose', aa ? () => aa.dispose() : undefined);
  attempt('bloom dispose', bloom ? () => bloom.dispose() : undefined);
  buffers.forEach((buffer, index) => attempt('owned buffer ' + index + ' destroy', () => buffer.destroy()));
  return failures;
}

function withCleanupFailures(primary: unknown, failures: readonly string[]): TerraPostprocessChainError {
  const message = primary instanceof Error ? primary.message : String(primary);
  const result = new TerraPostprocessChainError(failures.length
    ? message + '; cleanup also failed: ' + failures.join('; ')
    : message);
  (result as Error & { cause?: unknown }).cause = primary;
  return result;
}

async function withPostprocessErrorScopes<T>(
  device: GPUDevice,
  label: string,
  operation: () => T,
  includeOutOfMemory = false,
): Promise<T> {
  let validationOpen = false;
  let memoryOpen = false;
  let value: T | undefined;
  let operationFailed = false;
  let operationFailure: unknown;
  const diagnostics: string[] = [];
  try {
    if (includeOutOfMemory) {
      device.pushErrorScope('out-of-memory');
      memoryOpen = true;
    }
    device.pushErrorScope('validation');
    validationOpen = true;
    value = operation();
  } catch (error) {
    operationFailed = true;
    operationFailure = error;
  }
  const pending: Array<{ label: string; promise: Promise<GPUError | null> }> = [];
  if (validationOpen) {
    try { pending.push({ label: 'validation', promise: device.popErrorScope() }); }
    catch (error) { diagnostics.push('validation scope pop failed: ' + String(error)); }
  }
  if (memoryOpen) {
    try { pending.push({ label: 'out-of-memory', promise: device.popErrorScope() }); }
    catch (error) { diagnostics.push('out-of-memory scope pop failed: ' + String(error)); }
  }
  const results = await Promise.allSettled(pending.map((entry) => entry.promise));
  for (let i = 0; i < results.length; i += 1) {
    const result = results[i]!;
    const scopeLabel = pending[i]!.label;
    if (result.status === 'rejected') diagnostics.push(scopeLabel + ' scope rejected: ' + String(result.reason));
    else if (result.value) diagnostics.push(scopeLabel + ': ' + result.value.message);
  }
  if (operationFailed) {
    const cause = operationFailure;
    const message = label + ' failed: ' + (cause instanceof Error ? cause.message : String(cause)) +
      (diagnostics.length ? '; GPU diagnostics: ' + diagnostics.join('; ') : '');
    const error = new TerraPostprocessChainError(message);
    (error as Error & { cause?: unknown }).cause = cause;
    throw error;
  }
  if (diagnostics.length) throw new TerraPostprocessChainError(label + ' failed: ' + diagnostics.join('; '));
  return value as T;
}
export interface TerraPostprocessChain {
  readonly width: number;
  readonly height: number;
  readonly inputBuffer: GPUBuffer;
  /** Linear LDR RGBA32F output. Storage-readable by downstream GPU passes. */
  readonly outputBuffer: GPUBuffer;
  readonly hasBloom: boolean;
  readonly hasEdgeAa: boolean;
  readonly disposed: boolean;
  /**
   * Queue-write validated linear HDR RGBA32F. Call before encoding/submitting the chain;
   * after encoding, submit that command buffer before issuing another upload.
   */
  uploadHdrPixels(pixels: Float32Array): void;
  /**
   * Record bloom (if enabled), Reinhard tone map, then edge-AA (if enabled), in this order.
   * Does not submit; the caller submits this command encoder once after recording downstream work.
   */
  encodeAfterHdrRender(encoder: GPUCommandEncoder): void;
  /** Queue-write bloom parameters; submit any previously encoded command buffer first. */
  updateBloomOptions(options: TerraBloomOptions): void;
  /** Queue-write AA parameters; submit any previously encoded command buffer first. */
  updateEdgeAaOptions(options: EdgeAaOptions): void;
  /** Dimensions cannot change in place; dispose this chain and create another for resize. */
  resize(width: number, height: number): void;
  /** Idempotent. Call after submitting the final command buffer that references this chain. */
  dispose(): void;
}

export function validateTerraPostprocessChainConfig(config: TerraPostprocessChainConfig, limits: TerraPostprocessChainLimits): TerraPostprocessChainValidatedConfig {
  if (!Object.values(limits).every((value) => Number.isSafeInteger(value) && value > 0)) throw new TerraPostprocessChainError('device limits must be positive safe integers');
  if (config.inputFormat !== POSTPROCESS_CHAIN_HDR_FORMAT) throw new TerraPostprocessChainError('inputFormat must be linear-rgba32float');
  if (config.toneMap !== POSTPROCESS_CHAIN_TONEMAP) throw new TerraPostprocessChainError('toneMap must explicitly be reinhard');
  if (!Number.isSafeInteger(config.width) || config.width < 1 || !Number.isSafeInteger(config.height) || config.height < 1) throw new TerraPostprocessChainError('width and height must be positive safe integers');
  const pixelCount = config.width * config.height;
  if (!Number.isSafeInteger(pixelCount) || pixelCount > 4_194_304) throw new TerraPostprocessChainError('postprocess pixel count exceeds 4194304');
  const bufferBytes = pixelCount * 16;
  const workgroupsX = Math.ceil(config.width / WORKGROUP_SIZE), workgroupsY = Math.ceil(config.height / WORKGROUP_SIZE);
  if (bufferBytes > limits.maxBufferSize || bufferBytes > limits.maxStorageBufferBindingSize) throw new TerraPostprocessChainError('postprocess RGBA32F buffers exceed device limits');
  if (POSTPROCESS_CHAIN_PARAMS_BYTES > limits.maxUniformBufferBindingSize) throw new TerraPostprocessChainError('tone-map parameters exceed device maxUniformBufferBindingSize');
  if (Math.max(workgroupsX, workgroupsY) > limits.maxComputeWorkgroupsPerDimension) throw new TerraPostprocessChainError('tone-map dispatch exceeds maxComputeWorkgroupsPerDimension');
  if (limits.maxStorageBuffersPerShaderStage < 2) throw new TerraPostprocessChainError('tone-map requires two storage buffers per compute stage');
  if (config.bloom !== undefined && config.bloom !== false && (config.width % 2 !== 0 || config.height % 2 !== 0)) throw new TerraPostprocessChainError('bloom requires even dimensions; omit bloom or use even dimensions');
  return { width: config.width, height: config.height, pixelCount, bufferBytes, workgroupsX, workgroupsY };
}

/** Validate a linear HDR array: non-negative finite Float32 RGB and straight alpha in [0,1]. */
export function validateTerraPostprocessHdr(pixels: Float32Array, pixelCount: number): void {
  if (!(pixels instanceof Float32Array) || pixels.length !== pixelCount * 4) throw new TerraPostprocessChainError('HDR input must be a tightly packed Float32 RGBA array of the configured dimensions');
  for (let i = 0; i < pixels.length; i += 1) {
    const value = pixels[i]!;
    if (!Number.isFinite(value)) throw new TerraPostprocessChainError('HDR component ' + i + ' must be finite');
    if (i % 4 === 3) {
      if (value < 0 || value > 1) throw new TerraPostprocessChainError('HDR alpha at component ' + i + ' must be in [0, 1]');
    } else if (value < 0) throw new TerraPostprocessChainError('linear HDR RGB component ' + i + ' must be non-negative');
  }
}

/** CPU reference using the same optional bloom → Reinhard → optional linear-LDR AA order. */
export function terraPostprocessChainCpu(
  hdr: Float32Array,
  width: number,
  height: number,
  config: Pick<TerraPostprocessChainConfig, 'bloom' | 'edgeAa'>,
): Float32Array {
  if (!Number.isSafeInteger(width) || width < 1 || !Number.isSafeInteger(height) || height < 1) throw new TerraPostprocessChainError('width and height must be positive safe integers');
  const pixelCount = width * height;
  validateTerraPostprocessHdr(hdr, pixelCount);
  const scene = config.bloom === false || config.bloom === undefined
    ? hdr.slice()
    : terraBloomCpu(hdr, width, height, config.bloom).composite;
  const toneMapped = new Float32Array(hdr.length);
  for (let i = 0; i < scene.length; i += 4) {
    toneMapped[i] = scene[i]! / (1 + scene[i]!);
    toneMapped[i + 1] = scene[i + 1]! / (1 + scene[i + 1]!);
    toneMapped[i + 2] = scene[i + 2]! / (1 + scene[i + 2]!);
    toneMapped[i + 3] = scene[i + 3]!;
  }
  return config.edgeAa === false || config.edgeAa === undefined
    ? toneMapped
    : edgeAaCpu({ width, height, pixels: toneMapped, colorSpace: 'linear' }, config.edgeAa);
}

const TONEMAP_WGSL = `
struct Params { width: u32, height: u32, _pad0: u32, _pad1: u32, };
@group(0) @binding(0) var<storage, read> hdrInput: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> ldrOutput: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> params: Params;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) { return; }
  let index = gid.y * params.width + gid.x;
  let hdr = hdrInput[index];
  let nonnegative = max(hdr.rgb, vec3<f32>(0.0));
  let reinhard = nonnegative / (vec3<f32>(1.0) + nonnegative);
  ldrOutput[index] = vec4<f32>(reinhard, clamp(hdr.a, 0.0, 1.0));
}
`;

export async function createTerraPostprocessChain(
  device: GPUDevice,
  config: TerraPostprocessChainConfig,
): Promise<TerraPostprocessChain> {
  const checked = validateTerraPostprocessChainConfig(config, device.limits);
  const { pixelCount: pixels, bufferBytes: bytes, workgroupsX: groupsX, workgroupsY: groupsY } = checked;
  const owned: GPUBuffer[] = [];
  let hdrInput: GPUBuffer | undefined;
  let fallbackOutput: GPUBuffer | undefined;
  let bloom: TerraBloomGpuResources | undefined;
  let aa: EdgeAaGpuPass | undefined;
  let disposed = false;
  try {
    await withPostprocessErrorScopes(device, 'postprocess RGBA32F buffer allocation', () => {
      hdrInput = device.createBuffer({ label: 'postprocess linear HDR RGBA32F input', size: bytes, usage: STORAGE | COPY_DST | COPY_SRC });
      owned.push(hdrInput);
      if (!config.edgeAa) {
        fallbackOutput = device.createBuffer({ label: 'postprocess Reinhard linear LDR RGBA32F output', size: bytes, usage: STORAGE | COPY_SRC });
        owned.push(fallbackOutput);
      }
    }, true);
    if (config.bloom !== undefined && config.bloom !== false) {
      bloom = await createTerraBloomGpuResources(device, {
        width: config.width, height: config.height, inputFormat: 'rgba32float', outputFormat: 'rgba32float', inputBuffer: hdrInput!, options: config.bloom,
      });
    }
    if (config.edgeAa) aa = await createEdgeAaGpuPass(device, { width: config.width, height: config.height, colorSpace: 'linear', options: config.edgeAa });
    const mapTarget = aa?.inputBuffer ?? fallbackOutput;
    const mapSource = bloom?.outputBuffer ?? hdrInput;
    if (!mapTarget || !mapSource || mapTarget.size < bytes || mapSource.size < bytes ||
        (mapTarget.usage & STORAGE) === 0 || (mapSource.usage & STORAGE) === 0) {
      throw new TerraPostprocessChainError('tone-map source and target must be capacity-checked STORAGE RGBA32F buffers');
    }
    let params!: GPUBuffer;
    let module!: GPUShaderModule;
    await withPostprocessErrorScopes(device, 'postprocess tone-map parameter allocation', () => {
      params = device.createBuffer({ label: 'postprocess Reinhard parameters', size: POSTPROCESS_CHAIN_PARAMS_BYTES, usage: UNIFORM | COPY_DST });
      owned.push(params);
      const uniform = new ArrayBuffer(POSTPROCESS_CHAIN_PARAMS_BYTES), view = new DataView(uniform);
      view.setUint32(0, config.width, true); view.setUint32(4, config.height, true);
      device.queue.writeBuffer(params, 0, new Uint8Array(uniform));
      module = device.createShaderModule({ label: 'postprocess Reinhard WGSL', code: TONEMAP_WGSL });
    }, true);
    const compilation = await module.getCompilationInfo();
    const errors = compilation.messages.filter((message) => message.type === 'error');
    if (errors.length) throw new TerraPostprocessChainError('Reinhard WGSL compilation failed: ' + errors.map((message) => message.message).join('\n'));
    const { pipeline, bindGroup } = await withPostprocessErrorScopes(device, 'postprocess pipeline and bind-group setup', () => {
      const pipeline = device.createComputePipeline({ label: 'postprocess Reinhard compute', layout: 'auto', compute: { module, entryPoint: 'main' } });
      const bindGroup = device.createBindGroup({
        label: 'postprocess Reinhard linear input/output',
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: mapSource } },
          { binding: 1, resource: { buffer: mapTarget } },
          { binding: 2, resource: { buffer: params } },
        ],
      });
      return { pipeline, bindGroup };
    });
    const finalOutput = aa?.outputBuffer ?? fallbackOutput;
    if (!finalOutput) throw new TerraPostprocessChainError('postprocess output allocation failed');
    return {
      width: config.width,
      height: config.height,
      inputBuffer: hdrInput!,
      outputBuffer: finalOutput,
      hasBloom: bloom !== undefined,
      hasEdgeAa: aa !== undefined,
      get disposed() { return disposed; },
      uploadHdrPixels(values: Float32Array): void {
        if (disposed) throw new TerraPostprocessChainError('postprocess chain is disposed');
        validateTerraPostprocessHdr(values, pixels);
        device.queue.writeBuffer(hdrInput!, 0, new Uint8Array(values.buffer as ArrayBuffer, values.byteOffset, values.byteLength));
      },
      encodeAfterHdrRender(encoder: GPUCommandEncoder): void {
        if (disposed) throw new TerraPostprocessChainError('postprocess chain is disposed');
        if (bloom) bloom.encode(encoder);
        const pass = encoder.beginComputePass({ label: 'postprocess Reinhard tone map after bloom' });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(groupsX, groupsY);
        pass.end();
        if (aa) aa.encodeAfterToneMap(encoder);
      },
      updateBloomOptions(options: TerraBloomOptions): void {
        if (disposed) throw new TerraPostprocessChainError('postprocess chain is disposed');
        if (!bloom) throw new TerraPostprocessChainError('bloom is disabled for this chain');
        bloom.updateOptions(options);
      },
      updateEdgeAaOptions(options: EdgeAaOptions): void {
        if (disposed) throw new TerraPostprocessChainError('postprocess chain is disposed');
        if (!aa) throw new TerraPostprocessChainError('edge-AA is disabled for this chain');
        aa.updateOptions(options);
      },
      resize(width: number, height: number): void {
        if (disposed) throw new TerraPostprocessChainError('postprocess chain is disposed');
        if (width === config.width && height === config.height) return;
        throw new TerraPostprocessChainError('postprocess chain dimensions are immutable; dispose and create a new chain to resize');
      },
      dispose(): void {
        if (disposed) return;
        disposed = true;
        const cleanupFailures = cleanupPostprocessResources(aa, bloom, owned);
        if (cleanupFailures.length) {
          throw new TerraPostprocessChainError('postprocess dispose cleanup failed: ' + cleanupFailures.join('; '));
        }
      },
    };
  } catch (error) {
    const cleanupFailures = cleanupPostprocessResources(aa, bloom, owned);
    if (error instanceof TerraPostprocessChainError && cleanupFailures.length === 0) throw error;
    throw withCleanupFailures(error, cleanupFailures);
  }
}
