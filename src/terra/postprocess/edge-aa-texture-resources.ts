import { EDGE_AA_MAX_PIXELS, type EdgeAaOptions } from './edge-aa.ts';
import {
  EdgeAaTextureError,
  createEdgeAaTexturePass,
  validateEdgeAaTextureConfig,
  type EdgeAaTexturePass,
} from './edge-aa-texture.ts';

const MAX_DIMENSION = 8192;
const PARAMS_BYTES = 32;
const BYTES_PER_PIXEL = 4;
const MAX_OWNED_PEAK_BYTES = 2 * (EDGE_AA_MAX_PIXELS * BYTES_PER_PIXEL + PARAMS_BYTES);

export interface EdgeAaTextureResourcesConfig {
  readonly width: number;
  readonly height: number;
  readonly colorSpace: 'linear' | 'srgb';
  readonly sourceFormat: 'rgba8unorm' | 'bgra8unorm';
  readonly outputFormat: 'rgba8unorm' | 'bgra8unorm';
  readonly options?: EdgeAaOptions;
}
export interface EdgeAaTextureResourceCandidate {
  readonly width: number;
  readonly height: number;
  readonly texture: GPUTexture;
  readonly view: GPUTextureView;
  readonly pass: EdgeAaTexturePass;
  /** Estimate of one owned source texture plus its pass uniform buffer. */
  readonly footprintBytes: number;
}
export type EdgeAaTextureCandidateAllocator = (
  width: number,
  height: number,
  options: EdgeAaOptions,
) => Promise<EdgeAaTextureResourceCandidate>;
export interface EdgeAaTextureResourceLimits {
  readonly maxTextureDimension2D: number;
  readonly maxUniformBufferBindingSize: number;
  readonly maxSampledTexturesPerShaderStage: number;
  readonly maxColorAttachments: number;
}
export class EdgeAaTextureResourcesError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'EdgeAaTextureResourcesError';
  }
}
export function estimateEdgeAaTextureCandidateBytes(width: number, height: number): number {
  if (!Number.isSafeInteger(width) || width < 1 || width > MAX_DIMENSION || !Number.isSafeInteger(height) || height < 1 || height > MAX_DIMENSION) {
    throw new EdgeAaTextureResourcesError(`width and height must be in [1, ${MAX_DIMENSION}]`);
  }
  const pixels = width * height;
  if (!Number.isSafeInteger(pixels) || pixels > EDGE_AA_MAX_PIXELS) {
    throw new EdgeAaTextureResourcesError(`pixel count exceeds limit ${EDGE_AA_MAX_PIXELS}`);
  }
  const bytes = pixels * BYTES_PER_PIXEL + PARAMS_BYTES;
  if (!Number.isSafeInteger(bytes)) throw new EdgeAaTextureResourcesError('texture footprint estimate overflowed');
  return bytes;
}
export function estimateEdgeAaTextureResizePeakBytes(width: number, height: number, existingFootprintBytes = 0): number {
  if (!Number.isSafeInteger(existingFootprintBytes) || existingFootprintBytes < 0) throw new EdgeAaTextureResourcesError('existing footprint must be a non-negative safe integer');
  const candidate = estimateEdgeAaTextureCandidateBytes(width, height);
  const peak = candidate + existingFootprintBytes;
  if (!Number.isSafeInteger(peak) || peak > MAX_OWNED_PEAK_BYTES) {
    throw new EdgeAaTextureResourcesError(`resize peak estimate exceeds explicit cap ${MAX_OWNED_PEAK_BYTES} bytes`);
  }
  return peak;
}
function validateConfig(config: EdgeAaTextureResourcesConfig, limits: EdgeAaTextureResourceLimits): void {
  if (config.sourceFormat !== 'rgba8unorm' && config.sourceFormat !== 'bgra8unorm') {
    throw new EdgeAaTextureResourcesError('sourceFormat must be rgba8unorm or bgra8unorm');
  }
  try {
    validateEdgeAaTextureConfig(config, limits);
  } catch (error) {
    throw new EdgeAaTextureResourcesError(error instanceof Error ? error.message : String(error), { cause: error });
  }
}
function errorText(error: unknown): string { return error instanceof Error ? error.message : String(error); }
function rootCause(error: unknown): unknown {
  let current = error;
  const seen = new Set<unknown>();
  while (current instanceof Error && current.cause !== undefined && !seen.has(current)) {
    seen.add(current);
    current = current.cause;
  }
  return current;
}
function destroyCandidate(candidate: EdgeAaTextureResourceCandidate): unknown[] {
  const errors: unknown[] = [];
  try { candidate.pass.dispose(); } catch (error) { errors.push(error); }
  try { candidate.texture.destroy(); } catch (error) { errors.push(error); }
  return errors;
}
function cleanupMessage(primary: unknown, cleanupErrors: readonly unknown[]): string {
  return cleanupErrors.length > 0
    ? `${errorText(primary)}; candidate cleanup also failed: ${cleanupErrors.map(errorText).join('; ')}`
    : errorText(primary);
}
async function createTextureUnderScopes(device: GPUDevice, width: number, height: number, format: GPUTextureFormat): Promise<{ texture: GPUTexture; view: GPUTextureView }> {
  let validationPushed = false;
  let oomPushed = false;
  let operationFailed = false;
  let operationError: unknown;
  let result: { texture: GPUTexture; view: GPUTextureView } | undefined;
  let candidateTexture: GPUTexture | undefined;
  const scopeErrors: unknown[] = [];
  try {
    device.pushErrorScope('validation'); validationPushed = true;
    device.pushErrorScope('out-of-memory'); oomPushed = true;
    const texture = device.createTexture({
      label: 'Terra edge AA tone-map intermediate',
      size: { width, height, depthOrArrayLayers: 1 },
      format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    candidateTexture = texture;
    const view = texture.createView();
    result = { texture, view };
  } catch (error) {
    operationFailed = true;
    operationError = error;
  }
  const popped: Promise<GPUError | null>[] = [];
  if (oomPushed) { try { popped.push(device.popErrorScope()); } catch (error) { scopeErrors.push(error); } }
  if (validationPushed) { try { popped.push(device.popErrorScope()); } catch (error) { scopeErrors.push(error); } }
  const scopeResults = await Promise.allSettled(popped);
  for (const item of scopeResults) {
    if (item.status === 'rejected') scopeErrors.push(item.reason);
    else if (item.value) scopeErrors.push(item.value);
  }
  if (operationFailed || scopeErrors.length > 0 || !result) {
    const primary = operationFailed ? operationError : scopeErrors[0] ?? new Error('texture creation returned no resource');
    if (candidateTexture) {
      const cleanup: unknown[] = [];
      try { candidateTexture.destroy(); } catch (error) { cleanup.push(error); }
      throw new EdgeAaTextureResourcesError(cleanupMessage(primary, cleanup), { cause: primary });
    }
    const scopeDetail = scopeErrors.length > 0 ? ` Captured GPU errors: ${scopeErrors.map(errorText).join('; ')}.` : '';
    throw new EdgeAaTextureResourcesError(`LDR intermediate texture creation failed.${scopeDetail}`, { cause: operationFailed ? operationError : primary });
  }
  return result;
}
async function allocateCandidate(
  device: GPUDevice,
  template: EdgeAaTextureResourcesConfig,
  width: number,
  height: number,
  options: EdgeAaOptions,
): Promise<EdgeAaTextureResourceCandidate> {
  const { texture, view } = await createTextureUnderScopes(device, width, height, template.sourceFormat);
  try {
    const pass = await createEdgeAaTexturePass(device, view, {
      width, height, colorSpace: template.colorSpace, outputFormat: template.outputFormat, options,
    });
    return { width, height, texture, view, pass, footprintBytes: estimateEdgeAaTextureCandidateBytes(width, height) };
  } catch (error) {
    const cleanupErrors: unknown[] = [];
    try { texture.destroy(); } catch (cleanupError) { cleanupErrors.push(cleanupError); }
    throw new EdgeAaTextureResourcesError(cleanupMessage(error, cleanupErrors), { cause: rootCause(error) });
  }
}

export interface EdgeAaTextureResources {
  readonly ready: boolean;
  readonly disposed: boolean;
  readonly deviceLost: boolean;
  readonly width: number | undefined;
  readonly height: number | undefined;
  readonly sourceTexture: GPUTexture | undefined;
  readonly sourceView: GPUTextureView | undefined;
  readonly pass: EdgeAaTexturePass | undefined;
  readonly footprintBytes: number;
  readonly cleanupError: Error | undefined;
  isReadyFor(width: number, height: number): boolean;
  /** Returns false when superseded/disposed/lost. Latest failed resize rejects and retains the previous complete pair. */
  resize(width: number, height: number): Promise<boolean>;
  updateOptions(options: EdgeAaOptions): void;
  /** Enforces the configured frame dimensions before recording into the caller's output view. */
  encode(encoder: GPUCommandEncoder, targetView: GPUTextureView, width: number, height: number): void;
  dispose(): void;
}

/**
 * Creates a resource owner for a tone-map intermediate plus reusable texture
 * edge-AA pass. This owner does not own the viewer's HDR texture or canvas.
 * Resize creates a complete candidate before replacing the old pair, and
 * candidate allocation is serialized across resize requests. Peak accounting
 * includes the old pair and at most one candidate pair's LDR texture and
 * parameter-buffer storage; it is an estimate, not a driver-reported allocation size.
 */
export function createEdgeAaTextureResourceController(
  device: GPUDevice,
  config: EdgeAaTextureResourcesConfig,
  injectedAllocator?: EdgeAaTextureCandidateAllocator,
): EdgeAaTextureResources {
  const limits: EdgeAaTextureResourceLimits = {
    maxTextureDimension2D: device.limits.maxTextureDimension2D,
    maxUniformBufferBindingSize: device.limits.maxUniformBufferBindingSize,
    maxSampledTexturesPerShaderStage: device.limits.maxSampledTexturesPerShaderStage,
    maxColorAttachments: device.limits.maxColorAttachments,
  };
  validateConfig(config, limits);
  let active: EdgeAaTextureResourceCandidate | undefined;
  let disposed = false;
  let lost = false;
  let requestId = 0;
  // Serialize candidate creation so the old pair plus at most one pending pair
  // stays within the resize peak estimate, even during rapid viewport changes.
  let resizeQueue: Promise<void> = Promise.resolve();
  let currentOptions: EdgeAaOptions = { ...(config.options ?? {}) };
  let cleanupError: Error | undefined;
  const allocator = injectedAllocator ?? ((width, height, options) => allocateCandidate(device, config, width, height, options));

  const setCleanupError = (errors: readonly unknown[]): void => {
    cleanupError = errors.length ? new EdgeAaTextureResourcesError(`Resource cleanup failed: ${errors.map(errorText).join('; ')}`, { cause: errors[0] }) : undefined;
  };
  const release = (candidate: EdgeAaTextureResourceCandidate | undefined): void => {
    if (!candidate) return;
    setCleanupError(destroyCandidate(candidate));
  };
  const assertUsable = (): void => {
    if (disposed) throw new EdgeAaTextureResourcesError('edge AA texture resources are disposed');
    if (lost) throw new EdgeAaTextureResourcesError('edge AA texture device is lost');
  };
  const invalidateForLoss = (): void => {
    if (lost) return;
    lost = true;
    requestId += 1;
    const previous = active;
    active = undefined;
    release(previous);
  };
  void device.lost.then(invalidateForLoss);
  const isCurrentRequest = (id: number): boolean => !disposed && !lost && id === requestId;

  const resources: EdgeAaTextureResources = {
    get ready() { return active !== undefined && !disposed && !lost; },
    get disposed() { return disposed; },
    get deviceLost() { return lost; },
    get width() { return active?.width; },
    get height() { return active?.height; },
    get sourceTexture() { return active?.texture; },
    get sourceView() { return active?.view; },
    get pass() { return active?.pass; },
    get footprintBytes() { return active?.footprintBytes ?? 0; },
    get cleanupError() { return cleanupError; },
    isReadyFor(width, height) { return active?.width === width && active.height === height && !disposed && !lost; },
    resize(width, height) {
      assertUsable();
      validateConfig({ ...config, width, height, options: currentOptions }, limits);
      const estimatedPeak = estimateEdgeAaTextureResizePeakBytes(width, height, active?.footprintBytes ?? 0);
      if (estimatedPeak > MAX_OWNED_PEAK_BYTES) throw new EdgeAaTextureResourcesError('resize exceeds texture resource peak cap');
      const id = ++requestId;
      if (active?.width === width && active.height === height) return Promise.resolve(true);

      const task = resizeQueue.then(async (): Promise<boolean> => {
        if (!isCurrentRequest(id)) return false;
        const currentPeak = estimateEdgeAaTextureResizePeakBytes(width, height, active?.footprintBytes ?? 0);
        if (currentPeak > MAX_OWNED_PEAK_BYTES) throw new EdgeAaTextureResourcesError('resize exceeds texture resource peak cap');
        let candidate: EdgeAaTextureResourceCandidate;
        try {
          candidate = await allocator(width, height, { ...currentOptions });
        } catch (error) {
          if (!isCurrentRequest(id)) return false;
          throw new EdgeAaTextureResourcesError(`Unable to prepare ${width}x${height} edge AA resources; the previous pair remains active: ${errorText(error)}`, { cause: rootCause(error) });
        }
        if (!isCurrentRequest(id)) {
          setCleanupError(destroyCandidate(candidate));
          return false;
        }
        const expectedFootprint = estimateEdgeAaTextureCandidateBytes(width, height);
        if (candidate.width !== width || candidate.height !== height || candidate.footprintBytes !== expectedFootprint || candidate.pass.width !== width || candidate.pass.height !== height) {
          const cleanupErrors = destroyCandidate(candidate);
          throw new EdgeAaTextureResourcesError(
            `allocator returned inconsistent resources for ${width}x${height}${cleanupErrors.length ? `; cleanup failed: ${cleanupErrors.map(errorText).join('; ')}` : ''}`,
          );
        }
        try {
          candidate.pass.updateOptions({ ...currentOptions });
        } catch (error) {
          const cleanupErrors = destroyCandidate(candidate);
          throw new EdgeAaTextureResourcesError(`Unable to apply current edge AA options to resize candidate; the previous pair remains active: ${cleanupMessage(error, cleanupErrors)}`, { cause: error });
        }
        const previous = active;
        active = candidate;
        setCleanupError(previous ? destroyCandidate(previous) : []);
        return true;
      });
      resizeQueue = task.then(() => undefined, () => undefined);
      return task;
    },
    updateOptions(options) {
      assertUsable();
      const referenceWidth = active?.width ?? config.width;
      const referenceHeight = active?.height ?? config.height;
      validateConfig({ ...config, width: referenceWidth, height: referenceHeight, options }, limits);
      active?.pass.updateOptions(options);
      currentOptions = { ...options };
    },
    encode(encoder, targetView, width, height) {
      assertUsable();
      if (!active) throw new EdgeAaTextureResourcesError('edge AA texture resources are not ready');
      if (active.width !== width || active.height !== height) throw new EdgeAaTextureResourcesError('active edge AA resources do not match the requested frame size');
      active.pass.encode(encoder, targetView);
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      requestId += 1;
      const previous = active;
      active = undefined;
      release(previous);
      if (cleanupError) throw cleanupError;
    },
  };
  return resources;
}

export async function createEdgeAaTextureResources(device: GPUDevice, config: EdgeAaTextureResourcesConfig): Promise<EdgeAaTextureResources> {
  const resources = createEdgeAaTextureResourceController(device, config);
  try {
    const ready = await resources.resize(config.width, config.height);
    if (!ready) throw new EdgeAaTextureResourcesError('initial edge AA resource setup was superseded or device lost');
    return resources;
  } catch (error) {
    try { resources.dispose(); } catch { /* Preserve setup failure. */ }
    throw error;
  }
}
