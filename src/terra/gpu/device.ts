/**
 * Small WebGPU canvas/device owner for standalone Terra rendering.
 * The caller owns render pipelines and resources; destroy them before this context.
 */
export interface TerraDeviceOptions {
  /** Injectable for tests or environments that supply their own WebGPU interface. */
  gpu?: GPU;
  /** Defaults to compatibility discovery. Pass featureLevel: 'core' to require a core adapter. */
  adapterOptions?: GPURequestAdapterOptions;
  requiredFeatures?: GPUFeatureName[];
  requiredLimits?: Record<string, number>;
  alphaMode?: GPUCanvasAlphaMode;
}

export type TerraDeviceState = 'active' | 'lost' | 'destroyed';

/** Request core WebGPU whenever available, with explicit limits for compatibility adapters. */
export function terraGpuDeviceDescriptor(
  adapter: GPUAdapter,
  optionalFeatures: readonly GPUFeatureName[] = [],
  vertexStorageBuffers = 0,
): GPUDeviceDescriptor {
  const requiredFeatures = [...new Set<GPUFeatureName>(['core-features-and-limits', ...optionalFeatures])]
    .filter(feature => adapter.features?.has(feature));
  const available = adapter.limits?.maxStorageBuffersInVertexStage;
  return {
    requiredFeatures,
    ...(vertexStorageBuffers > 0 && available !== undefined && available >= vertexStorageBuffers
      ? { requiredLimits: { maxStorageBuffersInVertexStage: vertexStorageBuffers } }
      : {}),
  };
}

/** Adapt primitive-constant varyings to the provoking vertex rules of WebGPU Compatibility. */
export function terraGpuShaderSource(device: GPUDevice, code: string): string {
  return device.limits?.maxStorageBuffersInVertexStage !== undefined &&
    !device.features?.has('core-features-and-limits')
    ? code.replace(/@interpolate\(\s*flat\s*\)/g, '@interpolate(flat, either)')
    : code;
}

// configure() mutates a shared canvas context, so reserve each canvas even
// while its device request is pending. Otherwise two owners can overwrite one
// another's context and submit incompatible device resources.
const ownedCanvases = new WeakSet<HTMLCanvasElement>();
const ownedContexts = new WeakSet<GPUCanvasContext>();

export function reserveTerraCanvas(canvas: HTMLCanvasElement, context?: GPUCanvasContext): () => void {
  const contextCanvas = context?.canvas;
  if (contextCanvas && contextCanvas !== canvas) throw new Error('WebGPU context belongs to a different canvas');
  if (ownedCanvases.has(canvas) || (context && ownedContexts.has(context))) {
    throw new Error('This canvas already has a Terra device or renderer');
  }
  ownedCanvases.add(canvas);
  if (context) ownedContexts.add(context);
  let released = false;
  return () => {
    if (released) return;
    released = true;
    ownedCanvases.delete(canvas);
    if (context) ownedContexts.delete(context);
  };
}

export class TerraDevice {
  private currentState: TerraDeviceState = 'active';

  private constructor(
    readonly canvas: HTMLCanvasElement,
    readonly context: GPUCanvasContext,
    readonly adapter: GPUAdapter,
    readonly device: GPUDevice,
    readonly format: GPUTextureFormat,
    private readonly releaseCanvas: () => void,
  ) {
    void device.lost.then(() => {
      if (this.currentState === 'active') this.currentState = 'lost';
    });
  }

  static async create(canvas: HTMLCanvasElement, options: TerraDeviceOptions = {}): Promise<TerraDevice> {
    const release = reserveTerraCanvas(canvas);
    try {
      return await TerraDevice.createReserved(canvas, options, release);
    } catch (error) {
      release();
      throw error;
    }
  }

  private static async createReserved(canvas: HTMLCanvasElement, options: TerraDeviceOptions, release: () => void): Promise<TerraDevice> {
    const gpu = options.gpu ?? (typeof navigator === 'undefined' ? undefined : navigator.gpu);
    if (!gpu) throw new Error('WebGPU is unavailable in this browser or context');

    const context = canvas.getContext('webgpu');
    if (!context) throw new Error('Unable to create a WebGPU canvas context');

    const adapter = await gpu.requestAdapter({
      ...options.adapterOptions,
      featureLevel: options.adapterOptions?.featureLevel ?? 'compatibility',
    });
    if (!adapter) throw new Error('No compatible WebGPU adapter found');

    const features = options.requiredFeatures ?? [];
    for (const feature of features) {
      if (!adapter.features.has(feature)) {
        throw new Error(`Required WebGPU feature is unavailable: ${feature}`);
      }
    }

    const device = await adapter.requestDevice({
      ...terraGpuDeviceDescriptor(adapter, features),
      requiredLimits: options.requiredLimits,
    });

    try {
      const format = gpu.getPreferredCanvasFormat();
      context.configure({ device, format, alphaMode: options.alphaMode ?? 'opaque' });
      return new TerraDevice(canvas, context, adapter, device, format, release);
    } catch (error) {
      device.destroy();
      throw error;
    }
  }

  get state(): TerraDeviceState {
    return this.currentState;
  }

  /**
   * Resize using CSS dimensions and a device pixel ratio. Values are clamped to
   * the device limit. Returns true only if the drawing buffer changed.
   */
  resize(cssWidth: number, cssHeight: number, pixelRatio = 1): boolean {
    this.assertActive();
    if (![cssWidth, cssHeight, pixelRatio].every(Number.isFinite) ||
        cssWidth < 0 || cssHeight < 0 || pixelRatio <= 0) {
      throw new RangeError('Canvas size must be finite and non-negative, and pixel ratio positive');
    }
    const max = this.device.limits.maxTextureDimension2D;
    const width = Math.min(max, Math.max(1, Math.round(cssWidth * pixelRatio)));
    const height = Math.min(max, Math.max(1, Math.round(cssHeight * pixelRatio)));
    const changed = this.canvas.width !== width || this.canvas.height !== height;
    if (changed) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
    return changed;
  }

  currentTexture(): GPUTexture {
    this.assertActive();
    return this.context.getCurrentTexture();
  }

  destroy(): void {
    if (this.currentState === 'destroyed') return;
    this.currentState = 'destroyed';
    try {
      this.context.unconfigure();
    } finally {
      try {
        this.device.destroy();
      } finally {
        this.releaseCanvas();
      }
    }
  }

  private assertActive(): void {
    if (this.currentState !== 'active') throw new Error(`Terra device is ${this.currentState}`);
  }
}
