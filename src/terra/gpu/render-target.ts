/**
 * Single-sample color and depth surface. Dimensions are fixed for its lifetime.
 * The RGBA/BGRA color texture holds display-encoded color when rendered by Terra.
 */
export class TerraRenderTarget {
  readonly texture: GPUTexture;
  readonly view: GPUTextureView;
  private readonly depth: GPUTexture;
  private readonly depthView: GPUTextureView;
  private closed = false;

  constructor(
    private readonly device: GPUDevice,
    readonly width: number,
    readonly height: number,
    readonly format: 'rgba8unorm' | 'bgra8unorm',
  ) {
    const limit = device.limits.maxTextureDimension2D;
    if (![width, height].every(value => Number.isSafeInteger(value) && value > 0 && value <= limit)) {
      throw new RangeError('Render target dimensions must be positive integers within the device limit');
    }
    if (format !== 'rgba8unorm' && format !== 'bgra8unorm') {
      throw new Error('Terra render targets require rgba8unorm or bgra8unorm');
    }
    const texture = device.createTexture({
      label: 'Terra render target color',
      size: [width, height],
      format,
      viewFormats: [format === 'rgba8unorm' ? 'rgba8unorm-srgb' : 'bgra8unorm-srgb'],
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    let depth: GPUTexture | undefined;
    try {
      depth = device.createTexture({
        label: 'Terra render target depth',
        size: [width, height],
        format: 'depth24plus',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      this.view = texture.createView();
      this.texture = texture;
      this.depth = depth;
      this.depthView = depth.createView();
    } catch (error) {
      depth?.destroy();
      texture.destroy();
      throw error;
    }
  }

  get disposed(): boolean { return this.closed; }

  /** The caller owns the target and can dispose it after submitting its last use. */
  dispose(): void {
    if (this.closed) return;
    this.closed = true;
    this.depth.destroy();
    this.texture.destroy();
  }

  /** @internal */
  assertUsable(device: GPUDevice): void {
    if (this.closed) throw new Error('Render target is disposed');
    if (device !== this.device) throw new Error('Render target belongs to another GPU device');
  }

  /** @internal */
  depthAttachment(device: GPUDevice, format: GPUTextureFormat): GPUTextureView {
    this.assertUsable(device);
    if (format !== this.format) throw new Error('Render target format must match the renderer');
    return this.depthView;
  }
}
