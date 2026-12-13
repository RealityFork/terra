import { TerraRenderTarget } from '../gpu/render-target.ts';
import type { TerraWorldEffect } from './world-effects.ts';

export interface TerraSprite3D {
  /** Center in scene space, relative to the frame origin when one is supplied. */
  readonly position: readonly [number, number, number];
  /** Billboard width and height in render-target pixels. */
  readonly size: readonly [number, number];
  readonly texture: GPUTexture | TerraRenderTarget;
  readonly tint?: readonly [number, number, number, number];
}

export interface TerraHudSprite extends Omit<TerraSprite3D, 'position'> {
  /** Top left in render-target pixels, with Y down. */
  readonly position: readonly [number, number];
  /** Reverse the source image vertically while keeping the HUD rectangle fixed. */
  readonly flipY?: boolean;
}

export interface TerraSpriteLayers {
  readonly world?: readonly TerraSprite3D[];
  readonly worldEffects?: readonly TerraWorldEffect[];
  readonly hud?: readonly TerraHudSprite[];
}

/** Project a world-space sprite center to render-target pixels and WebGPU depth. */
export function projectTerraSprite(
  matrix: ArrayLike<number>, position: TerraSprite3D['position'], width: number, height: number,
): { readonly x: number; readonly y: number; readonly depth: number } | null {
  const [x, y, z] = position;
  const w = matrix[3]! * x + matrix[7]! * y + matrix[11]! * z + matrix[15]!;
  if (!(w > 0) || !Number.isFinite(w)) return null;
  const depth = (matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]!) / w;
  if (!(depth >= 0 && depth <= 1)) return null;
  const px = ((matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]!) / w + 1) * width * .5;
  const py = (1 - (matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]!) / w) * height * .5;
  return Number.isFinite(px) && Number.isFinite(py) ? { x: px, y: py, depth } : null;
}

interface SpriteDraw {
  readonly texture: GPUTexture;
  readonly depthTest: boolean;
  readonly depth: number;
  readonly flipY?: boolean;
  readonly x: number;
  readonly y: number;
  readonly size: readonly [number, number];
  readonly tint: NonNullable<TerraSprite3D['tint']>;
}

const white = [1, 1, 1, 1] as const;
const stride = 12;

const shader = `
@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var imageSampler: sampler;

struct Vertex {
  @builtin(position) clip: vec4f,
  @location(0) uv: vec2f,
  @location(1) tint: vec4f,
}

@vertex fn vertex(@builtin(vertex_index) i: u32, @location(0) rect: vec4f,
  @location(1) tint: vec4f, @location(2) depth: f32, @location(3) flipY: f32) -> Vertex {
  let uv = array<vec2f, 6>(
    vec2f(0,0),vec2f(1,0),vec2f(0,1),vec2f(0,1),vec2f(1,0),vec2f(1,1)
  )[i];
  let sourceUv = vec2f(uv.x, select(uv.y, 1.0 - uv.y, flipY > 0.0));
  return Vertex(vec4f(rect.xy+uv*rect.zw,depth,1),sourceUv,tint);
}

@fragment fn fragment(input: Vertex) -> @location(0) vec4f {
  return textureSample(image,imageSampler,input.uv)*input.tint;
}
`;

/** @internal Renderer-owned buffer, pipelines, and color-texture bindings. */
export class TerraSpriteBatch {
  private readonly layout: GPUBindGroupLayout;
  private readonly sampler: GPUSampler;
  private readonly worldPipeline: GPURenderPipeline;
  private readonly hudPipeline: GPURenderPipeline;
  private readonly bindings = new WeakMap<GPUTexture, GPUBindGroup>();
  private buffer: GPUBuffer | undefined;

  constructor(private readonly device: GPUDevice, format: GPUTextureFormat) {
    this.layout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });
    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    const module = device.createShaderModule({ label: 'Terra sprite layer', code: shader });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    const create = (depthCompare: GPUCompareFunction) => device.createRenderPipeline({
      label: 'Terra sprite ' + depthCompare,
      layout,
      vertex: {
        module, entryPoint: 'vertex',
        buffers: [{ arrayStride: stride * 4, stepMode: 'instance', attributes: [
          { shaderLocation: 0, offset: 0, format: 'float32x4' },
          { shaderLocation: 1, offset: 16, format: 'float32x4' },
          { shaderLocation: 2, offset: 32, format: 'float32' },
          { shaderLocation: 3, offset: 36, format: 'float32' },
        ] }],
      },
      fragment: {
        module, entryPoint: 'fragment',
        targets: [{ format, blend: {
          color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' },
          alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
        } }],
      },
      depthStencil: { format: 'depth24plus', depthCompare, depthWriteEnabled: false },
    });
    this.worldPipeline = create('less-equal');
    this.hudPipeline = create('always');
  }

  prepare(
    layers: TerraSpriteLayers, matrix: ArrayLike<number>, width: number, height: number, target?: TerraRenderTarget,
  ): readonly SpriteDraw[] {
    const resolve = (sprite: TerraSprite3D | TerraHudSprite): GPUTexture => {
      if (!sprite.position.every(Number.isFinite) || !sprite.size.every(value => Number.isFinite(value) && value > 0)) {
        throw new RangeError('Sprite position and size must be finite, and size must be positive');
      }
      if (sprite.tint?.some(value => !(value >= 0 && value <= 1))) throw new RangeError('Sprite tint must be in [0, 1]');
      if (sprite.texture instanceof TerraRenderTarget) sprite.texture.assertUsable(this.device);
      const texture = sprite.texture instanceof TerraRenderTarget ? sprite.texture.texture : sprite.texture;
      if (texture === target?.texture) throw new Error('A sprite cannot sample its current render target');
      if (texture.sampleCount !== 1 || texture.dimension !== '2d' || texture.depthOrArrayLayers !== 1 ||
          (texture.usage & GPUTextureUsage.TEXTURE_BINDING) === 0) {
        throw new Error('Sprites require a sampleable single-layer 2D texture');
      }
      return texture;
    };
    const output: SpriteDraw[] = [];
    for (const sprite of layers.world ?? []) {
      const texture = resolve(sprite);
      const projected = projectTerraSprite(matrix, sprite.position, width, height);
      if (!projected) continue;
      output.push({ ...projected, x: projected.x - sprite.size[0] * .5, y: projected.y - sprite.size[1] * .5,
        size: sprite.size, texture, tint: sprite.tint ?? white, depthTest: true });
    }
    output.sort((a, b) => b.depth - a.depth);
    for (const sprite of layers.hud ?? []) {
      const texture = resolve(sprite);
      output.push({ x: sprite.position[0], y: sprite.position[1], size: sprite.size,
        texture, tint: sprite.tint ?? white, depth: 0, depthTest: false, flipY: sprite.flipY });
    }
    return output;
  }

  encode(
    encoder: GPUCommandEncoder, color: GPUTextureView, depth: GPUTextureView,
    width: number, height: number, draws: readonly SpriteDraw[],
  ): void {
    if (!draws.length) return;
    const bytes = draws.length * stride * 4;
    if (bytes > this.device.limits.maxBufferSize) throw new RangeError('Sprite instance data exceeds the GPU buffer limit');
    if (!this.buffer || this.buffer.size < bytes) {
      const old = this.buffer;
      this.buffer = this.device.createBuffer({ label: 'Terra sprite instances',
        size: Math.min(this.device.limits.maxBufferSize, Math.max(bytes, (old?.size ?? 0) * 2)),
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
      old?.destroy();
    }
    const instances = new Float32Array(draws.length * stride);
    for (let index = 0; index < draws.length; index++) {
      const draw = draws[index]!;
      const offset = index * stride;
      instances.set([2 * draw.x / width - 1, 1 - 2 * draw.y / height, 2 * draw.size[0] / width,
        -2 * draw.size[1] / height, ...draw.tint, draw.depth, Number(draw.flipY === true)], offset);
    }
    this.device.queue.writeBuffer(this.buffer, 0, instances);
    const pass = encoder.beginRenderPass({ label: 'Terra world sprites and HUD',
      colorAttachments: [{ view: color, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: { view: depth, depthReadOnly: true } });
    pass.setVertexBuffer(0, this.buffer);
    for (let start = 0; start < draws.length;) {
      const item = draws[start]!;
      const texture = item.texture;
      let end = start + 1;
      while (end < draws.length && draws[end]!.texture === texture && draws[end]!.depthTest === item.depthTest) end++;
      let group = this.bindings.get(texture);
      if (!group) {
        group = this.device.createBindGroup({
          layout: this.layout,
          entries: [{ binding: 0, resource: texture.createView() }, { binding: 1, resource: this.sampler }],
        });
        this.bindings.set(texture, group);
      }
      pass.setPipeline(item.depthTest ? this.worldPipeline : this.hudPipeline);
      pass.setBindGroup(0, group);
      pass.draw(6, end - start, 0, start);
      start = end;
    }
    pass.end();
  }

  dispose(): void {
    this.buffer?.destroy();
    this.buffer = undefined;
  }
}
