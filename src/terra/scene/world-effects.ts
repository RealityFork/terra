import { terraGpuShaderSource } from '../gpu/device.ts';
import { mat4 } from '../../math.ts';

/** A soft window in the local UVs of a world effect. */
export interface TerraWorldEffectMask {
  readonly space: 'radial' | 'angular' | 'vertical';
  readonly start: number;
  readonly end: number;
  readonly feather: number;
  /** Stable UV noise in mask-coordinate units, from 0 to 0.95. */
  readonly irregularity?: number;
}

/** A depth-tested additive effect using a linear-sampled texture and linear RGB tint. */
export interface TerraWorldEffect {
  readonly shape: 'quad' | 'open-cylinder';
  readonly worldMatrix: ArrayLike<number>;
  readonly texture: GPUTexture;
  readonly tint: readonly [number, number, number, number];
  readonly mask?: TerraWorldEffectMask;
}

const quad = [-.5, -.5, 0, 0, 1, .5, -.5, 0, 1, 1, -.5, .5, 0, 0, 0,
  -.5, .5, 0, 0, 0, .5, -.5, 0, 1, 1, .5, .5, 0, 1, 0];

function openCylinder(): readonly number[] {
  const segments = 40;
  const vertices: number[] = [];
  const point = (u: number, v: number) => {
    const angle = u * Math.PI * 2;
    return [Math.sin(angle), 0.5 - v, Math.cos(angle), u, v];
  };
  for (let i = 0; i < segments; i++) {
    const a = i / segments, b = (i + 1) / segments;
    vertices.push(...point(a, 0), ...point(a, 1), ...point(b, 0), ...point(b, 0), ...point(a, 1), ...point(b, 1));
  }
  return vertices;
}

const shapes = { quad, 'open-cylinder': openCylinder() } as const;
const maskSpaces = { radial: 1, angular: 2, vertical: 3 } as const;
const noMask = [0, 0, 0, 0] as const;
const stride = 14;

function validMask(mask: TerraWorldEffectMask): boolean {
  const irregularity = mask.irregularity ?? 0;
  return Object.hasOwn(maskSpaces, mask.space) &&
    Number.isFinite(Math.fround(mask.start)) && Number.isFinite(Math.fround(mask.end)) &&
    mask.start <= mask.end && Number.isFinite(Math.fround(mask.feather)) && Math.fround(mask.feather) > 0 &&
    Number.isFinite(irregularity) && irregularity >= 0 && irregularity <= .95;
}

const shader = `
@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var imageSampler: sampler;
struct Vertex {
  @builtin(position) clip: vec4f,
  @location(0) uv: vec2f,
  @location(1) tint: vec4f,
  @location(2) @interpolate(flat) mask: vec4f,
}
@vertex fn vertex(
  @location(0) clip: vec4f, @location(1) uv: vec2f, @location(2) tint: vec4f, @location(3) mask: vec4f,
) -> Vertex {
  return Vertex(clip, uv, tint, mask);
}
fn maskHash(cell: vec2f) -> f32 {
  var p = fract(vec3f(cell.x, cell.y, cell.x) * 0.1031);
  p += vec3f(dot(p, p.yzx + vec3f(33.33)));
  return fract((p.x + p.y) * p.z);
}
fn maskNoise(uv: vec2f) -> f32 {
  let cell = floor(uv);
  let fraction = fract(uv);
  let weight = fraction * fraction * (vec2f(3.0) - 2.0 * fraction);
  return mix(
    mix(maskHash(cell), maskHash(cell + vec2f(1, 0)), weight.x),
    mix(maskHash(cell + vec2f(0, 1)), maskHash(cell + vec2f(1, 1)), weight.x),
    weight.y,
  );
}
fn maskAlpha(uv: vec2f, mask: vec4f) -> f32 {
  let p = uv - vec2f(0.5);
  var coord: f32;
  switch u32(mask.x) {
    case 1u: { coord = length(p) * 2.0; }
    case 2u: { coord = atan2(p.y, p.x + 0.0000001) * 0.159154943 + 0.5; }
    case 3u: { coord = 1.0 - uv.y; }
    default: { return 1.0; }
  }
  let irregularity = fract(mask.x);
  if (irregularity > 0.0) {
    // Low frequency varies the timing of whole branches. The second octave softens the boundary locally.
    let coarse = maskNoise(uv * 5.0 + vec2f(13.4, 20.6));
    let fine = maskNoise(uv * 12.0 + vec2f(27.2, 8.5));
    coord += irregularity * (mix(coarse, fine, 0.25) - 0.5);
  }
  // Evaluate transitions relative to the edge to keep small feathers representable.
  return smoothstep(-mask.w, 0.0, coord - mask.y) * (1.0 - smoothstep(0.0, mask.w, coord - mask.z));
}
@fragment fn fragment(input: Vertex) -> @location(0) vec4f {
  let c = textureSample(image, imageSampler, input.uv) * input.tint;
  let rgb = select(1.055 * pow(max(c.rgb, vec3f(0)), vec3f(1.0 / 2.4)) - 0.055,
    c.rgb * 12.92, c.rgb <= vec3f(0.0031308));
  return vec4f(rgb, c.a * maskAlpha(input.uv, input.mask));
}
`;

/** @internal A renderer-owned depth-tested effect pass on the display target. */
export class TerraWorldEffectBatch {
  private readonly layout: GPUBindGroupLayout;
  private readonly sampler: GPUSampler;
  private readonly pipeline: GPURenderPipeline;
  private readonly groups = new WeakMap<GPUTexture, GPUBindGroup>();
  private buffer?: GPUBuffer;

  constructor(private readonly device: GPUDevice, format: GPUTextureFormat) {
    this.layout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
    ] });
    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    const module = device.createShaderModule({ label: 'Terra world effects', code: terraGpuShaderSource(device, shader) });
    this.pipeline = device.createRenderPipeline({
      label: 'Terra additive world effects',
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.layout] }),
      vertex: { module, entryPoint: 'vertex', buffers: [{ arrayStride: stride * 4, attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x4' },
        { shaderLocation: 1, offset: 16, format: 'float32x2' },
        { shaderLocation: 2, offset: 24, format: 'float32x4' },
        { shaderLocation: 3, offset: 40, format: 'float32x4' },
      ] }] },
      fragment: { module, entryPoint: 'fragment', targets: [{ format, blend: {
        color: { srcFactor: 'src-alpha', dstFactor: 'one', operation: 'add' },
        alpha: { srcFactor: 'zero', dstFactor: 'one', operation: 'add' },
      } }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthCompare: 'less-equal', depthWriteEnabled: false },
    });
  }

  encode(encoder: GPUCommandEncoder, color: GPUTextureView, depth: GPUTextureView, viewProjection: Float32Array,
    effects: readonly TerraWorldEffect[]): void {
    const batches = new Map<GPUTexture, TerraWorldEffect[]>();
    let count = 0;
    for (const effect of effects) {
      const shape = shapes[effect.shape];
      if (!shape || effect.worldMatrix.length !== 16 || !Array.from(effect.worldMatrix).every(Number.isFinite) ||
          effect.tint.length !== 4 || !effect.tint.every(value => Number.isFinite(value) && value >= 0 && value <= 1) ||
          (effect.mask !== undefined && !validMask(effect.mask)) ||
          effect.texture.sampleCount !== 1 || effect.texture.dimension !== '2d' || effect.texture.depthOrArrayLayers !== 1 ||
          (effect.texture.usage & GPUTextureUsage.TEXTURE_BINDING) === 0) {
        throw new RangeError('Invalid additive world effect');
      }
      let batch = batches.get(effect.texture);
      if (!batch) batches.set(effect.texture, batch = []);
      batch.push(effect);
      count += shape.length / 5;
    }
    if (!count) return;
    const bytes = count * stride * 4;
    if (bytes > this.device.limits.maxBufferSize) throw new RangeError('World effects exceed the GPU vertex buffer limit');
    if (!this.buffer || this.buffer.size < bytes) {
      const previous = this.buffer;
      this.buffer = this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
      previous?.destroy();
    }

    const data = new Float32Array(count * stride);
    const clip = mat4.create();
    const ranges: { texture: GPUTexture; start: number; count: number }[] = [];
    let vertex = 0;
    for (const [texture, batch] of batches) {
      const start = vertex;
      for (const effect of batch) {
        mat4.multiply(clip, viewProjection, Float32Array.from(effect.worldMatrix));
        const shape = shapes[effect.shape];
        const mask = effect.mask;
        // Pack the discrete space and its fractional noise amplitude in the flat attribute.
        const maskData = mask
          ? [maskSpaces[mask.space] + (mask.irregularity ?? 0), mask.start, mask.end, mask.feather]
          : noMask;
        for (let i = 0; i < shape.length; i += 5) {
          const x = shape[i]!, y = shape[i + 1]!, z = shape[i + 2]!;
          const offset = vertex++ * stride;
          for (let row = 0; row < 4; row++) {
            data[offset + row] = clip[row]! * x + clip[row + 4]! * y + clip[row + 8]! * z + clip[row + 12]!;
          }
          data[offset + 4] = shape[i + 3]!;
          data[offset + 5] = shape[i + 4]!;
          data.set(effect.tint, offset + 6);
          data.set(maskData, offset + 10);
        }
      }
      ranges.push({ texture, start, count: vertex - start });
    }
    this.device.queue.writeBuffer(this.buffer, 0, data);
    const pass = encoder.beginRenderPass({ label: 'Terra additive effects',
      colorAttachments: [{ view: color, loadOp: 'load', storeOp: 'store' }],
      depthStencilAttachment: { view: depth, depthReadOnly: true } });
    pass.setPipeline(this.pipeline);
    pass.setVertexBuffer(0, this.buffer);
    for (const range of ranges) {
      let group = this.groups.get(range.texture);
      if (!group) {
        group = this.device.createBindGroup({ layout: this.layout, entries: [
          { binding: 0, resource: range.texture.createView() }, { binding: 1, resource: this.sampler },
        ] });
        this.groups.set(range.texture, group);
      }
      pass.setBindGroup(0, group);
      pass.draw(range.count, 1, range.start);
    }
    pass.end();
  }

  dispose(): void {
    this.buffer?.destroy();
    this.buffer = undefined;
  }
}
