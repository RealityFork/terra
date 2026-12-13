/**
 * Small directional depth-map prototype, independent of the Terra viewer.
 *
 * Contract: positions are world-space float32x3 triangles. lightViewProjection
 * uses WebGPU clip depth [0,1]; the generated depth texture clears to 1 and
 * caster fragments keep the nearest value (less). Receivers compare
 * referenceDepth <= storedDepth using nine nearest texel comparisons (3x3 PCF). receiverBias is
 * subtracted from the reference depth; raster depth bias is separately
 * configurable. This helper owns its texture, sampler, uniform buffer and
 * pipeline, but never owns the device or caller vertex buffers.
 *
 * Callers must encode the shadow pass before receiver draws that sample it.
 * One map has one mutable VP uniform, so do not encode different VPs into
 * overlapping in-flight use of this same instance without queue ordering.
 * Device loss remains caller-owned.
 */
export interface DirectionalShadowOptions {
  readonly width: number;
  readonly height: number;
  readonly depthBias?: number;
  readonly depthBiasSlopeScale?: number;
  /** Linear comparison filtering interpolates shadow edges; nearest preserves the default. */
  readonly comparisonFilter?: 'nearest' | 'linear';
  /** Opt in to per-draw front-face culling; callers must supply complete ranges. */
  readonly respectSidedness?: boolean;
}

export interface DirectionalShadowLimits {
  readonly maxTextureDimension2D: number;
  readonly maxUniformBufferBindingSize: number;
}

export function validateDirectionalShadowOptions(
  options: DirectionalShadowOptions,
  limits: DirectionalShadowLimits,
): void {
  if (options.comparisonFilter !== undefined && options.comparisonFilter !== 'nearest' && options.comparisonFilter !== 'linear') {
    throw new RangeError('comparisonFilter must be nearest or linear');
  }
  if (options.respectSidedness !== undefined && typeof options.respectSidedness !== 'boolean') {
    throw new RangeError('respectSidedness must be a boolean');
  }
  if (!Number.isSafeInteger(options.width) || options.width <= 0 ||
      !Number.isSafeInteger(options.height) || options.height <= 0) {
    throw new RangeError('shadow width and height must be positive safe integers');
  }
  if (options.width > limits.maxTextureDimension2D || options.height > limits.maxTextureDimension2D) {
    throw new RangeError('shadow dimensions exceed maxTextureDimension2D');
  }
  if (limits.maxUniformBufferBindingSize < 64) {
    throw new RangeError('device maxUniformBufferBindingSize is below the 64-byte light matrix');
  }
  const depthBias = options.depthBias ?? 0;
  if (!Number.isInteger(depthBias) || depthBias < -2_147_483_648 || depthBias > 2_147_483_647) {
    throw new RangeError('depthBias must be a signed 32-bit integer');
  }
  if (!Number.isFinite(options.depthBiasSlopeScale ?? 0)) {
    throw new RangeError('depthBiasSlopeScale must be finite');
  }
}

async function createScoped<T>(device: GPUDevice, label: string, allocate: () => T): Promise<T> {
  let pushed = 0;
  let value!: T;
  let operationError: unknown;
  let failed = false;
  const scopeErrors: unknown[] = [];
  try {
    device.pushErrorScope('validation'); pushed++;
    device.pushErrorScope('out-of-memory'); pushed++;
    value = allocate();
  } catch (error) {
    failed = true;
    operationError = error;
  }
  const pops: Promise<GPUError | null>[] = [];
  while (pushed > 0) {
    pushed--;
    try { pops.push(device.popErrorScope()); }
    catch (error) { scopeErrors.push(error); }
  }
  const settled = await Promise.allSettled(pops);
  for (const item of settled) {
    if (item.status === 'rejected') scopeErrors.push(item.reason);
    else if (item.value) scopeErrors.push(item.value);
  }
  if (failed || scopeErrors.length) {
    const cause = failed ? operationError : scopeErrors[0];
    const detail = scopeErrors.map(error => error instanceof Error ? error.message : String(error)).join('; ');
    throw new Error(`${label} failed${detail ? `: ${detail}` : ''}`, { cause });
  }
  return value;
}

const casterShader = /* wgsl */ `
struct Light { viewProjection: mat4x4<f32> };
@group(0) @binding(0) var<uniform> light: Light;
struct VertexOut { @builtin(position) clip: vec4<f32> };
@vertex fn vs(@location(0) worldPosition: vec3<f32>) -> VertexOut {
  var out: VertexOut;
  out.clip = light.viewProjection * vec4<f32>(worldPosition, 1.0);
  return out;
}
@fragment fn fs() {}
`;

/** Receiver-side WGSL fragment. Bind depth view at group 0/binding 0 and
 * comparison sampler at group 0/binding 1. Input clip position must be in
 * WebGPU clip coordinates (z/w in [0,1]); out-of-map receivers are lit. */
export const directionalShadowPcfWgsl = /* wgsl */ `
@group(0) @binding(0) var terraShadowDepth: texture_depth_2d;
@group(0) @binding(1) var terraShadowCompare: sampler_comparison;
fn terraDirectionalShadow(clip: vec4<f32>, receiverBias: f32) -> f32 {
  if (clip.w <= 0.0) { return 1.0; }
  let ndc = clip.xyz / clip.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) ||
      ndc.z < 0.0 || ndc.z > 1.0) { return 1.0; }
  let texel = 1.0 / vec2<f32>(textureDimensions(terraShadowDepth));
  var visibility = 0.0;
  for (var y: i32 = -1; y <= 1; y++) {
    for (var x: i32 = -1; x <= 1; x++) {
      visibility += textureSampleCompareLevel(
        terraShadowDepth, terraShadowCompare,
        uv + vec2<f32>(f32(x), f32(y)) * texel,
        ndc.z - receiverBias);
    }
  }
  return visibility / 9.0;
}
`;

export interface DirectionalShadowDrawRange {
  readonly firstVertex: number;
  readonly vertexCount: number;
  readonly doubleSided: boolean;
  readonly mirrored: boolean;
}

export interface DirectionalShadowMap {
  readonly depthTexture: GPUTexture;
  readonly depthView: GPUTextureView;
  readonly comparisonSampler: GPUSampler;
  encodeCasters(
    encoder: GPUCommandEncoder,
    positions: GPUBuffer,
    vertexCount: number,
    lightViewProjection: Float32Array,
    timestampWrites?: GPURenderPassTimestampWrites,
    drawRanges?: readonly DirectionalShadowDrawRange[],
  ): void;
  destroy(): void;
}

/** A borrowed target lets the world-space caster pipeline write a separate perspective shadow map. */
export async function createDirectionalShadowMap(
  device: GPUDevice,
  options: DirectionalShadowOptions,
  target?: { readonly texture: GPUTexture; readonly view: GPUTextureView },
): Promise<DirectionalShadowMap> {
  validateDirectionalShadowOptions(options, device.limits);
  const respectSidedness = options.respectSidedness === true;
  let texture: GPUTexture | undefined;
  let uniform: GPUBuffer | undefined;
  let pipeline: GPURenderPipeline | undefined;
  let sampler: GPUSampler | undefined;
  let destroyed = false;

  try {
    const resources = await createScoped(device, 'directional shadow resource creation', () => {
      const module = device.createShaderModule({ label: 'Terra directional shadow caster', code: casterShader });
      const layout = device.createBindGroupLayout({ entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform', minBindingSize: 64 } },
      ] });
      const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
      const makePipeline = (cullMode: GPUCullMode, frontFace: GPUFrontFace) => device.createRenderPipeline({
        label: 'Terra directional depth-only caster ' + cullMode + ' ' + frontFace,
        layout: pipelineLayout,
        vertex: { module, entryPoint: 'vs', buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }] },
        primitive: { topology: 'triangle-list', cullMode, frontFace },
        depthStencil: {
          format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less',
          depthBias: options.depthBias ?? 0,
          depthBiasSlopeScale: options.depthBiasSlopeScale ?? 0,
        },
      });
      pipeline = makePipeline('none', 'ccw');
      const sidedPipelines = respectSidedness ? [makePipeline('back', 'ccw'), makePipeline('back', 'cw')] : undefined;
      texture = target?.texture ?? device.createTexture({
        label: 'Terra directional shadow depth map',
        size: [options.width, options.height, 1],
        format: 'depth32float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      const view = target?.view ?? texture.createView();
      sampler = device.createSampler({
        compare: 'less-equal', minFilter: options.comparisonFilter ?? 'nearest', magFilter: options.comparisonFilter ?? 'nearest',
      });
      uniform = device.createBuffer({
        label: 'Terra directional shadow light matrix',
        size: 64,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      const bindGroup = device.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: uniform, size: 64 } }] });
      return { pipeline, sidedPipelines, texture, view, sampler, uniform, bindGroup };
    });
    ({ pipeline, texture, sampler, uniform } = resources);

    return {
      depthTexture: resources.texture,
      depthView: resources.view,
      comparisonSampler: resources.sampler,
      encodeCasters(encoder, positions, vertexCount, lightViewProjection, timestampWrites, drawRanges) {
        if (destroyed) throw new Error('directional shadow map is destroyed');
        if (!Number.isSafeInteger(vertexCount) || vertexCount < 0 || vertexCount % 3 !== 0) {
          throw new RangeError('vertexCount must be a nonnegative triangle-list count');
        }
        if (vertexCount > positions.size / 12) {
          throw new RangeError('vertexCount exceeds the tightly packed float32x3 vertex buffer');
        }
        if (lightViewProjection.length !== 16 || !lightViewProjection.every(Number.isFinite)) {
          throw new RangeError('lightViewProjection must contain 16 finite values');
        }
        let ranges: DirectionalShadowDrawRange[] | undefined;
        if (respectSidedness) {
          if (!Array.isArray(drawRanges) || drawRanges.length > vertexCount / 3) throw new RangeError('sided shadow casters require bounded draw ranges');
          ranges = [];
          let next = 0;
          for (const draw of drawRanges) {
            if (!draw || !Number.isSafeInteger(draw.firstVertex) || draw.firstVertex !== next ||
                !Number.isSafeInteger(draw.vertexCount) || draw.vertexCount <= 0 || draw.vertexCount % 3 !== 0 ||
                typeof draw.doubleSided !== 'boolean' || typeof draw.mirrored !== 'boolean') {
              throw new RangeError('invalid sided shadow caster range');
            }
            ranges.push({ firstVertex: draw.firstVertex, vertexCount: draw.vertexCount, doubleSided: draw.doubleSided, mirrored: draw.mirrored });
            next += draw.vertexCount;
            if (!Number.isSafeInteger(next) || next > vertexCount) throw new RangeError('sided shadow caster range exceeds vertices');
          }
          if (next !== vertexCount) throw new RangeError('sided shadow caster ranges must cover all vertices');
        } else if (drawRanges !== undefined) throw new RangeError('sided shadow caster ranges require opt-in');
        const matrixCopy = new Float32Array(lightViewProjection);
        device.queue.writeBuffer(resources.uniform, 0, matrixCopy);
        const pass = encoder.beginRenderPass({
          label: target ? 'Terra spot shadow depth pass' : 'Terra directional shadow depth pass',
          ...(timestampWrites ? { timestampWrites } : {}),
          colorAttachments: [],
          depthStencilAttachment: {
            view: resources.view, depthLoadOp: 'clear', depthClearValue: 1, depthStoreOp: 'store',
          },
        });
        pass.setBindGroup(0, resources.bindGroup);
        pass.setVertexBuffer(0, positions);
        if (respectSidedness) {
          for (const draw of ranges!) {
            pass.setPipeline(draw.doubleSided ? resources.pipeline : resources.sidedPipelines![draw.mirrored ? 1 : 0]!);
            pass.draw(draw.vertexCount, 1, draw.firstVertex);
          }
        } else {
          pass.setPipeline(resources.pipeline);
          pass.draw(vertexCount);
        }
        pass.end();
      },
      destroy() {
        if (destroyed) return;
        destroyed = true;
        resources.uniform.destroy();
        if (!target) resources.texture.destroy();
      },
    };
  } catch (error) {
    try { uniform?.destroy(); } catch { /* preserve creation failure */ }
    try { if (!target) texture?.destroy(); } catch { /* preserve creation failure */ }
    throw error;
  }
}
