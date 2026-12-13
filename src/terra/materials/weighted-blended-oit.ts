/**
 * Standalone weighted-blended order-independent transparency (WBOIT) resources.
 *
 * The helper owns two rgba16float accumulation targets and a composite pipeline.
 * Callers provide their transparent geometry pipeline using colorTargetStates and
 * call beginTransparentPass() with a matching opaque depth view, then
 * encodeComposite() after accumulation. Inputs are linear colors; keep the
 * per-pixel sum within rgba16float's finite range. The opaque input to the
 * resolve must have alpha exactly 1. maxTargetBytes caps only the two owned
 * accumulation textures, not all device/tab allocations. This is an approximate
 * compositing technique; it does not reproduce exact depth ordering or refraction.
 */
export const TERRA_WEIGHTED_OIT_ACCUMULATION_FORMAT: GPUTextureFormat = 'rgba16float';
export const TERRA_WEIGHTED_OIT_REVEALAGE_FORMAT: GPUTextureFormat = 'rgba16float';

export interface TerraWeightedOitLimits {
  readonly maxTextureDimension2D: number;
  readonly maxColorAttachments: number;
  readonly maxColorAttachmentBytesPerSample: number;
  readonly maxSampledTexturesPerShaderStage: number;
  readonly maxBindingsPerBindGroup: number;
}

export interface TerraWeightedOitConfig {
  readonly width: number;
  readonly height: number;
  readonly outputFormat: GPUTextureFormat;
  /** Optional cap for both OIT attachment textures together; excludes all other device memory. */
  readonly maxTargetBytes?: number;
}

export const TERRA_WEIGHTED_OIT_DEFAULT_MAX_TARGET_BYTES = 128 * 1024 * 1024;

export interface TerraWeightedOitEstimate {
  readonly attachmentBytesPerPixel: number;
  readonly targetBytes: number;
}

export interface TerraWeightedBlendedOit {
  readonly width: number;
  readonly height: number;
  readonly outputFormat: GPUTextureFormat;
  readonly accumulationView: GPUTextureView;
  readonly revealageView: GPUTextureView;
  /** Fresh descriptors for the caller's transparent render pipeline. */
  colorTargetStates(): GPUColorTargetState[];
  /** Begins a clear accumulation pass with caller-owned read-only depth. */
  beginTransparentPass(encoder: GPUCommandEncoder, depthView: GPUTextureView): GPURenderPassEncoder;
  /** Creates a bind group for the caller's opaque color view. */
  createCompositeBindGroup(opaqueColorView: GPUTextureView): GPUBindGroup;
  /** Composites accumulation over opaque color into caller-owned target view. */
  encodeComposite(
    encoder: GPUCommandEncoder,
    compositeBindGroup: GPUBindGroup,
    outputView: GPUTextureView,
  ): void;
  /** Destroy owned accumulation/revealage textures after queued work completes. */
  destroy(): void;
}

export class TerraWeightedBlendedOitError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TerraWeightedBlendedOitError';
  }
}

export function estimateTerraWeightedOit(config: Pick<TerraWeightedOitConfig, 'width' | 'height'>): TerraWeightedOitEstimate {
  if (!Number.isSafeInteger(config.width) || config.width < 1 ||
      !Number.isSafeInteger(config.height) || config.height < 1) {
    throw new RangeError('weighted OIT dimensions must be positive safe integers');
  }
  const attachmentBytesPerPixel = 16;
  const targetBytes = config.width * config.height * attachmentBytesPerPixel;
  if (!Number.isSafeInteger(targetBytes)) throw new RangeError('weighted OIT target size overflows safe integer range');
  return { attachmentBytesPerPixel, targetBytes };
}

const supportedOitOutputFormats = new Set<GPUTextureFormat>([
  'rgba8unorm',
  'bgra8unorm',
  'rgba16float',
  'rgba8unorm-srgb',
  'bgra8unorm-srgb',
]);

export function validateTerraWeightedOitConfig(
  config: TerraWeightedOitConfig,
  limits: TerraWeightedOitLimits,
): TerraWeightedOitEstimate {
  const estimate = estimateTerraWeightedOit(config);
  const maxTargetBytes = config.maxTargetBytes ?? TERRA_WEIGHTED_OIT_DEFAULT_MAX_TARGET_BYTES;
  if (!Number.isSafeInteger(maxTargetBytes) || maxTargetBytes < estimate.attachmentBytesPerPixel * 4) {
    throw new RangeError('weighted OIT maxTargetBytes must be a safe integer large enough for a 2x2 target');
  }
  if (estimate.targetBytes > maxTargetBytes) {
    throw new RangeError('weighted OIT attachment targets exceed maxTargetBytes');
  }
  if (config.width < 2 || config.height < 2 ||
      config.width > limits.maxTextureDimension2D || config.height > limits.maxTextureDimension2D) {
    throw new RangeError('weighted OIT dimensions exceed the 2D texture limit');
  }
  if (limits.maxColorAttachments < 2 || limits.maxColorAttachmentBytesPerSample < 16) {
    throw new RangeError('device color attachment limits do not support two rgba16float OIT targets');
  }
  if (limits.maxSampledTexturesPerShaderStage < 3 || limits.maxBindingsPerBindGroup < 3) {
    throw new RangeError('device binding limits do not support the OIT composite pass');
  }
  if (!supportedOitOutputFormats.has(config.outputFormat)) {
    throw new RangeError('weighted OIT outputFormat is outside the supported core color-format subset');
  }
  return estimate;
}

/** CPU oracle for the bounded depth weight used by TERRA_WEIGHTED_OIT_WGSL. */
export function terraWeightedOitWeight(depth: number): number {
  if (!Number.isFinite(depth)) throw new RangeError('weighted OIT depth must be finite');
  const z = Math.min(1, Math.max(0, Math.fround(depth)));
  const weight = Math.fround(0.01 + 3 * Math.pow(1 - z, 3));
  return Math.min(3.01, Math.max(0.01, Math.fround(weight)));
}

/** CPU oracle for WBOIT accumulation and resolve, useful for diagnostics/tests. */
export function compositeTerraWeightedOit(
  opaque: readonly [number, number, number, number],
  transparent: readonly { readonly color: readonly [number, number, number]; readonly alpha: number; readonly depth: number }[],
): [number, number, number, number] {
  if (opaque.length !== 4 || opaque.some((value) => !Number.isFinite(value)) || opaque[3] !== 1) {
    throw new RangeError('weighted OIT background must be finite opaque RGBA with alpha exactly 1');
  }
  let accumR = 0, accumG = 0, accumB = 0, accumA = 0, revealage = 1;
  for (const layer of transparent) {
    if (!layer || layer.color.length !== 3 ||
        !layer.color.every((value) => Number.isFinite(value) && value >= 0) ||
        !Number.isFinite(layer.alpha) || layer.alpha < 0 || layer.alpha > 1) {
      throw new RangeError('weighted OIT layers require finite nonnegative color and normalized alpha');
    }
    const alpha = Math.fround(layer.alpha);
    const weight = terraWeightedOitWeight(layer.depth);
    accumR = Math.fround(accumR + Math.fround(Math.fround(layer.color[0]) * alpha * weight));
    accumG = Math.fround(accumG + Math.fround(Math.fround(layer.color[1]) * alpha * weight));
    accumB = Math.fround(accumB + Math.fround(Math.fround(layer.color[2]) * alpha * weight));
    accumA = Math.fround(accumA + Math.fround(alpha * weight));
    revealage = Math.fround(revealage * Math.fround(1 - alpha));
  }
  const transparentAlpha = Math.fround(1 - revealage);
  const divisor = Math.max(accumA, 1e-6);
  return [
    Math.fround(Math.fround(accumR / divisor) * transparentAlpha + Math.fround(opaque[0]) * revealage),
    Math.fround(Math.fround(accumG / divisor) * transparentAlpha + Math.fround(opaque[1]) * revealage),
    Math.fround(Math.fround(accumB / divisor) * transparentAlpha + Math.fround(opaque[2]) * revealage),
    Math.fround(transparentAlpha + Math.fround(opaque[3]) * revealage),
  ];
}

/** WGSL fragment output contract for pipelines using colorTargetStates(). */
export const TERRA_WEIGHTED_OIT_WGSL = /* wgsl */ `
struct TerraWeightedOitFragmentOutput {
  @location(0) accumulation: vec4<f32>,
  @location(1) revealage: vec4<f32>,
}
fn terraWeightedOitWeight(depth: f32) -> f32 {
  let z = clamp(depth, 0.0, 1.0);
  return clamp(0.01 + 3.0 * pow(1.0 - z, 3.0), 0.01, 3.01);
}
fn terraWeightedOitOutput(color: vec3<f32>, alphaInput: f32, depth: f32) -> TerraWeightedOitFragmentOutput {
  let alpha = clamp(alphaInput, 0.0, 1.0);
  let weight = terraWeightedOitWeight(depth);
  var output: TerraWeightedOitFragmentOutput;
  output.accumulation = vec4<f32>(color * alpha * weight, alpha * weight);
  output.revealage = vec4<f32>(alpha);
  return output;
}
`;

const compositeShader = /* wgsl */ `
@group(0) @binding(0) var accumulationTexture: texture_2d<f32>;
@group(0) @binding(1) var revealageTexture: texture_2d<f32>;
@group(0) @binding(2) var opaqueTexture: texture_2d<f32>;
struct VertexOut { @builtin(position) position: vec4<f32> };
@vertex fn vs(@builtin(vertex_index) index: u32) -> VertexOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  var output: VertexOut;
  output.position = vec4<f32>(positions[index], 0.0, 1.0);
  return output;
}
@fragment fn fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
  let pixel = vec2<i32>(position.xy);
  let accumulation = textureLoad(accumulationTexture, pixel, 0);
  let revealage = clamp(textureLoad(revealageTexture, pixel, 0).r, 0.0, 1.0);
  let opaque = textureLoad(opaqueTexture, pixel, 0);
  let transparentColor = accumulation.rgb / max(accumulation.a, 1e-6);
  let alpha = 1.0 - revealage;
  return vec4<f32>(transparentColor * alpha + opaque.rgb * revealage,
                   alpha + opaque.a * revealage);
}
`;

export async function createTerraWeightedBlendedOit(
  device: GPUDevice,
  config: TerraWeightedOitConfig,
): Promise<TerraWeightedBlendedOit> {
  validateTerraWeightedOitConfig(config, device.limits);
  const usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
  const textures: GPUTexture[] = [];
  const scopePops: Promise<GPUError | null>[] = [];
  let scopesToPop = 0;
  let primaryError: unknown;
  let hasPrimaryError = false;
  let candidate: TerraWeightedBlendedOit | undefined;
  let module: GPUShaderModule | undefined;
  let destroyed = false;
  try {
    // Keep OOM outermost and validation innermost. No async work occurs while
    // WebGPU's device-wide error-scope stack is open.
    device.pushErrorScope('out-of-memory');
    scopesToPop += 1;
    device.pushErrorScope('validation');
    scopesToPop += 1;
    const accumulation = device.createTexture({
      label: 'Terra weighted OIT accumulation',
      size: [config.width, config.height, 1],
      format: TERRA_WEIGHTED_OIT_ACCUMULATION_FORMAT,
      usage,
    });
    textures.push(accumulation);
    const revealage = device.createTexture({
      label: 'Terra weighted OIT revealage',
      size: [config.width, config.height, 1],
      format: TERRA_WEIGHTED_OIT_REVEALAGE_FORMAT,
      usage,
    });
    textures.push(revealage);
    module = device.createShaderModule({ label: 'Terra weighted OIT composite shader', code: compositeShader });
    const layout = device.createBindGroupLayout({
      label: 'Terra weighted OIT composite layout',
      entries: [0, 1, 2].map((binding) => ({
        binding,
        visibility: GPUShaderStage.FRAGMENT,
        texture: { sampleType: 'unfilterable-float' as GPUTextureSampleType, viewDimension: '2d' as GPUTextureViewDimension },
      })),
    });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    const pipeline = device.createRenderPipeline({
      label: 'Terra weighted OIT composite pipeline',
      layout: pipelineLayout,
      vertex: { module, entryPoint: 'vs' },
      fragment: { module, entryPoint: 'fs', targets: [{ format: config.outputFormat }] },
      primitive: { topology: 'triangle-list' },
    });
    const accumulationView = accumulation.createView();
    const revealageView = revealage.createView();
    const colorTargetStates = (): GPUColorTargetState[] => [
      {
        format: TERRA_WEIGHTED_OIT_ACCUMULATION_FORMAT,
        blend: {
          color: { operation: 'add', srcFactor: 'one', dstFactor: 'one' },
          alpha: { operation: 'add', srcFactor: 'one', dstFactor: 'one' },
        },
        writeMask: GPUColorWrite.ALL,
      },
      {
        format: TERRA_WEIGHTED_OIT_REVEALAGE_FORMAT,
        blend: {
          color: { operation: 'add', srcFactor: 'zero', dstFactor: 'one-minus-src' },
          alpha: { operation: 'add', srcFactor: 'zero', dstFactor: 'one-minus-src' },
        },
        writeMask: GPUColorWrite.ALL,
      },
    ];
    candidate = {
      width: config.width,
      height: config.height,
      outputFormat: config.outputFormat,
      accumulationView,
      revealageView,
      colorTargetStates,
      beginTransparentPass(encoder, depthView) {
        if (destroyed) throw new Error('weighted OIT resources are destroyed');
        const pass = encoder.beginRenderPass({
          colorAttachments: [
            { view: accumulationView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
            { view: revealageView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 1, g: 1, b: 1, a: 1 } },
          ],
          depthStencilAttachment: { view: depthView, depthReadOnly: true },
        });
        pass.setViewport(0, 0, config.width, config.height, 0, 1);
        return pass;
      },
      createCompositeBindGroup(opaqueColorView) {
        if (destroyed) throw new Error('weighted OIT resources are destroyed');
        return device.createBindGroup({
          label: 'Terra weighted OIT composite bind group',
          layout,
          entries: [
            { binding: 0, resource: accumulationView },
            { binding: 1, resource: revealageView },
            { binding: 2, resource: opaqueColorView },
          ],
        });
      },
      encodeComposite(encoder, compositeBindGroup, outputView) {
        if (destroyed) throw new Error('weighted OIT resources are destroyed');
        const pass = encoder.beginRenderPass({
          colorAttachments: [{
            view: outputView,
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0, g: 0, b: 0, a: 0 },
          }],
        });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, compositeBindGroup);
        pass.setViewport(0, 0, config.width, config.height, 0, 1);
        pass.draw(3);
        pass.end();
      },
      destroy() {
        if (destroyed) return;
        destroyed = true;
        for (const texture of textures.splice(0)) texture.destroy();
      },
    };
  } catch (error) {
    primaryError = error;
    hasPrimaryError = true;
  }

  // Start every pop in LIFO order before awaiting any, preventing concurrent
  // factory calls from interleaving the shared device error-scope stack.
  for (let index = 0; index < scopesToPop; index += 1) {
    try {
      scopePops.push(device.popErrorScope());
    } catch (error) {
      if (!hasPrimaryError) {
        primaryError = error;
        hasPrimaryError = true;
      }
      break;
    }
  }

  try {
    const scopedResults = await Promise.race([
      Promise.all(scopePops).then((values) => ({ kind: 'scopes' as const, values })),
      device.lost.then((info) => ({ kind: 'lost' as const, info })),
    ]);
    if (scopedResults.kind === 'lost') {
      throw new Error('weighted OIT device was lost: ' + scopedResults.info.message);
    }
    if (hasPrimaryError) throw primaryError;
    const scopeError = scopedResults.values.find((error) => error !== null);
    if (scopeError) {
      throw new TerraWeightedBlendedOitError(
        'weighted OIT GPU resource initialization failed: ' + scopeError.message,
      );
    }

    const compilation = await Promise.race([
      module!.getCompilationInfo().then((info) => ({ kind: 'compilation' as const, info })),
      device.lost.then((info) => ({ kind: 'lost' as const, info })),
    ]);
    if (compilation.kind === 'lost') {
      throw new Error('weighted OIT device was lost: ' + compilation.info.message);
    }
    const shaderErrors = compilation.info.messages.filter((message) => message.type === 'error');
    if (shaderErrors.length > 0) {
      throw new TerraWeightedBlendedOitError(
        'weighted OIT composite shader compilation failed: ' + shaderErrors.map((message) => message.message).join('; '),
      );
    }
    return candidate!;
  } catch (error) {
    destroyed = true;
    for (const texture of textures.splice(0)) {
      try { texture.destroy(); } catch { /* preserve the setup error */ }
    }
    if (hasPrimaryError) throw primaryError;
    throw error;
  }
}
