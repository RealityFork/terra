/**
 * Experimental texture-backed bloom for a linear rgba16float HDR render target.
 * It uses fullscreen render passes and preserves source alpha. This is not a
 * performance claim; the viewer can opt in and disable it independently.
 */
export interface TerraTextureBloomOptions {
  readonly threshold: number;
  /** Soft-threshold width; limited to 65504 to keep rgba16float intermediates finite. */
  readonly knee: number;
  readonly radius: number;
  /** Effective intensity is capped at 65504 for rgba16float output; larger finite f32 values behave as 65504. */
  readonly intensity: number;
}

export class TerraTextureBloomError extends Error {
  constructor(message: string, cause?: unknown) {
    super(message, cause === undefined ? undefined : { cause });
    this.name = 'TerraTextureBloomError';
  }
}

const MAX_DIMENSION = 8192;
const MAX_PIXELS = 4_194_304;
const MAX_RADIUS = 8;
const TEXTURE_FORMAT: GPUTextureFormat = 'rgba16float';
const WGSL = `
struct Params {
  width: u32, height: u32, halfWidth: u32, halfHeight: u32,
  threshold: f32, knee: f32, radius: u32, intensity: f32,
}
@group(0) @binding(0) var sourceTexture: texture_2d<f32>;
@group(0) @binding(1) var secondaryTexture: texture_2d<f32>;
@group(0) @binding(2) var<uniform> params: Params;

struct VertexOut { @builtin(position) position: vec4<f32>, }
@vertex
fn fullscreenVertex(@builtin(vertex_index) index: u32) -> VertexOut {
  let positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0)
  );
  var out: VertexOut;
  out.position = vec4<f32>(positions[index], 0.0, 1.0);
  return out;
}
fn extract(color: vec3<f32>) -> vec3<f32> {
  let c = max(color, vec3<f32>(0.0));
  let brightness = max(c.r, max(c.g, c.b));
  var soft = 0.0;
  if (params.knee > 0.0) {
    soft = clamp((brightness - params.threshold + params.knee) / (2.0 * params.knee), 0.0, 1.0);
  }
  let contribution = max(brightness - params.threshold, params.knee * soft * soft);
  var scale = 0.0;
  if (brightness > 1e-8) { scale = contribution / brightness; }
  return c * scale;
}
@fragment
fn downsampleFragment(input: VertexOut) -> @location(0) vec4<f32> {
  let p = vec2<u32>(input.position.xy);
  let dims = textureDimensions(sourceTexture, 0);
  var rgb = vec3<f32>(0.0);
  var count = 0.0;
  for (var oy = 0u; oy < 2u; oy += 1u) {
    for (var ox = 0u; ox < 2u; ox += 1u) {
      let q = p * 2u + vec2<u32>(ox, oy);
      if (q.x < dims.x && q.y < dims.y) {
        rgb += extract(textureLoad(sourceTexture, vec2<i32>(q), 0).rgb);
        count += 1.0;
      }
    }
  }
  return vec4<f32>(rgb / max(count, 1.0), 1.0);
}
fn blurPixel(p: vec2<u32>, horizontal: bool) -> vec4<f32> {
  let dims = textureDimensions(sourceTexture, 0);
  let radius = i32(params.radius);
  let maxCoord = vec2<i32>(dims) - vec2<i32>(1);
  var rgb = vec3<f32>(0.0);
  var weightSum = 0.0;
  let sigma = max(f32(params.radius) * 0.5, 0.5);
  for (var k = -radius; k <= radius; k += 1) {
    let offset = select(vec2<i32>(0, k), vec2<i32>(k, 0), horizontal);
    let q = clamp(vec2<i32>(p) + offset, vec2<i32>(0), maxCoord);
    let weight = select(1.0, exp(-f32(k * k) / (2.0 * sigma * sigma)), params.radius > 0u);
    rgb += textureLoad(sourceTexture, q, 0).rgb * weight;
    weightSum += weight;
  }
  return vec4<f32>(rgb / max(weightSum, 1e-8), 1.0);
}
@fragment
fn blurXFragment(input: VertexOut) -> @location(0) vec4<f32> {
  return blurPixel(vec2<u32>(input.position.xy), true);
}
@fragment
fn blurYFragment(input: VertexOut) -> @location(0) vec4<f32> {
  return blurPixel(vec2<u32>(input.position.xy), false);
}
fn cleanHdrChannel(value: f32) -> f32 {
  if (value != value) { return 0.0; }
  return clamp(value, 0.0, 65504.0);
}
fn addBloomChannel(baseValue: f32, glowValue: f32) -> f32 {
  let base = cleanHdrChannel(baseValue);
  let glow = cleanHdrChannel(glowValue);
  let intensity = min(params.intensity, 65504.0);
  if (intensity <= 0.0) { return base; }
  let safeGlow = min(glow, 65504.0 / intensity);
  return min(base + safeGlow * intensity, 65504.0);
}
@fragment
fn compositeFragment(input: VertexOut) -> @location(0) vec4<f32> {
  let p = vec2<i32>(input.position.xy);
  let base = textureLoad(sourceTexture, p, 0);
  let glow = textureLoad(secondaryTexture, p / 2, 0);
  return vec4<f32>(
    addBloomChannel(base.r, glow.r),
    addBloomChannel(base.g, glow.g),
    addBloomChannel(base.b, glow.b),
    base.a,
  );
}
`;

export interface TerraTextureBloom {
  readonly width: number;
  readonly height: number;
  readonly outputView: GPUTextureView;
  /** Exposed for fixture-only texture readback; viewer rendering stays GPU-resident. */
  readonly outputTexture: GPUTexture;
  readonly options: TerraTextureBloomOptions;
  /** Records downsample, separable blur, and linear additive composite. */
  encode(encoder: GPUCommandEncoder): void;
  updateOptions(options: TerraTextureBloomOptions): void;
  /** Replaces size-dependent intermediates. The caller must rebind outputView afterward. */
  resize(width: number, height: number, sourceTexture: GPUTexture): Promise<void>;
  /** Idempotent; caller must submit any command buffer referencing these textures first. */
  dispose(): void;
}

function checkedOptions(options: TerraTextureBloomOptions): TerraTextureBloomOptions {
  if (!options || ![options.threshold, options.knee, options.intensity].every(Number.isFinite) ||
      options.threshold < 0 || options.knee < 0 || options.knee > 65504 || options.intensity < 0 ||
      !Number.isFinite(Math.fround(options.threshold)) || !Number.isFinite(Math.fround(options.knee)) ||
      !Number.isFinite(Math.fround(options.intensity)) ||
      !Number.isInteger(options.radius) || options.radius < 0 || options.radius > MAX_RADIUS) {
    throw new TerraTextureBloomError('threshold and intensity must be non-negative finite Float32 values; knee must be in [0, 65504] for rgba16float intermediates; radius must be an integer in [0, 8]');
  }
  return { ...options };
}

function checkedDimensions(width: number, height: number, device: GPUDevice): void {
  if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) || width < 1 || height < 1 ||
      width > MAX_DIMENSION || height > MAX_DIMENSION || width > device.limits.maxTextureDimension2D ||
      height > device.limits.maxTextureDimension2D || width * height > MAX_PIXELS) {
    throw new TerraTextureBloomError(`dimensions must be positive, at most ${MAX_DIMENSION} per side, within device texture limits and within ${MAX_PIXELS} pixels`);
  }
}

function makeParams(width: number, height: number, options: TerraTextureBloomOptions): ArrayBuffer {
  const buffer = new ArrayBuffer(32);
  const view = new DataView(buffer);
  view.setUint32(0, width, true); view.setUint32(4, height, true);
  view.setUint32(8, Math.ceil(width / 2), true); view.setUint32(12, Math.ceil(height / 2), true);
  view.setFloat32(16, options.threshold, true); view.setFloat32(20, options.knee, true);
  view.setUint32(24, options.radius, true); view.setFloat32(28, options.intensity, true);
  return buffer;
}

function makeTexture(device: GPUDevice, label: string, width: number, height: number): GPUTexture {
  return device.createTexture({
    label, size: [width, height], format: TEXTURE_FORMAT,
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
  });
}

async function withTextureBloomScopes<T>(device: GPUDevice, operation: () => T): Promise<T> {
  let validationPushed = false, outOfMemoryPushed = false;
  let failed = false, cause: unknown, value!: T;
  const errors: unknown[] = [];
  try {
    device.pushErrorScope('validation'); validationPushed = true;
    device.pushErrorScope('out-of-memory'); outOfMemoryPushed = true;
    value = operation();
  } catch (error) { failed = true; cause = error; }
  const pending: Promise<GPUError | null>[] = [];
  if (outOfMemoryPushed) { try { pending.push(device.popErrorScope()); } catch (error) { errors.push(error); } }
  if (validationPushed) { try { pending.push(device.popErrorScope()); } catch (error) { errors.push(error); } }
  for (const result of await Promise.allSettled(pending)) {
    if (result.status === 'rejected') errors.push(result.reason);
    else if (result.value) errors.push(result.value);
  }
  if (failed) throw new TerraTextureBloomError('GPU bloom setup operation failed' + (errors.length ? ': ' + errors.map((error) => error instanceof Error ? error.message : String(error)).join('; ') : ''), cause);
  if (errors.length) throw new TerraTextureBloomError('GPU bloom setup validation failed: ' + errors.map((error) => error instanceof Error ? error.message : String(error)).join('; '), errors[0]);
  return value;
}

export async function createTerraTextureBloom(
  device: GPUDevice,
  width: number,
  height: number,
  sourceTexture: GPUTexture,
  initialOptions: TerraTextureBloomOptions = { threshold: 1, knee: 0.5, radius: 3, intensity: 0.7 },
): Promise<TerraTextureBloom> {
  checkedDimensions(width, height, device);
  let options = checkedOptions(initialOptions);
  if (!sourceTexture || sourceTexture.width !== width || sourceTexture.height !== height || sourceTexture.format !== TEXTURE_FORMAT ||
      (sourceTexture.usage & GPUTextureUsage.TEXTURE_BINDING) === 0) {
    throw new TerraTextureBloomError('source must be a matching rgba16float HDR texture');
  }
  const resources: GPUTexture[] = [];
  let disposed = false;
  let currentWidth = width, currentHeight = height;
  let low: GPUTexture, horizontal: GPUTexture, glow: GPUTexture, composite: GPUTexture;
  let pipelines: readonly GPURenderPipeline[];
  let groups: readonly GPUBindGroup[];
  let resizeRequest = 0;

  const module = device.createShaderModule({ label: 'Terra texture bloom WGSL', code: WGSL });
  const compilation = await module.getCompilationInfo();
  const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
  if (shaderErrors.length) {
    throw new TerraTextureBloomError('bloom WGSL compilation failed: ' + shaderErrors.map((message) => message.message).join('\\n'));
  }
  let initialParams: GPUBuffer | undefined;
  try {
    await withTextureBloomScopes(device, () => {
      initialParams = device.createBuffer({ label: 'Terra rgba16float bloom parameters', size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    });
  } catch (error) {
    try { initialParams?.destroy(); } catch { /* Preserve the setup error. */ }
    throw error;
  }
  if (!initialParams) throw new TerraTextureBloomError('texture bloom parameter allocation failed');
  let params: GPUBuffer = initialParams;
  let layout: GPUBindGroupLayout;
  try {
    const result = await withTextureBloomScopes(device, () => {
      const groupLayout = device.createBindGroupLayout({
        label: 'Terra texture bloom sampled inputs and parameters',
        entries: [
          { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
          { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
          { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 32 } },
        ],
      });
      const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [groupLayout] });
      const entryPoints = ['downsampleFragment', 'blurXFragment', 'blurYFragment', 'compositeFragment'] as const;
      const built = entryPoints.map((fragmentEntry) => device.createRenderPipeline({
        label: `Terra texture bloom ${fragmentEntry}`, layout: pipelineLayout,
        vertex: { module, entryPoint: 'fullscreenVertex' },
        fragment: { module, entryPoint: fragmentEntry, targets: [{ format: TEXTURE_FORMAT }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      }));
      return { groupLayout, built } as const;
    });
    layout = result.groupLayout;
    pipelines = result.built;
  } catch (error) {
    try { params.destroy(); } catch { /* preserve setup failure */ }
    if (error instanceof TerraTextureBloomError) throw error;
    throw new TerraTextureBloomError('texture bloom pipeline setup failed: ' + (error instanceof Error ? error.message : String(error)), error);
  }

  const allocateTargets = (nextWidth: number, nextHeight: number, nextSource: GPUTexture, parameterBuffer = params): {
    readonly textures: GPUTexture[];
    readonly targets: readonly [GPUTexture, GPUTexture, GPUTexture, GPUTexture];
    readonly bindGroups: readonly GPUBindGroup[];
  } => {
    checkedDimensions(nextWidth, nextHeight, device);
    if (!nextSource || nextSource.width !== nextWidth || nextSource.height !== nextHeight || nextSource.format !== TEXTURE_FORMAT ||
        (nextSource.usage & GPUTextureUsage.TEXTURE_BINDING) === 0) {
      throw new TerraTextureBloomError('source must be a matching rgba16float HDR texture');
    }
    const nextLowWidth = Math.ceil(nextWidth / 2), nextLowHeight = Math.ceil(nextHeight / 2);
    const made: GPUTexture[] = [];
    try {
      const lowTexture = makeTexture(device, 'Terra bloom threshold downsample', nextLowWidth, nextLowHeight); made.push(lowTexture);
      const horizontalTexture = makeTexture(device, 'Terra bloom horizontal blur', nextLowWidth, nextLowHeight); made.push(horizontalTexture);
      const glowTexture = makeTexture(device, 'Terra bloom vertical blur', nextLowWidth, nextLowHeight); made.push(glowTexture);
      const compositeTexture = makeTexture(device, 'Terra bloom linear HDR composite', nextWidth, nextHeight); made.push(compositeTexture);
      const groups = [
        device.createBindGroup({ layout, entries: [
          { binding: 0, resource: nextSource.createView() }, { binding: 1, resource: nextSource.createView() },
          { binding: 2, resource: { buffer: parameterBuffer } },
        ] }),
        device.createBindGroup({ layout, entries: [
          { binding: 0, resource: lowTexture.createView() }, { binding: 1, resource: lowTexture.createView() },
          { binding: 2, resource: { buffer: parameterBuffer } },
        ] }),
        device.createBindGroup({ layout, entries: [
          { binding: 0, resource: horizontalTexture.createView() }, { binding: 1, resource: horizontalTexture.createView() },
          { binding: 2, resource: { buffer: parameterBuffer } },
        ] }),
        device.createBindGroup({ layout, entries: [
          { binding: 0, resource: nextSource.createView() }, { binding: 1, resource: glowTexture.createView() },
          { binding: 2, resource: { buffer: parameterBuffer } },
        ] }),
      ];
      return { textures: made, targets: [lowTexture, horizontalTexture, glowTexture, compositeTexture], bindGroups: groups };
    } catch (error) {
      for (const texture of made) {
        try { texture.destroy(); } catch { /* continue cleanup */ }
      }
      throw error;
    }
  };

  const replaceTargets = (nextWidth: number, nextHeight: number, nextSource: GPUTexture): void => {
    const allocated = allocateTargets(nextWidth, nextHeight, nextSource);
    try {
      device.queue.writeBuffer(params, 0, makeParams(nextWidth, nextHeight, options));
    } catch (error) {
      for (const texture of allocated.textures) {
        try { texture.destroy(); } catch { /* continue cleanup */ }
      }
      throw error;
    }
    const previous = resources.splice(0);
    resources.push(...allocated.textures);
    [low, horizontal, glow, composite] = allocated.targets;
    groups = allocated.bindGroups;
    currentWidth = nextWidth; currentHeight = nextHeight;
    for (const texture of previous) {
      try { texture.destroy(); } catch { /* continue releasing the previous size */ }
    }
  };

  try {
    await withTextureBloomScopes(device, () => replaceTargets(width, height, sourceTexture));
  } catch (error) {
    try { params.destroy(); } catch { /* preserve target allocation failure */ }
    for (const texture of resources) {
      try { texture.destroy(); } catch { /* continue releasing partial allocations */ }
    }
    throw new TerraTextureBloomError('texture bloom target allocation failed: ' + (error instanceof Error ? error.message : String(error)), error);
  }

  const render = (encoder: GPUCommandEncoder, index: number, target: GPUTexture, label: string): void => {
    const pass = encoder.beginRenderPass({
      label,
      colorAttachments: [{ view: target.createView(), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
    });
    pass.setPipeline(pipelines[index]!);
    pass.setBindGroup(0, groups[index]!);
    pass.draw(3);
    pass.end();
  };

  return {
    get width() { return currentWidth; },
    get height() { return currentHeight; },
    get outputView() { return composite.createView(); },
    get outputTexture() { return composite; },
    get options() { return options; },
    encode(encoder): void {
      if (disposed) throw new TerraTextureBloomError('texture bloom is disposed');
      render(encoder, 0, low, 'Terra bloom threshold and downsample');
      render(encoder, 1, horizontal, 'Terra bloom horizontal blur');
      render(encoder, 2, glow, 'Terra bloom vertical blur');
      render(encoder, 3, composite, 'Terra bloom additive HDR composite');
    },
    updateOptions(nextOptions): void {
      if (disposed) throw new TerraTextureBloomError('texture bloom is disposed');
      const checked = checkedOptions(nextOptions);
      device.queue.writeBuffer(params, 0, makeParams(currentWidth, currentHeight, checked));
      options = checked;
    },
    resize(nextWidth, nextHeight, nextSource): Promise<void> {
      const request = ++resizeRequest;
      return (async () => {
        if (disposed) throw new TerraTextureBloomError('texture bloom is disposed');
        checkedDimensions(nextWidth, nextHeight, device);
        let nextParams: GPUBuffer | undefined;
        try {
          await withTextureBloomScopes(device, () => {
            nextParams = device.createBuffer({
              label: 'Terra rgba16float bloom resize parameters',
              size: 32,
              usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
            });
            return nextParams;
          });
        } catch (error) {
          try { nextParams?.destroy(); } catch { /* preserve buffer allocation failure */ }
          throw new TerraTextureBloomError(
            'texture bloom resize parameter allocation failed: ' + (error instanceof Error ? error.message : String(error)),
            error,
          );
        }
        let allocated: ReturnType<typeof allocateTargets> | undefined;
        let candidateOptions = options;
        try {
          await withTextureBloomScopes(device, () => {
            candidateOptions = options;
            allocated = allocateTargets(nextWidth, nextHeight, nextSource, nextParams!);
            device.queue.writeBuffer(nextParams!, 0, makeParams(nextWidth, nextHeight, candidateOptions));
            return allocated;
          });
          while (request === resizeRequest && options !== candidateOptions) {
            const latestOptions = options;
            await withTextureBloomScopes(device, () => {
              device.queue.writeBuffer(nextParams!, 0, makeParams(nextWidth, nextHeight, latestOptions));
            });
            candidateOptions = latestOptions;
          }
        } catch (error) {
          for (const texture of allocated?.textures ?? []) {
            try { texture.destroy(); } catch { /* continue candidate cleanup */ }
          }
          try { nextParams!.destroy(); } catch { /* preserve resize failure */ }
          throw new TerraTextureBloomError(
            'texture bloom resize candidate failed: ' + (error instanceof Error ? error.message : String(error)),
            error,
          );
        }
        if (disposed || request !== resizeRequest) {
          for (const texture of allocated!.textures) {
            try { texture.destroy(); } catch { /* continue candidate cleanup */ }
          }
          try { nextParams!.destroy(); } catch { /* continue candidate cleanup */ }
          if (disposed) throw new TerraTextureBloomError('texture bloom was disposed while resize was pending');
          return;
        }
        const previousTextures = resources.splice(0);
        const previousParams = params;
        resources.push(...allocated!.textures);
        [low, horizontal, glow, composite] = allocated!.targets;
        groups = allocated!.bindGroups;
        params = nextParams!;
        currentWidth = nextWidth;
        currentHeight = nextHeight;
        for (const texture of previousTextures) {
          try { texture.destroy(); } catch { /* continue releasing previous targets */ }
        }
        try { previousParams.destroy(); } catch { /* keep the successful resize */ }
      })();
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      const cleanupErrors: unknown[] = [];
      for (const texture of resources) {
        try { texture.destroy(); } catch (error) { cleanupErrors.push(error); }
      }
      resources.length = 0;
      try { params.destroy(); } catch (error) { cleanupErrors.push(error); }
      if (cleanupErrors.length) {
        throw new TerraTextureBloomError('texture bloom cleanup failed: ' + cleanupErrors.map((error) => error instanceof Error ? error.message : String(error)).join('; '), cleanupErrors[0]);
      }
    },
  };
}

export interface TerraTextureBloomCpuResult {
  readonly width: number;
  readonly height: number;
  readonly halfWidth: number;
  readonly halfHeight: number;
  readonly glow: Float32Array;
  readonly composite: Float32Array;
}

/** Independent CPU oracle for the texture pass contract, including odd-size box edges. */
export function terraTextureBloomCpu(
  rgba: Float32Array,
  width: number,
  height: number,
  options: TerraTextureBloomOptions,
): TerraTextureBloomCpuResult {
  checkedOptions(options);
  if (!(rgba instanceof Float32Array) || !Number.isSafeInteger(width) || !Number.isSafeInteger(height) ||
      width < 1 || height < 1 || width * height > MAX_PIXELS || rgba.length !== width * height * 4) {
    throw new TerraTextureBloomError('CPU reference requires tightly packed RGBA Float32 pixels and valid dimensions');
  }
  for (let i = 0; i < rgba.length; i += 1) if (!Number.isFinite(rgba[i]!)) {
    throw new TerraTextureBloomError(`input component ${i} must be finite`);
  }
  const halfWidth = Math.ceil(width / 2), halfHeight = Math.ceil(height / 2);
  const low = new Float32Array(halfWidth * halfHeight * 4);
  for (let y = 0; y < halfHeight; y++) for (let x = 0; x < halfWidth; x++) {
    let count = 0;
    const dst = (y * halfWidth + x) * 4;
    for (let oy = 0; oy < 2; oy++) for (let ox = 0; ox < 2; ox++) {
      const sx = x * 2 + ox, sy = y * 2 + oy;
      if (sx >= width || sy >= height) continue;
      const src = (sy * width + sx) * 4;
      const brightness = Math.max(Math.max(rgba[src]!, 0), Math.max(rgba[src + 1]!, 0), Math.max(rgba[src + 2]!, 0));
      let soft = 0;
      if (options.knee > 0) soft = Math.max(0, Math.min(1, (brightness - options.threshold + options.knee) / (2 * options.knee)));
      const contribution = Math.max(brightness - options.threshold, options.knee * soft * soft);
      const scale = brightness > 1e-8 ? contribution / brightness : 0;
      low[dst] += Math.max(rgba[src]!, 0) * scale;
      low[dst + 1] += Math.max(rgba[src + 1]!, 0) * scale;
      low[dst + 2] += Math.max(rgba[src + 2]!, 0) * scale;
      count += 1;
    }
    low[dst] /= count; low[dst + 1] /= count; low[dst + 2] /= count; low[dst + 3] = 1;
  }
  const weights: number[] = [];
  const sigma = Math.max(options.radius * 0.5, 0.5);
  let total = 0;
  for (let k = -options.radius; k <= options.radius; k++) {
    const w = options.radius === 0 ? 1 : Math.exp(-(k * k) / (2 * sigma * sigma));
    weights.push(w); total += w;
  }
  const normalized = weights.map((weight) => weight / total);
  const horizontal = new Float32Array(low.length), glow = new Float32Array(low.length);
  const blur = (input: Float32Array, output: Float32Array, xAxis: boolean): void => {
    for (let y = 0; y < halfHeight; y++) for (let x = 0; x < halfWidth; x++) {
      const dst = (y * halfWidth + x) * 4;
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let k = -options.radius; k <= options.radius; k++) {
          const sx = xAxis ? Math.max(0, Math.min(halfWidth - 1, x + k)) : x;
          const sy = xAxis ? y : Math.max(0, Math.min(halfHeight - 1, y + k));
          sum += input[(sy * halfWidth + sx) * 4 + c]! * normalized[k + options.radius]!;
        }
        output[dst + c] = sum;
      }
      output[dst + 3] = 1;
    }
  };
  blur(low, horizontal, true); blur(horizontal, glow, false);
  const composite = new Float32Array(rgba.length);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const dst = (y * width + x) * 4, srcGlow = (Math.floor(y / 2) * halfWidth + Math.floor(x / 2)) * 4;
    const boundedIntensity = Math.min(options.intensity, 65504);
    composite[dst] = Math.min(65504, Math.max(0, rgba[dst]!) + Math.max(0, glow[srcGlow]!) * boundedIntensity);
    composite[dst + 1] = Math.min(65504, Math.max(0, rgba[dst + 1]!) + Math.max(0, glow[srcGlow + 1]!) * boundedIntensity);
    composite[dst + 2] = Math.min(65504, Math.max(0, rgba[dst + 2]!) + Math.max(0, glow[srcGlow + 2]!) * boundedIntensity);
    composite[dst + 3] = rgba[dst + 3]!;
  }
  return { width, height, halfWidth, halfHeight, glow, composite };
}
