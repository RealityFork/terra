/**
 * GPU resources for a standalone cascaded directional-shadow prototype.
 *
 * Owns depth32float maps, one depth-only caster pipeline, per-map matrices and
 * a receiver layout/bind group. It does not own the device or caster buffers.
 * Each renderCastersAndSubmit call owns a command encoder and submits the depth
 * work before returning. An optional extra-caster callback runs synchronously in
 * the same cascade pass after the baseline draw, with the existing matrix bind
 * group. If it throws, the pass ends and no command buffer is submitted. This
 * prevents frames racing through reused matrix uniforms before submission; later
 * receiver work can be submitted normally on the same queue. Receiver WGSL expects positive camera view depth and increasing
 * far boundaries. Slice padding is part of the CPU fit input; it does not discover
 * off-camera casters automatically.
 *
 * Limits: at most four maps, dimensions at most 8192, estimated depth storage
 * at most 128 MiB (4 bytes/texel; excludes driver overhead). After successful
 * setup, device-loss handling is caller-owned: observe device.lost and call
 * destroy(); rendering rejects after loss. Not viewer wiring.
 */
export const TERRA_CSM_GPU_MAX_CASCADES = 4;
export const TERRA_CSM_GPU_MAX_TEXTURE_DIMENSION = 8192;
export const TERRA_CSM_GPU_MAX_DEPTH_BYTES = 128 * 1024 * 1024;

export interface CascadedShadowGpuOptions {
  readonly width: number;
  readonly height: number;
  readonly cascadeCount: number;
  readonly depthBias?: number;
  readonly depthBiasSlopeScale?: number;
  /** Optional stricter logical depth-storage budget, capped by the helper maximum. */
  readonly maxDepthBytes?: number;
}
export interface CascadedShadowGpuLimits {
  readonly maxTextureDimension2D: number;
  readonly maxUniformBufferBindingSize: number;
  readonly maxSampledTexturesPerShaderStage: number;
  readonly maxSamplersPerShaderStage: number;
  readonly maxBindingsPerBindGroup: number;
}
export interface CascadedShadowGpuEstimate {
  readonly depthBytes: number;
  readonly uniformBytes: number;
}
export interface CascadedShadowCaster {
  readonly positions: GPUBuffer;
  /** Tightly packed float32x3 triangle list. Zero vertices still clears this map. */
  readonly vertexCount: number;
}
export type CascadedShadowExtraCasterEncoder = (
  pass: GPURenderPassEncoder,
  lightMatrixBindGroup: GPUBindGroup,
  cascadeIndex: number,
) => void;

export interface CascadedShadowGpuMapSet {
  readonly width: number;
  readonly height: number;
  readonly cascadeCount: number;
  readonly depthViews: readonly GPUTextureView[];
  readonly comparisonSampler: GPUSampler;
  /** Exact layout used to create the matrix bind groups supplied to extra-caster callbacks. */
  readonly casterMatrixBindGroupLayout: GPUBindGroupLayout;
  readonly receiverBindGroupLayout: GPUBindGroupLayout;
  readonly receiverBindGroup: GPUBindGroup;
  /**
   * Records clear + static + optional additional caster draws into a caller-owned
   * encoder. The caller must submit or discard that encoder before destroying
   * this map set. This method never submits on its own.
   */
  encodeCasters?(
    encoder: GPUCommandEncoder,
    casters: readonly CascadedShadowCaster[],
    lightViewProjections: readonly Float32Array[],
    encodeAdditionalCasters?: CascadedShadowExtraCasterEncoder,
  ): void;
  /** Clears, renders, and submits one depth pass per cascade before returning. */
  renderCastersAndSubmit(
    casters: readonly CascadedShadowCaster[],
    lightViewProjections: readonly Float32Array[],
    encodeAdditionalCasters?: CascadedShadowExtraCasterEncoder,
  ): void;
  destroy(): void;
}

export function estimateCascadedShadowGpuBytes(
  options: Pick<CascadedShadowGpuOptions, 'width' | 'height' | 'cascadeCount'>,
): CascadedShadowGpuEstimate {
  if (!Number.isSafeInteger(options.width) || options.width < 1 ||
      !Number.isSafeInteger(options.height) || options.height < 1 ||
      !Number.isSafeInteger(options.cascadeCount) || options.cascadeCount < 1) {
    throw new RangeError('width, height, and cascadeCount must be positive safe integers');
  }
  const depthBytes = options.width * options.height * options.cascadeCount * 4;
  const uniformBytes = options.cascadeCount * 64;
  if (!Number.isSafeInteger(depthBytes) || !Number.isSafeInteger(uniformBytes)) {
    throw new RangeError('cascaded shadow resource estimate overflowed');
  }
  return { depthBytes, uniformBytes };
}

export function validateCascadedShadowGpuOptions(
  options: CascadedShadowGpuOptions,
  limits: CascadedShadowGpuLimits,
): CascadedShadowGpuEstimate {
  if (!Number.isSafeInteger(options.width) || options.width < 2 ||
      !Number.isSafeInteger(options.height) || options.height < 2) {
    throw new RangeError('shadow dimensions must be integers >= 2');
  }
  if (options.width > TERRA_CSM_GPU_MAX_TEXTURE_DIMENSION ||
      options.height > TERRA_CSM_GPU_MAX_TEXTURE_DIMENSION ||
      options.width > limits.maxTextureDimension2D || options.height > limits.maxTextureDimension2D) {
    throw new RangeError('shadow dimensions exceed the helper or device texture limit');
  }
  if (!Number.isSafeInteger(options.cascadeCount) || options.cascadeCount < 1 ||
      options.cascadeCount > TERRA_CSM_GPU_MAX_CASCADES) {
    throw new RangeError('cascadeCount must be in [1, ' + TERRA_CSM_GPU_MAX_CASCADES + ']');
  }
  if (options.cascadeCount > limits.maxSampledTexturesPerShaderStage ||
      limits.maxSamplersPerShaderStage < 1 ||
      options.cascadeCount + 1 > limits.maxBindingsPerBindGroup) {
    throw new RangeError('device sampled-texture, sampler, or bind-group limits do not support this cascade set');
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
  const estimate = estimateCascadedShadowGpuBytes(options);
  const budget = Math.min(options.maxDepthBytes ?? TERRA_CSM_GPU_MAX_DEPTH_BYTES, TERRA_CSM_GPU_MAX_DEPTH_BYTES);
  if (!Number.isSafeInteger(budget) || budget <= 0 || estimate.depthBytes > budget) {
    throw new RangeError('estimated cascade depth storage exceeds the configured 128 MiB maximum');
  }
  return estimate;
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

/** Generates group(0) receiver declarations: N depth views and one comparison sampler. */
export function cascadedDirectionalShadowWgsl(cascadeCount: number): string {
  if (!Number.isSafeInteger(cascadeCount) || cascadeCount < 1 ||
      cascadeCount > TERRA_CSM_GPU_MAX_CASCADES) {
    throw new RangeError('cascadeCount must be in [1, ' + TERRA_CSM_GPU_MAX_CASCADES + ']');
  }
  const declarations: string[] = [];
  const sampleFunctions: string[] = [];
  const branches: string[] = [];
  for (let index = 0; index < cascadeCount; index += 1) {
    declarations.push('@group(0) @binding(' + index + ') var terraCascadeDepth' + index + ': texture_depth_2d;');
    sampleFunctions.push(
      'fn terraCascadeVisibility' + index + '(clip: vec4<f32>, receiverBias: f32) -> f32 {\n' +
      '  if (clip.w <= 0.0) { return 1.0; }\n' +
      '  let ndc = clip.xyz / clip.w;\n' +
      '  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);\n' +
      '  if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || ndc.z < 0.0 || ndc.z > 1.0) { return 1.0; }\n' +
      '  let texel = 1.0 / vec2<f32>(textureDimensions(terraCascadeDepth' + index + '));\n' +
      '  var visibility = 0.0;\n' +
      '  for (var y: i32 = -1; y <= 1; y++) {\n' +
      '    for (var x: i32 = -1; x <= 1; x++) {\n' +
      '      visibility += textureSampleCompareLevel(terraCascadeDepth' + index + ', terraCascadeCompare, ' +
      'uv + vec2<f32>(f32(x), f32(y)) * texel, ndc.z - receiverBias);\n' +
      '    }\n' +
      '  }\n' +
      '  return visibility / 9.0;\n' +
      '}',
    );
    if (index < cascadeCount - 1) {
      branches.push('  if (viewDepth <= splitFarDepths[' + index + ']) { return terraCascadeVisibility' +
        index + '(clipPositions[' + index + '], receiverBias); }');
    }
  }
  const selection = branches.join('\n');
  const declarationsText = declarations.join('\n');
  const functionsText = sampleFunctions.join('\n');
  const samplerBinding = cascadeCount;
  return [
    declarationsText,
    '@group(0) @binding(' + samplerBinding + ') var terraCascadeCompare: sampler_comparison;',
    functionsText,
    'fn terraCascadedDirectionalShadow(',
    '  viewDepth: f32,',
    '  splitFarDepths: array<f32, ' + cascadeCount + '>,',
    '  clipPositions: array<vec4<f32>, ' + cascadeCount + '>,',
    '  receiverBias: f32',
    ') -> f32 {',
    selection,
    '  return terraCascadeVisibility' + (cascadeCount - 1) + '(clipPositions[' + (cascadeCount - 1) + '], receiverBias);',
    '}',
  ].join('\n');
}

async function allocateScoped<T>(
  device: GPUDevice,
  allocate: () => T,
  cleanup: () => void,
): Promise<T> {
  let pushed = 0;
  let value!: T;
  let failed = false;
  let operationError: unknown;
  const errors: unknown[] = [];
  try {
    device.pushErrorScope('validation'); pushed += 1;
    device.pushErrorScope('out-of-memory'); pushed += 1;
    value = allocate();
  } catch (error) {
    failed = true;
    operationError = error;
  }
  const pops: Promise<GPUError | null>[] = [];
  while (pushed > 0) {
    pushed -= 1;
    try { pops.push(device.popErrorScope()); }
    catch (error) { errors.push(error); }
  }
  const settled = await Promise.allSettled(pops);
  for (const item of settled) {
    if (item.status === 'rejected') errors.push(item.reason);
    else if (item.value) errors.push(item.value);
  }
  if (failed || errors.length) {
    try { cleanup(); } catch (error) { errors.push(error); }
    const cause = failed ? operationError : errors[0];
    const detail = [
      ...(failed ? [operationError] : []),
      ...errors,
    ].map(error => error instanceof Error ? error.message : String(error)).join('; ');
    throw new Error('cascaded shadow GPU allocation failed' + (detail ? ': ' + detail : ''), { cause });
  }
  return value;
}

export async function createCascadedDirectionalShadowMaps(
  device: GPUDevice,
  options: CascadedShadowGpuOptions,
): Promise<CascadedShadowGpuMapSet> {
  validateCascadedShadowGpuOptions(options, device.limits);
  const count = options.cascadeCount;
  const textures: GPUTexture[] = [];
  const uniforms: GPUBuffer[] = [];
  const views: GPUTextureView[] = [];
  const casterGroups: GPUBindGroup[] = [];
  let casterPipeline: GPURenderPipeline | undefined;
  let casterLayout: GPUBindGroupLayout | undefined;
  let sampler: GPUSampler | undefined;
  let receiverLayout: GPUBindGroupLayout | undefined;
  let receiverGroup: GPUBindGroup | undefined;
  let destroyed = false;
  let lost = false;
  void device.lost.then(() => { lost = true; });

  const cleanup = () => {
    let firstError: unknown;
    for (const buffer of uniforms.splice(0)) {
      try { buffer.destroy(); } catch (error) { firstError ??= error; }
    }
    for (const texture of textures.splice(0)) {
      try { texture.destroy(); } catch (error) { firstError ??= error; }
    }
    if (firstError) throw firstError;
  };

  try {
    await allocateScoped(device, () => {
      const casterModule = device.createShaderModule({ label: 'Terra CSM caster shader', code: casterShader });
      casterLayout = device.createBindGroupLayout({ entries: [{
        binding: 0, visibility: GPUShaderStage.VERTEX,
        buffer: { type: 'uniform', minBindingSize: 64 },
      }] });
      const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [casterLayout] });
      casterPipeline = device.createRenderPipeline({
        label: 'Terra CSM depth-only caster pipeline',
        layout: pipelineLayout,
        vertex: {
          module: casterModule, entryPoint: 'vs',
          buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: {
          format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less',
          depthBias: options.depthBias ?? 0,
          depthBiasSlopeScale: options.depthBiasSlopeScale ?? 0,
        },
      });
      receiverLayout = device.createBindGroupLayout({
        entries: [
          ...Array.from({ length: count }, (_, binding) => ({
            binding, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' as GPUTextureSampleType },
          })),
          { binding: count, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'comparison' } },
        ],
      });
      sampler = device.createSampler({ compare: 'less-equal', minFilter: 'nearest', magFilter: 'nearest' });
      for (let index = 0; index < count; index += 1) {
        const texture = device.createTexture({
          label: 'Terra CSM depth map ' + index,
          size: [options.width, options.height, 1],
          format: 'depth32float',
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        textures.push(texture);
        views.push(texture.createView());
        const uniform = device.createBuffer({
          label: 'Terra CSM light matrix ' + index,
          size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        uniforms.push(uniform);
        casterGroups.push(device.createBindGroup({
          layout: casterLayout!,
          entries: [{ binding: 0, resource: { buffer: uniform, size: 64 } }],
        }));
      }
      receiverGroup = device.createBindGroup({
        layout: receiverLayout!,
        entries: [
          ...views.map((resource, binding) => ({ binding, resource })),
          { binding: count, resource: sampler! },
        ],
      });
      return true;
    }, cleanup);
    if (lost) throw new Error('GPU device was lost while creating cascaded shadow maps');
  } catch (error) {
    try { cleanup(); } catch { /* preserve primary failure */ }
    throw error;
  }

  const mapSet: CascadedShadowGpuMapSet = {
    width: options.width,
    height: options.height,
    cascadeCount: count,
    depthViews: views,
    comparisonSampler: sampler!,
    casterMatrixBindGroupLayout: casterLayout!,
    receiverBindGroupLayout: receiverLayout!,
    receiverBindGroup: receiverGroup!,
    encodeCasters(encoder, casters, matrices, encodeAdditionalCasters) {
      if (destroyed || lost) throw new Error(destroyed ? 'cascaded shadow maps are destroyed' : 'GPU device was lost');
      if (!encoder || typeof encoder !== 'object') throw new TypeError('caller-owned command encoder is required');
      if (encodeAdditionalCasters !== undefined && typeof encodeAdditionalCasters !== 'function') {
        throw new TypeError('encodeAdditionalCasters must be a synchronous function');
      }
      if (casters.length !== count || matrices.length !== count) {
        throw new RangeError('casters and lightViewProjections must match cascadeCount');
      }
      for (let index = 0; index < count; index += 1) {
        const caster = casters[index]!;
        if (!Number.isSafeInteger(caster.vertexCount) || caster.vertexCount < 0 || caster.vertexCount % 3 !== 0) {
          throw new RangeError('cascade ' + index + ' vertexCount must be a nonnegative triangle-list count');
        }
        if (typeof GPUBufferUsage !== 'undefined' &&
            (caster.positions.usage & GPUBufferUsage.VERTEX) === 0) {
          throw new RangeError('cascade ' + index + ' positions buffer must include VERTEX usage');
        }
        if (caster.vertexCount > caster.positions.size / 12) {
          throw new RangeError('cascade ' + index + ' vertexCount exceeds tightly packed float32x3 buffer');
        }
        const matrix = matrices[index]!;
        if (matrix.length !== 16 || !matrix.every(Number.isFinite)) {
          throw new RangeError('cascade ' + index + ' matrix must contain 16 finite values');
        }
      }
      for (let index = 0; index < count; index += 1) {
        device.queue.writeBuffer(uniforms[index]!, 0, new Float32Array(matrices[index]!));
        const pass = encoder.beginRenderPass({
          label: 'Terra CSM depth pass ' + index,
          colorAttachments: [],
          depthStencilAttachment: {
            view: views[index]!, depthLoadOp: 'clear', depthClearValue: 1, depthStoreOp: 'store',
          },
        });
        try {
          pass.setPipeline(casterPipeline!);
          pass.setBindGroup(0, casterGroups[index]!);
          pass.setVertexBuffer(0, casters[index]!.positions);
          pass.draw(casters[index]!.vertexCount);
          const callbackResult: unknown = encodeAdditionalCasters?.(pass, casterGroups[index]!, index);
          if (callbackResult !== undefined && callbackResult !== null &&
              (typeof callbackResult === 'object' || typeof callbackResult === 'function') &&
              typeof (callbackResult as { then?: unknown }).then === 'function') {
            throw new TypeError('encodeAdditionalCasters must finish synchronously while the depth pass is active');
          }
        } finally {
          pass.end();
        }
      }
    },
    renderCastersAndSubmit(casters, matrices, encodeAdditionalCasters) {
      const encoder = device.createCommandEncoder({ label: 'Terra CSM depth frame' });
      mapSet.encodeCasters!(encoder, casters, matrices, encodeAdditionalCasters);
      device.queue.submit([encoder.finish()]);
    },
    destroy() {
      if (destroyed) return;
      destroyed = true;
      cleanup();
    },
  };
  return mapSet;
}
