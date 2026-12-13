import {
  packViewerCsmMaskMaterialUniforms,
  viewerCsmMaskShader,
  VIEWER_CSM_MASK_MATERIAL_UNIFORM_BYTES,
  VIEWER_CSM_MASK_VERTEX_BUFFER_LAYOUT,
  VIEWER_CSM_MASK_VERTEX_STRIDE,
  type ViewerCsmMaskDraw,
  type ViewerCsmPreparedMaskCasters,
} from './viewer-csm-mask-casters.ts';
import {
  VIEWER_CSM_MAX_PACKED_CASTER_BYTES,
  VIEWER_CSM_MAX_PACKED_CASTER_COUNT,
  VIEWER_CSM_MAX_PACKED_CASTER_VERTICES,
} from './viewer-cascaded-shadow-controller.ts';

export interface ViewerCsmMaskTextureBinding {
  /** Caller-owned baseColor texture view; the encoder never destroys it. */
  readonly view: GPUTextureView;
  /** Caller-owned sampler; the encoder never destroys it. */
  readonly sampler: GPUSampler;
}

export type ViewerCsmMaskTextureResolver =
  (textureIndex: number | null) => ViewerCsmMaskTextureBinding;

/**
 * Owns only its pipeline, vertex/uniform buffers and material bind groups.
 * The caller supplies the compatible light-matrix bind group for each cascade
 * and owns every texture view/sampler returned by the resolver. Dispose only
 * after command buffers that reference this encoder have been submitted.
 */
export interface ViewerCsmMaskDepthEncoder {
  readonly vertexCount: number;
  readonly drawCount: number;
  encode(pass: GPURenderPassEncoder, lightMatrixBindGroup: GPUBindGroup): void;
  dispose(): void;
}

export interface ViewerCsmMaskDepthLimits {
  readonly minUniformBufferOffsetAlignment: number;
  readonly maxUniformBufferBindingSize: number;
  readonly maxBufferSize: number;
  readonly maxBindGroups: number;
  readonly maxVertexBuffers: number;
  readonly maxVertexAttributes: number;
  readonly maxVertexBufferArrayStride: number;
  readonly maxDynamicUniformBuffersPerPipelineLayout: number;
  readonly maxUniformBuffersPerShaderStage: number;
  readonly maxSampledTexturesPerShaderStage: number;
  readonly maxSamplersPerShaderStage: number;
  readonly maxBindingsPerBindGroup: number;
}

export interface ViewerCsmMaskDepthOptions {
  /** Match the enclosing cascade pipeline's constant depth bias. */
  readonly depthBias?: number;
  /** Match the enclosing cascade pipeline's depth-bias slope scale. */
  readonly depthBiasSlopeScale?: number;
  /** Select back-face culling per draw; legacy CSM callers retain two-sided casting. */
  readonly respectSidedness?: boolean;
}

export interface ViewerCsmMaskDepthPlan {
  readonly vertices: Float32Array;
  readonly draws: readonly ViewerCsmMaskDraw[];
  readonly drawUniforms: Float32Array;
  readonly uniformStride: number;
  readonly textureIndices: readonly (number | null)[];
  readonly vertexCount: number;
  readonly byteLength: number;
  readonly uniformByteLength: number;
}

export class ViewerCsmMaskDepthError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerCsmMaskDepthError';
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function alignUp(value: number, alignment: number): number {
  const result = Math.ceil(value / alignment) * alignment;
  if (!Number.isSafeInteger(result)) throw new ViewerCsmMaskDepthError('MASK uniform size overflows safe integer range');
  return result;
}

/**
 * Snapshot and preflight the adapter output before asking WebGPU to allocate.
 * This also makes subsequent encode calls independent of caller mutation.
 */
export function prepareViewerCsmMaskDepthPlan(
  prepared: ViewerCsmPreparedMaskCasters,
  limits: ViewerCsmMaskDepthLimits,
): ViewerCsmMaskDepthPlan {
  if (!isRecord(prepared) || !(prepared.vertices instanceof Float32Array) ||
      !Array.isArray(prepared.draws) || !Number.isSafeInteger(prepared.vertexCount) ||
      prepared.vertexCount < 0 || prepared.vertexCount > VIEWER_CSM_MAX_PACKED_CASTER_VERTICES ||
      prepared.vertexCount % 3 !== 0 ||
      prepared.vertices.length !== prepared.vertexCount * 6 ||
      prepared.byteLength !== prepared.vertices.byteLength ||
      prepared.byteLength > VIEWER_CSM_MAX_PACKED_CASTER_BYTES) {
    throw new ViewerCsmMaskDepthError('prepared MASK caster vertex payload is malformed or exceeds limits');
  }
  if (prepared.draws.length > VIEWER_CSM_MAX_PACKED_CASTER_COUNT) {
    throw new ViewerCsmMaskDepthError('MASK draw count exceeds the bounded CSM primitive-instance limit');
  }
  const alignment = limits.minUniformBufferOffsetAlignment;
  if (!Number.isSafeInteger(alignment) || alignment < 1 ||
      !Number.isSafeInteger(limits.maxUniformBufferBindingSize) || limits.maxUniformBufferBindingSize < 64 ||
      !Number.isSafeInteger(limits.maxBufferSize) || limits.maxBufferSize < 0 ||
      !Number.isSafeInteger(limits.maxBindGroups) || limits.maxBindGroups < 2 ||
      !Number.isSafeInteger(limits.maxVertexBuffers) || limits.maxVertexBuffers < 1 ||
      !Number.isSafeInteger(limits.maxVertexAttributes) || limits.maxVertexAttributes < 3 ||
      !Number.isSafeInteger(limits.maxVertexBufferArrayStride) || limits.maxVertexBufferArrayStride < VIEWER_CSM_MASK_VERTEX_STRIDE ||
      !Number.isSafeInteger(limits.maxDynamicUniformBuffersPerPipelineLayout) ||
      limits.maxDynamicUniformBuffersPerPipelineLayout < 1 ||
      !Number.isSafeInteger(limits.maxUniformBuffersPerShaderStage) || limits.maxUniformBuffersPerShaderStage < 1 ||
      !Number.isSafeInteger(limits.maxSampledTexturesPerShaderStage) || limits.maxSampledTexturesPerShaderStage < 1 ||
      !Number.isSafeInteger(limits.maxSamplersPerShaderStage) || limits.maxSamplersPerShaderStage < 1 ||
      !Number.isSafeInteger(limits.maxBindingsPerBindGroup) || limits.maxBindingsPerBindGroup < 3) {
    throw new ViewerCsmMaskDepthError('WebGPU limits do not support the MASK depth-pass layout');
  }

  for (let i = 0; i < prepared.vertices.length; i += 1) {
    if (!Number.isFinite(prepared.vertices[i]!)) {
      throw new ViewerCsmMaskDepthError('prepared MASK caster vertices contain a non-finite component');
    }
  }
  const draws: ViewerCsmMaskDraw[] = [];
  const textureIndices: (number | null)[] = [];
  const uniqueTextures = new Set<number | null>();
  let nextExpectedFirstVertex = 0;
  for (let i = 0; i < prepared.draws.length; i += 1) {
    const source = prepared.draws[i] as ViewerCsmMaskDraw;
    if (!isRecord(source) ||
        !Number.isSafeInteger(source.firstVertex) || source.firstVertex < 0 ||
        !Number.isSafeInteger(source.vertexCount) || source.vertexCount <= 0 || source.vertexCount % 3 !== 0 ||
        source.firstVertex + source.vertexCount > prepared.vertexCount ||
        (source.textureIndex !== null && (!Number.isSafeInteger(source.textureIndex) || source.textureIndex < 0))) {
      throw new ViewerCsmMaskDepthError('MASK draw ' + i + ' has an invalid vertex range or texture index');
    }
    if (source.firstVertex !== nextExpectedFirstVertex) {
      throw new ViewerCsmMaskDepthError('MASK draw ranges must partition the prepared vertex payload without gaps or overlap');
    }
    nextExpectedFirstVertex += source.vertexCount;
    const uniform = packViewerCsmMaskMaterialUniforms(source);
    if (uniform.byteLength !== VIEWER_CSM_MASK_MATERIAL_UNIFORM_BYTES ||
        uniform.some((component) => !Number.isFinite(component))) {
      throw new ViewerCsmMaskDepthError('MASK draw ' + i + ' has invalid material uniforms');
    }
    const frozen = Object.freeze({
      firstVertex: source.firstVertex,
      vertexCount: source.vertexCount,
      meshIndex: source.meshIndex,
      primitiveIndex: source.primitiveIndex,
      nodeIndex: source.nodeIndex,
      materialIndex: source.materialIndex,
      doubleSided: source.doubleSided,
      mirrored: source.mirrored,
      textureIndex: source.textureIndex,
      baseColorFactorAlpha: source.baseColorFactorAlpha,
      alphaCutoff: source.alphaCutoff,
      uvTransform: Object.freeze({
        offset: Object.freeze([...source.uvTransform.offset] as [number, number]),
        rotation: source.uvTransform.rotation,
        scale: Object.freeze([...source.uvTransform.scale] as [number, number]),
        texCoord: source.uvTransform.texCoord,
      }),
    });
    draws.push(frozen);
    if (!uniqueTextures.has(source.textureIndex)) {
      uniqueTextures.add(source.textureIndex);
      textureIndices.push(source.textureIndex);
    }
  }
  if (nextExpectedFirstVertex !== prepared.vertexCount) {
    throw new ViewerCsmMaskDepthError('MASK draw ranges do not cover the prepared vertex payload');
  }

  const uniformStride = alignUp(VIEWER_CSM_MASK_MATERIAL_UNIFORM_BYTES, alignment);
  const uniformByteLength = uniformStride * draws.length;
  if (!Number.isSafeInteger(uniformByteLength) || uniformByteLength > limits.maxBufferSize ||
      (prepared.byteLength > limits.maxBufferSize)) {
    throw new ViewerCsmMaskDepthError('MASK vertex or uniform buffer exceeds maxBufferSize');
  }
  const vertices = new Float32Array(prepared.vertices);
  const drawUniforms = new Float32Array(uniformByteLength / Float32Array.BYTES_PER_ELEMENT);
  draws.forEach((draw, index) => {
    drawUniforms.set(packViewerCsmMaskMaterialUniforms(draw), index * uniformStride / Float32Array.BYTES_PER_ELEMENT);
  });
  return Object.freeze({
    vertices,
    draws: Object.freeze(draws),
    drawUniforms,
    uniformStride,
    textureIndices: Object.freeze(textureIndices),
    vertexCount: prepared.vertexCount,
    byteLength: prepared.byteLength,
    uniformByteLength,
  });
}

function checkedBinding(
  textureIndex: number | null,
  resolveTexture: ViewerCsmMaskTextureResolver,
): ViewerCsmMaskTextureBinding {
  const binding = resolveTexture(textureIndex);
  if (!isRecord(binding) || binding.view === undefined || binding.view === null ||
      binding.sampler === undefined || binding.sampler === null) {
    const name = textureIndex === null ? 'white fallback' : 'texture ' + textureIndex;
    throw new ViewerCsmMaskDepthError('MASK ' + name + ' requires a caller-owned texture view and sampler');
  }
  return binding as ViewerCsmMaskTextureBinding;
}

/**
 * Create a depth-only alpha-tested MASK encoder. The supplied layout must be
 * the layout used to create the cascade matrix bind groups passed to encode().
 * Texture views and samplers are resolved once and borrowed; no fallback can
 * silently change a MASK draw into OPAQUE.
 */
export async function createViewerCsmMaskDepthEncoder(
  device: GPUDevice,
  lightMatrixBindGroupLayout: GPUBindGroupLayout,
  prepared: ViewerCsmPreparedMaskCasters,
  resolveTexture: ViewerCsmMaskTextureResolver,
  options: ViewerCsmMaskDepthOptions = {},
): Promise<ViewerCsmMaskDepthEncoder> {
  if (options.respectSidedness !== undefined && typeof options.respectSidedness !== 'boolean') {
    throw new ViewerCsmMaskDepthError('respectSidedness must be a boolean');
  }
  const respectSidedness = options.respectSidedness === true;
  const plan = prepareViewerCsmMaskDepthPlan(prepared, device.limits);
  if (respectSidedness && plan.draws.some(draw => typeof draw.doubleSided !== 'boolean' || typeof draw.mirrored !== 'boolean')) {
    throw new ViewerCsmMaskDepthError('sided MASK casters require validated per-draw sidedness and winding');
  }
  if (typeof resolveTexture !== 'function') throw new TypeError('MASK texture resolver must be a function');
  const depthBias = options.depthBias ?? 0;
  const depthBiasSlopeScale = options.depthBiasSlopeScale ?? 0;
  if (!Number.isInteger(depthBias) || depthBias < -2_147_483_648 || depthBias > 2_147_483_647 ||
      !Number.isFinite(depthBiasSlopeScale)) {
    throw new ViewerCsmMaskDepthError('MASK pipeline depth bias must match finite CSM settings');
  }
  const bindings = new Map<number | null, ViewerCsmMaskTextureBinding>();
  for (const textureIndex of plan.textureIndices) {
    bindings.set(textureIndex, checkedBinding(textureIndex, resolveTexture));
  }
  if (plan.draws.length === 0) {
    return {
      vertexCount: 0,
      drawCount: 0,
      encode() { /* No MASK draws in this scene. */ },
      dispose() { /* No owned GPU resources. */ },
    };
  }

  const shader = device.createShaderModule({ label: 'Terra CSM MASK depth shader', code: viewerCsmMaskShader });
  const compilation = await shader.getCompilationInfo();
  const shaderErrors = compilation.messages
    .filter((message) => message.type === 'error')
    .map((message) => 'line ' + message.lineNum + ': ' + message.message);
  if (shaderErrors.length) throw new ViewerCsmMaskDepthError('MASK WGSL compilation failed: ' + shaderErrors.join('; '));

  const ownedBuffers: GPUBuffer[] = [];
  let disposed = false;
  const release = () => {
    for (const buffer of ownedBuffers.splice(0)) {
      try { buffer.destroy(); } catch { /* continue releasing owned resources */ }
    }
  };
  let pushedScopes = 0;
  try {
    device.pushErrorScope('validation');
    pushedScopes += 1;
    device.pushErrorScope('out-of-memory');
    pushedScopes += 1;

    const materialLayout = device.createBindGroupLayout({
      label: 'Terra CSM MASK material layout',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: VIEWER_CSM_MASK_MATERIAL_UNIFORM_BYTES } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });
    const pipelineLayout = device.createPipelineLayout({
      label: 'Terra CSM MASK depth pipeline layout',
      bindGroupLayouts: [lightMatrixBindGroupLayout, materialLayout],
    });
    const makePipeline = (cullMode: GPUCullMode, frontFace: GPUFrontFace) => device.createRenderPipeline({
      label: 'Terra CSM alpha-tested MASK depth pipeline ' + cullMode + ' ' + frontFace,
      layout: pipelineLayout,
      vertex: { module: shader, entryPoint: 'vs', buffers: [VIEWER_CSM_MASK_VERTEX_BUFFER_LAYOUT] },
      fragment: { module: shader, entryPoint: 'fs', targets: [] },
      primitive: { topology: 'triangle-list', cullMode, frontFace },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
        depthBias,
        depthBiasSlopeScale,
      },
    });
    const pipeline = makePipeline('none', 'ccw');
    const sidedPipelines = respectSidedness ? [makePipeline('back', 'ccw'), makePipeline('back', 'cw')] : undefined;
    const vertexBuffer = device.createBuffer({
      label: 'Terra CSM MASK vertices',
      size: plan.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    ownedBuffers.push(vertexBuffer);
    const uniformBuffer = device.createBuffer({
      label: 'Terra CSM MASK material uniforms',
      size: plan.uniformByteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    ownedBuffers.push(uniformBuffer);
    device.queue.writeBuffer(vertexBuffer, 0, new Uint8Array(
      plan.vertices.buffer as ArrayBuffer, plan.vertices.byteOffset, plan.vertices.byteLength,
    ));
    device.queue.writeBuffer(uniformBuffer, 0, new Uint8Array(
      plan.drawUniforms.buffer as ArrayBuffer, plan.drawUniforms.byteOffset, plan.drawUniforms.byteLength,
    ));

    const groups = new Map<number | null, GPUBindGroup>();
    for (const [textureIndex, binding] of bindings) {
      groups.set(textureIndex, device.createBindGroup({
        label: 'Terra CSM MASK material texture ' + String(textureIndex),
        layout: materialLayout,
        entries: [
          { binding: 0, resource: { buffer: uniformBuffer, offset: 0, size: VIEWER_CSM_MASK_MATERIAL_UNIFORM_BYTES } },
          { binding: 1, resource: binding.view },
          { binding: 2, resource: binding.sampler },
        ],
      }));
    }
    const setupErrors: unknown[] = [];
    const popPromises: Promise<GPUError | null>[] = [];
    while (pushedScopes > 0) {
      pushedScopes -= 1;
      try { popPromises.push(device.popErrorScope()); }
      catch (error) { setupErrors.push(error); }
    }
    const popResults = await Promise.allSettled(popPromises);
    for (const result of popResults) {
      if (result.status === 'rejected') setupErrors.push(result.reason);
      else if (result.value) setupErrors.push(result.value);
    }
    if (setupErrors.length) {
      throw new ViewerCsmMaskDepthError('MASK GPU setup failed: ' + setupErrors.map((item) =>
        item instanceof Error ? item.message : String(item)).join('; '));
    }

    let livePipeline: GPURenderPipeline | undefined = pipeline;
    let liveVertexBuffer: GPUBuffer | undefined = vertexBuffer;
    return {
      vertexCount: plan.vertexCount,
      drawCount: plan.draws.length,
      encode(pass, lightMatrixBindGroup) {
        if (disposed || !livePipeline || !liveVertexBuffer) throw new Error('MASK depth encoder is disposed');
        if (!pass || !lightMatrixBindGroup) throw new TypeError('MASK encode requires an active depth pass and cascade matrix bind group');
        if (!respectSidedness) pass.setPipeline(livePipeline);
        pass.setBindGroup(0, lightMatrixBindGroup);
        pass.setVertexBuffer(0, liveVertexBuffer);
        for (let i = 0; i < plan.draws.length; i += 1) {
          const draw = plan.draws[i]!;
          if (respectSidedness) pass.setPipeline(draw.doubleSided ? livePipeline : sidedPipelines![draw.mirrored ? 1 : 0]!);
          const group = groups.get(draw.textureIndex);
          if (!group) throw new ViewerCsmMaskDepthError('MASK texture binding disappeared after setup');
          pass.setBindGroup(1, group, [i * plan.uniformStride]);
          pass.draw(draw.vertexCount, 1, draw.firstVertex);
        }
      },
      dispose() {
        if (disposed) return;
        disposed = true;
        release();
        groups.clear();
        bindings.clear();
        livePipeline = undefined;
        liveVertexBuffer = undefined;
      },
    };
  } catch (error) {
    const scopeErrors: unknown[] = [];
    const popPromises: Promise<GPUError | null>[] = [];
    while (pushedScopes > 0) {
      pushedScopes -= 1;
      try { popPromises.push(device.popErrorScope()); }
      catch (popError) { scopeErrors.push(popError); }
    }
    const popResults = await Promise.allSettled(popPromises);
    for (const result of popResults) {
      if (result.status === 'rejected') scopeErrors.push(result.reason);
      else if (result.value) scopeErrors.push(result.value);
    }
    if (scopeErrors.length && error instanceof Error) {
      error.message += '; WebGPU setup: ' + scopeErrors.map((item) => item instanceof Error ? item.message : String(item)).join('; ');
    }
    release();
    throw error;
  }
}
