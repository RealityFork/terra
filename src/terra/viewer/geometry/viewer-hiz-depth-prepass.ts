import { ViewerHiZFrameSlotPool } from './viewer-hiz-frame-slots.ts';

const POSITION_UNIFORM_BYTES = 128;
const DEFAULT_MAX_DRAW_COUNT = 16_384;
const DEFAULT_MAX_FRAMES_IN_FLIGHT = 2;
const MAX_FRAMES_IN_FLIGHT = 4;
const DEFAULT_MAX_TOTAL_BYTES = 32 * 1024 * 1024;
const MAX_DRAW_COUNT_LIMIT = 65_536;

export class ViewerHiZDepthPrepassError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerHiZDepthPrepassError';
  }
}

export interface ViewerHiZDepthPrepassPlan {
  readonly width: number;
  readonly height: number;
  readonly maxDrawCount: number;
  readonly frameSlotCount: number;
  readonly uniformAlignment: number;
  readonly depthTextureBytes: number;
  readonly gpuUniformBytes: number;
  readonly cpuStagingBytes: number;
  /** Accounts the depth texture, frame-slot uniform buffers, and CPU staging arrays. */
  readonly totalBytes: number;
}

export interface ViewerHiZDepthPrepassOptions {
  readonly waitForRetirement?: () => Promise<void>;
  readonly width: number;
  readonly height: number;
  readonly maxDrawCount?: number;
  readonly maxFramesInFlight?: number;
  readonly maxTotalBytes?: number;
  /** Shared geometry stride. POSITION must be Float32x3 at byte offset zero. */
  readonly vertexStrideBytes?: number;
}

export interface ViewerHiZStaticDepthDraw {
  readonly visible: boolean;
  readonly alphaMode: 'OPAQUE' | 'MASK' | 'BLEND';
  readonly doubleSided: boolean;
  readonly vertexBuffer: GPUBuffer;
  readonly indexBuffer: GPUBuffer;
  readonly indexFormat: 'uint16' | 'uint32';
  readonly indexCount: number;
  readonly firstIndex?: number;
  readonly baseVertex?: number;
  /** Current world matrix used by the color draw for this same instance. */
  readonly modelMatrix: ArrayLike<number>;
  /** Same-frame selector commands; exactly one level per instance may draw. */
  readonly selectedLodLevels?: readonly {
    readonly vertexBuffer: GPUBuffer;
    readonly indexBuffer: GPUBuffer;
    readonly indexFormat: GPUIndexFormat;
    readonly indexCount: number;
    readonly commandsBuffer: GPUBuffer;
    readonly commandOffset: number;
  }[];
}

export interface ViewerHiZDepthFrame {
  readonly slotIndex: number;
  /** Release the frame slot after this frame's queue work completes. */
  releaseAfter(completion: PromiseLike<unknown>): Promise<void>;
  /** Fence queued writes and release the slot; the caller must discard the encoder. */
  discard(): Promise<void>;
}

export interface ViewerHiZDepthPrepass {
  readonly width: number;
  readonly height: number;
  readonly maxDrawCount: number;
  readonly frameSlotCount: number;
  readonly totalBytes: number;
  readonly depthTexture: GPUTexture;
  readonly depthView: GPUTextureView;
  /**
   * Render fresh current-frame depth from static OPAQUE geometry only. MASK and
   * BLEND draws are skipped, which can reduce culling but cannot create false
   * occluders. The caller must use the same clip matrix and model matrices for
   * the color pass. Every successful call clears and rewrites the whole depth
   * texture; this helper never consumes prior-frame depth.
   */
  encode(
    encoder: GPUCommandEncoder,
    clipFromWorld: ArrayLike<number>,
    draws: readonly ViewerHiZStaticDepthDraw[],
    timestampWrites?: GPURenderPassTimestampWrites,
  ): ViewerHiZDepthFrame;
  /**
   * Stop new frames, discard any encoded frame handles, and defer depth texture
   * destruction until queued work settles. The caller must not submit an encoder
   * after its frame handle has been discarded or this prepass has been disposed.
   */
  dispose(): void;
}

interface FrameSlot {
  readonly uniformBuffer: GPUBuffer;
  readonly bindGroup: GPUBindGroup;
  readonly staging: Float32Array;
  readonly cameraMatrix: Float32Array;
}

type CullingVariant = 'ccw' | 'cw' | 'none';

function positiveInteger(value: number, label: string, max = Number.MAX_SAFE_INTEGER): number {
  if (!Number.isSafeInteger(value) || value <= 0 || value > max) {
    throw new ViewerHiZDepthPrepassError(label + ' must be a positive bounded integer');
  }
  return value;
}

export function planViewerHiZDepthPrepass(
  width: number,
  height: number,
  options: Pick<ViewerHiZDepthPrepassOptions, 'maxDrawCount' | 'maxFramesInFlight' | 'maxTotalBytes'> = {},
  limits: Partial<Pick<GPUSupportedLimits, 'maxTextureDimension2D' | 'maxBufferSize' | 'maxUniformBufferBindingSize' | 'minUniformBufferOffsetAlignment'>> = {},
): ViewerHiZDepthPrepassPlan {
  positiveInteger(width, 'width');
  positiveInteger(height, 'height');
  const maxDimension = limits.maxTextureDimension2D ?? 8192;
  if (width > maxDimension || height > maxDimension) {
    throw new ViewerHiZDepthPrepassError('depth dimensions exceed maxTextureDimension2D');
  }
  const maxDrawCount = positiveInteger(
    options.maxDrawCount ?? DEFAULT_MAX_DRAW_COUNT,
    'maxDrawCount',
    MAX_DRAW_COUNT_LIMIT,
  );
  const frameSlotCount = positiveInteger(
    options.maxFramesInFlight ?? DEFAULT_MAX_FRAMES_IN_FLIGHT,
    'maxFramesInFlight',
    MAX_FRAMES_IN_FLIGHT,
  );
  const maxTotalBytes = positiveInteger(options.maxTotalBytes ?? DEFAULT_MAX_TOTAL_BYTES, 'maxTotalBytes');
  const uniformAlignment = positiveInteger(
    Math.max(256, limits.minUniformBufferOffsetAlignment ?? 256),
    'minUniformBufferOffsetAlignment',
  );
  const perSlotGpuBytes = maxDrawCount * uniformAlignment;
  const perSlotCpuBytes = maxDrawCount * POSITION_UNIFORM_BYTES;
  const depthTextureBytes = width * height * 4;
  const gpuUniformBytes = perSlotGpuBytes * frameSlotCount;
  const cpuStagingBytes = perSlotCpuBytes * frameSlotCount;
  const totalBytes = depthTextureBytes + gpuUniformBytes + cpuStagingBytes;
  const maxBufferSize = limits.maxBufferSize ?? 256 * 1024 * 1024;
  const maxUniformBufferBindingSize = limits.maxUniformBufferBindingSize ?? 64 * 1024;
  if (!Number.isSafeInteger(perSlotGpuBytes) || !Number.isSafeInteger(perSlotCpuBytes) ||
      !Number.isSafeInteger(depthTextureBytes) || !Number.isSafeInteger(totalBytes)) {
    throw new ViewerHiZDepthPrepassError('depth prepass byte estimate overflowed');
  }
  if (perSlotGpuBytes > maxBufferSize) {
    throw new ViewerHiZDepthPrepassError('a frame uniform buffer exceeds maxBufferSize');
  }
  if (POSITION_UNIFORM_BYTES > maxUniformBufferBindingSize) {
    throw new ViewerHiZDepthPrepassError('uniform bindings exceed maxUniformBufferBindingSize');
  }
  if (totalBytes > maxTotalBytes) {
    throw new ViewerHiZDepthPrepassError('depth prepass resources exceed maxTotalBytes');
  }
  return Object.freeze({
    width,
    height,
    maxDrawCount,
    frameSlotCount,
    uniformAlignment,
    depthTextureBytes,
    gpuUniformBytes,
    cpuStagingBytes,
    totalBytes,
  });
}

function copyMatrix(source: ArrayLike<number>, target: Float32Array, offset: number, label: string): void {
  if (source === null || source === undefined || typeof source.length !== 'number' || source.length !== 16) {
    throw new ViewerHiZDepthPrepassError(label + ' must contain 16 matrix components');
  }
  for (let index = 0; index < 16; index += 1) {
    const value = Number(source[index]);
    const f32 = Math.fround(value);
    if (!Number.isFinite(value) || !Number.isFinite(f32)) {
      throw new ViewerHiZDepthPrepassError(label + ' must be finite Float32-representable values');
    }
    target[offset + index] = f32;
  }
}

function validateAffineModelMatrix(matrix: Float32Array, offset: number): void {
  const epsilon = 1e-5;
  if (Math.abs(matrix[offset + 3]!) > epsilon || Math.abs(matrix[offset + 7]!) > epsilon ||
      Math.abs(matrix[offset + 11]!) > epsilon || Math.abs(matrix[offset + 15]! - 1) > epsilon) {
    throw new ViewerHiZDepthPrepassError('modelMatrix must be affine');
  }
}

function createShader(device: GPUDevice): GPUShaderModule {
  return device.createShaderModule({
    label: 'Terra Hi-Z depth prepass shader',
    code: /* wgsl */`
struct Transforms {
  clipFromWorld: mat4x4<f32>,
  model: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> transforms: Transforms;

struct VertexInput {
  @location(0) position: vec3<f32>,
};

@vertex
fn vsMain(input: VertexInput) -> @invariant @builtin(position) vec4<f32> {
  let worldPosition = transforms.model * vec4<f32>(input.position, 1.0);
  return transforms.clipFromWorld * worldPosition;
}
`,
  });
}

function cullingVariant(draw: ViewerHiZStaticDepthDraw, matrix: Float32Array, offset: number): CullingVariant {
  if (draw.doubleSided) return 'none';
  const a = matrix[offset]!, b = matrix[offset + 4]!, c = matrix[offset + 8]!;
  const d = matrix[offset + 1]!, e = matrix[offset + 5]!, f = matrix[offset + 9]!;
  const g = matrix[offset + 2]!, h = matrix[offset + 6]!, i = matrix[offset + 10]!;
  const determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  if (!Number.isFinite(determinant) || determinant === 0) return 'none';
  return determinant < 0 ? 'cw' : 'ccw';
}

function makePipeline(
  device: GPUDevice,
  layout: GPUPipelineLayout,
  shader: GPUShaderModule,
  vertexStrideBytes: number,
  variant: CullingVariant,
): GPURenderPipeline {
  return device.createRenderPipeline({
    label: 'Terra Hi-Z depth-only ' + variant,
    layout,
    vertex: {
      module: shader,
      entryPoint: 'vsMain',
      buffers: [{
        arrayStride: vertexStrideBytes,
        stepMode: 'vertex',
        attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
      }],
    },
    primitive: {
      topology: 'triangle-list',
      frontFace: variant === 'cw' ? 'cw' : 'ccw',
      cullMode: variant === 'none' ? 'none' : 'back',
    },
    depthStencil: {
      format: 'depth32float',
      depthWriteEnabled: true,
      depthCompare: 'less',
    },
  });
}

/**
 * Owns a fresh depth32float attachment suitable for the Hi-Z pyramid. This is
 * intentionally a separate pass: the viewer's existing depth24plus color
 * attachment cannot be sampled as a portable Hi-Z source.
 */
export async function createViewerHiZDepthPrepass(
  device: GPUDevice,
  options: ViewerHiZDepthPrepassOptions,
): Promise<ViewerHiZDepthPrepass> {
  if (!device || typeof device !== 'object') throw new ViewerHiZDepthPrepassError('device is required');
  if (!options || typeof options !== 'object') throw new ViewerHiZDepthPrepassError('options are required');
  const waitForRetirement = options.waitForRetirement ?? (() => device.queue.onSubmittedWorkDone());
  const limits = device.limits;
  const plan = planViewerHiZDepthPrepass(options.width, options.height, options, limits);
  const vertexStrideBytes = options.vertexStrideBytes ?? 64;
  if (!Number.isSafeInteger(vertexStrideBytes) || vertexStrideBytes < 12 || vertexStrideBytes % 4 !== 0) {
    throw new ViewerHiZDepthPrepassError('vertexStrideBytes must be a positive 4-byte aligned stride of at least 12');
  }

  let depthTexture: GPUTexture | undefined;
  const slots: FrameSlot[] = [];
  const allocatedUniformBuffers: GPUBuffer[] = [];
  const errorScopeFilters: GPUErrorFilter[] = ['internal', 'out-of-memory', 'validation'];
  let openScopeCount = 0;
  let scopesPopped = false;
  const closeErrorScopes = async (): Promise<(GPUError | null)[]> => {
    const pending: Promise<GPUError | null>[] = [];
    let synchronousError: unknown;
    while (openScopeCount > 0) {
      // Decrement before calling pop: a synchronous throw after pop must not pop an outer caller scope.
      openScopeCount -= 1;
      try { pending.push(device.popErrorScope()); }
      catch (error) { synchronousError ??= error; }
    }
    scopesPopped = true;
    const settled = await Promise.allSettled(pending);
    if (synchronousError !== undefined) {
      throw new ViewerHiZDepthPrepassError('popErrorScope failed: ' +
        (synchronousError instanceof Error ? synchronousError.message : String(synchronousError)));
    }
    if (settled.some((result) => result.status === 'rejected')) {
      throw new ViewerHiZDepthPrepassError('popErrorScope promise rejected');
    }
    return settled.map((result) => (result as PromiseFulfilledResult<GPUError | null>).value);
  };
  const setupLoss = { lost: false };
  const weakSetupLoss = new WeakRef(setupLoss);
  void device.lost.then(() => {
    const state = weakSetupLoss.deref();
    if (state) state.lost = true;
  }).catch(() => undefined);
  try {
    for (const filter of errorScopeFilters) {
      device.pushErrorScope(filter);
      openScopeCount += 1;
    }
    depthTexture = device.createTexture({
      label: 'Terra Hi-Z current-frame depth',
      size: { width: plan.width, height: plan.height, depthOrArrayLayers: 1 },
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    const bindGroupLayout = device.createBindGroupLayout({
      label: 'Terra Hi-Z depth transform layout',
      entries: [{
        binding: 0,
        visibility: GPUShaderStage.VERTEX,
        buffer: {
          type: 'uniform',
          hasDynamicOffset: true,
          minBindingSize: POSITION_UNIFORM_BYTES,
        },
      }],
    });
    const pipelineLayout = device.createPipelineLayout({
      label: 'Terra Hi-Z depth pipeline layout',
      bindGroupLayouts: [bindGroupLayout],
    });
    const shader = createShader(device);
    const pipelines: Record<CullingVariant, GPURenderPipeline> = {
      ccw: makePipeline(device, pipelineLayout, shader, vertexStrideBytes, 'ccw'),
      cw: makePipeline(device, pipelineLayout, shader, vertexStrideBytes, 'cw'),
      none: makePipeline(device, pipelineLayout, shader, vertexStrideBytes, 'none'),
    };
    for (let slotIndex = 0; slotIndex < plan.frameSlotCount; slotIndex += 1) {
      const uniformBuffer = device.createBuffer({
        label: 'Terra Hi-Z depth transforms slot ' + slotIndex,
        size: plan.maxDrawCount * plan.uniformAlignment,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      allocatedUniformBuffers.push(uniformBuffer);
      const bindGroup = device.createBindGroup({
        label: 'Terra Hi-Z depth transforms bind group ' + slotIndex,
        layout: bindGroupLayout,
        entries: [{ binding: 0, resource: { buffer: uniformBuffer, offset: 0, size: POSITION_UNIFORM_BYTES } }],
      });
      slots.push({
        uniformBuffer,
        bindGroup,
        staging: new Float32Array(plan.maxDrawCount * 32),
        cameraMatrix: new Float32Array(16),
      });
    }
    const depthView = depthTexture.createView({ label: 'Terra Hi-Z depth view' });
    const results = await closeErrorScopes();
    const errors = results.filter((error): error is GPUError => error !== null);
    if (errors.length) throw new ViewerHiZDepthPrepassError(errors.map((error) => error.message).join('; '));
    if (setupLoss.lost) throw new ViewerHiZDepthPrepassError('device lost during depth-prepass setup');

    let disposed = false;
    let disposeSharedScheduled = false;
    const frameHandles = new Set<ViewerHiZDepthFrame>();
    let frameSlots!: ViewerHiZFrameSlotPool;
    frameSlots = new ViewerHiZFrameSlotPool(plan.frameSlotCount, (index) => {
      slots[index]?.uniformBuffer.destroy();
    });
    const destroyShared = (): void => {
      if (disposeSharedScheduled) return;
      disposeSharedScheduled = true;
      depthTexture?.destroy();
    };
    const dispose = (): void => {
      if (disposed) return;
      disposed = true;
      for (const frame of [...frameHandles]) {
        try { void frame.discard().catch(() => undefined); } catch { /* already consumed */ }
      }
      frameSlots.dispose();
      void waitForRetirement().then(destroyShared, destroyShared);
    };
    const depthTextureRef = depthTexture;
    const prepass: ViewerHiZDepthPrepass = {
      width: plan.width,
      height: plan.height,
      maxDrawCount: plan.maxDrawCount,
      frameSlotCount: plan.frameSlotCount,
      totalBytes: plan.totalBytes,
      depthTexture: depthTextureRef,
      depthView,
      encode(encoder, clipFromWorld, draws, timestampWrites) {
        if (disposed) throw new ViewerHiZDepthPrepassError('depth prepass is disposed');
        if (!encoder || typeof encoder !== 'object') throw new ViewerHiZDepthPrepassError('encoder is required');
        if (!Array.isArray(draws) || draws.length > plan.maxDrawCount) {
          throw new ViewerHiZDepthPrepassError('draw list must be an array within maxDrawCount');
        }
        const lease = frameSlots.acquire();
        if (!lease) throw new ViewerHiZDepthPrepassError('no free depth-prepass frame slot');
        const slot = slots[lease.slotIndex]!;
        let queuedWrites = false;
        try {
          copyMatrix(clipFromWorld, slot.cameraMatrix, 0, 'clipFromWorld');
          const eligible: ViewerHiZStaticDepthDraw[] = [];
          for (let index = 0; index < draws.length; index += 1) {
            const draw = draws[index]!;
            if (!draw || typeof draw !== 'object' || typeof draw.visible !== 'boolean' ||
                typeof draw.doubleSided !== 'boolean') {
              throw new ViewerHiZDepthPrepassError('draw ' + index + ' has invalid flags');
            }
            if (!['OPAQUE', 'MASK', 'BLEND'].includes(draw.alphaMode)) {
              throw new ViewerHiZDepthPrepassError('draw ' + index + ' has unsupported alphaMode');
            }
            if (!draw.visible || draw.alphaMode !== 'OPAQUE' || draw.indexCount === 0) continue;
            if (!draw.vertexBuffer || !draw.indexBuffer || draw.vertexBuffer.destroyed || draw.indexBuffer.destroyed) {
              throw new ViewerHiZDepthPrepassError('draw ' + index + ' requires live vertex and index buffers');
            }
            if ((draw.vertexBuffer.usage & GPUBufferUsage.VERTEX) === 0 ||
                (draw.indexBuffer.usage & GPUBufferUsage.INDEX) === 0) {
              throw new ViewerHiZDepthPrepassError('draw ' + index + ' buffers have incorrect usage');
            }
            if (draw.indexFormat !== 'uint16' && draw.indexFormat !== 'uint32') {
              throw new ViewerHiZDepthPrepassError('draw ' + index + ' has unsupported indexFormat');
            }
            if (!Number.isSafeInteger(draw.indexCount) || draw.indexCount < 0 || draw.indexCount % 3 !== 0) {
              throw new ViewerHiZDepthPrepassError('draw ' + index + ' indexCount must be a triangle-list count');
            }
            const firstIndex = draw.firstIndex ?? 0;
            const baseVertex = draw.baseVertex ?? 0;
            if (!Number.isSafeInteger(firstIndex) || firstIndex < 0 ||
                !Number.isSafeInteger(baseVertex) || baseVertex < -0x80000000 || baseVertex > 0x7fffffff) {
              throw new ViewerHiZDepthPrepassError('draw ' + index + ' has invalid indexed draw offsets');
            }
            const indexBytes = draw.indexFormat === 'uint16' ? 2 : 4;
            if ((firstIndex + draw.indexCount) * indexBytes > draw.indexBuffer.size) {
              throw new ViewerHiZDepthPrepassError('draw ' + index + ' index range exceeds its buffer');
            }
            if (draw.selectedLodLevels !== undefined) {
              if (!Array.isArray(draw.selectedLodLevels) || draw.selectedLodLevels.length < 1 ||
                  draw.selectedLodLevels.length > 8) {
                throw new ViewerHiZDepthPrepassError('draw ' + index + ' has invalid selected LOD levels');
              }
              for (const level of draw.selectedLodLevels) {
                if (!level?.vertexBuffer || !level.indexBuffer || !level.commandsBuffer ||
                    level.vertexBuffer.destroyed || level.indexBuffer.destroyed || level.commandsBuffer.destroyed ||
                    (level.vertexBuffer.usage & GPUBufferUsage.VERTEX) === 0 ||
                    (level.indexBuffer.usage & GPUBufferUsage.INDEX) === 0 ||
                    (level.commandsBuffer.usage & GPUBufferUsage.INDIRECT) === 0 ||
                    (level.indexFormat !== 'uint16' && level.indexFormat !== 'uint32') ||
                    !Number.isSafeInteger(level.indexCount) || level.indexCount < 3 || level.indexCount % 3 !== 0 ||
                    level.indexCount * (level.indexFormat === 'uint16' ? 2 : 4) > level.indexBuffer.size ||
                    !Number.isSafeInteger(level.commandOffset) || level.commandOffset < 0 ||
                    level.commandOffset % 4 !== 0 || level.commandOffset + 20 > level.commandsBuffer.size) {
                  throw new ViewerHiZDepthPrepassError('draw ' + index + ' has invalid selected LOD buffers or command');
                }
              }
            }
            const matrixOffset = eligible.length * 32;
            slot.staging.set(slot.cameraMatrix, matrixOffset);
            copyMatrix(draw.modelMatrix, slot.staging, matrixOffset + 16, 'draw ' + index + ' modelMatrix');
            validateAffineModelMatrix(slot.staging, matrixOffset + 16);
            eligible.push(draw);
          }
          for (let index = 0; index < eligible.length; index += 1) {
            queuedWrites = true;
            device.queue.writeBuffer(
              slot.uniformBuffer,
              index * plan.uniformAlignment,
              slot.staging.buffer,
              index * POSITION_UNIFORM_BYTES,
              POSITION_UNIFORM_BYTES,
            );
          }
          const pass = encoder.beginRenderPass({
            label: 'Terra Hi-Z fresh static depth prepass',
            ...(timestampWrites ? { timestampWrites } : {}),
            colorAttachments: [],
            depthStencilAttachment: {
              view: depthView,
              depthClearValue: 1,
              depthLoadOp: 'clear',
              depthStoreOp: 'store',
            },
          });
          for (let index = 0; index < eligible.length; index += 1) {
            const draw = eligible[index]!;
            pass.setPipeline(pipelines[cullingVariant(draw, slot.staging, index * 32 + 16)]);
            pass.setBindGroup(0, slot.bindGroup, [index * plan.uniformAlignment]);
            if (draw.selectedLodLevels) {
              for (const level of draw.selectedLodLevels) {
                pass.setVertexBuffer(0, level.vertexBuffer);
                pass.setIndexBuffer(level.indexBuffer, level.indexFormat);
                pass.drawIndexedIndirect(level.commandsBuffer, level.commandOffset);
              }
            } else {
              pass.setVertexBuffer(0, draw.vertexBuffer);
              pass.setIndexBuffer(draw.indexBuffer, draw.indexFormat);
              pass.drawIndexed(draw.indexCount, 1, draw.firstIndex ?? 0, draw.baseVertex ?? 0, 0);
            }
          }
          pass.end();
          let frameConsumed = false;
          let frame!: ViewerHiZDepthFrame;
          const releaseAfter = (completion: PromiseLike<unknown>): Promise<void> => {
            if (frameConsumed) throw new ViewerHiZDepthPrepassError('depth frame is already released');
            frameConsumed = true;
            frameHandles.delete(frame);
            return lease.releaseAfter(completion);
          };
          frame = Object.freeze({
            slotIndex: lease.slotIndex,
            releaseAfter,
            discard: () => releaseAfter(waitForRetirement()),
          });
          frameHandles.add(frame);
          return frame;
        } catch (error) {
          if (queuedWrites) {
            void lease.releaseAfter(waitForRetirement()).catch(() => undefined);
          } else {
            lease.releaseUnused();
          }
          throw error;
        }
      },
      dispose,
    };
    const weakPrepass = new WeakRef(prepass);
    void device.lost.then(() => weakPrepass.deref()?.dispose()).catch(() => undefined);
    return Object.freeze(prepass);
  } catch (error) {
    if (!scopesPopped && openScopeCount > 0) {
      try { await closeErrorScopes(); } catch { /* preserve setup failure */ }
    }
    for (const buffer of allocatedUniformBuffers) buffer.destroy();
    depthTexture?.destroy();
    if (error instanceof ViewerHiZDepthPrepassError) throw error;
    throw new ViewerHiZDepthPrepassError(error instanceof Error ? error.message : String(error));
  }
}
