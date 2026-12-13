import {
  createGltfGpuMorphDeformer,
  GltfGpuMorphError,
  prepareGltfGpuMorphSource,
  validateGltfGpuMorphWeights,
  type GltfGpuMorphDeformer,
  type GltfGpuMorphSource,
} from './gltf-morph-gpu.ts';
import { estimateGltfGpuMorphInstanceBufferBytes } from './gltf-morph-instance.ts';

const STORAGE = 0x80;
const COPY_DST = 0x08;
const COPY_SRC = 0x04;
const INDIRECT = 0x100;
const UNIFORM = 0x40;
const DEFAULT_MAX_VERTICES = 1_000_000;
const DEFAULT_MAX_TARGETS = 64;
const DEFAULT_MAX_GPU_BYTES = 64 * 1024 * 1024;

const GATE_WGSL = `
struct StatusWord { value: u32 };
struct DrawArgs {
  indexCount: u32,
  instanceCount: u32,
  firstIndex: u32,
  baseVertex: i32,
  firstInstance: u32,
};
struct DrawParams {
  indexCount: u32,
  firstIndex: u32,
  baseVertex: i32,
  firstInstance: u32,
};

@group(0) @binding(0) var<storage, read> status: StatusWord;
@group(0) @binding(1) var<storage, read_write> drawArgs: DrawArgs;
@group(0) @binding(2) var<uniform> params: DrawParams;

@compute @workgroup_size(1)
fn gateDraw() {
  drawArgs.indexCount = params.indexCount;
  drawArgs.instanceCount = select(1u, 0u, status.value != 0u);
  drawArgs.firstIndex = params.firstIndex;
  drawArgs.baseVertex = params.baseVertex;
  drawArgs.firstInstance = params.firstInstance;
}
`;

export interface GltfGpuMorphFailClosedDrawArgs {
  readonly indexCount: number;
  readonly firstIndex?: number;
  readonly baseVertex?: number;
  readonly firstInstance?: number;
}

export interface GltfGpuMorphFailClosedOptions {
  /** Per-instance GPU-buffer cap for the deformer plus gate/status/indirect/uniform buffers. Default 64 MiB; excludes CPU snapshots/packing, caller mesh/material buffers, driver overhead, and other instances. */
  readonly maxGpuBufferBytes?: number;
  readonly maxVertices?: number;
  readonly maxTargets?: number;
  /**
   * Source primitive's indexed draw arguments. indexCount must match the bound
   * index slice. instanceCount is set to one only when status is zero.
   * Nonzero firstInstance requires the enabled indirect-first-instance feature.
   */
  readonly drawArgs: GltfGpuMorphFailClosedDrawArgs;
}

export interface GltfGpuMorphFailClosedBuffers {
  /** Borrowed STORAGE|VERTEX output, packed float32x4. Instance owns it. */
  readonly positions: GPUBuffer;
  /** Borrowed STORAGE|VERTEX output, packed float32x4. Instance owns it. */
  readonly normals: GPUBuffer;
}

export interface GltfGpuMorphPassSetup {
  setPipeline(pipeline: GPURenderPipeline): void;
  setBindGroup(index: number, bindGroup: GPUBindGroup, dynamicOffsets?: Iterable<number>): void;
  setVertexBuffer(slot: number, buffer: GPUBuffer, offset?: number, size?: number): void;
  setIndexBuffer(buffer: GPUBuffer, indexFormat: GPUIndexFormat, offset?: number, size?: number): void;
  setViewport(x: number, y: number, width: number, height: number, minDepth: number, maxDepth: number): void;
  setScissorRect(x: number, y: number, width: number, height: number): void;
  setStencilReference(reference: number): void;
  setBlendConstant(color: GPUColor): void;
}

/**
 * Reusable same-frame fail-closed morph draw. The implementation owns the
 * render pass draw call: callers can configure state through the restricted
 * facade but cannot issue a direct draw through that facade.
 *
 * The device-lost listener prevents further submissions; callers must still
 * call dispose() after device loss to release this instance's owned buffers
 * and deformer resources.
 */
export interface GltfGpuMorphFailClosedInstance {
  readonly vertexCount: number;
  readonly targetCount: number;
  readonly drawBuffers: GltfGpuMorphFailClosedBuffers;
  /** Borrowed for setup-only diagnostics; do not destroy or write this buffer. */
  readonly indirectArgsBuffer: GPUBuffer;
  /**
   * Encode morph -> status copy -> GPU gate -> render pass -> drawIndexedIndirect
   * in one command buffer and submit once. No status readback occurs.
   */
  submitFrame(
    weights: ArrayLike<number>,
    renderPass: GPURenderPassDescriptor,
    setupDrawState: (pass: GltfGpuMorphPassSetup, buffers: GltfGpuMorphFailClosedBuffers) => void,
  ): void;
  dispose(): void;
}

export class GltfGpuMorphFailClosedError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfGpuMorphFailClosedError';
  }
}

function positiveLimit(value: unknown, fallback: number, label: string): number {
  const resolved = value === undefined ? fallback : value;
  if (typeof resolved !== 'number' || !Number.isSafeInteger(resolved) || resolved < 1) {
    throw new GltfGpuMorphFailClosedError(label + ' must be a positive safe integer');
  }
  return resolved;
}

function u32(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0 || value > 0xffffffff) {
    throw new GltfGpuMorphFailClosedError(label + ' must be a u32 integer');
  }
  return value;
}

function i32(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < -0x80000000 || value > 0x7fffffff) {
    throw new GltfGpuMorphFailClosedError(label + ' must be an i32 integer');
  }
  return value;
}

function checkErrorScopeErrors(errors: readonly (GPUError | null)[]): void {
  const error = errors.find((value) => value !== null);
  if (error !== undefined && error !== null) {
    throw new GltfGpuMorphFailClosedError('WebGPU fail-closed setup failed: ' + error.message);
  }
}

function scopedSync<T>(
  device: GPUDevice,
  operation: () => T,
): { readonly value: T; readonly errors: Promise<readonly (GPUError | null)[]> } {
  device.pushErrorScope('out-of-memory');
  try {
    device.pushErrorScope('validation');
  } catch (error) {
    const oom = device.popErrorScope();
    void oom.catch(() => {});
    throw error;
  }
  let value: T;
  try {
    value = operation();
  } catch (error) {
    const validation = device.popErrorScope();
    const oom = device.popErrorScope();
    void Promise.all([validation, oom]).catch(() => {});
    throw error;
  }
  const validation = device.popErrorScope();
  const oom = device.popErrorScope();
  return { value, errors: Promise.all([validation, oom]) };
}

function observeLoss(lost: Promise<GPUDeviceLostInfo>, state: { lost: boolean }): void {
  // The long-lived device promise retains only this small state cell.
  void lost.then(() => { state.lost = true; }, () => { state.lost = true; });
}

function drawStateFacade(pass: GPURenderPassEncoder): GltfGpuMorphPassSetup {
  return Object.freeze({
    setPipeline: (pipeline: GPURenderPipeline) => pass.setPipeline(pipeline),
    setBindGroup: (index: number, bindGroup: GPUBindGroup, dynamicOffsets?: Iterable<number>) =>
      pass.setBindGroup(index, bindGroup, dynamicOffsets),
    setVertexBuffer: (slot: number, buffer: GPUBuffer, offset?: number, size?: number) =>
      pass.setVertexBuffer(slot, buffer, offset, size),
    setIndexBuffer: (buffer: GPUBuffer, indexFormat: GPUIndexFormat, offset?: number, size?: number) =>
      pass.setIndexBuffer(buffer, indexFormat, offset, size),
    setViewport: (x: number, y: number, width: number, height: number, minDepth: number, maxDepth: number) =>
      pass.setViewport(x, y, width, height, minDepth, maxDepth),
    setScissorRect: (x: number, y: number, width: number, height: number) => pass.setScissorRect(x, y, width, height),
    setStencilReference: (reference: number) => pass.setStencilReference(reference),
    setBlendConstant: (color: GPUColor) => pass.setBlendConstant(color),
  });
}

/**
 * Create a bounded deformer plus a GPU validation gate that suppresses the
 * entire indexed draw if any vertex sets any nonzero morph validation status.
 * CPU never reads status in the frame path.
 */
export async function createGltfGpuMorphFailClosedInstance(
  device: GPUDevice,
  source: GltfGpuMorphSource,
  options: GltfGpuMorphFailClosedOptions,
): Promise<GltfGpuMorphFailClosedInstance> {
  if (device === null || typeof device !== 'object') throw new GltfGpuMorphFailClosedError('device must be a GPUDevice');
  if (options === null || typeof options !== 'object') throw new GltfGpuMorphFailClosedError('options must be an object');
  if (device.limits.maxStorageBuffersPerShaderStage < 8) {
    throw new GltfGpuMorphFailClosedError('device requires at least 8 storage buffers per shader stage');
  }
  const maxVertices = positiveLimit(options.maxVertices, DEFAULT_MAX_VERTICES, 'maxVertices');
  const maxTargets = positiveLimit(options.maxTargets, DEFAULT_MAX_TARGETS, 'maxTargets');
  const maxGpuBufferBytes = positiveLimit(options.maxGpuBufferBytes, DEFAULT_MAX_GPU_BYTES, 'maxGpuBufferBytes');
  const indexCount = u32(options.drawArgs?.indexCount, 'drawArgs.indexCount');
  const firstIndex = u32(options.drawArgs.firstIndex ?? 0, 'drawArgs.firstIndex');
  const baseVertex = i32(options.drawArgs.baseVertex ?? 0, 'drawArgs.baseVertex');
  const firstInstance = u32(options.drawArgs.firstInstance ?? 0, 'drawArgs.firstInstance');
  if (firstInstance !== 0 && !device.features?.has('indirect-first-instance')) {
    throw new GltfGpuMorphFailClosedError(
      'nonzero drawArgs.firstInstance requires the indirect-first-instance device feature',
    );
  }

  const deviceLimits = {
    maxBufferSize: device.limits.maxBufferSize,
    maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
    maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
  };
  const preparedSource = prepareGltfGpuMorphSource(source, deviceLimits);
  if (preparedSource.vertexCount > maxVertices) {
    throw new GltfGpuMorphFailClosedError('vertex count exceeds maxVertices (' + maxVertices + ')');
  }
  if (preparedSource.targetCount > maxTargets) {
    throw new GltfGpuMorphFailClosedError('target count exceeds maxTargets (' + maxTargets + ')');
  }
  const deformerBytes = estimateGltfGpuMorphInstanceBufferBytes(preparedSource.vertexCount, preparedSource.targetCount);
  const helperBytes = 4 + 20 + 16;
  const totalBytes = deformerBytes + helperBytes;
  if (!Number.isSafeInteger(totalBytes) || totalBytes > maxGpuBufferBytes) {
    throw new GltfGpuMorphFailClosedError('morph plus fail-closed buffers exceed maxGpuBufferBytes (' + maxGpuBufferBytes + ')');
  }
  if (helperBytes > device.limits.maxBufferSize || 16 > device.limits.maxUniformBufferBindingSize ||
      4 > device.limits.maxStorageBufferBindingSize) {
    throw new GltfGpuMorphFailClosedError('fail-closed gate buffers exceed device limits');
  }

  const deformer: GltfGpuMorphDeformer = await createGltfGpuMorphDeformer(device, preparedSource);
  const ownedBuffers: GPUBuffer[] = [];
  const lifecycle = { lost: false, disposed: false };
  observeLoss(device.lost, lifecycle);
  try {
    const gateSetup = scopedSync(device, () => {
      const status = device.createBuffer({
        label: 'morph fail-closed copied status',
        size: 4,
        usage: STORAGE | COPY_DST,
      });
      ownedBuffers.push(status);
      const indirectArgs = device.createBuffer({
        label: 'morph fail-closed indexed indirect args',
        size: 20,
        usage: STORAGE | INDIRECT | COPY_SRC,
      });
      ownedBuffers.push(indirectArgs);
      const paramsData = new Uint32Array([indexCount, firstIndex, baseVertex >>> 0, firstInstance]);
      const params = device.createBuffer({ label: 'morph fail-closed draw args', size: 16, usage: UNIFORM, mappedAtCreation: true });
      ownedBuffers.push(params);
      new Uint8Array(params.getMappedRange()).set(new Uint8Array(paramsData.buffer));
      params.unmap();
      const module = device.createShaderModule({ label: 'morph indirect validation gate', code: GATE_WGSL });
      return { status, indirectArgs, params, module };
    });
    const { status, indirectArgs, params, module } = gateSetup.value;
    checkErrorScopeErrors(await gateSetup.errors);
    if (lifecycle.lost) throw new GltfGpuMorphFailClosedError('GPU device was lost during fail-closed setup');
    const pipelinePromise = device.createComputePipelineAsync({
      label: 'morph fail-closed draw gate pipeline',
      layout: 'auto',
      compute: { module, entryPoint: 'gateDraw' },
    });
    const compilationPromise = module.getCompilationInfo();
    const [pipeline, compilation] = await Promise.all([pipelinePromise, compilationPromise]);
    const compilationErrors = compilation.messages
      .filter((message) => message.type === 'error')
      .map((message) => message.message);
    if (compilationErrors.length > 0) {
      throw new GltfGpuMorphFailClosedError('morph fail-closed WGSL compilation failed: ' + compilationErrors.join('; '));
    }
    if (lifecycle.lost) throw new GltfGpuMorphFailClosedError('GPU device was lost during fail-closed setup');

    const bindSetup = scopedSync(device, () => {
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: status } },
          { binding: 1, resource: { buffer: indirectArgs } },
          { binding: 2, resource: { buffer: params } },
        ],
      });
      return bindGroup;
    });
    const bindGroup = bindSetup.value;
    checkErrorScopeErrors(await bindSetup.errors);
    if (lifecycle.lost) throw new GltfGpuMorphFailClosedError('GPU device was lost during fail-closed setup');

    const drawBuffers: GltfGpuMorphFailClosedBuffers = Object.freeze({
      positions: deformer.positionsBuffer,
      normals: deformer.normalsBuffer,
    });
    let submitting = false;
    let disposeRequested = false;
    const disposeNow = (): void => {
      if (lifecycle.disposed) return;
      lifecycle.disposed = true;
      disposeRequested = false;
      for (const buffer of ownedBuffers) buffer.destroy();
      deformer.dispose();
    };
    const assertActive = (): void => {
      if (lifecycle.disposed || disposeRequested) throw new GltfGpuMorphFailClosedError('fail-closed morph instance is disposed');
      if (lifecycle.lost) throw new GltfGpuMorphFailClosedError('GPU device is lost');
      if (submitting) throw new GltfGpuMorphFailClosedError('fail-closed frame submission is not reentrant');
    };
    const instance: GltfGpuMorphFailClosedInstance = {
      vertexCount: preparedSource.vertexCount,
      targetCount: preparedSource.targetCount,
      drawBuffers,
      indirectArgsBuffer: indirectArgs,
      submitFrame(weights, renderPassDescriptor, setupDrawState): void {
        assertActive();
        if (renderPassDescriptor === null || typeof renderPassDescriptor !== 'object') {
          throw new GltfGpuMorphFailClosedError('renderPassDescriptor must be an object');
        }
        if (typeof setupDrawState !== 'function') {
          throw new GltfGpuMorphFailClosedError('setupDrawState must be a function');
        }
        submitting = true;
        try {
          const packedWeights = validateGltfGpuMorphWeights(weights, preparedSource.targetCount)
            .slice(0, preparedSource.targetCount);
          const encoder = device.createCommandEncoder({ label: 'morph fail-closed frame' });
          deformer.encode(encoder);
          deformer.copyValidationStatus(encoder, status);
          const gate = encoder.beginComputePass({ label: 'suppress draw on any morph status' });
          gate.setPipeline(pipeline);
          gate.setBindGroup(0, bindGroup);
          gate.dispatchWorkgroups(1);
          gate.end();

          const renderPass = encoder.beginRenderPass(renderPassDescriptor);
          try {
            setupDrawState(drawStateFacade(renderPass), drawBuffers);
            renderPass.drawIndexedIndirect(indirectArgs, 0);
          } finally {
            renderPass.end();
          }
          deformer.updateWeights(packedWeights);
          device.queue.submit([encoder.finish()]);
        } finally {
          submitting = false;
          if (disposeRequested) disposeNow();
        }
      },
      dispose(): void {
        if (lifecycle.disposed || disposeRequested) return;
        if (submitting) {
          disposeRequested = true;
          return;
        }
        disposeNow();
      },
    };
    return Object.freeze(instance);
  } catch (error) {
    for (const buffer of ownedBuffers) {
      try { buffer.destroy(); } catch { /* Keep the setup failure. */ }
    }
    deformer.dispose();
    if (error instanceof GltfGpuMorphFailClosedError) throw error;
    if (error instanceof GltfGpuMorphError) throw new GltfGpuMorphFailClosedError(error.message);
    throw new GltfGpuMorphFailClosedError(error instanceof Error ? error.message : String(error));
  }
}
