import {
  validateGltfGpuMorphWeights,
  type GltfGpuMorphDeformer,
} from './gltf-morph-gpu.ts';
import {
  type GltfGpuMorphTangentDeformer,
} from './gltf-morph-tangent.ts';
import type { GltfGpuTangentFrameOrthogonalizer } from '../gltf-tangent-frame.ts';

const STORAGE = 0x80;
const COPY_DST = 0x08;
const COPY_SRC = 0x04;
const INDIRECT = 0x100;
const UNIFORM = 0x40;
const MAX_GATE_BUFFER_BYTES = 44;

const WGSL = `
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
@group(0) @binding(0) var<storage, read> positionNormalStatus: array<u32>;
@group(0) @binding(1) var<storage, read> tangentStatus: array<u32>;
@group(0) @binding(2) var<storage, read_write> drawArgs: DrawArgs;
@group(0) @binding(3) var<uniform> params: DrawParams;
@compute @workgroup_size(1)
fn gateDraw() {
  drawArgs.indexCount = params.indexCount;
  drawArgs.instanceCount = select(1u, 0u, positionNormalStatus[0] != 0u || tangentStatus[0] != 0u);
  drawArgs.firstIndex = params.firstIndex;
  drawArgs.baseVertex = params.baseVertex;
  drawArgs.firstInstance = params.firstInstance;
}
`;

export interface GltfGpuMorphPntFailClosedOptions {
  readonly drawArgs: {
    readonly indexCount: number;
    readonly firstIndex?: number;
    readonly baseVertex?: number;
    readonly firstInstance?: number;
  };
  /** Cap for this gate's 44 bytes, or 48 bytes when tangent-frame status is included. */
  readonly maxGateBufferBytes?: number;
}

export interface GltfGpuMorphPntDrawBuffers {
  readonly positions: GPUBuffer;
  readonly normals: GPUBuffer;
  readonly tangents: GPUBuffer;
}

export interface GltfGpuMorphPntPassSetup {
  setPipeline(pipeline: GPURenderPipeline): void;
  setBindGroup(index: number, bindGroup: GPUBindGroup, dynamicOffsets?: Iterable<number>): void;
  setVertexBuffer(slot: number, buffer: GPUBuffer, offset?: number, size?: number): void;
  setIndexBuffer(buffer: GPUBuffer, indexFormat: GPUIndexFormat, offset?: number, size?: number): void;
  setViewport(x: number, y: number, width: number, height: number, minDepth: number, maxDepth: number): void;
  setScissorRect(x: number, y: number, width: number, height: number): void;
  setStencilReference(reference: number): void;
  setBlendConstant(color: GPUColor): void;
}

export interface GltfGpuMorphPntFailClosedFrame {
  /** Encode producers, status copies, and the indirect gate into the caller's encoder exactly once. */
  encode(encoder: GPUCommandEncoder): void;
  /** Set draw state and issue the indirect draw in a render pass from the same encoder. */
  draw(
    renderPass: GPURenderPassEncoder,
    setupDrawState: (pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphPntDrawBuffers) => void,
  ): void;
  /** Call only after submitting the command buffer containing encode() and draw(). */
  commit(): void;
  /** Call only after discarding the encoder that contains this frame. */
  cancel(): void;
}

export interface GltfGpuMorphPntFailClosedGate {
  /** Borrowed output buffers from the producer deformers; this gate never destroys them. */
  readonly drawBuffers: GltfGpuMorphPntDrawBuffers;
  /** Borrowed indirect arguments for setup-only diagnostics; do not write/destroy. */
  readonly indirectArgsBuffer: GPUBuffer;
  /**
   * Reserves the gate and snapshots both weight arrays. Only one frame may be
   * open at once because producers reuse weight/pose buffers. Queue writes occur
   * before the caller submits the shared encoder.
   */
  beginFrame(
    positionNormalWeights: ArrayLike<number>,
    tangentWeights: ArrayLike<number>,
    options?: { readonly expectedDrawCount?: number },
  ): GltfGpuMorphPntFailClosedFrame;
  /** Convenience single-encoder submission path. */
  submitFrame(
    positionNormalWeights: ArrayLike<number>,
    tangentWeights: ArrayLike<number>,
    renderPass: GPURenderPassDescriptor,
    setupDrawState: (pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphPntDrawBuffers) => void,
  ): void;
  /** Dispose the gate only; producer deformers remain caller-owned. Call after device loss. */
  dispose(): void;
}

export class GltfGpuMorphPntFailClosedError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfGpuMorphPntFailClosedError';
  }
}

function checkU32(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0 || value > 0xffffffff) {
    throw new GltfGpuMorphPntFailClosedError(label + ' must be a u32 integer');
  }
  return value;
}

function checkI32(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < -0x80000000 || value > 0x7fffffff) {
    throw new GltfGpuMorphPntFailClosedError(label + ' must be an i32 integer');
  }
  return value;
}

function snapshotWeights(weights: ArrayLike<number>, targetCount: number, label: string): Float32Array {
  if (weights === null || typeof weights !== 'object' || !Number.isSafeInteger(weights.length) || weights.length !== targetCount) {
    throw new GltfGpuMorphPntFailClosedError(label + ' length must equal its producer target count');
  }
  const result = new Float32Array(targetCount);
  for (let index = 0; index < targetCount; index += 1) {
    const value = weights[index]!;
    const f32 = Math.fround(value);
    if (!Number.isFinite(value) || !Number.isFinite(f32)) {
      throw new GltfGpuMorphPntFailClosedError(label + '[' + index + '] must be a finite Float32 value');
    }
    result[index] = f32;
  }
  return result;
}

function popScopes(
  device: GPUDevice,
  count: number,
): { readonly promises: Promise<GPUError | null>[]; readonly syncErrors: unknown[] } {
  const promises: Promise<GPUError | null>[] = [];
  const syncErrors: unknown[] = [];
  for (let index = 0; index < count; index += 1) {
    try {
      promises.push(device.popErrorScope());
    } catch (error) {
      syncErrors.push(error);
    }
  }
  return { promises, syncErrors };
}

function scopedSync<T>(device: GPUDevice, operation: () => T): { value: T; errors: Promise<readonly (GPUError | null)[]> } {
  let openScopes = 0;
  try {
    device.pushErrorScope('out-of-memory');
    openScopes += 1;
    device.pushErrorScope('validation');
    openScopes += 1;
  } catch (error) {
    const cleanup = popScopes(device, openScopes);
    void Promise.allSettled(cleanup.promises);
    throw error;
  }
  let value: T;
  try {
    value = operation();
  } catch (error) {
    const cleanup = popScopes(device, openScopes);
    void Promise.allSettled(cleanup.promises);
    throw error;
  }
  const popped = popScopes(device, openScopes);
  const errors = Promise.all(popped.promises).then((values) => {
    if (popped.syncErrors.length > 0) {
      throw new Error('GPU error-scope pop failed: ' + popped.syncErrors.map((error) =>
        error instanceof Error ? error.message : String(error)).join('; '));
    }
    return values;
  });
  return { value, errors };
}

function assertScopes(errors: readonly (GPUError | null)[]): void {
  const found = errors.find((error) => error !== null);
  if (found) throw new GltfGpuMorphPntFailClosedError('GPU PNT gate setup failed: ' + found.message);
}

function passFacade(pass: GPURenderPassEncoder): GltfGpuMorphPntPassSetup {
  return Object.freeze({
    setPipeline: (pipeline: GPURenderPipeline) => pass.setPipeline(pipeline),
    setBindGroup: (index: number, bindGroup: GPUBindGroup, dynamicOffsets?: Iterable<number>) => {
      if (dynamicOffsets === undefined) pass.setBindGroup(index, bindGroup);
      else pass.setBindGroup(index, bindGroup, dynamicOffsets);
    },
    setVertexBuffer: (slot: number, buffer: GPUBuffer, offset?: number, size?: number) =>
      pass.setVertexBuffer(slot, buffer, offset, size),
    setIndexBuffer: (buffer: GPUBuffer, format: GPUIndexFormat, offset?: number, size?: number) =>
      pass.setIndexBuffer(buffer, format, offset, size),
    setViewport: (x: number, y: number, width: number, height: number, minDepth: number, maxDepth: number) =>
      pass.setViewport(x, y, width, height, minDepth, maxDepth),
    setScissorRect: (x: number, y: number, width: number, height: number) => pass.setScissorRect(x, y, width, height),
    setStencilReference: (reference: number) => pass.setStencilReference(reference),
    setBlendConstant: (color: GPUColor) => pass.setBlendConstant(color),
  });
}

/**
 * Create the draw gate for separately owned POSITION/NORMAL and TANGENT
 * deformers. Any nonzero status from either producer forces indirect
 * instanceCount=0. This module does not perform readback, skinning, or viewer
 * integration. A single queue/encoder order is required.
 */
export async function createGltfGpuMorphPntFailClosedGate(
  device: GPUDevice,
  positionNormal: GltfGpuMorphDeformer,
  tangent: GltfGpuMorphTangentDeformer,
  options: GltfGpuMorphPntFailClosedOptions,
  tangentFrame?: GltfGpuTangentFrameOrthogonalizer,
): Promise<GltfGpuMorphPntFailClosedGate> {
  if (!device || typeof device !== 'object') throw new GltfGpuMorphPntFailClosedError('device must be a GPUDevice');
  if (!positionNormal || !tangent || positionNormal.vertexCount !== tangent.vertexCount) {
    throw new GltfGpuMorphPntFailClosedError('POSITION/NORMAL and TANGENT deformers must have matching vertex counts');
  }
  if (!options || typeof options !== 'object') throw new GltfGpuMorphPntFailClosedError('options must be an object');
  if (tangentFrame && tangentFrame.vertexCount !== tangent.vertexCount) {
    throw new GltfGpuMorphPntFailClosedError('tangent-frame vertex count must match tangent deformer');
  }
  const gateBytes = MAX_GATE_BUFFER_BYTES + (tangentFrame ? 4 : 0);
  if (device.limits.maxStorageBuffersPerShaderStage < (tangentFrame ? 4 : 3)) {
    throw new GltfGpuMorphPntFailClosedError('device does not support the PNT gate storage-buffer count');
  }
  const cap = options.maxGateBufferBytes ?? gateBytes;
  if (!Number.isSafeInteger(cap) || cap < gateBytes) {
    throw new GltfGpuMorphPntFailClosedError('maxGateBufferBytes must be at least ' + gateBytes);
  }
  const drawArgs = options.drawArgs;
  if (!drawArgs || typeof drawArgs !== 'object') throw new GltfGpuMorphPntFailClosedError('drawArgs must be an object');
  const indexCount = checkU32(drawArgs.indexCount, 'drawArgs.indexCount');
  const firstIndex = checkU32(drawArgs.firstIndex ?? 0, 'drawArgs.firstIndex');
  const baseVertex = checkI32(drawArgs.baseVertex ?? 0, 'drawArgs.baseVertex');
  const firstInstance = checkU32(drawArgs.firstInstance ?? 0, 'drawArgs.firstInstance');
  if (firstInstance !== 0 && !device.features?.has('indirect-first-instance')) {
    throw new GltfGpuMorphPntFailClosedError('nonzero firstInstance requires indirect-first-instance');
  }
  if (device.limits.maxBufferSize < 20 || device.limits.maxUniformBufferBindingSize < 16 ||
      device.limits.maxStorageBufferBindingSize < 4) {
    throw new GltfGpuMorphPntFailClosedError('PNT gate buffers exceed device limits');
  }

  const owned: GPUBuffer[] = [];
  const lifecycle = { lost: false, disposed: false };
  void device.lost.then(() => { lifecycle.lost = true; }, () => { lifecycle.lost = true; });
  try {
    const setup = scopedSync(device, () => {
      const positionNormalStatus = device.createBuffer({
        label: 'P/N status consumed by PNT draw gate',
        size: 4,
        usage: STORAGE | COPY_DST,
      });
      owned.push(positionNormalStatus);
      const tangentStatus = device.createBuffer({
        label: 'T status consumed by PNT draw gate',
        size: 4,
        usage: STORAGE | COPY_DST,
      });
      owned.push(tangentStatus);
      let tangentFrameStatus: GPUBuffer | undefined;
      if (tangentFrame) {
        tangentFrameStatus = device.createBuffer({
          label: 'orthogonal tangent-frame status consumed by PNT draw gate',
          size: 4,
          usage: STORAGE | COPY_DST,
        });
        owned.push(tangentFrameStatus);
      }
      const indirectArgs = device.createBuffer({
        label: 'PNT fail-closed indexed indirect arguments',
        size: 20,
        usage: STORAGE | INDIRECT | COPY_SRC,
      });
      owned.push(indirectArgs);
      const paramsBytes = new Uint8Array(new Uint32Array([indexCount, firstIndex, baseVertex >>> 0, firstInstance]).buffer);
      const params = device.createBuffer({ label: 'PNT gate draw parameters', size: 16, usage: UNIFORM, mappedAtCreation: true });
      owned.push(params);
      new Uint8Array(params.getMappedRange()).set(paramsBytes);
      params.unmap();
      let shaderCode = WGSL;
      if (tangentFrame) {
        shaderCode = shaderCode
          .replace(
            '@group(0) @binding(2) var<storage, read_write> drawArgs: DrawArgs;',
            '@group(0) @binding(2) var<storage, read> tangentFrameStatus: array<u32>;\n' +
              '@group(0) @binding(3) var<storage, read_write> drawArgs: DrawArgs;',
          )
          .replace(
            '@group(0) @binding(3) var<uniform> params: DrawParams;',
            '@group(0) @binding(4) var<uniform> params: DrawParams;',
          )
          .replace(
            'positionNormalStatus[0] != 0u || tangentStatus[0] != 0u',
            'positionNormalStatus[0] != 0u || tangentStatus[0] != 0u || tangentFrameStatus[0] != 0u',
          );
      }
      const module = device.createShaderModule({ label: 'P/N/T fail-closed draw gate', code: shaderCode });
      return { positionNormalStatus, tangentStatus, tangentFrameStatus, indirectArgs, params, module };
    });
    const { positionNormalStatus, tangentStatus, tangentFrameStatus, indirectArgs, params, module } = setup.value;
    assertScopes(await setup.errors);
    if (lifecycle.lost) throw new GltfGpuMorphPntFailClosedError('GPU device was lost during setup');
    const pipelinePromise = device.createComputePipelineAsync({
      label: 'P/N/T draw gate pipeline',
      layout: 'auto',
      compute: { module, entryPoint: 'gateDraw' },
    });
    const compilationPromise = module.getCompilationInfo();
    const [pipeline, compilation] = await Promise.all([pipelinePromise, compilationPromise]);
    const shaderErrors = compilation.messages.filter((message) => message.type === 'error').map((message) => message.message);
    if (shaderErrors.length > 0) throw new GltfGpuMorphPntFailClosedError('PNT gate WGSL failed: ' + shaderErrors.join('; '));
    if (lifecycle.lost) throw new GltfGpuMorphPntFailClosedError('GPU device was lost during setup');
    const bindSetup = scopedSync(device, () => device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: tangentFrame
        ? [
            { binding: 0, resource: { buffer: positionNormalStatus } },
            { binding: 1, resource: { buffer: tangentStatus } },
            { binding: 2, resource: { buffer: tangentFrameStatus! } },
            { binding: 3, resource: { buffer: indirectArgs } },
            { binding: 4, resource: { buffer: params } },
          ]
        : [
            { binding: 0, resource: { buffer: positionNormalStatus } },
            { binding: 1, resource: { buffer: tangentStatus } },
            { binding: 2, resource: { buffer: indirectArgs } },
            { binding: 3, resource: { buffer: params } },
          ],
    }));
    const bindGroup = bindSetup.value;
    assertScopes(await bindSetup.errors);
    if (lifecycle.lost) throw new GltfGpuMorphPntFailClosedError('GPU device was lost during setup');

    let disposed = false;
    let submitting = false;
    let disposeRequested = false;
    let activeFrame: object | undefined;
    const drawBuffers = Object.freeze({
      positions: positionNormal.positionsBuffer,
      normals: positionNormal.normalsBuffer,
      tangents: tangentFrame?.tangentsBuffer ?? tangent.tangentsBuffer,
    });
    const disposeNow = () => {
      if (disposed) return;
      disposed = true;
      disposeRequested = false;
      for (const buffer of owned) buffer.destroy();
    };
    const assertCanBegin = () => {
      if (disposed || disposeRequested) throw new GltfGpuMorphPntFailClosedError('PNT gate is disposed');
      if (lifecycle.lost) throw new GltfGpuMorphPntFailClosedError('GPU device is lost');
      if (submitting) throw new GltfGpuMorphPntFailClosedError('PNT gate frame is not reentrant');
    };
    const releaseFrame = (token: object): void => {
      if (activeFrame !== token) throw new GltfGpuMorphPntFailClosedError('PNT frame token is stale');
      activeFrame = undefined;
      submitting = false;
      if (disposeRequested) disposeNow();
    };
    const beginFrame = (
      pnWeights: ArrayLike<number>,
      tWeights: ArrayLike<number>,
      options: { readonly expectedDrawCount?: number } = {},
    ): GltfGpuMorphPntFailClosedFrame => {
      assertCanBegin();
      const expectedDrawCount = options.expectedDrawCount ?? 1;
      if (!Number.isSafeInteger(expectedDrawCount) || expectedDrawCount < 1 || expectedDrawCount > 5) {
        throw new GltfGpuMorphPntFailClosedError('expectedDrawCount must be an integer in [1, 5]');
      }
      const packedPnWeights = validateGltfGpuMorphWeights(pnWeights, positionNormal.targetCount).slice(0, positionNormal.targetCount);
      const packedTWeights = snapshotWeights(tWeights, tangent.targetCount, 'tangentWeights');
      const token = {};
      submitting = true;
      activeFrame = token;
      try {
        positionNormal.updateWeights(packedPnWeights);
        tangent.updateWeights(packedTWeights);
      } catch (error) {
        releaseFrame(token);
        throw error;
      }
      let encoded = false;
      let drawCount = 0;
      let poisoned = false;
      const assertToken = () => {
        if (activeFrame !== token || disposed) throw new GltfGpuMorphPntFailClosedError('PNT frame token is no longer active');
        if (lifecycle.lost) throw new GltfGpuMorphPntFailClosedError('GPU device is lost');
        if (poisoned) throw new GltfGpuMorphPntFailClosedError('PNT frame token is poisoned; discard its encoder and cancel');
      };
      return Object.freeze({
        encode(encoder: GPUCommandEncoder): void {
          assertToken();
          if (encoded) throw new GltfGpuMorphPntFailClosedError('PNT frame encode may be called only once');
          if (!encoder || typeof encoder !== 'object') throw new GltfGpuMorphPntFailClosedError('encoder must be a GPUCommandEncoder');
          encoded = true;
          try {
            positionNormal.encode(encoder);
            positionNormal.copyValidationStatus(encoder, positionNormalStatus);
            tangent.encode(encoder);
            tangent.copyStatus(encoder, tangentStatus);
            if (tangentFrame) {
              tangentFrame.encode(encoder);
              tangentFrame.copyStatus(encoder, tangentFrameStatus!);
            }
            const gatePass = encoder.beginComputePass({ label: 'suppress draw on any P/N/T morph status' });
            gatePass.setPipeline(pipeline);
            gatePass.setBindGroup(0, bindGroup);
            gatePass.dispatchWorkgroups(1);
            gatePass.end();
          } catch (error) {
            poisoned = true;
            throw error;
          }
        },
        draw(renderPass: GPURenderPassEncoder, setupDrawState: (
          pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphPntDrawBuffers,
        ) => void): void {
          assertToken();
          if (!encoded) throw new GltfGpuMorphPntFailClosedError('encode the PNT frame before drawing');
          if (drawCount >= expectedDrawCount) throw new GltfGpuMorphPntFailClosedError(expectedDrawCount === 1 ? 'PNT frame draw may be called only once' : 'PNT frame draw count exceeds its declared two-pass limit');
          if (!renderPass || typeof renderPass !== 'object' || typeof setupDrawState !== 'function') {
            throw new GltfGpuMorphPntFailClosedError('renderPass and setupDrawState are required');
          }
          drawCount += 1;
          try {
            setupDrawState(passFacade(renderPass), drawBuffers);
            renderPass.drawIndexedIndirect(indirectArgs, 0);
          } catch (error) {
            poisoned = true;
            throw error;
          }
        },
        commit(): void {
          assertToken();
          if (!encoded || drawCount !== expectedDrawCount) throw new GltfGpuMorphPntFailClosedError('commit requires encoded producers, gate, and every declared indirect draw');
          releaseFrame(token);
        },
        cancel(): void {
          if (activeFrame !== token) return;
          releaseFrame(token);
        },
      });
    };
    return Object.freeze({
      drawBuffers,
      indirectArgsBuffer: indirectArgs,
      beginFrame,
      submitFrame(
        pnWeights: ArrayLike<number>,
        tWeights: ArrayLike<number>,
        renderPass: GPURenderPassDescriptor,
        setupDrawState: (pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphPntDrawBuffers) => void,
      ): void {
        if (!renderPass || typeof renderPass !== 'object') throw new GltfGpuMorphPntFailClosedError('renderPass must be an object');
        const frame = beginFrame(pnWeights, tWeights);
        try {
          const encoder = device.createCommandEncoder({ label: 'P/N/T fail-closed frame' });
          frame.encode(encoder);
          const render = encoder.beginRenderPass(renderPass);
          try {
            frame.draw(render, setupDrawState);
          } finally {
            render.end();
          }
          device.queue.submit([encoder.finish()]);
          frame.commit();
        } catch (error) {
          frame.cancel();
          throw error;
        }
      },
      dispose(): void {
        if (disposed || disposeRequested) return;
        if (submitting) disposeRequested = true;
        else disposeNow();
      },
    });
  } catch (error) {
    for (const buffer of owned) {
      try { buffer.destroy(); } catch { /* Keep setup error. */ }
    }
    if (error instanceof GltfGpuMorphPntFailClosedError) throw error;
    throw new GltfGpuMorphPntFailClosedError(error instanceof Error ? error.message : String(error));
  }
}
