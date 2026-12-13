/**
 * Primitive-wide parity reducer for PNT skinning outputs.
 *
 * The producer writes one {parity,status} pair per vertex into a caller-owned
 * storage buffer. This helper reduces the complete primitive to either a
 * single CCW front-face draw, a single CW front-face draw, or no draw. It uses
 * two indirect commands so the CPU never reads the result to choose a pipeline.
 * Caller owns the producer buffer and must keep it alive/on the same device
 * until this gate is disposed. The caller must configure the requested
 * frontFace for each callback and must submit the encoder after encode/draw.
 * The helper does not prove the producer wrote current-frame data.
 */

const STORAGE = 0x80;
const INDIRECT = 0x100;
const COPY_DST = 0x08;
const UNIFORM = 0x40;
const MAX_VERTEX_COUNT = 262_144;
const DEFAULT_MAX_GPU_BYTES = 4096;

export type TerraPntParity = -1 | 1;
export type TerraPntFrontFace = 'ccw' | 'cw';

export interface TerraPntVertexParity {
  /** +1, -1, or 0 for invalid/unclassified. */
  readonly parity: number;
  /** Any nonzero status invalidates the complete primitive. */
  readonly status: number;
}

export interface TerraPntPrimitiveParityResult {
  readonly valid: boolean;
  readonly parity: TerraPntParity | 0;
  readonly frontFace: TerraPntFrontFace | null;
  readonly reason: 'uniform-positive' | 'uniform-negative' | 'empty' | 'invalid-vertex' | 'mixed-parity';
}

export class TerraPntPrimitiveParityError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TerraPntPrimitiveParityError';
  }
}

/** CPU oracle for the whole-primitive fail-closed policy. */
export function classifyTerraPntPrimitiveParity(
  vertices: readonly TerraPntVertexParity[],
): TerraPntPrimitiveParityResult {
  if (vertices.length === 0) {
    return { valid: false, parity: 0, frontFace: null, reason: 'empty' };
  }
  let parity: TerraPntParity | 0 = 0;
  for (const vertex of vertices) {
    if (!Number.isInteger(vertex.status) || vertex.status !== 0 ||
        (vertex.parity !== -1 && vertex.parity !== 1)) {
      return { valid: false, parity: 0, frontFace: null, reason: 'invalid-vertex' };
    }
    if (parity !== 0 && parity !== vertex.parity) {
      return { valid: false, parity: 0, frontFace: null, reason: 'mixed-parity' };
    }
    parity = vertex.parity;
  }
  return parity < 0
    ? { valid: true, parity, frontFace: 'cw', reason: 'uniform-negative' }
    : { valid: true, parity, frontFace: 'ccw', reason: 'uniform-positive' };
}

export interface TerraPntPrimitiveParityGateOptions {
  readonly vertexCount: number;
  readonly drawArgs: {
    readonly indexCount: number;
    readonly firstIndex?: number;
    readonly baseVertex?: number;
    readonly firstInstance?: number;
  };
  readonly maxGpuBufferBytes?: number;
}

export interface TerraPntPrimitiveParityFrame {
  /**
   * Record positive then negative indexed-indirect draws in this frame's render
   * pass. configure must bind a pipeline/material with the requested frontFace.
   */
  draw(
    pass: GPURenderPassEncoder,
    configure: (pass: GPURenderPassEncoder, frontFace: TerraPntFrontFace) => void,
  ): void;
  /** Call only after submitting the encoder passed to beginFrame. */
  markSubmitted(): void;
  /** Call only after discarding the encoder passed to beginFrame. */
  abort(): void;
}

export interface TerraPntPrimitiveParityGate {
  readonly vertexCount: number;
  readonly indirectArgsBuffer: GPUBuffer;
  /**
   * Records clear → parity reduction → command finalization. Only one frame may
   * be pending because the gate reuses its aggregate and indirect buffers.
   */
  beginFrame(encoder: GPUCommandEncoder): TerraPntPrimitiveParityFrame;
  dispose(): void;
}

export interface TerraPntPrimitiveParityGateInput {
  /** Caller-owned GPU storage buffer with 8 bytes per vertex: int32 parity, uint32 status. */
  readonly vertexStateBuffer: GPUBuffer;
  /**
   * Optional prior 20-byte indexed-indirect args. When supplied, its instanceCount
   * must be 1 for either parity command to be enabled. Keep it alive/on the same
   * device until gate disposal; producer work must precede this gate in the same
   * encoder. Intended to compose another fail-closed producer gate.
   */
  readonly prerequisiteDrawArgsBuffer?: GPUBuffer;
}

const SHADER = `
struct VertexState {
  parity: i32,
  status: u32,
};
struct AggregateState {
  mask: atomic<u32>,
};
struct IndirectWords {
  words: array<u32>,
};
struct DrawParams {
  indexCount: u32,
  firstIndex: u32,
  baseVertexBits: u32,
  firstInstance: u32,
};
@group(0) @binding(0) var<storage, read> vertexStates: array<VertexState>;
@group(0) @binding(1) var<storage, read_write> aggregate: AggregateState;
@group(0) @binding(2) var<storage, read_write> indirectWords: IndirectWords;
@group(0) @binding(3) var<uniform> drawParams: DrawParams;
@group(0) @binding(4) var<storage, read> prerequisiteDrawArgs: array<u32>;

@compute @workgroup_size(64)
fn validateVertices(@builtin(global_invocation_id) id: vec3<u32>) {
  let count = arrayLength(&vertexStates);
  if (id.x >= count) { return; }
  let entry = vertexStates[id.x];
  if (entry.status != 0u) {
    atomicOr(&aggregate.mask, 4u);
  } else if (entry.parity == 1) {
    atomicOr(&aggregate.mask, 1u);
  } else if (entry.parity == -1) {
    atomicOr(&aggregate.mask, 2u);
  } else {
    atomicOr(&aggregate.mask, 4u);
  }
}

@compute @workgroup_size(1)
fn finalizeIndirect() {
  let mask = atomicLoad(&aggregate.mask);
  let prerequisiteValid = prerequisiteDrawArgs[1] == 1u;
  let positive = mask == 1u && prerequisiteValid;
  let negative = mask == 2u && prerequisiteValid;
  indirectWords.words[0] = drawParams.indexCount;
  indirectWords.words[1] = select(0u, 1u, positive);
  indirectWords.words[2] = drawParams.firstIndex;
  indirectWords.words[3] = drawParams.baseVertexBits;
  indirectWords.words[4] = drawParams.firstInstance;
  indirectWords.words[5] = drawParams.indexCount;
  indirectWords.words[6] = select(0u, 1u, negative);
  indirectWords.words[7] = drawParams.firstIndex;
  indirectWords.words[8] = drawParams.baseVertexBits;
  indirectWords.words[9] = drawParams.firstInstance;
}
`;

function validateOptions(device: GPUDevice, input: TerraPntPrimitiveParityGateInput, options: TerraPntPrimitiveParityGateOptions): {
  readonly vertexCount: number;
  readonly indexCount: number;
  readonly firstIndex: number;
  readonly baseVertex: number;
  readonly firstInstance: number;
  readonly totalBytes: number;
} {
  const { vertexCount, drawArgs } = options;
  if (!Number.isSafeInteger(vertexCount) || vertexCount < 1 || vertexCount > MAX_VERTEX_COUNT) {
    throw new TerraPntPrimitiveParityError('vertexCount must be in [1, ' + MAX_VERTEX_COUNT + ']');
  }
  const indexCount = drawArgs.indexCount;
  const firstIndex = drawArgs.firstIndex ?? 0;
  const baseVertex = drawArgs.baseVertex ?? 0;
  const firstInstance = drawArgs.firstInstance ?? 0;
  if (!Number.isSafeInteger(indexCount) || indexCount < 1 || indexCount > 0xffff_ffff ||
      !Number.isSafeInteger(firstIndex) || firstIndex < 0 || firstIndex > 0xffff_ffff ||
      !Number.isSafeInteger(baseVertex) || baseVertex < -0x8000_0000 || baseVertex > 0x7fff_ffff ||
      !Number.isSafeInteger(firstInstance) || firstInstance < 0 || firstInstance > 0xffff_ffff) {
    throw new TerraPntPrimitiveParityError('drawArgs are outside indexed-indirect argument ranges');
  }
  if (firstInstance !== 0 && !device.features.has('indirect-first-instance')) {
    throw new TerraPntPrimitiveParityError('nonzero firstInstance requires indirect-first-instance');
  }
  const stateBytes = vertexCount * 8;
  if (input.vertexStateBuffer.size < stateBytes || (input.vertexStateBuffer.usage & STORAGE) === 0) {
    throw new TerraPntPrimitiveParityError('vertexStateBuffer must provide STORAGE usage and 8 bytes per vertex');
  }
  const workgroups = Math.ceil(vertexCount / 64);
  if (workgroups > device.limits.maxComputeWorkgroupsPerDimension) {
    throw new TerraPntPrimitiveParityError('vertexCount exceeds the device compute dispatch limit');
  }
  const prerequisite = input.prerequisiteDrawArgsBuffer;
  if (prerequisite && (prerequisite.size < 20 || (prerequisite.usage & STORAGE) === 0)) {
    throw new TerraPntPrimitiveParityError('prerequisiteDrawArgsBuffer must provide STORAGE usage and 20 bytes');
  }
  const totalBytes = 4 + 40 + 16 + (prerequisite ? 0 : 20);
  const budget = options.maxGpuBufferBytes ?? DEFAULT_MAX_GPU_BYTES;
  if (!Number.isSafeInteger(budget) || budget < 0 || totalBytes > budget) {
    throw new TerraPntPrimitiveParityError('primitive parity gate exceeds its aggregate GPU buffer budget');
  }
  if (Math.max(4, 40, 16, 20) > device.limits.maxBufferSize ||
      stateBytes > device.limits.maxStorageBufferBindingSize ||
      4 > device.limits.maxStorageBufferBindingSize ||
      40 > device.limits.maxStorageBufferBindingSize ||
      20 > device.limits.maxStorageBufferBindingSize ||
      device.limits.maxStorageBuffersPerShaderStage < 4) {
    throw new TerraPntPrimitiveParityError('primitive parity buffers exceed device limits');
  }
  return { vertexCount, indexCount, firstIndex, baseVertex, firstInstance, totalBytes };
}

/**
 * Create the bounded GPU primitive parity gate. The producer state must contain
 * exactly one signed parity + status record per vertex. Both indirect commands
 * are rewritten every encode; unknown parity/status values close the draw.
 */
export async function createTerraPntPrimitiveParityGate(
  device: GPUDevice,
  input: TerraPntPrimitiveParityGateInput,
  options: TerraPntPrimitiveParityGateOptions,
): Promise<TerraPntPrimitiveParityGate> {
  if (!device || !input?.vertexStateBuffer || !options?.drawArgs) {
    throw new TerraPntPrimitiveParityError('device, producer state and drawArgs are required');
  }
  const validated = validateOptions(device, input, options);
  const owned: GPUBuffer[] = [];
  let oomScope = false;
  let validationScope = false;
  const lossState = { lost: false };
  void device.lost.then(() => { lossState.lost = true; });
  try {
    device.pushErrorScope('out-of-memory');
    oomScope = true;
    device.pushErrorScope('validation');
    validationScope = true;
    const aggregate = device.createBuffer({
      label: 'primitive PNT parity aggregate',
      size: 4,
      usage: STORAGE | 0x04 | 0x08,
    });
    owned.push(aggregate);
    const indirectArgs = device.createBuffer({
      label: 'primitive PNT dual-front-face indirect args',
      size: 40,
      usage: STORAGE | INDIRECT | 0x04 | 0x08,
    });
    owned.push(indirectArgs);
    const params = device.createBuffer({
      label: 'primitive PNT parity draw params',
      size: 16,
      usage: UNIFORM | COPY_DST,
    });
    owned.push(params);
    const prerequisiteArgs = input.prerequisiteDrawArgsBuffer ?? device.createBuffer({
      label: 'primitive PNT parity default prerequisite args',
      size: 20,
      usage: STORAGE | COPY_DST,
    });
    if (!input.prerequisiteDrawArgsBuffer) {
      owned.push(prerequisiteArgs);
      device.queue.writeBuffer(prerequisiteArgs, 4, new Uint32Array([1]));
    }
    const paramsData = new Uint32Array([
      validated.indexCount,
      validated.firstIndex,
      validated.baseVertex >>> 0,
      validated.firstInstance,
    ]);
    device.queue.writeBuffer(params, 0, paramsData);
    const shader = device.createShaderModule({ label: 'primitive PNT parity reducer', code: SHADER });
    const compilation = shader.getCompilationInfo();
    const bindGroupLayout = device.createBindGroupLayout({
      label: 'primitive PNT parity layout',
      entries: [
        { binding: 0, visibility: 4, buffer: { type: 'read-only-storage', minBindingSize: validated.vertexCount * 8 } },
        { binding: 1, visibility: 4, buffer: { type: 'storage', minBindingSize: 4 } },
        { binding: 2, visibility: 4, buffer: { type: 'storage', minBindingSize: 40 } },
        { binding: 3, visibility: 4, buffer: { type: 'uniform', minBindingSize: 16 } },
        { binding: 4, visibility: 4, buffer: { type: 'read-only-storage', minBindingSize: 20 } },
      ],
    });
    const pipelineLayout = device.createPipelineLayout({
      label: 'primitive PNT parity pipeline layout',
      bindGroupLayouts: [bindGroupLayout],
    });
    const bindGroup = device.createBindGroup({
      label: 'primitive PNT parity inputs',
      layout: bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: input.vertexStateBuffer, size: validated.vertexCount * 8 } },
        { binding: 1, resource: { buffer: aggregate, size: 4 } },
        { binding: 2, resource: { buffer: indirectArgs, size: 40 } },
        { binding: 3, resource: { buffer: params, size: 16 } },
        { binding: 4, resource: { buffer: prerequisiteArgs, size: 20 } },
      ],
    });
    const validatePipeline = device.createComputePipeline({
      label: 'primitive PNT per-vertex parity scan',
      layout: pipelineLayout,
      compute: { module: shader, entryPoint: 'validateVertices' },
    });
    const finalizePipeline = device.createComputePipeline({
      label: 'primitive PNT indirect command finalizer',
      layout: pipelineLayout,
      compute: { module: shader, entryPoint: 'finalizeIndirect' },
    });
    const validationPromise = device.popErrorScope();
    validationScope = false;
    const oomPromise = device.popErrorScope();
    oomScope = false;
    const [validationError, oomError, info] = await Promise.all([validationPromise, oomPromise, compilation]);
    if (validationError) throw new TerraPntPrimitiveParityError('GPU parity setup validation failed: ' + validationError.message);
    if (oomError) throw new TerraPntPrimitiveParityError('GPU parity setup ran out of memory');
    const compileError = info.messages.find((message) => message.type === 'error');
    if (compileError) throw new TerraPntPrimitiveParityError('GPU parity WGSL compilation failed: ' + compileError.message);
    if (lossState.lost) throw new TerraPntPrimitiveParityError('device was lost during primitive parity setup');

    let disposed = false;
    let disposeRequested = false;
    let framePending = false;
    const destroyOwned = (): void => {
      if (disposed) return;
      disposed = true;
      for (const buffer of owned) {
        try { buffer.destroy(); } catch { /* Best-effort cleanup after loss. */ }
      }
    };
    const ensureAlive = (): void => {
      if (disposed || disposeRequested) throw new TerraPntPrimitiveParityError('primitive parity gate is disposed');
      if (lossState.lost) throw new TerraPntPrimitiveParityError('device is lost');
    };
    return {
      vertexCount: validated.vertexCount,
      indirectArgsBuffer: indirectArgs,
      beginFrame(encoder) {
        ensureAlive();
        if (framePending) throw new TerraPntPrimitiveParityError('a parity-gate frame is already pending');
        if (!encoder || typeof encoder.beginComputePass !== 'function' || typeof encoder.clearBuffer !== 'function') {
          throw new TerraPntPrimitiveParityError('beginFrame requires a live command encoder');
        }
        framePending = true;
        try {
          encoder.clearBuffer(aggregate, 0, 4);
          const scan = encoder.beginComputePass({ label: 'primitive parity vertex scan' });
          scan.setPipeline(validatePipeline);
          scan.setBindGroup(0, bindGroup);
          scan.dispatchWorkgroups(Math.ceil(validated.vertexCount / 64));
          scan.end();
          const finalize = encoder.beginComputePass({ label: 'primitive parity indirect finalize' });
          finalize.setPipeline(finalizePipeline);
          finalize.setBindGroup(0, bindGroup);
          finalize.dispatchWorkgroups(1);
          finalize.end();
        } catch (error) {
          // The caller must discard this partially recorded encoder before retrying.
          framePending = false;
          if (disposeRequested) destroyOwned();
          throw error;
        }
        let drawn = false;
        let completed = false;
        const settle = (): void => {
          if (completed) throw new TerraPntPrimitiveParityError('parity-gate frame is already settled');
          completed = true;
          framePending = false;
          if (disposeRequested) destroyOwned();
        };
        return {
          draw(pass, configure) {
            if (completed || !framePending || lossState.lost) {
              throw new TerraPntPrimitiveParityError('parity-gate frame is not live');
            }
            if (drawn) throw new TerraPntPrimitiveParityError('parity-gate frame can draw only once');
            if (!pass || typeof pass.drawIndexedIndirect !== 'function') {
              throw new TerraPntPrimitiveParityError('draw requires a live render pass');
            }
            configure(pass, 'ccw');
            pass.drawIndexedIndirect(indirectArgs, 0);
            configure(pass, 'cw');
            pass.drawIndexedIndirect(indirectArgs, 20);
            drawn = true;
          },
          markSubmitted() {
            if (completed || !framePending) throw new TerraPntPrimitiveParityError('parity-gate frame is not pending');
            settle();
          },
          abort() {
            if (completed || !framePending) throw new TerraPntPrimitiveParityError('parity-gate frame is not pending');
            settle();
          },
        };
      },
      dispose() {
        if (disposed || disposeRequested) return;
        disposeRequested = true;
        if (!framePending) destroyOwned();
      },
    };
  } catch (error) {
    const pendingScopePops: Promise<unknown>[] = [];
    if (validationScope) {
      try { pendingScopePops.push(device.popErrorScope()); } catch { /* Preserve setup failure. */ }
      validationScope = false;
    }
    if (oomScope) {
      try { pendingScopePops.push(device.popErrorScope()); } catch { /* Preserve setup failure. */ }
      oomScope = false;
    }
    await Promise.allSettled(pendingScopePops);
    for (const buffer of owned) {
      try { buffer.destroy(); } catch { /* Best-effort setup rollback. */ }
    }
    throw error;
  }
}

export const TERRA_PNT_PRIMITIVE_PARITY_WGSL = SHADER;
