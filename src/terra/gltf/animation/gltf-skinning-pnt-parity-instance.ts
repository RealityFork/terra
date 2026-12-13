import {
  createTerraPntPrimitiveParityGate,
  type TerraPntPrimitiveParityFrame,
  type TerraPntPrimitiveParityGate,
  type TerraPntPrimitiveParityGateOptions,
} from './gltf-skinning-pnt-primitive-parity.ts';

const STORAGE = 0x80;
const COPY_DST = 0x08;
const UNIFORM = 0x40;
const WORKGROUP_SIZE = 64;
const MAX_VERTEX_COUNT = 262_144;
const MAX_JOINT_COUNT = 65_536;
const DEFAULT_MAX_GPU_BYTES = 64 * 1024 * 1024;
const DEFAULT_MAX_CPU_BYTES = 64 * 1024 * 1024;

export class TerraGltfSkinPntParityInstanceError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TerraGltfSkinPntParityInstanceError';
  }
}

export interface TerraGltfSkinPntParitySource {
  readonly jointCount: number;
  readonly jointIndices0: Uint32Array;
  readonly weights0: Float32Array;
}

export interface TerraGltfSkinPntParityInstanceOptions extends Omit<TerraPntPrimitiveParityGateOptions, 'vertexCount' | 'maxGpuBufferBytes'> {
  readonly maxGpuBufferBytes?: number;
  readonly maxCpuSnapshotBytes?: number;
  /** Caller-owned 20-byte PNT gate args; gate requires instanceCount=1 before enabling either parity draw. */
  readonly prerequisiteDrawArgsBuffer?: GPUBuffer;
}

export interface TerraGltfSkinPntParityFrame {
  draw(
    pass: GPURenderPassEncoder,
    configure: Parameters<TerraPntPrimitiveParityFrame['draw']>[1],
  ): void;
  /** Call only after submitting the encoder containing this frame's producer, gate, and draws. */
  markSubmitted(): void;
  /** Call only after discarding the encoder. */
  abort(): void;
}

export interface TerraGltfSkinPntParityInstance {
  readonly vertexCount: number;
  readonly jointCount: number;
  readonly cpuSnapshotBytes: number;
  readonly retainedCpuSnapshotBytes: number;
  readonly indirectArgsBuffer: GPUBuffer;
  /**
   * Queue-upload the pose, then record per-vertex blended parity production and
   * primitive-wide gate reduction in this same encoder. Draws later in that
   * encoder use only current-frame parity; do not issue another frame until the
   * returned frame is committed or aborted.
   */
  beginFrame(jointMatrices: ArrayLike<number>, encoder: GPUCommandEncoder): TerraGltfSkinPntParityFrame;
  dispose(): void;
}

interface Snapshot {
  readonly jointCount: number;
  readonly vertexCount: number;
  readonly jointIndices0: Uint32Array<ArrayBuffer>;
  readonly weights0: Float32Array<ArrayBuffer>;
  readonly cpuSnapshotBytes: number;
}

interface Sizes {
  readonly jointCount: number;
  readonly vertexCount: number;
  readonly inputBytes: number;
  readonly matrixBytes: number;
  readonly stateBytes: number;
  readonly gateBytes: number;
  readonly gpuBytes: number;
}

function sharedBuffer(buffer: ArrayBufferLike): boolean {
  if (typeof SharedArrayBuffer === 'undefined') return false;
  const getter = Object.getOwnPropertyDescriptor(SharedArrayBuffer.prototype, 'byteLength')?.get;
  if (!getter) return false;
  try { getter.call(buffer); return true; } catch { return false; }
}

function snapshotSource(source: TerraGltfSkinPntParitySource, maxCpuBytes: number): Snapshot {
  if (!source || !Number.isSafeInteger(source.jointCount) || source.jointCount < 1 ||
      source.jointCount > MAX_JOINT_COUNT) {
    throw new TerraGltfSkinPntParityInstanceError('jointCount is outside the supported range');
  }
  if (!(source.jointIndices0 instanceof Uint32Array) || !(source.weights0 instanceof Float32Array)) {
    throw new TerraGltfSkinPntParityInstanceError('JOINTS_0 and WEIGHTS_0 must be Uint32Array and Float32Array');
  }
  if (sharedBuffer(source.jointIndices0.buffer) || sharedBuffer(source.weights0.buffer)) {
    throw new TerraGltfSkinPntParityInstanceError('SharedArrayBuffer source data is unsupported');
  }
  const jointIndices0 = new Uint32Array(new ArrayBuffer(source.jointIndices0.length * 4));
  const weights0 = new Float32Array(new ArrayBuffer(source.weights0.length * 4));
  for (let i = 0; i < jointIndices0.length; i += 1) jointIndices0[i] = source.jointIndices0[i]!;
  for (let i = 0; i < weights0.length; i += 1) weights0[i] = source.weights0[i]!;
  if (jointIndices0.length === 0 || jointIndices0.length % 4 !== 0 ||
      weights0.length !== jointIndices0.length) {
    throw new TerraGltfSkinPntParityInstanceError('JOINTS_0 and WEIGHTS_0 counts must be matching VEC4 arrays');
  }
  const vertexCount = jointIndices0.length / 4;
  if (vertexCount > MAX_VERTEX_COUNT) {
    throw new TerraGltfSkinPntParityInstanceError('vertexCount exceeds the parity producer cap');
  }
  const cpuSnapshotBytes = jointIndices0.byteLength + weights0.byteLength;
  if (!Number.isSafeInteger(cpuSnapshotBytes) || cpuSnapshotBytes > maxCpuBytes) {
    throw new TerraGltfSkinPntParityInstanceError('parity source exceeds maxCpuSnapshotBytes');
  }
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    let sum = 0;
    const seen = new Set<number>();
    for (let slot = 0; slot < 4; slot += 1) {
      const index = vertex * 4 + slot;
      const joint = jointIndices0[index]!;
      const weight = weights0[index]!;
      if (joint >= source.jointCount) {
        throw new TerraGltfSkinPntParityInstanceError('joint index at vertex ' + vertex + ' is out of range');
      }
      if (!Number.isFinite(weight) || weight < 0 || weight > 1 || !Number.isFinite(Math.fround(weight))) {
        throw new TerraGltfSkinPntParityInstanceError('weight at vertex ' + vertex + ' is outside [0,1]');
      }
      if (weight > 0) {
        if (seen.has(joint)) throw new TerraGltfSkinPntParityInstanceError('nonzero joint influence is duplicated');
        seen.add(joint);
        sum += weight;
      }
    }
    if (!(sum > 0) || Math.abs(sum - 1) > 2e-7 * seen.size) {
      throw new TerraGltfSkinPntParityInstanceError('weights at vertex ' + vertex + ' must sum to one');
    }
  }
  return { jointCount: source.jointCount, vertexCount, jointIndices0, weights0, cpuSnapshotBytes };
}

function sizesFor(device: GPUDevice, snapshot: Snapshot, gpuBudget: number, hasPrerequisite: boolean): Sizes {
  const inputBytes = snapshot.vertexCount * 32;
  const matrixBytes = snapshot.jointCount * 64;
  const stateBytes = snapshot.vertexCount * 8;
  const gateBytes = hasPrerequisite ? 60 : 80;
  const gpuBytes = inputBytes + matrixBytes + stateBytes + gateBytes;
  if (!Number.isSafeInteger(gpuBytes) || gpuBytes > gpuBudget) {
    throw new TerraGltfSkinPntParityInstanceError('producer plus primitive gate exceed maxGpuBufferBytes');
  }
  const largestBuffer = Math.max(inputBytes / 2, matrixBytes, stateBytes, 40);
  if (largestBuffer > device.limits.maxBufferSize ||
      Math.max(inputBytes / 2, matrixBytes, stateBytes) > device.limits.maxStorageBufferBindingSize ||
      device.limits.maxStorageBuffersPerShaderStage < 4 ||
      Math.ceil(snapshot.vertexCount / WORKGROUP_SIZE) > device.limits.maxComputeWorkgroupsPerDimension) {
    throw new TerraGltfSkinPntParityInstanceError('parity producer buffers exceed device limits');
  }
  return { jointCount: snapshot.jointCount, vertexCount: snapshot.vertexCount, inputBytes, matrixBytes, stateBytes, gateBytes, gpuBytes };
}

function snapshotPose(jointCount: number, values: ArrayLike<number>): Float32Array<ArrayBuffer> {
  if (!values || values.length !== jointCount * 16) {
    throw new TerraGltfSkinPntParityInstanceError('jointMatrices length does not match jointCount');
  }
  const copied = new Float32Array(new ArrayBuffer(jointCount * 64));
  for (let index = 0; index < copied.length; index += 1) {
    const value = Number(values[index]);
    const rounded = Math.fround(value);
    if (!Number.isFinite(value) || !Number.isFinite(rounded)) {
      throw new TerraGltfSkinPntParityInstanceError('jointMatrices must contain finite Float32 values');
    }
    copied[index] = rounded;
  }
  for (let joint = 0; joint < jointCount; joint += 1) {
    const offset = joint * 16;
    if (copied[offset + 3] !== 0 || copied[offset + 7] !== 0 ||
        copied[offset + 11] !== 0 || copied[offset + 15] !== 1) {
      throw new TerraGltfSkinPntParityInstanceError('joint matrix ' + joint + ' must be affine column-major');
    }
  }
  return copied;
}

const PRODUCER_WGSL = `
struct JointIndices { values: array<vec4<u32>> };
struct SkinWeights { values: array<vec4<f32>> };
struct JointMatrices { values: array<mat4x4<f32>> };
struct VertexParity { parity: i32, status: u32 };
struct VertexParityBuffer { values: array<VertexParity> };
@group(0) @binding(0) var<storage, read> jointIndices: JointIndices;
@group(0) @binding(1) var<storage, read> skinWeights: SkinWeights;
@group(0) @binding(2) var<storage, read> jointMatrices: JointMatrices;
@group(0) @binding(3) var<storage, read_write> outputParity: VertexParityBuffer;
@compute @workgroup_size(64)
fn produceParity(@builtin(global_invocation_id) id: vec3<u32>) {
  let vertexCount = arrayLength(&jointIndices.values);
  if (id.x >= vertexCount) { return; }
  let indices = jointIndices.values[id.x];
  let weights = skinWeights.values[id.x];
  var columns0 = vec3<f32>(0.0);
  var columns1 = vec3<f32>(0.0);
  var columns2 = vec3<f32>(0.0);
  var sum = 0.0;
  for (var slot = 0u; slot < 4u; slot += 1u) {
    if (weights[slot] > 0.0) {
      let matrix = jointMatrices.values[indices[slot]];
      columns0 += matrix[0].xyz * weights[slot];
      columns1 += matrix[1].xyz * weights[slot];
      columns2 += matrix[2].xyz * weights[slot];
      sum += weights[slot];
    }
  }
  if (!(sum > 0.0)) {
    outputParity.values[id.x] = VertexParity(0, 1u);
    return;
  }
  columns0 /= sum;
  columns1 /= sum;
  columns2 /= sum;
  let scale = max(max(max(abs(columns0.x), abs(columns0.y)), abs(columns0.z)),
    max(max(max(abs(columns1.x), abs(columns1.y)), abs(columns1.z)),
      max(max(abs(columns2.x), abs(columns2.y)), abs(columns2.z))));
  if (!(scale >= 1e-8 && scale <= 1e12)) {
    outputParity.values[id.x] = VertexParity(0, 1u);
    return;
  }
  let a = columns0 / scale;
  let b = columns1 / scale;
  let c = columns2 / scale;
  let determinant = dot(a, cross(b, c));
  if (!(abs(determinant) > 1e-3)) {
    outputParity.values[id.x] = VertexParity(0, 1u);
    return;
  }
  outputParity.values[id.x] = VertexParity(select(-1, 1, determinant > 0.0), 0u);
}
`;

export function classifyGltfSkinPntParityCpu(
  source: TerraGltfSkinPntParitySource,
  jointMatrices: ArrayLike<number>,
): Int32Array {
  const snapshot = snapshotSource(source, DEFAULT_MAX_CPU_BYTES);
  const matrices = snapshotPose(snapshot.jointCount, jointMatrices);
  const output = new Int32Array(snapshot.vertexCount * 2);
  for (let vertex = 0; vertex < snapshot.vertexCount; vertex += 1) {
    const columns = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    let sum = 0;
    for (let slot = 0; slot < 4; slot += 1) {
      const index = vertex * 4 + slot;
      const weight = snapshot.weights0[index]!;
      if (weight <= 0) continue;
      const joint = snapshot.jointIndices0[index]!;
      const offset = joint * 16;
      sum += weight;
      for (let column = 0; column < 3; column += 1) {
        for (let row = 0; row < 3; row += 1) {
          columns[column]![row] += matrices[offset + column * 4 + row]! * weight;
        }
      }
    }
    for (let column = 0; column < 3; column += 1) {
      for (let row = 0; row < 3; row += 1) columns[column]![row] /= sum;
    }
    const scale = Math.max(...columns.flat().map(Math.abs));
    if (!Number.isFinite(scale) || scale < 1e-8 || scale > 1e12) {
      output[vertex * 2] = 0;
      output[vertex * 2 + 1] = 1;
      continue;
    }
    const a = columns[0]!.map((value) => value / scale);
    const b = columns[1]!.map((value) => value / scale);
    const c = columns[2]!.map((value) => value / scale);
    const determinant = a[0]! * (b[1]! * c[2]! - b[2]! * c[1]!) +
      b[0]! * (c[1]! * a[2]! - c[2]! * a[1]!) +
      c[0]! * (a[1]! * b[2]! - a[2]! * b[1]!);
    if (!Number.isFinite(determinant) || Math.abs(determinant) <= 1e-3) {
      output[vertex * 2] = 0;
      output[vertex * 2 + 1] = 1;
    } else {
      output[vertex * 2] = determinant < 0 ? -1 : 1;
      output[vertex * 2 + 1] = 0;
    }
  }
  return output;
}

export async function createGltfSkinPntParityInstance(
  device: GPUDevice,
  source: TerraGltfSkinPntParitySource,
  options: TerraGltfSkinPntParityInstanceOptions,
): Promise<TerraGltfSkinPntParityInstance> {
  if (!device || !source || !options?.drawArgs) {
    throw new TerraGltfSkinPntParityInstanceError('device, skin parity source and drawArgs are required');
  }
  const snapshot = snapshotSource(source, options.maxCpuSnapshotBytes ?? DEFAULT_MAX_CPU_BYTES);
  const gpuBudget = options.maxGpuBufferBytes ?? DEFAULT_MAX_GPU_BYTES;
  if (!Number.isSafeInteger(gpuBudget) || gpuBudget < 0) {
    throw new TerraGltfSkinPntParityInstanceError('maxGpuBufferBytes must be a nonnegative safe integer');
  }
  const sizes = sizesFor(device, snapshot, gpuBudget, Boolean(options.prerequisiteDrawArgsBuffer));
  const buffers: GPUBuffer[] = [];
  let validationScope = false;
  let oomScope = false;
  let gate: TerraPntPrimitiveParityGate | undefined;
  const lossState = { lost: false };
  void device.lost.then(() => { lossState.lost = true; });
  try {
    device.pushErrorScope('out-of-memory');
    oomScope = true;
    device.pushErrorScope('validation');
    validationScope = true;
    const joints = device.createBuffer({
      label: 'PNT parity source joints',
      size: sizes.inputBytes / 2,
      usage: STORAGE | COPY_DST,
    });
    buffers.push(joints);
    const weights = device.createBuffer({
      label: 'PNT parity source weights',
      size: sizes.inputBytes / 2,
      usage: STORAGE | COPY_DST,
    });
    buffers.push(weights);
    const matrices = device.createBuffer({
      label: 'PNT parity current joint matrices',
      size: sizes.matrixBytes,
      usage: STORAGE | COPY_DST,
    });
    buffers.push(matrices);
    const output = device.createBuffer({
      label: 'PNT per-vertex parity and validity',
      size: sizes.stateBytes,
      usage: STORAGE,
    });
    buffers.push(output);
    const module = device.createShaderModule({ label: 'PNT weighted parity producer', code: PRODUCER_WGSL });
    const compilation = module.getCompilationInfo();
    const layout = device.createBindGroupLayout({
      label: 'PNT parity producer layout',
      entries: [
        { binding: 0, visibility: 4, buffer: { type: 'read-only-storage', minBindingSize: sizes.inputBytes / 2 } },
        { binding: 1, visibility: 4, buffer: { type: 'read-only-storage', minBindingSize: sizes.inputBytes / 2 } },
        { binding: 2, visibility: 4, buffer: { type: 'read-only-storage', minBindingSize: sizes.matrixBytes } },
        { binding: 3, visibility: 4, buffer: { type: 'storage', minBindingSize: sizes.stateBytes } },
      ],
    });
    const pipelineLayout = device.createPipelineLayout({
      label: 'PNT parity producer pipeline layout',
      bindGroupLayouts: [layout],
    });
    const bindGroup = device.createBindGroup({
      label: 'PNT parity producer bindings',
      layout,
      entries: [
        { binding: 0, resource: { buffer: joints, size: sizes.inputBytes / 2 } },
        { binding: 1, resource: { buffer: weights, size: sizes.inputBytes / 2 } },
        { binding: 2, resource: { buffer: matrices, size: sizes.matrixBytes } },
        { binding: 3, resource: { buffer: output, size: sizes.stateBytes } },
      ],
    });
    const pipeline = device.createComputePipeline({
      label: 'PNT per-vertex blended determinant',
      layout: pipelineLayout,
      compute: { module, entryPoint: 'produceParity' },
    });
    device.queue.writeBuffer(joints, 0, snapshot.jointIndices0);
    device.queue.writeBuffer(weights, 0, snapshot.weights0);
    const validationPromise = device.popErrorScope();
    validationScope = false;
    const oomPromise = device.popErrorScope();
    oomScope = false;
    const [validationError, oomError, compilationInfo] = await Promise.all([validationPromise, oomPromise, compilation]);
    if (validationError) throw new TerraGltfSkinPntParityInstanceError('parity producer setup validation failed: ' + validationError.message);
    if (oomError) throw new TerraGltfSkinPntParityInstanceError('parity producer setup ran out of memory');
    const shaderError = compilationInfo.messages.find((message) => message.type === 'error');
    if (shaderError) throw new TerraGltfSkinPntParityInstanceError('parity producer WGSL failed: ' + shaderError.message);
    if (lossState.lost) throw new TerraGltfSkinPntParityInstanceError('device was lost during parity producer setup');

    gate = await createTerraPntPrimitiveParityGate(device, {
      vertexStateBuffer: output,
      prerequisiteDrawArgsBuffer: options.prerequisiteDrawArgsBuffer,
    }, {
      vertexCount: sizes.vertexCount,
      drawArgs: options.drawArgs,
      maxGpuBufferBytes: sizes.gateBytes,
    });
    if (lossState.lost) throw new TerraGltfSkinPntParityInstanceError('device was lost during parity gate setup');

    let disposed = false;
    let disposeRequested = false;
    let pending = false;
    let poisoned = false;
    let retainedCpuSnapshotBytes = snapshot.cpuSnapshotBytes;
    const destroyAll = (): void => {
      if (disposed) return;
      disposed = true;
      retainedCpuSnapshotBytes = 0;
      gate!.dispose();
      for (const buffer of buffers) {
        try { buffer.destroy(); } catch { /* Best effort cleanup after loss. */ }
      }
    };
    const ensureAlive = (): void => {
      if (disposed || disposeRequested) throw new TerraGltfSkinPntParityInstanceError('parity instance is disposed');
      if (lossState.lost) throw new TerraGltfSkinPntParityInstanceError('device is lost');
      if (poisoned) throw new TerraGltfSkinPntParityInstanceError('parity instance cannot recover after an encoder recording error; dispose it');
    };
    return {
      vertexCount: sizes.vertexCount,
      jointCount: sizes.jointCount,
      cpuSnapshotBytes: snapshot.cpuSnapshotBytes,
      get retainedCpuSnapshotBytes() { return retainedCpuSnapshotBytes; },
      indirectArgsBuffer: gate.indirectArgsBuffer,
      beginFrame(jointMatrices, encoder) {
        ensureAlive();
        if (pending) throw new TerraGltfSkinPntParityInstanceError('a parity frame is already pending');
        if (!encoder || typeof encoder.beginComputePass !== 'function') {
          throw new TerraGltfSkinPntParityInstanceError('beginFrame requires a live command encoder');
        }
        pending = true;
        let pose: Float32Array<ArrayBuffer>;
        try {
          pose = snapshotPose(sizes.jointCount, jointMatrices);
        } catch (error) {
          pending = false;
          throw error;
        }
        try {
          device.queue.writeBuffer(matrices, 0, pose);
          const producerPass = encoder.beginComputePass({ label: 'PNT current-frame parity producer' });
          producerPass.setPipeline(pipeline);
          producerPass.setBindGroup(0, bindGroup);
          producerPass.dispatchWorkgroups(Math.ceil(sizes.vertexCount / WORKGROUP_SIZE));
          producerPass.end();
          const gateFrame = gate!.beginFrame(encoder);
          let complete = false;
          return {
            draw(pass, configure) {
              if (complete || !pending || lossState.lost) {
                throw new TerraGltfSkinPntParityInstanceError('parity frame is not live');
              }
              gateFrame.draw(pass, configure);
            },
            markSubmitted() {
              if (complete || !pending) throw new TerraGltfSkinPntParityInstanceError('parity frame is not pending');
              gateFrame.markSubmitted();
              complete = true;
              pending = false;
              if (disposeRequested) destroyAll();
            },
            abort() {
              if (complete || !pending) throw new TerraGltfSkinPntParityInstanceError('parity frame is not pending');
              gateFrame.abort();
              complete = true;
              pending = false;
              if (disposeRequested) destroyAll();
            },
          };
        } catch (error) {
          // Any partial command encoder must be discarded; make this instance inert rather than reuse stale output.
          poisoned = true;
          pending = false;
          if (disposeRequested) destroyAll();
          throw error;
        }
      },
      dispose() {
        if (disposed || disposeRequested) return;
        disposeRequested = true;
        if (!pending) destroyAll();
      },
    };
  } catch (error) {
    const pendingScopePops: Promise<unknown>[] = [];
    if (validationScope) {
      try { pendingScopePops.push(device.popErrorScope()); } catch { /* Preserve original error. */ }
      validationScope = false;
    }
    if (oomScope) {
      try { pendingScopePops.push(device.popErrorScope()); } catch { /* Preserve original error. */ }
      oomScope = false;
    }
    await Promise.allSettled(pendingScopePops);
    gate?.dispose();
    for (const buffer of buffers) {
      try { buffer.destroy(); } catch { /* Best-effort setup rollback. */ }
    }
    throw error;
  }
}

export const TERRA_GLTF_SKIN_PNT_PARITY_PRODUCER_WGSL = PRODUCER_WGSL;
