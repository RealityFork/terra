/**
 * Standalone GPU tangent-frame orthogonalizer.
 *
 * It Gram–Schmidt projects morphed tangent xyz off the morphed normal, safely
 * normalizes the result, and copies the tangent handedness sign unchanged.
 * Degenerate/non-finite vertices set a status bit and write zero xyz; this
 * helper does not suppress draw calls, skin, or update any viewer material.
 */
const STORAGE = 0x80;
const COPY_SRC = 0x04;
const COPY_DST = 0x08;
const VERTEX = 0x20;
const UNIFORM = 0x40;
const WORKGROUP_SIZE = 64;
const DEFAULT_MAX_VERTICES = 1_000_000;
const DEFAULT_MAX_GPU_BYTES = 64 * 1024 * 1024;
const LENGTH_FLOOR = 1e-20;
const SMALL_SCALE_REJECTION = 1e-20 / 1.732051;
const LARGE_SCALE = 1e19;
const LARGE_SCALE_FACTOR = 2.710505431213761e-20;
const sharedBufferByteLength = typeof SharedArrayBuffer === 'undefined'
  ? undefined
  : Object.getOwnPropertyDescriptor(SharedArrayBuffer.prototype, 'byteLength')?.get;
const typedArrayPrototype = Object.getPrototypeOf(Float32Array.prototype) as object;
const typedArrayLength = Object.getOwnPropertyDescriptor(typedArrayPrototype, 'length')?.get;
const typedArrayBuffer = Object.getOwnPropertyDescriptor(typedArrayPrototype, 'buffer')?.get;

export const GltfTangentFrameStatus = {
  InvalidOrNonFinite: 1,
  DegenerateNormal: 2,
  DegenerateProjectedTangent: 4,
} as const;

export class GltfTangentFrameError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfTangentFrameError';
  }
}

export interface GltfTangentFrameCpuResult {
  readonly tangents: Float32Array;
  /** Bitwise OR of per-vertex validation bits; zero means all vertices are valid. */
  readonly status: number;
}

export interface GltfTangentFrameGpuOptions {
  readonly maxVertices?: number;
  /** Per-instance output/status/params buffers only; excludes caller input buffers and driver overhead. */
  readonly maxGpuBufferBytes?: number;
}

export interface GltfGpuTangentFrameOrthogonalizer {
  readonly vertexCount: number;
  /** Borrowed STORAGE|VERTEX packed float32x4 output; helper owns and destroys it. */
  readonly tangentsBuffer: GPUBuffer;
  /** Borrowed STORAGE|COPY_SRC status word. This helper does not read it back. */
  readonly statusBuffer: GPUBuffer;
  /** Clear status, then orthogonalize all vertices in this encoder. */
  encode(encoder: GPUCommandEncoder): void;
  /** Setup-only status copy. Destination must be COPY_DST and contain four bytes at offset. */
  copyStatus(encoder: GPUCommandEncoder, destination: GPUBuffer, destinationOffset?: number): void;
  /** Caller retains ownership of normalBuffer and tangentBuffer and must keep them alive until dispose. */
  dispose(): void;
}

const WGSL = `
struct Vec4Array { values: array<vec4<f32>> };
struct Params { vertexCount: u32, pad0: u32, pad1: u32, pad2: u32 };
@group(0) @binding(0) var<storage, read> inputNormals: Vec4Array;
@group(0) @binding(1) var<storage, read> inputTangents: Vec4Array;
@group(0) @binding(2) var<storage, read_write> outputTangents: Vec4Array;
@group(0) @binding(3) var<storage, read_write> status: atomic<u32>;
@group(0) @binding(4) var<uniform> params: Params;

fn finiteScalar(value: f32) -> bool {
  return value == value && abs(value) <= 3.402823466e+38;
}
fn finiteVec3(value: vec3<f32>) -> bool {
  return finiteScalar(value.x) && finiteScalar(value.y) && finiteScalar(value.z);
}
fn failVertex(vertex: u32, handedness: f32, code: u32) {
  atomicOr(&status, code);
  outputTangents.values[vertex] = vec4<f32>(0.0, 0.0, 0.0, handedness);
}
fn normalizedSafe(value: vec3<f32>) -> vec4<f32> {
  let scale = max(max(abs(value.x), abs(value.y)), abs(value.z));
  if (!finiteScalar(scale) || !(scale > 0.0) || scale <= 1.0e-20 / 1.732051) {
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
  }
  var scaled = value;
  if (scale > 1.0e19) {
    scaled = value * 2.710505431213761e-20;
  } else {
    scaled = value / scale;
  }
  let length = sqrt(dot(scaled, scaled));
  if (!finiteScalar(length) || !(length > 0.0) ||
      (scale <= 1.0e19 && scale <= 1.0e-20 / length)) {
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
  }
  return vec4<f32>(scaled / length, 1.0);
}

@compute @workgroup_size(64)
fn orthogonalize(@builtin(global_invocation_id) id: vec3<u32>) {
  let vertex = id.x;
  if (vertex >= params.vertexCount) { return; }
  let baseNormal = inputNormals.values[vertex].xyz;
  let inputTangent = inputTangents.values[vertex];
  let inputHandedness = inputTangent.w;
  let outputHandedness = select(1.0, inputHandedness, inputHandedness == -1.0 || inputHandedness == 1.0);
  if (!finiteVec3(baseNormal) || !finiteVec3(inputTangent.xyz) ||
      !(inputHandedness == -1.0 || inputHandedness == 1.0)) {
    failVertex(vertex, outputHandedness, 1u);
    return;
  }

  let normal = normalizedSafe(baseNormal);
  if (normal.w == 0.0) {
    failVertex(vertex, outputHandedness, 2u);
    return;
  }

  let tangentScale = max(max(abs(inputTangent.x), abs(inputTangent.y)), abs(inputTangent.z));
  if (!finiteScalar(tangentScale) || !(tangentScale > 0.0)) {
    failVertex(vertex, outputHandedness, 4u);
    return;
  }
  var scaledTangent = inputTangent.xyz;
  if (tangentScale > 1.0e19) {
    scaledTangent = inputTangent.xyz * 2.710505431213761e-20;
  } else {
    scaledTangent = inputTangent.xyz / tangentScale;
  }
  let projected = scaledTangent - normal.xyz * dot(normal.xyz, scaledTangent);
  let projectedScale = max(max(abs(projected.x), abs(projected.y)), abs(projected.z));
  if (!finiteScalar(projectedScale) || !(projectedScale > 0.0)) {
    failVertex(vertex, outputHandedness, 4u);
    return;
  }
  var scaledProjected = projected;
  if (projectedScale > 1.0e19) {
    scaledProjected = projected * 2.710505431213761e-20;
  } else {
    scaledProjected = projected / projectedScale;
  }
  let projectedLength = sqrt(dot(scaledProjected, scaledProjected));
  if (!finiteScalar(projectedLength) || !(projectedLength > 0.0)) {
    failVertex(vertex, outputHandedness, 4u);
    return;
  }
  if (tangentScale <= 1.0e19 && tangentScale <= 1.0e-20 / projectedScale / projectedLength) {
    failVertex(vertex, outputHandedness, 4u);
    return;
  }
  outputTangents.values[vertex] = vec4<f32>(scaledProjected / projectedLength, outputHandedness);
}
`;

const CLEAR_WGSL = `
@group(0) @binding(0) var<storage, read_write> status: atomic<u32>;
@compute @workgroup_size(1)
fn clearStatus() {
  atomicStore(&status, 0u);
}
`;

function shared(buffer: ArrayBufferLike): boolean {
  if (!sharedBufferByteLength) return false;
  try {
    sharedBufferByteLength.call(buffer);
    return true;
  } catch {
    return false;
  }
}

function snapshotPackedVec4(values: unknown, label: string): Float32Array {
  if (!(values instanceof Float32Array) || !typedArrayLength || !typedArrayBuffer) {
    throw new GltfTangentFrameError(label + ' must be a Float32Array packed VEC4');
  }
  let length: number;
  let buffer: ArrayBufferLike;
  try {
    length = typedArrayLength.call(values) as number;
    buffer = typedArrayBuffer.call(values) as ArrayBufferLike;
  } catch {
    throw new GltfTangentFrameError(label + ' must be an attached Float32Array');
  }
  if (shared(buffer)) throw new GltfTangentFrameError(label + ' cannot use SharedArrayBuffer-backed data');
  if (length < 4 || length % 4 !== 0) throw new GltfTangentFrameError(label + ' must contain packed VEC4 values');
  const copy = new Float32Array(length);
  for (let i = 0; i < length; i += 1) copy[i] = values[i]!;
  return copy;
}

function finite3(x: number, y: number, z: number): boolean {
  return Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z) &&
    Number.isFinite(Math.fround(x)) && Number.isFinite(Math.fround(y)) && Number.isFinite(Math.fround(z));
}

function normalizeSafe(x: number, y: number, z: number): [number, number, number] | undefined {
  const scale = Math.max(Math.abs(x), Math.abs(y), Math.abs(z));
  if (!Number.isFinite(scale) || !(scale > 0) || scale <= SMALL_SCALE_REJECTION) return undefined;
  const sx = scale > LARGE_SCALE ? x * LARGE_SCALE_FACTOR : x / scale;
  const sy = scale > LARGE_SCALE ? y * LARGE_SCALE_FACTOR : y / scale;
  const sz = scale > LARGE_SCALE ? z * LARGE_SCALE_FACTOR : z / scale;
  const length = Math.hypot(sx, sy, sz);
  if (!Number.isFinite(length) || !(length > 0) ||
      (scale <= LARGE_SCALE && scale <= LENGTH_FLOOR / length)) return undefined;
  return [Math.fround(sx / length), Math.fround(sy / length), Math.fround(sz / length)];
}

/** CPU Gram–Schmidt reference over packed float32x4 arrays. */
export function orthogonalizeGltfTangentFrameCpu(
  normals: Float32Array,
  tangents: Float32Array,
): GltfTangentFrameCpuResult {
  const normalCopy = snapshotPackedVec4(normals, 'normals');
  const tangentCopy = snapshotPackedVec4(tangents, 'tangents');
  if (normalCopy.length !== tangentCopy.length) {
    throw new GltfTangentFrameError('normal and tangent vertex counts must match');
  }
  const output = new Float32Array(tangentCopy.length);
  let status = 0;
  const vertices = tangentCopy.length / 4;
  for (let vertex = 0; vertex < vertices; vertex += 1) {
    const base = vertex * 4;
    const tx = tangentCopy[base]!;
    const ty = tangentCopy[base + 1]!;
    const tz = tangentCopy[base + 2]!;
    const rawW = tangentCopy[base + 3]!;
    const handedness = rawW === -1 || rawW === 1 ? rawW : 1;
    const nx = normalCopy[base]!;
    const ny = normalCopy[base + 1]!;
    const nz = normalCopy[base + 2]!;
    if (!finite3(nx, ny, nz) || !finite3(tx, ty, tz) || (rawW !== -1 && rawW !== 1)) {
      status |= GltfTangentFrameStatus.InvalidOrNonFinite;
      output.set([0, 0, 0, handedness], base);
      continue;
    }
    const normal = normalizeSafe(nx, ny, nz);
    if (normal === undefined) {
      status |= GltfTangentFrameStatus.DegenerateNormal;
      output.set([0, 0, 0, handedness], base);
      continue;
    }
    const tangentScale = Math.max(Math.abs(tx), Math.abs(ty), Math.abs(tz));
    if (!Number.isFinite(tangentScale) || !(tangentScale > 0)) {
      status |= GltfTangentFrameStatus.DegenerateProjectedTangent;
      output.set([0, 0, 0, handedness], base);
      continue;
    }
    const scaleTangent = tangentScale > LARGE_SCALE
      ? [tx * LARGE_SCALE_FACTOR, ty * LARGE_SCALE_FACTOR, tz * LARGE_SCALE_FACTOR]
      : [tx / tangentScale, ty / tangentScale, tz / tangentScale];
    const dot = normal[0] * scaleTangent[0]! + normal[1] * scaleTangent[1]! + normal[2] * scaleTangent[2]!;
    const projected = [
      scaleTangent[0]! - normal[0] * dot,
      scaleTangent[1]! - normal[1] * dot,
      scaleTangent[2]! - normal[2] * dot,
    ];
    if (!projected.every(Number.isFinite)) {
      status |= GltfTangentFrameStatus.InvalidOrNonFinite;
      output.set([0, 0, 0, handedness], base);
      continue;
    }
    const projectedScale = Math.max(Math.abs(projected[0]!), Math.abs(projected[1]!), Math.abs(projected[2]!));
    if (!(projectedScale > 0)) {
      status |= GltfTangentFrameStatus.DegenerateProjectedTangent;
      output.set([0, 0, 0, handedness], base);
      continue;
    }
    const projectedUnit = [
      projected[0]! / projectedScale,
      projected[1]! / projectedScale,
      projected[2]! / projectedScale,
    ];
    const projectedLength = Math.hypot(projectedUnit[0]!, projectedUnit[1]!, projectedUnit[2]!);
    if (!Number.isFinite(projectedLength) || !(projectedLength > 0) ||
        (tangentScale <= LARGE_SCALE && tangentScale <= LENGTH_FLOOR / projectedScale / projectedLength)) {
      status |= GltfTangentFrameStatus.DegenerateProjectedTangent;
      output.set([0, 0, 0, handedness], base);
      continue;
    }
    output.set([
      Math.fround(projectedUnit[0]! / projectedLength),
      Math.fround(projectedUnit[1]! / projectedLength),
      Math.fround(projectedUnit[2]! / projectedLength),
      handedness,
    ], base);
  }
  return { tangents: output, status };
}

function positiveLimit(value: unknown, fallback: number, label: string): number {
  const resolved = value === undefined ? fallback : value;
  if (typeof resolved !== 'number' || !Number.isSafeInteger(resolved) || resolved < 1) {
    throw new GltfTangentFrameError(label + ' must be a positive safe integer');
  }
  return resolved;
}

function scopedSync<T>(device: GPUDevice, operation: () => T): {
  readonly value: T;
  readonly errors: Promise<readonly (GPUError | null)[]>;
} {
  device.pushErrorScope('out-of-memory');
  try {
    device.pushErrorScope('validation');
  } catch (error) {
    const pending = device.popErrorScope();
    void pending.catch(() => {});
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

function checkScopes(errors: readonly (GPUError | null)[]): void {
  const error = errors.find((entry) => entry !== null);
  if (error) throw new GltfTangentFrameError('WebGPU tangent frame setup failed: ' + error.message);
}

/**
 * Consume caller-owned packed vec4 normal/tangent STORAGE buffers. The GPU
 * buffer sizes/usages and same-device identity cannot be queried by WebGPU;
 * callers must provide at least vertexCount*16 bytes and keep them alive until
 * dispose. The helper's cap covers only its output/status/params buffers.
 */
export async function createGltfGpuTangentFrameOrthogonalizer(
  device: GPUDevice,
  normalBuffer: GPUBuffer,
  tangentBuffer: GPUBuffer,
  vertexCount: number,
  options: GltfTangentFrameGpuOptions = {},
): Promise<GltfGpuTangentFrameOrthogonalizer> {
  if (!device || typeof device !== 'object') throw new GltfTangentFrameError('device must be a GPUDevice');
  const maxVertices = positiveLimit(options.maxVertices, DEFAULT_MAX_VERTICES, 'maxVertices');
  const maxGpuBufferBytes = positiveLimit(options.maxGpuBufferBytes, DEFAULT_MAX_GPU_BYTES, 'maxGpuBufferBytes');
  if (!Number.isSafeInteger(vertexCount) || vertexCount < 1 || vertexCount > maxVertices) {
    throw new GltfTangentFrameError('vertexCount must be in range 1..' + maxVertices);
  }
  if (device.limits.maxStorageBuffersPerShaderStage < 4) {
    throw new GltfTangentFrameError('device requires four storage buffers per compute stage');
  }
  const outputBytes = vertexCount * 16;
  const groups = Math.ceil(vertexCount / WORKGROUP_SIZE);
  const ownBytes = outputBytes + 4 + 16;
  if (![outputBytes, groups, ownBytes].every(Number.isSafeInteger) ||
      outputBytes > device.limits.maxBufferSize ||
      outputBytes > device.limits.maxStorageBufferBindingSize ||
      16 > device.limits.maxBufferSize || 16 > device.limits.maxUniformBufferBindingSize ||
      4 > device.limits.maxBufferSize || 4 > device.limits.maxStorageBufferBindingSize ||
      groups > device.limits.maxComputeWorkgroupsPerDimension ||
      ownBytes > maxGpuBufferBytes) {
    throw new GltfTangentFrameError('tangent frame buffers exceed device limits or maxGpuBufferBytes');
  }

  const owned: GPUBuffer[] = [];
  const loss = { lost: false };
  void device.lost.then(() => { loss.lost = true; }, () => { loss.lost = true; });
  try {
    const allocation = scopedSync(device, () => {
      const output = device.createBuffer({
        label: 'orthogonal tangent STORAGE|VERTEX',
        size: outputBytes,
        usage: STORAGE | VERTEX | COPY_SRC,
      });
      owned.push(output);
      const status = device.createBuffer({ label: 'tangent frame status', size: 4, usage: STORAGE | COPY_SRC });
      owned.push(status);
      const paramsData = new Uint32Array([vertexCount, 0, 0, 0]);
      const params = device.createBuffer({ label: 'tangent frame parameters', size: 16, usage: UNIFORM, mappedAtCreation: true });
      owned.push(params);
      try {
        new Uint8Array(params.getMappedRange()).set(new Uint8Array(paramsData.buffer));
        params.unmap();
      } catch (error) {
        try { params.destroy(); } catch { /* Preserve mapping failure. */ }
        throw error;
      }
      const module = device.createShaderModule({ label: 'Gram–Schmidt tangent frame shader', code: WGSL });
      const clearModule = device.createShaderModule({ label: 'tangent frame status clear shader', code: CLEAR_WGSL });
      return { output, status, params, module, clearModule };
    });
    const { output, status, params, module, clearModule } = allocation.value;
    checkScopes(await allocation.errors);
    if (loss.lost) throw new GltfTangentFrameError('GPU device was lost during tangent frame setup');
    const [pipeline, clearPipeline, moduleInfo, clearInfo] = await Promise.all([
      device.createComputePipelineAsync({
        label: 'Gram–Schmidt tangent frame pipeline',
        layout: 'auto',
        compute: { module, entryPoint: 'orthogonalize' },
      }),
      device.createComputePipelineAsync({
        label: 'tangent frame status clear pipeline',
        layout: 'auto',
        compute: { module: clearModule, entryPoint: 'clearStatus' },
      }),
      module.getCompilationInfo(),
      clearModule.getCompilationInfo(),
    ]);
    const shaderErrors = [...moduleInfo.messages, ...clearInfo.messages]
      .filter((message) => message.type === 'error')
      .map((message) => message.message);
    if (shaderErrors.length > 0) throw new GltfTangentFrameError('WGSL tangent frame compilation failed: ' + shaderErrors.join('; '));
    if (loss.lost) throw new GltfTangentFrameError('GPU device was lost during tangent frame setup');

    const bind = scopedSync(device, () => {
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: normalBuffer } },
          { binding: 1, resource: { buffer: tangentBuffer } },
          { binding: 2, resource: { buffer: output } },
          { binding: 3, resource: { buffer: status } },
          { binding: 4, resource: { buffer: params } },
        ],
      });
      const clearBindGroup = device.createBindGroup({
        layout: clearPipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: status } }],
      });
      return { bindGroup, clearBindGroup };
    });
    const { bindGroup, clearBindGroup } = bind.value;
    checkScopes(await bind.errors);
    if (loss.lost) throw new GltfTangentFrameError('GPU device was lost during tangent frame setup');

    let disposed = false;
    const assertActive = () => {
      if (disposed) throw new GltfTangentFrameError('tangent frame helper is disposed');
      if (loss.lost) throw new GltfTangentFrameError('GPU device is lost');
    };
    return Object.freeze({
      vertexCount,
      tangentsBuffer: output,
      statusBuffer: status,
      encode(encoder: GPUCommandEncoder): void {
        assertActive();
        if (!encoder || typeof encoder !== 'object') throw new GltfTangentFrameError('encoder must be a GPUCommandEncoder');
        const clear = encoder.beginComputePass({ label: 'clear tangent frame status' });
        clear.setPipeline(clearPipeline);
        clear.setBindGroup(0, clearBindGroup);
        clear.dispatchWorkgroups(1);
        clear.end();
        const pass = encoder.beginComputePass({ label: 'Gram–Schmidt tangent frame' });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(groups);
        pass.end();
      },
      copyStatus(encoder: GPUCommandEncoder, destination: GPUBuffer, destinationOffset = 0): void {
        assertActive();
        if (!Number.isSafeInteger(destinationOffset) || destinationOffset < 0 || destinationOffset % 4 !== 0) {
          throw new GltfTangentFrameError('status destinationOffset must be a non-negative multiple of four');
        }
        encoder.copyBufferToBuffer(status, 0, destination, destinationOffset, 4);
      },
      dispose(): void {
        if (disposed) return;
        disposed = true;
        for (const buffer of owned) buffer.destroy();
      },
    });
  } catch (error) {
    for (const buffer of owned) {
      try { buffer.destroy(); } catch { /* Keep setup error. */ }
    }
    if (error instanceof GltfTangentFrameError) throw error;
    throw new GltfTangentFrameError(error instanceof Error ? error.message : String(error));
  }
}
