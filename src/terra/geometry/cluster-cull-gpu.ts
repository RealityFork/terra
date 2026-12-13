/**
 * GPU sphere-frustum culling that writes tightly packed WebGPU
 * drawIndexedIndirect argument records. This is a standalone data/rendering
 * helper; it is not wired into Terra's viewer or LOD selection.
 *
 * Input spheres are world-space. Six planes use inward-facing normalized
 * (nx, ny, nz, d) equations where inside satisfies dot(n, center) + d >= 0.
 * Packing moves the center to f32 and rounds the radius outward to preserve
 * enclosure after conversion. The shader adds a small f32 arithmetic margin.
 */

export type FrustumPlane = readonly [number, number, number, number];

export interface ClusterCullInput {
  readonly center: readonly [number, number, number];
  readonly radius: number;
  readonly firstIndex: number;
  readonly indexCount: number;
}

export const CLUSTER_CULL_INPUT_STRIDE_BYTES = 32;
export const DRAW_INDEXED_INDIRECT_STRIDE_BYTES = 20;
export const CLUSTER_CULL_WORKGROUP_SIZE = 64;
const F32_MAX = 3.4028234663852886e38;

export class ClusterCullValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ClusterCullValidationError';
  }
}

function requireFiniteFloat32(value: number, label: string): number {
  if (!Number.isFinite(value) || Math.abs(value) > F32_MAX) {
    throw new ClusterCullValidationError(`${label} must be finite and representable as float32`);
  }
  const rounded = Math.fround(value);
  if (!Number.isFinite(rounded)) {
    throw new ClusterCullValidationError(`${label} must be finite and representable as float32`);
  }
  return rounded;
}

function nextFloat32Up(value: number): number {
  if (!Number.isFinite(value) || value < 0 || value > F32_MAX) {
    throw new ClusterCullValidationError('outward radius must be a finite nonnegative float32');
  }
  let rounded = Math.fround(value);
  if (rounded < value) {
    const bits = new Uint32Array(new Float32Array([rounded]).buffer);
    bits[0] = bits[0]! + 1;
    rounded = new Float32Array(bits.buffer)[0]!;
  }
  return rounded;
}

/**
 * Pack each sphere and draw range into a 32-byte storage record:
 * vec4<f32>(center.xyz, radius), then vec4<u32>(firstIndex,indexCount,0,0).
 * firstIndex and indexCount are bounded to u32 for the GPU storage payload.
 */
export function packClusterCullInputs(clusters: readonly ClusterCullInput[]): Uint8Array<ArrayBuffer> {
  if (!Array.isArray(clusters) || clusters.length === 0) {
    throw new ClusterCullValidationError('clusters must be a non-empty array');
  }
  if (clusters.length > 0xffffffff) {
    throw new ClusterCullValidationError('cluster count exceeds u32');
  }

  const bytes: Uint8Array<ArrayBuffer> = new Uint8Array(new ArrayBuffer(clusters.length * CLUSTER_CULL_INPUT_STRIDE_BYTES));
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < clusters.length; i += 1) {
    const cluster = clusters[i];
    if (cluster === null || typeof cluster !== 'object') {
      throw new ClusterCullValidationError(`cluster ${i} must be an object`);
    }
    if (!Array.isArray(cluster.center)) {
      throw new ClusterCullValidationError(`cluster ${i} center must be a vec3 tuple`);
    }
    if (cluster.center.length !== 3) {
      throw new ClusterCullValidationError(`cluster ${i} center must contain three values`);
    }
    if (!Number.isFinite(cluster.radius) || cluster.radius < 0) {
      throw new ClusterCullValidationError(`cluster ${i} radius must be finite and nonnegative`);
    }
    if (!Number.isSafeInteger(cluster.firstIndex) || cluster.firstIndex < 0 || cluster.firstIndex > 0xffffffff) {
      throw new ClusterCullValidationError(`cluster ${i} firstIndex must be a u32 integer`);
    }
    if (!Number.isSafeInteger(cluster.indexCount) || cluster.indexCount <= 0 ||
        cluster.indexCount % 3 !== 0 || cluster.indexCount > 0xffffffff) {
      throw new ClusterCullValidationError(`cluster ${i} indexCount must be a positive u32 multiple of three`);
    }

    const roundedCenter = [
      requireFiniteFloat32(cluster.center[0]!, `cluster ${i} center.x`),
      requireFiniteFloat32(cluster.center[1]!, `cluster ${i} center.y`),
      requireFiniteFloat32(cluster.center[2]!, `cluster ${i} center.z`),
    ];
    const centerShift = Math.hypot(
      roundedCenter[0]! - cluster.center[0]!,
      roundedCenter[1]! - cluster.center[1]!,
      roundedCenter[2]! - cluster.center[2]!,
    );
    const radius = nextFloat32Up(cluster.radius + centerShift);
    const base = i * CLUSTER_CULL_INPUT_STRIDE_BYTES;
    view.setFloat32(base, roundedCenter[0]!, true);
    view.setFloat32(base + 4, roundedCenter[1]!, true);
    view.setFloat32(base + 8, roundedCenter[2]!, true);
    view.setFloat32(base + 12, radius, true);
    view.setUint32(base + 16, cluster.firstIndex, true);
    view.setUint32(base + 20, cluster.indexCount, true);
    view.setUint32(base + 24, 0, true);
    view.setUint32(base + 28, 0, true);
  }
  return bytes;
}

/**
 * Pack replacement spheres only when command layout is identical to the
 * original cluster set. Validation and packing finish before a caller writes
 * any bytes to the GPU, so a late invalid entry cannot partially update input.
 */
export function packClusterCullInputUpdate(
  clusters: readonly ClusterCullInput[],
  expectedLayout: readonly Pick<ClusterCullInput, 'firstIndex' | 'indexCount'>[],
): Uint8Array<ArrayBuffer> {
  if (!Array.isArray(clusters) || !Array.isArray(expectedLayout) || clusters.length !== expectedLayout.length) {
    throw new ClusterCullValidationError('updated cluster count must match the original draw layout');
  }
  const bytes = packClusterCullInputs(clusters);
  for (let index = 0; index < expectedLayout.length; index += 1) {
    const expected = expectedLayout[index];
    const actual = clusters[index];
    if (expected === undefined || actual === undefined ||
        actual.firstIndex !== expected.firstIndex || actual.indexCount !== expected.indexCount) {
      throw new ClusterCullValidationError('cluster update must preserve firstIndex/indexCount at command ' + index);
    }
  }
  return bytes;
}

/** Validate normalized inward planes and pack six vec4<f32> values (96 bytes). */
export function packFrustumPlanes(planes: readonly FrustumPlane[]): Uint8Array<ArrayBuffer> {
  if (!Array.isArray(planes) || planes.length !== 6) {
    throw new ClusterCullValidationError('frustum must contain exactly six planes');
  }
  const bytes: Uint8Array<ArrayBuffer> = new Uint8Array(new ArrayBuffer(6 * 16));
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < 6; i += 1) {
    const plane = planes[i];
    if (!Array.isArray(plane)) {
      throw new ClusterCullValidationError(`frustum plane ${i} must be a vec4 tuple`);
    }
    if (plane.length !== 4) {
      throw new ClusterCullValidationError(`frustum plane ${i} must contain four values`);
    }
    const packed = [
      requireFiniteFloat32(plane[0]!, `frustum plane ${i}.x`),
      requireFiniteFloat32(plane[1]!, `frustum plane ${i}.y`),
      requireFiniteFloat32(plane[2]!, `frustum plane ${i}.z`),
      requireFiniteFloat32(plane[3]!, `frustum plane ${i}.d`),
    ];
    const normalLength = Math.hypot(packed[0]!, packed[1]!, packed[2]!);
    if (Math.abs(normalLength - 1) > 1e-3) {
      throw new ClusterCullValidationError(`frustum plane ${i} normal must be normalized`);
    }
    for (let component = 0; component < 4; component += 1) {
      view.setFloat32(i * 16 + component * 4, packed[component]!, true);
    }
  }
  return bytes;
}

/** WGSL compute program. Plane contact and a small f32 margin remain visible. */
export const CLUSTER_CULL_WGSL = `
struct ClusterInput {
  centerRadius: vec4<f32>,
  draw: vec4<u32>,
};

struct DrawIndexedIndirectArgs {
  indexCount: u32,
  instanceCount: u32,
  firstIndex: u32,
  baseVertex: i32,
  firstInstance: u32,
};

struct InputClusters {
  values: array<ClusterInput>,
};

struct OutputCommands {
  values: array<DrawIndexedIndirectArgs>,
};

struct Frustum {
  planes: array<vec4<f32>, 6>,
};

@group(0) @binding(0) var<storage, read> clusters: InputClusters;
@group(0) @binding(1) var<uniform> frustum: Frustum;
@group(0) @binding(2) var<storage, read_write> commands: OutputCommands;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) invocation: vec3<u32>) {
  let index = invocation.x;
  if (index >= arrayLength(&clusters.values)) {
    return;
  }

  let source = clusters.values[index];
  let center = source.centerRadius.xyz;
  let radius = source.centerRadius.w;
  var visible = true;

  for (var planeIndex = 0u; planeIndex < 6u; planeIndex += 1u) {
    let plane = frustum.planes[planeIndex];
    let signedDistance = dot(plane.xyz, center) + plane.w;
    let planeRadius = radius * length(plane.xyz);
    let magnitude = abs(plane.x * center.x) + abs(plane.y * center.y) +
      abs(plane.z * center.z) + abs(plane.w) + planeRadius + 1.0;
    let margin = magnitude * 0.000001;
    if (signedDistance < -planeRadius - margin) {
      visible = false;
      break;
    }
  }

  commands.values[index].indexCount = source.draw.y;
  commands.values[index].instanceCount = select(0u, 1u, visible);
  commands.values[index].firstIndex = source.draw.x;
  commands.values[index].baseVertex = 0;
  commands.values[index].firstInstance = 0u;
}
`;

export interface ClusterCullGpuResources {
  readonly inputBuffer: GPUBuffer;
  readonly frustumBuffer: GPUBuffer;
  /** STORAGE | INDIRECT | COPY_SRC, five u32 values per cluster. */
  readonly indirectBuffer: GPUBuffer;
  readonly clusterCount: number;
  setFrustum(planes: readonly FrustumPlane[]): void;
  /**
   * Queue replacement sphere records without reallocating buffers. Cluster count,
   * order, firstIndex, and indexCount must match creation-time values. Call before
   * encoding the next cull dispatch; queue ordering makes the write visible to
   * subsequently submitted command buffers.
   */
  updateClusters(clusters: readonly ClusterCullInput[]): void;
  encode(encoder: GPUCommandEncoder): void;
  destroy(): void;
}

/**
 * Create GPU buffers/pipeline/bind group and encode a compute dispatch into a
 * caller-owned command encoder. The caller owns the device and encoder.
 */
export async function createClusterCullGpuResources(
  device: GPUDevice,
  clusters: readonly ClusterCullInput[],
  initialPlanes: readonly FrustumPlane[],
): Promise<ClusterCullGpuResources> {
  const inputBytes = packClusterCullInputs(clusters);
  const planeBytes = packFrustumPlanes(initialPlanes);
  const count = clusters.length;
  const drawLayout = Object.freeze(clusters.map(({ firstIndex, indexCount }) => Object.freeze({ firstIndex, indexCount })));
  const commandByteLength = count * DRAW_INDEXED_INDIRECT_STRIDE_BYTES;
  const maxStorage = device.limits.maxStorageBufferBindingSize;
  const maxWorkgroups = device.limits.maxComputeWorkgroupsPerDimension;
  if (inputBytes.byteLength > maxStorage || commandByteLength > maxStorage) {
    throw new ClusterCullValidationError('cluster buffers exceed maxStorageBufferBindingSize');
  }
  if (Math.ceil(count / CLUSTER_CULL_WORKGROUP_SIZE) > maxWorkgroups) {
    throw new ClusterCullValidationError('cluster count exceeds maxComputeWorkgroupsPerDimension');
  }

  let inputBuffer: GPUBuffer | undefined;
  let frustumBuffer: GPUBuffer | undefined;
  let indirectBuffer: GPUBuffer | undefined;
  let validationScopeOpen = true;
  device.pushErrorScope('validation');
  try {
    inputBuffer = device.createBuffer({
      label: 'Terra cluster cull inputs',
      size: inputBytes.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    frustumBuffer = device.createBuffer({
      label: 'Terra cull frustum planes',
      size: planeBytes.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    indirectBuffer = device.createBuffer({
      label: 'Terra cull indexed indirect commands',
      size: commandByteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC,
    });
    device.queue.writeBuffer(inputBuffer, 0, inputBytes);
    device.queue.writeBuffer(frustumBuffer, 0, planeBytes);

    const module = device.createShaderModule({ label: 'Terra cluster cull WGSL', code: CLUSTER_CULL_WGSL });
    const pipeline = device.createComputePipeline({
      label: 'Terra cluster sphere frustum culling',
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    const bindGroup = device.createBindGroup({
      label: 'Terra cluster cull bindings',
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: inputBuffer } },
        { binding: 1, resource: { buffer: frustumBuffer } },
        { binding: 2, resource: { buffer: indirectBuffer } },
      ],
    });
    const validationError = await device.popErrorScope();
    validationScopeOpen = false;
    if (validationError) throw new Error(`WebGPU validation failed creating culling resources: ${validationError.message}`);

    let destroyed = false;
    return {
      inputBuffer,
      frustumBuffer,
      indirectBuffer,
      clusterCount: count,
      setFrustum(planes) {
        if (destroyed) throw new Error('cluster culling resources are destroyed');
        const bytes = packFrustumPlanes(planes);
        device.queue.writeBuffer(frustumBuffer!, 0, bytes);
      },
      updateClusters(nextClusters) {
        if (destroyed) throw new Error('cluster culling resources are destroyed');
        const bytes = packClusterCullInputUpdate(nextClusters, drawLayout);
        device.queue.writeBuffer(inputBuffer!, 0, bytes);
      },
      encode(encoder) {
        if (destroyed) throw new Error('cluster culling resources are destroyed');
        const pass = encoder.beginComputePass({ label: 'Terra cluster frustum cull' });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(Math.ceil(count / CLUSTER_CULL_WORKGROUP_SIZE));
        pass.end();
      },
      destroy() {
        if (destroyed) return;
        destroyed = true;
        inputBuffer!.destroy();
        frustumBuffer!.destroy();
        indirectBuffer!.destroy();
      },
    };
  } catch (error) {
    const validationError = validationScopeOpen ? await device.popErrorScope() : null;
    inputBuffer?.destroy();
    frustumBuffer?.destroy();
    indirectBuffer?.destroy();
    if (validationError) {
      throw new Error(`WebGPU validation failed creating culling resources: ${validationError.message}`);
    }
    throw error;
  }
}
