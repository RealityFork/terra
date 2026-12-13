/**
 * GPU cluster culling plus index-range compaction for one opaque
 * primitive/material/instance.
 *
 * The cluster order in the compacted index buffer is nondeterministic because
 * invocations reserve ranges with atomicAdd. The order inside each original
 * index range is preserved. Output capacity defaults to the complete source
 * index count, which is the validated worst case. The shader also guards
 * capacity and raises an overflow flag; its finalize pass emits a zero draw on
 * overflow so it never silently renders a truncated index list.
 *
 * Encoding resets counters, dispatches cluster cull/copy, then dispatches a
 * separate finalize pass. The pass boundary is the global synchronization point;
 * no workgroupBarrier is used to synchronize independent workgroups.
 */

import {
  CLUSTER_CULL_INPUT_STRIDE_BYTES,
  DRAW_INDEXED_INDIRECT_STRIDE_BYTES,
  packClusterCullInputs,
  packFrustumPlanes,
  type ClusterCullInput,
  type FrustumPlane,
} from './cluster-cull-gpu.ts';

export interface CompactIndexLayout {
  readonly sourceIndexCount: number;
  readonly outputCapacityIndexCount: number;
  readonly clusterCount: number;
  /** Already packed conservative f32 cluster records, 32 bytes per cluster. */
  readonly clusterBytes: Uint8Array<ArrayBuffer>;
  /** Already packed f32 frustum planes, six vec4 values. */
  readonly frustumBytes: Uint8Array<ArrayBuffer>;
}

export class ClusterIndexCompactionError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ClusterIndexCompactionError';
  }
}

export interface CpuCompactReference {
  /** Source cluster IDs selected from the already-packed f32 bounds. */
  readonly visibleClusterIndices: readonly number[];
  /** Exact source index groups concatenated in cluster order. */
  readonly compactedIndices: Uint32Array;
}

/**
 * CPU oracle using the same f32-packed inputs as the GPU. It uses a slightly
 * larger arithmetic margin, making it conservative around plane contact.
 * This is diagnostic/reference code, not the runtime culling path.
 */
export function buildCpuCompactReference(
  sourceIndices: Uint32Array,
  layout: CompactIndexLayout,
): CpuCompactReference {
  if (sourceIndices.length !== layout.sourceIndexCount) {
    throw new ClusterIndexCompactionError('source index count does not match prepared layout');
  }
  const clusterView = new DataView(layout.clusterBytes.buffer, layout.clusterBytes.byteOffset, layout.clusterBytes.byteLength);
  const planeView = new DataView(layout.frustumBytes.buffer, layout.frustumBytes.byteOffset, layout.frustumBytes.byteLength);
  const visibleClusterIndices: number[] = [];
  let visibleIndexCount = 0;

  for (let clusterIndex = 0; clusterIndex < layout.clusterCount; clusterIndex += 1) {
    const base = clusterIndex * CLUSTER_CULL_INPUT_STRIDE_BYTES;
    const centerX = clusterView.getFloat32(base, true);
    const centerY = clusterView.getFloat32(base + 4, true);
    const centerZ = clusterView.getFloat32(base + 8, true);
    const radius = clusterView.getFloat32(base + 12, true);
    let visible = true;
    for (let planeIndex = 0; planeIndex < 6; planeIndex += 1) {
      const planeBase = planeIndex * 16;
      const nx = planeView.getFloat32(planeBase, true);
      const ny = planeView.getFloat32(planeBase + 4, true);
      const nz = planeView.getFloat32(planeBase + 8, true);
      const d = planeView.getFloat32(planeBase + 12, true);
      const signedDistance = nx * centerX + ny * centerY + nz * centerZ + d;
      const planeRadius = radius * Math.hypot(nx, ny, nz);
      const magnitude = Math.abs(nx * centerX) + Math.abs(ny * centerY) +
        Math.abs(nz * centerZ) + Math.abs(d) + planeRadius + 1;
      if (signedDistance < -planeRadius - magnitude * 0.000002) {
        visible = false;
        break;
      }
    }
    if (visible) {
      visibleClusterIndices.push(clusterIndex);
      visibleIndexCount += clusterView.getUint32(base + 20, true);
    }
  }

  const compactedIndices = new Uint32Array(visibleIndexCount);
  let destination = 0;
  for (const clusterIndex of visibleClusterIndices) {
    const base = clusterIndex * CLUSTER_CULL_INPUT_STRIDE_BYTES;
    const firstIndex = clusterView.getUint32(base + 16, true);
    const indexCount = clusterView.getUint32(base + 20, true);
    compactedIndices.set(sourceIndices.subarray(firstIndex, firstIndex + indexCount), destination);
    destination += indexCount;
  }
  return Object.freeze({
    visibleClusterIndices: Object.freeze(visibleClusterIndices),
    compactedIndices,
  });
}

/**
 * Validate a complete primitive partition and prepare GPU payloads.
 * Each cluster range must be contiguous and together cover the source buffer.
 */
export function prepareCompactIndexLayout(
  sourceIndices: Uint32Array,
  clusters: readonly ClusterCullInput[],
  planes: readonly FrustumPlane[],
  outputCapacityIndexCount = sourceIndices.length,
): CompactIndexLayout {
  if (!(sourceIndices instanceof Uint32Array) || sourceIndices.length === 0 || sourceIndices.length % 3 !== 0) {
    throw new ClusterIndexCompactionError('sourceIndices must be a non-empty Uint32Array of triangle indices');
  }
  if (sourceIndices.length > 0xffffffff) {
    throw new ClusterIndexCompactionError('source index count exceeds the u32 indirect command limit');
  }
  if (!Array.isArray(clusters) || clusters.length === 0) {
    throw new ClusterIndexCompactionError('clusters must be a non-empty array');
  }
  if (!Number.isSafeInteger(outputCapacityIndexCount) ||
      outputCapacityIndexCount < sourceIndices.length ||
      outputCapacityIndexCount > 0xffffffff) {
    throw new ClusterIndexCompactionError('output capacity must cover the full source index count and fit u32');
  }

  let expectedFirstIndex = 0;
  for (let clusterIndex = 0; clusterIndex < clusters.length; clusterIndex += 1) {
    const cluster = clusters[clusterIndex];
    if (!cluster || cluster.firstIndex !== expectedFirstIndex) {
      throw new ClusterIndexCompactionError('cluster ranges must be ordered, contiguous, and non-overlapping');
    }
    if (!Number.isSafeInteger(cluster.indexCount) || cluster.indexCount <= 0 || cluster.indexCount % 3 !== 0) {
      throw new ClusterIndexCompactionError('cluster indexCount must be a positive multiple of three');
    }
    expectedFirstIndex += cluster.indexCount;
    if (expectedFirstIndex > sourceIndices.length) {
      throw new ClusterIndexCompactionError('cluster range exceeds the source index buffer');
    }
  }
  if (expectedFirstIndex !== sourceIndices.length) {
    throw new ClusterIndexCompactionError('cluster ranges must cover every source index exactly');
  }

  const clusterBytes = packClusterCullInputs(clusters);
  const frustumBytes = packFrustumPlanes(planes);
  if (clusterBytes.byteLength !== clusters.length * CLUSTER_CULL_INPUT_STRIDE_BYTES) {
    throw new ClusterIndexCompactionError('cluster payload length is inconsistent');
  }
  return Object.freeze({
    sourceIndexCount: sourceIndices.length,
    outputCapacityIndexCount,
    clusterCount: clusters.length,
    clusterBytes,
    frustumBytes,
  });
}

export const CLUSTER_INDEX_COMPACTION_WGSL = `
struct ClusterInput {
  centerRadius: vec4<f32>,
  draw: vec4<u32>,
};

struct InputClusters {
  values: array<ClusterInput>,
};

struct Frustum {
  planes: array<vec4<f32>, 6>,
};

struct DrawIndexedIndirectArgs {
  indexCount: u32,
  instanceCount: u32,
  firstIndex: u32,
  baseVertex: i32,
  firstInstance: u32,
};

struct OutputCommands {
  values: array<DrawIndexedIndirectArgs>,
};

@group(0) @binding(0) var<storage, read> clusters: InputClusters;
@group(0) @binding(1) var<uniform> frustum: Frustum;
@group(0) @binding(2) var<storage, read> sourceIndices: array<u32>;
@group(0) @binding(3) var<storage, read_write> compactIndices: array<u32>;
@group(0) @binding(4) var<storage, read_write> compactCount: atomic<u32>;
@group(0) @binding(5) var<storage, read_write> overflowFlag: atomic<u32>;

@compute @workgroup_size(64)
fn compactVisibleClusters(@builtin(global_invocation_id) invocation: vec3<u32>) {
  let clusterIndex = invocation.x;
  if (clusterIndex >= arrayLength(&clusters.values)) {
    return;
  }

  let source = clusters.values[clusterIndex];
  let center = source.centerRadius.xyz;
  let radius = source.centerRadius.w;
  var visible = true;

  for (var planeIndex = 0u; planeIndex < 6u; planeIndex = planeIndex + 1u) {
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

  if (!visible) {
    return;
  }

  let destinationBase = atomicAdd(&compactCount, source.draw.y);
  let capacity = arrayLength(&compactIndices);
  if (destinationBase > capacity || source.draw.y > capacity - min(destinationBase, capacity)) {
    atomicStore(&overflowFlag, 1u);
    return;
  }
  for (var localIndex = 0u; localIndex < source.draw.y; localIndex = localIndex + 1u) {
    compactIndices[destinationBase + localIndex] = sourceIndices[source.draw.x + localIndex];
  }
}
`;

export const CLUSTER_INDEX_COMPACTION_FINALIZE_WGSL = `
struct DrawIndexedIndirectArgs {
  indexCount: u32,
  instanceCount: u32,
  firstIndex: u32,
  baseVertex: i32,
  firstInstance: u32,
};

struct OutputCommands {
  values: array<DrawIndexedIndirectArgs>,
};

@group(0) @binding(0) var<storage, read> compactIndices: array<u32>;
@group(0) @binding(1) var<storage, read_write> compactCount: atomic<u32>;
@group(0) @binding(2) var<storage, read_write> overflowFlag: atomic<u32>;
@group(0) @binding(3) var<storage, read_write> commands: OutputCommands;

@compute @workgroup_size(1)
fn finalizeCommand() {
  let count = atomicLoad(&compactCount);
  let overflowed = atomicLoad(&overflowFlag) != 0u || count > arrayLength(&compactIndices);
  commands.values[0].indexCount = select(count, 0u, overflowed);
  commands.values[0].instanceCount = select(1u, 0u, overflowed || count == 0u);
  commands.values[0].firstIndex = 0u;
  commands.values[0].baseVertex = 0;
  commands.values[0].firstInstance = 0u;
}
`;

export interface ClusterIndexCompactionResources {
  readonly compactIndexBuffer: GPUBuffer;
  /** STORAGE | INDIRECT | COPY_SRC; one 20-byte DrawIndexedIndirectArgs. */
  readonly indirectBuffer: GPUBuffer;
  readonly overflowBuffer: GPUBuffer;
  readonly clusterCount: number;
  readonly outputCapacityIndexCount: number;
  setFrustum(planes: readonly FrustumPlane[]): void;
  /** Reset → cull/reserve/copy → globally ordered finalize dispatch. */
  encode(encoder: GPUCommandEncoder): void;
  destroy(): void;
}

function makeBuffer(
  device: GPUDevice,
  size: number,
  usage: GPUBufferUsageFlags,
  label: string,
): GPUBuffer {
  return device.createBuffer({ size, usage, label });
}

/** Allocate compaction buffers and compute pipelines for one indexed primitive. */
export async function createClusterIndexCompactionResources(
  device: GPUDevice,
  sourceIndices: Uint32Array,
  clusters: readonly ClusterCullInput[],
  initialPlanes: readonly FrustumPlane[],
  outputCapacityIndexCount = sourceIndices.length,
): Promise<ClusterIndexCompactionResources> {
  const layout = prepareCompactIndexLayout(sourceIndices, clusters, initialPlanes, outputCapacityIndexCount);
  const sourceBytes = sourceIndices.byteLength;
  const compactBytes = layout.outputCapacityIndexCount * Uint32Array.BYTES_PER_ELEMENT;
  const commandBytes = DRAW_INDEXED_INDIRECT_STRIDE_BYTES;
  const maxStorage = device.limits.maxStorageBufferBindingSize;
  const maxBuffer = device.limits.maxBufferSize;
  if (layout.clusterBytes.byteLength > maxStorage || sourceBytes > maxStorage ||
      compactBytes > maxStorage || commandBytes > maxStorage) {
    throw new ClusterIndexCompactionError('compaction storage buffers exceed maxStorageBufferBindingSize');
  }
  if (sourceBytes > maxBuffer || compactBytes > maxBuffer) {
    throw new ClusterIndexCompactionError('compaction buffers exceed maxBufferSize');
  }
  if (Math.ceil(layout.clusterCount / 64) > device.limits.maxComputeWorkgroupsPerDimension) {
    throw new ClusterIndexCompactionError('cluster count exceeds maxComputeWorkgroupsPerDimension');
  }

  let clusterBuffer: GPUBuffer | undefined;
  let planeBuffer: GPUBuffer | undefined;
  let sourceIndexBuffer: GPUBuffer | undefined;
  let compactIndexBuffer: GPUBuffer | undefined;
  let counterBuffer: GPUBuffer | undefined;
  let overflowBuffer: GPUBuffer | undefined;
  let indirectBuffer: GPUBuffer | undefined;
  const sourceIndexSnapshot = new Uint32Array(sourceIndices.length);
  sourceIndexSnapshot.set(sourceIndices);
  let clusterBindGroup: GPUBindGroup | undefined;
  let finalizeBindGroup: GPUBindGroup | undefined;
  let validationScopeOpen = false;

  device.pushErrorScope('validation');
  validationScopeOpen = true;
  try {
    clusterBuffer = makeBuffer(device, layout.clusterBytes.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, 'compaction cluster records');
    planeBuffer = makeBuffer(device, layout.frustumBytes.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 'compaction frustum');
    sourceIndexBuffer = makeBuffer(device, sourceBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, 'compaction source indices');
    compactIndexBuffer = makeBuffer(device, compactBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.INDEX | GPUBufferUsage.COPY_SRC, 'compacted indexed geometry');
    counterBuffer = makeBuffer(device, 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, 'compaction atomic index count');
    overflowBuffer = makeBuffer(device, 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, 'compaction overflow flag');
    indirectBuffer = makeBuffer(device, commandBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC, 'single compact drawIndexedIndirect command');
    device.queue.writeBuffer(clusterBuffer, 0, layout.clusterBytes);
    device.queue.writeBuffer(planeBuffer, 0, layout.frustumBytes);
    device.queue.writeBuffer(sourceIndexBuffer, 0, sourceIndexSnapshot);

    const clusterModule = device.createShaderModule({ label: 'Terra cluster index compaction WGSL', code: CLUSTER_INDEX_COMPACTION_WGSL });
    const clusterPipeline = device.createComputePipeline({
      label: 'Terra sphere cull and visible range compaction',
      layout: 'auto',
      compute: { module: clusterModule, entryPoint: 'compactVisibleClusters' },
    });
    clusterBindGroup = device.createBindGroup({
      label: 'Terra cluster compaction inputs and outputs',
      layout: clusterPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: clusterBuffer } },
        { binding: 1, resource: { buffer: planeBuffer } },
        { binding: 2, resource: { buffer: sourceIndexBuffer } },
        { binding: 3, resource: { buffer: compactIndexBuffer } },
        { binding: 4, resource: { buffer: counterBuffer } },
        { binding: 5, resource: { buffer: overflowBuffer } },
      ],
    });

    const finalizeModule = device.createShaderModule({ label: 'Terra compact draw finalize WGSL', code: CLUSTER_INDEX_COMPACTION_FINALIZE_WGSL });
    const finalizePipeline = device.createComputePipeline({
      label: 'Terra finalize compact draw command',
      layout: 'auto',
      compute: { module: finalizeModule, entryPoint: 'finalizeCommand' },
    });
    finalizeBindGroup = device.createBindGroup({
      label: 'Terra compact draw finalize bindings',
      layout: finalizePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: compactIndexBuffer } },
        { binding: 1, resource: { buffer: counterBuffer } },
        { binding: 2, resource: { buffer: overflowBuffer } },
        { binding: 3, resource: { buffer: indirectBuffer } },
      ],
    });

    const validation = await device.popErrorScope();
    validationScopeOpen = false;
    if (validation) throw new Error('WebGPU validation failed creating compaction: ' + validation.message);

    let destroyed = false;
    return {
      compactIndexBuffer,
      indirectBuffer,
      overflowBuffer,
      clusterCount: layout.clusterCount,
      outputCapacityIndexCount: layout.outputCapacityIndexCount,
      setFrustum(planes) {
        if (destroyed) throw new Error('compaction resources have been destroyed');
        const bytes = packFrustumPlanes(planes);
        device.queue.writeBuffer(planeBuffer!, 0, bytes);
      },
      encode(encoder) {
        if (destroyed) throw new Error('compaction resources have been destroyed');
        encoder.clearBuffer(counterBuffer!);
        encoder.clearBuffer(overflowBuffer!);
        const compactPass = encoder.beginComputePass({ label: 'cull and compact visible cluster ranges' });
        compactPass.setPipeline(clusterPipeline);
        compactPass.setBindGroup(0, clusterBindGroup!);
        compactPass.dispatchWorkgroups(Math.ceil(layout.clusterCount / 64));
        compactPass.end();
        const finalizePass = encoder.beginComputePass({ label: 'finalize one compact indirect draw' });
        finalizePass.setPipeline(finalizePipeline);
        finalizePass.setBindGroup(0, finalizeBindGroup!);
        finalizePass.dispatchWorkgroups(1);
        finalizePass.end();
      },
      destroy() {
        if (destroyed) return;
        destroyed = true;
        clusterBuffer!.destroy();
        planeBuffer!.destroy();
        sourceIndexBuffer!.destroy();
        compactIndexBuffer!.destroy();
        counterBuffer!.destroy();
        overflowBuffer!.destroy();
        indirectBuffer!.destroy();
      },
    };
  } catch (error) {
    if (validationScopeOpen) await device.popErrorScope();
    clusterBuffer?.destroy();
    planeBuffer?.destroy();
    sourceIndexBuffer?.destroy();
    compactIndexBuffer?.destroy();
    counterBuffer?.destroy();
    overflowBuffer?.destroy();
    indirectBuffer?.destroy();
    throw error;
  }
}
