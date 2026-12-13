/**
 * Experimental cluster index compaction: one 64-lane workgroup per cluster.
 * Lane zero performs the sphere test and one atomic range reservation, then
 * all lanes cooperate on the range copy. The baseline compactor remains
 * available separately.
 *
 * Output order across clusters is unspecified because reservations are atomic;
 * source index order within each cluster range is preserved. Intended only for
 * one opaque primitive/material/instance. Not a LOD or multi-draw system.
 */

import {
  CLUSTER_INDEX_COMPACTION_FINALIZE_WGSL,
  ClusterIndexCompactionError,
  prepareCompactIndexLayout,
  type CompactIndexLayout,
} from './cluster-index-compaction.ts';
import {
  DRAW_INDEXED_INDIRECT_STRIDE_BYTES,
  packFrustumPlanes,
  type ClusterCullInput,
  type FrustumPlane,
} from './cluster-cull-gpu.ts';

export const CLUSTER_INDEX_COMPACTION_WORKGROUP_SIZE = 64;

export const CLUSTER_INDEX_COMPACTION_WORKGROUP_WGSL = `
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

@group(0) @binding(0) var<storage, read> clusters: InputClusters;
@group(0) @binding(1) var<uniform> frustum: Frustum;
@group(0) @binding(2) var<storage, read> sourceIndices: array<u32>;
@group(0) @binding(3) var<storage, read_write> compactIndices: array<u32>;
@group(0) @binding(4) var<storage, read_write> compactCount: atomic<u32>;
@group(0) @binding(5) var<storage, read_write> overflowFlag: atomic<u32>;

var<workgroup> groupVisible: u32;
var<workgroup> destinationBase: u32;

fn sphereIntersectsFrustum(center: vec3<f32>, radius: f32) -> bool {
  for (var planeIndex = 0u; planeIndex < 6u; planeIndex = planeIndex + 1u) {
    let plane = frustum.planes[planeIndex];
    let signedDistance = dot(plane.xyz, center) + plane.w;
    let planeRadius = radius * length(plane.xyz);
    let magnitude = abs(plane.x * center.x) + abs(plane.y * center.y) +
      abs(plane.z * center.z) + abs(plane.w) + planeRadius + 1.0;
    let margin = magnitude * 0.000001;
    if (signedDistance < -planeRadius - margin) {
      return false;
    }
  }
  return true;
}

@compute @workgroup_size(64)
fn compactCluster(
  @builtin(workgroup_id) workgroup: vec3<u32>,
  @builtin(local_invocation_index) lane: u32,
) {
  let source = clusters.values[workgroup.x];
  if (lane == 0u) {
    if (sphereIntersectsFrustum(source.centerRadius.xyz, source.centerRadius.w)) {
      let reservedBase = atomicAdd(&compactCount, source.draw.y);
      let capacity = arrayLength(&compactIndices);
      if (reservedBase > capacity ||
          source.draw.y > capacity - min(reservedBase, capacity)) {
        atomicStore(&overflowFlag, 1u);
        groupVisible = 0u;
        destinationBase = 0u;
      } else {
        groupVisible = 1u;
        destinationBase = reservedBase;
      }
    } else {
      groupVisible = 0u;
      destinationBase = 0u;
    }
  }

  // All invocations in this workgroup reach the barrier before any early return.
  workgroupBarrier();

  if (groupVisible == 0u) {
    return;
  }

  let indexCount = source.draw.y;
  for (var localIndex = lane; localIndex < indexCount; localIndex = localIndex + 64u) {
    compactIndices[destinationBase + localIndex] = sourceIndices[source.draw.x + localIndex];
  }
}
`;

export interface WorkgroupCompactionTimestamps {
  readonly querySet: GPUQuerySet;
  readonly queryBase: number;
}

export interface ClusterIndexWorkgroupCompactionResources {
  readonly compactIndexBuffer: GPUBuffer;
  /** STORAGE | INDIRECT | COPY_SRC; one 20-byte DrawIndexedIndirectArgs. */
  readonly indirectBuffer: GPUBuffer;
  readonly overflowBuffer: GPUBuffer;
  readonly clusterCount: number;
  readonly outputCapacityIndexCount: number;
  setFrustum(planes: readonly FrustumPlane[]): void;
  /** Reset → one-workgroup-per-cluster cull/copy → finalize pass. */
  encode(encoder: GPUCommandEncoder, timestamps?: WorkgroupCompactionTimestamps): void;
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

export function validateClusterWorkgroupDispatchCount(
  clusterCount: number,
  maxComputeWorkgroupsPerDimension: number,
): void {
  if (!Number.isSafeInteger(clusterCount) || clusterCount <= 0 ||
      !Number.isSafeInteger(maxComputeWorkgroupsPerDimension) || maxComputeWorkgroupsPerDimension <= 0) {
    throw new ClusterIndexCompactionError('cluster count and workgroup limit must be positive safe integers');
  }
  if (clusterCount > maxComputeWorkgroupsPerDimension) {
    throw new ClusterIndexCompactionError('cluster count exceeds maxComputeWorkgroupsPerDimension');
  }
}

function validateDeviceLimits(device: GPUDevice, layout: CompactIndexLayout): void {
  const storageLimit = device.limits.maxStorageBufferBindingSize;
  const bufferLimit = device.limits.maxBufferSize;
  if (layout.clusterBytes.byteLength === 0 || layout.sourceIndexCount === 0 ||
      layout.outputCapacityIndexCount === 0) {
    throw new ClusterIndexCompactionError('workgroup compaction requires non-empty cluster and index storage');
  }
  if (layout.clusterBytes.byteLength > storageLimit ||
      layout.sourceIndexCount * Uint32Array.BYTES_PER_ELEMENT > storageLimit ||
      layout.outputCapacityIndexCount * Uint32Array.BYTES_PER_ELEMENT > storageLimit ||
      DRAW_INDEXED_INDIRECT_STRIDE_BYTES > storageLimit) {
    throw new ClusterIndexCompactionError('workgroup compaction storage exceeds maxStorageBufferBindingSize');
  }
  if (layout.sourceIndexCount * Uint32Array.BYTES_PER_ELEMENT > bufferLimit ||
      layout.outputCapacityIndexCount * Uint32Array.BYTES_PER_ELEMENT > bufferLimit) {
    throw new ClusterIndexCompactionError('workgroup compaction buffers exceed maxBufferSize');
  }
  // This path dispatches exactly one workgroup for every cluster.
  validateClusterWorkgroupDispatchCount(
    layout.clusterCount,
    device.limits.maxComputeWorkgroupsPerDimension,
  );
}

/** Create the experimental 64-lane-per-cluster cull/copy resources. */
export async function createClusterIndexWorkgroupCompactionResources(
  device: GPUDevice,
  sourceIndices: Uint32Array,
  clusters: readonly ClusterCullInput[],
  initialPlanes: readonly FrustumPlane[],
  outputCapacityIndexCount = sourceIndices.length,
): Promise<ClusterIndexWorkgroupCompactionResources> {
  const layout = prepareCompactIndexLayout(sourceIndices, clusters, initialPlanes, outputCapacityIndexCount);
  validateDeviceLimits(device, layout);
  const sourceBytes = layout.sourceIndexCount * Uint32Array.BYTES_PER_ELEMENT;
  const compactBytes = layout.outputCapacityIndexCount * Uint32Array.BYTES_PER_ELEMENT;
  const commandBytes = DRAW_INDEXED_INDIRECT_STRIDE_BYTES;

  let clusterBuffer: GPUBuffer | undefined;
  let planeBuffer: GPUBuffer | undefined;
  let sourceBuffer: GPUBuffer | undefined;
  let compactBuffer: GPUBuffer | undefined;
  let countBuffer: GPUBuffer | undefined;
  let overflowBuffer: GPUBuffer | undefined;
  let indirectBuffer: GPUBuffer | undefined;
  let validationScopeOpen = true;
  device.pushErrorScope('validation');
  try {
    clusterBuffer = makeBuffer(
      device,
      layout.clusterBytes.byteLength,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      'workgroup compaction cluster records',
    );
    planeBuffer = makeBuffer(
      device,
      layout.frustumBytes.byteLength,
      GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      'workgroup compaction frustum',
    );
    sourceBuffer = makeBuffer(
      device,
      sourceBytes,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      'workgroup compaction source indices',
    );
    compactBuffer = makeBuffer(
      device,
      compactBytes,
      GPUBufferUsage.STORAGE | GPUBufferUsage.INDEX | GPUBufferUsage.COPY_SRC,
      'workgroup compacted index output',
    );
    countBuffer = makeBuffer(
      device,
      4,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      'workgroup compaction index counter',
    );
    overflowBuffer = makeBuffer(
      device,
      4,
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      'workgroup compaction overflow flag',
    );
    indirectBuffer = makeBuffer(
      device,
      commandBytes,
      GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC,
      'workgroup compact indexed indirect command',
    );

    const sourceSnapshot = new Uint32Array(sourceIndices.length);
    sourceSnapshot.set(sourceIndices);
    device.queue.writeBuffer(clusterBuffer, 0, layout.clusterBytes);
    device.queue.writeBuffer(planeBuffer, 0, layout.frustumBytes);
    device.queue.writeBuffer(sourceBuffer, 0, sourceSnapshot);

    const cullModule = device.createShaderModule({
      label: 'Terra workgroup cluster index compaction WGSL',
      code: CLUSTER_INDEX_COMPACTION_WORKGROUP_WGSL,
    });
    const cullPipeline = device.createComputePipeline({
      label: 'Terra one workgroup per cluster cull-copy pipeline',
      layout: 'auto',
      compute: { module: cullModule, entryPoint: 'compactCluster' },
    });
    const cullGroup = device.createBindGroup({
      label: 'Terra workgroup cull-copy bindings',
      layout: cullPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: clusterBuffer } },
        { binding: 1, resource: { buffer: planeBuffer } },
        { binding: 2, resource: { buffer: sourceBuffer } },
        { binding: 3, resource: { buffer: compactBuffer } },
        { binding: 4, resource: { buffer: countBuffer } },
        { binding: 5, resource: { buffer: overflowBuffer } },
      ],
    });

    const finalizeModule = device.createShaderModule({
      label: 'Terra workgroup compact draw finalize WGSL',
      code: CLUSTER_INDEX_COMPACTION_FINALIZE_WGSL,
    });
    const finalizePipeline = device.createComputePipeline({
      label: 'Terra workgroup finalize compact command',
      layout: 'auto',
      compute: { module: finalizeModule, entryPoint: 'finalizeCommand' },
    });
    const finalizeGroup = device.createBindGroup({
      label: 'Terra workgroup compact finalize bindings',
      layout: finalizePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: compactBuffer } },
        { binding: 1, resource: { buffer: countBuffer } },
        { binding: 2, resource: { buffer: overflowBuffer } },
        { binding: 3, resource: { buffer: indirectBuffer } },
      ],
    });

    const validation = await device.popErrorScope();
    validationScopeOpen = false;
    if (validation) throw new Error('WebGPU validation failed creating workgroup compaction: ' + validation.message);

    let destroyed = false;
    return {
      compactIndexBuffer: compactBuffer,
      indirectBuffer,
      overflowBuffer,
      clusterCount: layout.clusterCount,
      outputCapacityIndexCount: layout.outputCapacityIndexCount,
      setFrustum(planes) {
        if (destroyed) throw new Error('workgroup compaction resources have been destroyed');
        const bytes = packFrustumPlanes(planes);
        device.queue.writeBuffer(planeBuffer!, 0, bytes);
      },
      encode(encoder, timestamps) {
        if (destroyed) throw new Error('workgroup compaction resources have been destroyed');
        if (timestamps && (!Number.isSafeInteger(timestamps.queryBase) || timestamps.queryBase < 0 ||
            timestamps.queryBase + 3 >= timestamps.querySet.count ||
            !device.features.has('timestamp-query'))) {
          throw new ClusterIndexCompactionError('workgroup timestamp query indices or device feature are invalid');
        }
        encoder.clearBuffer(countBuffer!);
        encoder.clearBuffer(overflowBuffer!);
        const copyPass = encoder.beginComputePass({
          label: 'workgroup cull and parallel cluster range copy',
          ...(timestamps ? { timestampWrites: {
            querySet: timestamps.querySet,
            beginningOfPassWriteIndex: timestamps.queryBase,
            endOfPassWriteIndex: timestamps.queryBase + 1,
          } } : {}),
        });
        copyPass.setPipeline(cullPipeline);
        copyPass.setBindGroup(0, cullGroup);
        copyPass.dispatchWorkgroups(layout.clusterCount);
        copyPass.end();
        const finalizePass = encoder.beginComputePass({
          label: 'workgroup compact indirect finalize',
          ...(timestamps ? { timestampWrites: {
            querySet: timestamps.querySet,
            beginningOfPassWriteIndex: timestamps.queryBase + 2,
            endOfPassWriteIndex: timestamps.queryBase + 3,
          } } : {}),
        });
        finalizePass.setPipeline(finalizePipeline);
        finalizePass.setBindGroup(0, finalizeGroup);
        finalizePass.dispatchWorkgroups(1);
        finalizePass.end();
      },
      destroy() {
        if (destroyed) return;
        destroyed = true;
        clusterBuffer!.destroy();
        planeBuffer!.destroy();
        sourceBuffer!.destroy();
        compactBuffer!.destroy();
        countBuffer!.destroy();
        overflowBuffer!.destroy();
        indirectBuffer!.destroy();
      },
    };
  } catch (error) {
    if (validationScopeOpen) await device.popErrorScope();
    clusterBuffer?.destroy();
    planeBuffer?.destroy();
    sourceBuffer?.destroy();
    compactBuffer?.destroy();
    countBuffer?.destroy();
    overflowBuffer?.destroy();
    indirectBuffer?.destroy();
    throw error;
  }
}
