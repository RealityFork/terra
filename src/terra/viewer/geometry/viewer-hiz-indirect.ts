export interface ViewerHiZClusterDraw {
  readonly indexCount: number;
  readonly firstIndex: number;
  readonly baseVertex?: number;
}

export class ViewerHiZIndirectError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerHiZIndirectError';
  }
}

export const VIEWER_HIZ_INDEXED_INDIRECT_STRIDE_BYTES = 20;
const DRAW_META_STRIDE_BYTES = 16;
const WORKGROUP_SIZE = 64;
const DEFAULT_MAX_CLUSTER_COUNT = 65_536;
const DEFAULT_MAX_TOTAL_BYTES = 4 * 1024 * 1024;

export function packViewerHiZClusterDraws(draws: readonly ViewerHiZClusterDraw[]): Uint8Array<ArrayBuffer> {
  if (!Array.isArray(draws) || draws.length === 0 || draws.length > DEFAULT_MAX_CLUSTER_COUNT) {
    throw new ViewerHiZIndirectError('draws must be a non-empty bounded array');
  }
  const bytes: Uint8Array<ArrayBuffer> = new Uint8Array(new ArrayBuffer(draws.length * DRAW_META_STRIDE_BYTES));
  const view = new DataView(bytes.buffer);
  for (let index = 0; index < draws.length; index += 1) {
    const draw = draws[index];
    if (!draw || typeof draw !== 'object' ||
        !Number.isSafeInteger(draw.indexCount) || draw.indexCount <= 0 ||
        draw.indexCount % 3 !== 0 || draw.indexCount > 0xffffffff ||
        !Number.isSafeInteger(draw.firstIndex) || draw.firstIndex < 0 || draw.firstIndex > 0xffffffff) {
      throw new ViewerHiZIndirectError(`draw ${index} has invalid indexCount/firstIndex`);
    }
    const baseVertex = draw.baseVertex ?? 0;
    if (!Number.isSafeInteger(baseVertex) || baseVertex < -0x80000000 || baseVertex > 0x7fffffff) {
      throw new ViewerHiZIndirectError(`draw ${index} baseVertex must be an i32`);
    }
    const offset = index * DRAW_META_STRIDE_BYTES;
    view.setUint32(offset, draw.indexCount, true);
    view.setUint32(offset + 4, draw.firstIndex, true);
    view.setInt32(offset + 8, baseVertex, true);
    view.setUint32(offset + 12, 0, true);
  }
  return bytes;
}

const FILTER_SHADER = /* wgsl */`
struct DrawMetadata {
  indexCount: u32,
  firstIndex: u32,
  baseVertex: i32,
  pad: u32,
};
struct DrawIndexedIndirectArgs {
  indexCount: u32,
  instanceCount: u32,
  firstIndex: u32,
  baseVertex: i32,
  firstInstance: u32,
};

@group(0) @binding(0) var<storage, read> visibility: array<u32>;
@group(0) @binding(1) var<storage, read> draws: array<DrawMetadata>;
@group(0) @binding(2) var<storage, read_write> commands: array<DrawIndexedIndirectArgs>;
@group(0) @binding(3) var<uniform> params: vec4<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  if (index >= params.x) { return; }
  let draw = draws[index];
  let visible = visibility[index] != 1u;
  commands[index].indexCount = draw.indexCount;
  commands[index].instanceCount = select(0u, 1u, visible);
  commands[index].firstIndex = draw.firstIndex;
  commands[index].baseVertex = draw.baseVertex;
  commands[index].firstInstance = 0u;
}
`;

export interface ViewerHiZIndirectDrawFilter {
  readonly clusterCount: number;
  readonly commandsBuffer: GPUBuffer;
  readonly commandByteLength: number;
  /** Always true: commands encode firstInstance=0 and do not require the optional feature. */
  readonly usesZeroFirstInstance: true;
  /** Informational only; true does not change this helper's command layout. */
  readonly indirectFirstInstanceFeatureAvailable: boolean;
  /** Encode after the Hi-Z predicate in the same command encoder. */
  encode(encoder: GPUCommandEncoder, timestampWrites?: GPUComputePassTimestampWrites): void;
  dispose(): void;
}

export interface ViewerHiZIndirectDrawFilterOptions {
  readonly maxClusterCount?: number;
  readonly maxTotalBytes?: number;
}

/**
 * Translate GPU visibility flags (0 visible, 1 occluded) into one indexed
 * indirect argument record per static cluster. Unknown flags fail open as
 * visible. Each command always has firstInstance=0, so the optional
 * indirect-first-instance feature is not required. The caller binds a shared
 * vertex/index buffer and draws each record at its 20-byte offset.
 */
export async function createViewerHiZIndirectDrawFilter(
  device: GPUDevice,
  visibilityBuffer: GPUBuffer,
  draws: readonly ViewerHiZClusterDraw[],
  options: ViewerHiZIndirectDrawFilterOptions = {},
): Promise<ViewerHiZIndirectDrawFilter> {
  if (!device || typeof device !== 'object') throw new ViewerHiZIndirectError('device is required');
  if (!visibilityBuffer || typeof visibilityBuffer !== 'object') {
    throw new ViewerHiZIndirectError('visibilityBuffer is required');
  }
  if (!options || typeof options !== 'object') throw new ViewerHiZIndirectError('options must be an object');
  const metadata = packViewerHiZClusterDraws(draws);
  const count = draws.length;
  if (visibilityBuffer.size < count * 4 ||
      (visibilityBuffer.usage & GPUBufferUsage.STORAGE) === 0) {
    throw new ViewerHiZIndirectError('visibilityBuffer must be a STORAGE buffer with one u32 per cluster');
  }
  const maxCount = options.maxClusterCount ?? DEFAULT_MAX_CLUSTER_COUNT;
  const maxTotal = options.maxTotalBytes ?? DEFAULT_MAX_TOTAL_BYTES;
  if (!Number.isSafeInteger(maxCount) || maxCount <= 0 || count > maxCount) {
    throw new ViewerHiZIndirectError('cluster count exceeds maxClusterCount');
  }
  if (!Number.isSafeInteger(maxTotal) || maxTotal <= 0) {
    throw new ViewerHiZIndirectError('maxTotalBytes must be a positive safe integer');
  }
  const commandByteLength = count * VIEWER_HIZ_INDEXED_INDIRECT_STRIDE_BYTES;
  const totalBytes = metadata.byteLength + commandByteLength + 16;
  if (!Number.isSafeInteger(totalBytes) || totalBytes > maxTotal) {
    throw new ViewerHiZIndirectError('filter buffers exceed maxTotalBytes');
  }
  const maxStorage = device.limits.maxStorageBufferBindingSize;
  const maxBuffer = device.limits.maxBufferSize;
  const dispatchCount = Math.ceil(count / WORKGROUP_SIZE);
  if (metadata.byteLength > maxStorage || commandByteLength > maxStorage ||
      metadata.byteLength > maxBuffer || commandByteLength > maxBuffer || 16 > device.limits.maxUniformBufferBindingSize ||
      dispatchCount > device.limits.maxComputeWorkgroupsPerDimension) {
    throw new ViewerHiZIndirectError('filter buffers or dispatch exceed device limits');
  }

  const buffers: GPUBuffer[] = [];
  let validationOpen = false;
  let memoryOpen = false;
  let internalOpen = false;
  const closeScopes = (): Promise<(GPUError | null)[]> => {
    const pending: Promise<GPUError | null>[] = [];
    if (validationOpen) { validationOpen = false; pending.push(device.popErrorScope()); }
    if (memoryOpen) { memoryOpen = false; pending.push(device.popErrorScope()); }
    if (internalOpen) { internalOpen = false; pending.push(device.popErrorScope()); }
    return Promise.all(pending);
  };

  try {
    device.pushErrorScope('internal'); internalOpen = true;
    device.pushErrorScope('out-of-memory'); memoryOpen = true;
    device.pushErrorScope('validation'); validationOpen = true;
    const drawBuffer = device.createBuffer({
      label: 'Viewer Hi-Z indirect draw metadata',
      size: metadata.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    buffers.push(drawBuffer);
    device.queue.writeBuffer(drawBuffer, 0, metadata);
    const commandsBuffer = device.createBuffer({
      label: 'Viewer Hi-Z filtered indexed indirect commands',
      size: commandByteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC,
    });
    buffers.push(commandsBuffer);
    const paramsBuffer = device.createBuffer({
      label: 'Viewer Hi-Z indirect filter params',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    buffers.push(paramsBuffer);
    const params = new Uint32Array(new ArrayBuffer(16));
    params[0] = count;
    device.queue.writeBuffer(paramsBuffer, 0, params.buffer as ArrayBuffer);

    const module = device.createShaderModule({ label: 'Viewer Hi-Z indirect filter WGSL', code: FILTER_SHADER });
    const bindGroupLayout = device.createBindGroupLayout({
      label: 'Viewer Hi-Z indirect filter layout',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage', minBindingSize: 4 } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage', minBindingSize: DRAW_META_STRIDE_BYTES } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage', minBindingSize: VIEWER_HIZ_INDEXED_INDIRECT_STRIDE_BYTES } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', minBindingSize: 16 } },
      ],
    });
    const pipelineLayout = device.createPipelineLayout({
      label: 'Viewer Hi-Z indirect filter pipeline layout',
      bindGroupLayouts: [bindGroupLayout],
    });
    const pipeline = device.createComputePipeline({
      label: 'Viewer Hi-Z indirect filter pipeline',
      layout: pipelineLayout,
      compute: { module, entryPoint: 'main' },
    });
    const bindGroup = device.createBindGroup({
      label: 'Viewer Hi-Z indirect filter bindings',
      layout: bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: visibilityBuffer } },
        { binding: 1, resource: { buffer: drawBuffer } },
        { binding: 2, resource: { buffer: commandsBuffer } },
        { binding: 3, resource: { buffer: paramsBuffer } },
      ],
    });
    const errors = await closeScopes();
    const scopeError = errors.find((error) => error !== null);
    if (scopeError) throw new ViewerHiZIndirectError('WebGPU Hi-Z indirect filter setup failed: ' + scopeError.message);

    let disposed = false;
    const featureAvailable = device.features.has('indirect-first-instance');
    const result: ViewerHiZIndirectDrawFilter = {
      clusterCount: count,
      commandsBuffer,
      commandByteLength,
      usesZeroFirstInstance: true,
      indirectFirstInstanceFeatureAvailable: featureAvailable,
      encode(encoder, timestampWrites): void {
        if (disposed) throw new ViewerHiZIndirectError('cannot encode a disposed indirect filter');
        if (!encoder || typeof encoder !== 'object') throw new ViewerHiZIndirectError('encoder is required');
        const pass = encoder.beginComputePass({ label: 'Viewer Hi-Z indirect command filter', ...(timestampWrites ? { timestampWrites } : {}) });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(dispatchCount, 1, 1);
        pass.end();
      },
      dispose(): void {
        if (disposed) return;
        disposed = true;
        for (const buffer of buffers) buffer.destroy();
      },
    };
    const weak = new WeakRef(result);
    void device.lost.then(() => weak.deref()?.dispose()).catch(() => undefined);
    return result;
  } catch (error) {
    if (validationOpen || memoryOpen || internalOpen) await Promise.allSettled([closeScopes()]);
    for (const buffer of buffers) buffer.destroy();
    if (error instanceof ViewerHiZIndirectError) throw error;
    throw new ViewerHiZIndirectError('Could not create Hi-Z indirect draw filter: ' +
      (error instanceof Error ? error.message : String(error)));
  }
}
