/** Bounded GPU compaction of one-hot LOD/visibility commands into instanced draws. */
export interface ViewerLodCompactLevel { readonly indexCount: number }
export interface ViewerLodCompactBucket {
  readonly levelIndex: number;
  readonly winding: 'ccw' | 'cw';
  readonly commandsBuffer: GPUBuffer;
  readonly commandByteOffset: number;
  readonly mapBuffer: GPUBuffer;
  readonly mapByteOffset: number;
  readonly mapByteLength: number;
}
export interface ViewerLodCompactor {
  readonly byteSize: number;
  readonly buckets: readonly ViewerLodCompactBucket[];
  encode(encoder: GPUCommandEncoder, input: GPUBuffer, timestampWrites?: GPUComputePassTimestampWrites): void;
  dispose(): void;
}
export function planViewerLodCompactor(instanceCount: number, levelCount: number, alignment: number) {
  if (!Number.isSafeInteger(instanceCount) || instanceCount < 1 || instanceCount > 4096 ||
      !Number.isSafeInteger(levelCount) || levelCount < 1 || levelCount > 8 ||
      !Number.isSafeInteger(alignment) || alignment < 4) throw new Error('invalid LOD compactor dimensions');
  const stride = Math.ceil(instanceCount * 4 / alignment) * alignment;
  const bucketCount = levelCount * 2;
  const mapBytes = stride * bucketCount;
  const argsBytes = bucketCount * 20;
  const orientationBytes = instanceCount * 4;
  const byteSize = mapBytes + argsBytes + orientationBytes + 16;
  if (![stride, mapBytes, argsBytes, orientationBytes, byteSize].every(Number.isSafeInteger)) throw new Error('LOD compactor size overflow');
  return Object.freeze({ stride, bucketCount, mapBytes, argsBytes, orientationBytes, byteSize });
}

const SHADER = /* wgsl */`
struct Args { indexCount: u32, instanceCount: u32, firstIndex: u32, baseVertex: i32, firstInstance: u32 };
struct AtomicArgs { indexCount: u32, instanceCount: atomic<u32>, firstIndex: u32, baseVertex: i32, firstInstance: u32 };
@group(0) @binding(0) var<storage, read> inputArgs: array<Args>;
@group(0) @binding(1) var<storage, read> winding: array<u32>;
@group(0) @binding(2) var<storage, read_write> args: array<AtomicArgs>;
@group(0) @binding(3) var<storage, read_write> instanceMap: array<u32>;
@group(0) @binding(4) var<uniform> params: vec4<u32>;
@compute @workgroup_size(64)
fn compact(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let n = params.x;
  let levels = params.y;
  let stride = params.z;
  if (levels == 0u || levels > 8u || n == 0u || n > 4096u ||
      i >= n || i >= arrayLength(&winding) || n > arrayLength(&inputArgs) / levels ||
      2u * levels > arrayLength(&args) || stride < n ||
      2u * levels > arrayLength(&instanceMap) / stride) { return; }
  let side = winding[i];
  if (side > 1u) { return; }
  for (var level = 0u; level < levels; level += 1u) {
    let source = inputArgs[i * levels + level];
    if (source.instanceCount != 1u) { continue; }
    let bucket = side * levels + level;
    let slot = atomicAdd(&args[bucket].instanceCount, 1u);
    if (slot < n) { instanceMap[bucket * stride + slot] = i; }
  }
}
`;

export async function createViewerLodCompactor(device: GPUDevice, levels: readonly ViewerLodCompactLevel[],
  winding: readonly number[], maxBytes: number): Promise<ViewerLodCompactor> {
  const plan = planViewerLodCompactor(winding.length, levels.length, device.limits.minStorageBufferOffsetAlignment);
  if (!Number.isSafeInteger(maxBytes) || plan.byteSize > maxBytes ||
      Math.max(plan.mapBytes, plan.argsBytes, plan.orientationBytes) > device.limits.maxBufferSize ||
      Math.max(plan.mapBytes, plan.argsBytes, plan.orientationBytes) > device.limits.maxStorageBufferBindingSize ||
      levels.some(level => !Number.isSafeInteger(level.indexCount) || level.indexCount < 3 ||
        level.indexCount > 0xffffffff || level.indexCount % 3 !== 0) ||
      winding.some(value => value !== 0 && value !== 1)) throw new Error('LOD compactor budget or metadata invalid');
  const owned: GPUBuffer[] = [];
  let scopes = 0;
  const popScopes = async () => {
    const pending: Promise<GPUError | null>[] = [];
    while (scopes > 0) { scopes--; pending.push(device.popErrorScope()); }
    return Promise.all(pending);
  };
  try {
    for (const filter of ['internal', 'out-of-memory', 'validation'] as const) {
      device.pushErrorScope(filter); scopes++;
    }
    const make = (label: string, size: number, usage: GPUBufferUsageFlags) => {
      const buffer = device.createBuffer({ label, size, usage }); owned.push(buffer); return buffer;
    };
    const args = make('LOD compact indirect args', plan.argsBytes,
      GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
    const maps = make('LOD compact instance maps', plan.mapBytes, GPUBufferUsage.STORAGE);
    const orientations = make('LOD compact winding', plan.orientationBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const params = make('LOD compact params', 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(orientations, 0, new Uint32Array(winding));
    device.queue.writeBuffer(params, 0, new Uint32Array([winding.length, levels.length, plan.stride / 4, 0]));
    const initialArgs = new Uint32Array(plan.argsBytes / 4);
    const buckets: ViewerLodCompactBucket[] = [];
    for (let side = 0; side < 2; side++) for (let level = 0; level < levels.length; level++) {
      const index = side * levels.length + level;
      initialArgs[index * 5] = levels[level]!.indexCount;
      buckets.push(Object.freeze({ levelIndex: level, winding: side ? 'cw' : 'ccw',
        commandsBuffer: args, commandByteOffset: index * 20, mapBuffer: maps,
        mapByteOffset: index * plan.stride, mapByteLength: winding.length * 4 }));
    }
    const shader = device.createShaderModule({ label: 'LOD compact WGSL', code: SHADER });
    const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module: shader, entryPoint: 'compact' } });
    const errors = await popScopes();
    const setupError = errors.find(error => error !== null);
    if (setupError) throw new Error('LOD compactor GPU setup failed: ' + setupError.message);
    let disposed = false;
    return Object.freeze({ byteSize: plan.byteSize, buckets: Object.freeze(buckets),
      encode(encoder: GPUCommandEncoder, input: GPUBuffer, timestampWrites?: GPUComputePassTimestampWrites) {
        if (disposed || input.size < winding.length * levels.length * 20 || !(input.usage & GPUBufferUsage.STORAGE)) {
          throw new Error('invalid LOD compact input');
        }
        const bindings = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: input } }, { binding: 1, resource: { buffer: orientations } },
          { binding: 2, resource: { buffer: args } }, { binding: 3, resource: { buffer: maps } },
          { binding: 4, resource: { buffer: params } },
        ] });
        device.queue.writeBuffer(args, 0, initialArgs);
        const pass = encoder.beginComputePass({ label: 'Compact visible LOD instances', ...(timestampWrites ? { timestampWrites } : {}) });
        pass.setPipeline(pipeline); pass.setBindGroup(0, bindings);
        pass.dispatchWorkgroups(Math.ceil(winding.length / 64)); pass.end();
      },
      dispose() { if (!disposed) { disposed = true; for (const buffer of owned) buffer.destroy(); } },
    });
  } catch (error) {
    try { await popScopes(); } catch { /* Keep the setup failure. */ }
    for (const buffer of owned) buffer.destroy();
    throw error;
  }
}
