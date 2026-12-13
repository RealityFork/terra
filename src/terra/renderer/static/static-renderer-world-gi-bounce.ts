import { WORLD_GI_BOUNCE_WGSL } from '../../gi/world/world-gi-bounce.ts';
import { createWorldGiSurfaceBindings } from '../../gi/world/world-gi-surface-material-bindings.ts';
import type { WorldGiGpuBvh } from '../../gi/world/geometry/world-gi-bvh-gpu-owner.ts';
import type { GltfMaterialDescriptor } from '../../gltf/materials/gltf-materials.ts';

/** Per-frame bounded one-bounce preparation. This does not own the scene/BVH.
 * Caller retains both until dispose and checks its own scene generation. */
export async function prepareStaticWorldGiBounce(device: GPUDevice, options: {
  bvh: WorldGiGpuBvh; material: GltfMaterialDescriptor; whiteView: GPUTextureView;
  whiteSampler: GPUSampler; records: Float32Array;
  direction: readonly [number, number, number]; irradiance: readonly [number, number, number];
  isCurrent: () => boolean; waitForRetirement: () => Promise<void>;
  raceDeviceLoss: <T>(operation: Promise<T>) => Promise<T>;
}): Promise<{ surfaceBuffer: GPUBuffer; dispose(): Promise<void> }> {
  const { bvh, material, records, isCurrent, waitForRetirement } = options;
  const count = records.length / 20;
  if (!(records instanceof Float32Array) || !Number.isSafeInteger(count) || count < 1 || count > 128 ||
      !Array.from(records).every(Number.isFinite) || typeof isCurrent !== 'function' ||
      typeof waitForRetirement !== 'function' || !isCurrent()) throw new Error('Invalid or stale world GI bounce inputs');
  const values = [...options.direction, ...options.irradiance];
  const len = Math.hypot(...options.direction);
  if (values.some(v => !Number.isFinite(v) || !Number.isFinite(Math.fround(v))) ||
      !(len > 1e-8) || options.irradiance.some(v => v < 0)) throw new Error('Invalid world GI directional light');
  if (device.limits.maxBindGroups < 3 || device.limits.maxStorageBuffersPerShaderStage < 8) throw new Error('World GI bounce device limits unsupported');
  // Renderer-owned waiter removes its listener as soon as each operation settles.
  const alive = options.raceDeviceLoss;
  const owned: GPUBuffer[] = [];
  let materialBinding: ReturnType<typeof createWorldGiSurfaceBindings> | undefined;
  let submitted = false;
  let disposed = false;
  let cleanupTask: Promise<void> | undefined;
  const cleanup = (): Promise<void> => {
    if (disposed) return Promise.resolve();
    if (cleanupTask) return cleanupTask;
    const task = (async () => {
      if (submitted) await waitForRetirement();
      if (materialBinding?.state === 'ready') materialBinding.destroy();
      for (const b of owned) try { b.destroy(); } catch { /* device lost */ }
      disposed = true;
    })();
    cleanupTask = task;
    void task.catch(() => { if (cleanupTask === task) cleanupTask = undefined; });
    return task;
  };
  try {
    device.pushErrorScope('validation');
    device.pushErrorScope('out-of-memory');
    let failure: unknown;
    let surfaceBuffer: GPUBuffer | undefined;
    let readback: GPUBuffer | undefined;
    let pipeline: GPUComputePipeline | undefined;
    let groups: GPUBindGroup[] = [];
    try {
      const bvhLayout = device.createBindGroupLayout({ entries: Array.from({ length: 7 }, (_, binding) => ({
        binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' as const },
      })) });
      // The material bridge enqueues a uniform write before any command submit.
      submitted = true;
      materialBinding = createWorldGiSurfaceBindings(device, material, {
        uv0: false, uv1: false, emissiveStrength: 1, baseMip: 0, emissiveMip: 0,
        textures: new Map(), whiteFallback: { view: options.whiteView, sampler: options.whiteSampler },
      });
      if (materialBinding.state !== 'ready') throw new Error(materialBinding.reason);
      const workLayout = device.createBindGroupLayout({ entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', minBindingSize: 64 } },
      ] });
      const shader = device.createShaderModule({ label: 'Terra bounded world GI bounce', code: WORLD_GI_BOUNCE_WGSL });
      const compilation = await alive(shader.getCompilationInfo());
      const errors = compilation.messages.filter(message => message.type === 'error');
      if (errors.length) throw new Error('World GI bounce shader compilation failed: ' + errors.map(message => message.message).join('; '));
      if (!isCurrent()) throw new Error('World GI bounce scene changed');
      pipeline = await alive(device.createComputePipelineAsync({ layout: device.createPipelineLayout({
        bindGroupLayouts: [bvhLayout, materialBinding.layout, workLayout],
      }), compute: { module: shader, entryPoint: 'terraWorldBounce' } }));
      const make = (size: number, usage: GPUBufferUsageFlags, label: string) => {
        const b = device.createBuffer({ size, usage, label }); owned.push(b); return b;
      };
      const work = make(records.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, 'Terra world GI records');
      const params = make(64, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 'Terra world GI parameters');
      surfaceBuffer = make(count * 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, 'Terra world GI radiance');
      readback = make(count * 16, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, 'Terra world GI status');
      const p = new ArrayBuffer(64);
      new Uint32Array(p, 0, 4).set([bvh.tlasRoot, count, 0, 0]);
      const f = new Float32Array(p);
      f.set(options.direction.map(v => v / len), 4); f.set(options.irradiance, 8);
      f.set([0.001, 10000], 12);
      const recordCopy = new Float32Array(records.length);
      recordCopy.set(records);
      device.queue.writeBuffer(work, 0, recordCopy);
      device.queue.writeBuffer(params, 0, p);
      const buffers = [bvh.nodes, bvh.triangleOrder, bvh.instanceOrder, bvh.geometries, bvh.positions, bvh.indices, bvh.instances];
      groups = [
        device.createBindGroup({ layout: bvhLayout, entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) }),
        materialBinding.group,
        device.createBindGroup({ layout: workLayout, entries: [
          { binding: 0, resource: { buffer: work } }, { binding: 1, resource: { buffer: params } },
        ] }),
      ];
      if (!isCurrent()) throw new Error('World GI bounce scene changed');
      const encoder = device.createCommandEncoder({ label: 'Terra world GI bounce' });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline); groups.forEach((group, index) => pass.setBindGroup(index, group));
      pass.dispatchWorkgroups(Math.ceil(count / 64)); pass.end();
      for (let i = 0; i < count; i++) {
        encoder.copyBufferToBuffer(work, i * 80 + 64, surfaceBuffer, i * 16, 16);
        encoder.copyBufferToBuffer(work, i * 80 + 64, readback, i * 16, 16);
      }
      device.queue.submit([encoder.finish()]);
    } catch (error) { failure = error; }
    const scopes = await alive(Promise.allSettled([device.popErrorScope(), device.popErrorScope()]));
    for (const scope of scopes) {
      if (scope.status === 'rejected') failure ??= scope.reason;
      else if (scope.value) failure ??= scope.value;
    }
    if (failure) throw failure;
    if (!surfaceBuffer || !readback) throw new Error('World GI bounce resources unavailable');
    await alive(readback.mapAsync(GPUMapMode.READ));
    try {
      const values = new Float32Array(readback.getMappedRange());
      for (let i = 0; i < count; i++) {
        const status = values[i * 4 + 3];
        if ((status !== 0 && status !== 1) || !Number.isFinite(values[i * 4]) ||
            !Number.isFinite(values[i * 4 + 1]) || !Number.isFinite(values[i * 4 + 2])) {
          throw new Error('World GI traversal invalid or ambiguous');
        }
      }
    } finally { readback.unmap(); }
    if (!isCurrent()) throw new Error('World GI bounce scene changed');
    return { surfaceBuffer, dispose: cleanup };
  } catch (error) {
    await cleanup();
    throw error;
  }
}
