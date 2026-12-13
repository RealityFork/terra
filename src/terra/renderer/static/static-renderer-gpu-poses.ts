import type { TerraSceneInstanceHandle, SceneAssetLimits } from './static-renderer-mixed-scene.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
import { popErrorScopes, type ErrorScopeStack } from './static-renderer-extension-pipelines.ts';
import type { StaticRendererGpuLifetime } from './static-renderer-gpu-lifetime.ts';

/** Records start with four f32 values: translation xyz and positive uniform scale. */
export interface TerraSceneGpuPoseSource {
  readonly buffer: GPUBuffer;
  readonly byteOffset?: number;
  readonly byteStride?: number;
  /** Enclose all driven geometry in world space when fitting directional shadows. */
  readonly worldBounds?: { readonly min: readonly number[]; readonly max: readonly number[] };
}

export interface TerraSceneGpuPoseBinding {
  /** Restore the CPU-authored base transforms. The producer retains ownership of its buffer. */
  dispose(): void;
}

const targetWords = 36;
const cpuBytesPerMember = 256;
const removedSlot = 0xffffffff;
const inactiveSlot = new Uint32Array([removedSlot]);

function fail(message: string): never { throw new TerraStaticGlbRendererError(message); }

function poseShader(modelStride: number) {
  return /* wgsl */ `
struct Target { slot: u32, word: u32, pad: vec2u, world: mat4x4f, normal: mat4x4f }
struct Model { world: mat4x4f, normal: mat4x4f, @size(${modelStride - 128}) flags: vec4f }
@group(0) @binding(0) var<storage, read> source: array<f32>;
@group(0) @binding(1) var<storage, read> targets: array<Target>;
@group(0) @binding(2) var<storage, read_write> models: array<Model>;
@compute @workgroup_size(64)
fn prepare(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= arrayLength(&targets)) { return; }
  let t = targets[id.x];
  if (t.slot == 0xffffffffu) { return; }
  let p = vec4f(source[t.word], source[t.word+1u], source[t.word+2u], source[t.word+3u]);
  var scale = 1.0;
  var translation = vec3f(0);
  if (all(abs(p) <= vec4f(3.4028234e38)) && p.w >= 1.1754944e-38) {
    scale = p.w;
    translation = p.xyz;
  }
  models[t.slot].world = mat4x4f(t.world[0] * scale, t.world[1] * scale, t.world[2] * scale,
    vec4f(translation + t.world[3].xyz * scale, 1));
  models[t.slot].normal = mat4x4f(t.normal[0] / scale, t.normal[1] / scale, t.normal[2] / scale, vec4f(0,0,0,1));
}`;
}

interface Member { readonly slots: readonly number[]; readonly animation?: unknown }
interface Range { readonly start: number; readonly slots: readonly number[] }
interface Stream {
  readonly buffer: GPUBuffer;
  readonly group: GPUBindGroup;
  readonly count: number;
  readonly members: Map<TerraSceneInstanceHandle, Range>;
  readonly bounds?: TerraSceneGpuPoseSource['worldBounds'];
}

/** Inputs are borrowed. Each stream owns a stable mapping and a snapshot of its affine base models. */
export function createMixedGpuPoseStreams(device: GPUDevice, modelStride: number, lifetime: StaticRendererGpuLifetime,
  find: (handle: TerraSceneInstanceHandle) => Member | undefined, dirty: (slot: number) => void,
) {
  const streams = new Set<Stream>();
  const owners = new Map<TerraSceneInstanceHandle, Stream>();
  let pipeline: GPUComputePipeline | undefined;
  let bytes = 0, cpuBytes = 0;

  function release(stream: Stream) {
    if (!streams.delete(stream)) return;
    for (const [handle, range] of stream.members) {
      owners.delete(handle);
      for (const slot of range.slots) dirty(slot);
    }
    cpuBytes -= stream.members.size * cpuBytesPerMember;
    stream.members.clear();
    bytes -= stream.count * targetWords * 4;
    stream.buffer.destroy();
  }

  return {
    get bytes() { return bytes; },
    get cpuBytes() { return cpuBytes; },
    has(handle: TerraSceneInstanceHandle) { return owners.has(handle); },
    remove(handle: TerraSceneInstanceHandle) {
      const stream = owners.get(handle);
      if (!stream) return;
      const range = stream.members.get(handle)!;
      owners.delete(handle);
      stream.members.delete(handle);
      cpuBytes -= cpuBytesPerMember;
      if (!stream.members.size) { release(stream); return; }
      // A replacement may reuse these slots in the same scene transaction.
      for (let i = 0; i < range.slots.length; i++) {
        device.queue.writeBuffer(stream.buffer, (range.start + i) * targetWords * 4, inactiveSlot);
      }
    },
    async bind(handles: readonly TerraSceneInstanceHandle[], input: TerraSceneGpuPoseSource, models: GPUBuffer,
      staging: Float32Array, budget: SceneAssetLimits, needsBounds: boolean, assertReady: () => void): Promise<TerraSceneGpuPoseBinding> {
      const { buffer, byteOffset = 0, byteStride = 16, worldBounds } = input;
      if (!buffer || !(buffer.usage & GPUBufferUsage.STORAGE) || buffer.mapState !== 'unmapped' ||
          !Number.isSafeInteger(byteStride) || byteStride < 16 || byteStride % 4 ||
          !Number.isSafeInteger(byteOffset) || byteOffset < 0 || byteOffset % 4 || !handles.length) {
        fail('Invalid GPU pose storage buffer or record layout');
      }
      const end = byteOffset + (handles.length - 1) * byteStride + 16;
      const alignment = device.limits.minStorageBufferOffsetAlignment;
      const start = byteOffset - byteOffset % alignment;
      if (!Number.isSafeInteger(end) || end > buffer.size || end - start > device.limits.maxStorageBufferBindingSize) {
        fail('GPU pose records exceed the source storage range');
      }
      const bounds = worldBounds && { min: Array.from(worldBounds.min), max: Array.from(worldBounds.max) };
      if ((needsBounds && !bounds) || (bounds && (bounds.min.length !== 3 || bounds.max.length !== 3 ||
          !bounds.min.every((v, i) => Number.isFinite(v) && Number.isFinite(bounds.max[i]) && v <= bounds.max[i]!)))) {
        fail('GPU pose directional shadows require finite conservative world bounds');
      }
      const memberBytes = handles.length * cpuBytesPerMember;
      if (memberBytes > budget.maxSceneCpuBytes) fail('GPU pose mapping exceeds the scene budget');
      let count = 0;
      const members = new Map<TerraSceneInstanceHandle, Range>();
      for (const handle of handles) {
        const member = find(handle);
        if (!member || member.animation || owners.has(handle) || members.has(handle)) fail('GPU poses need distinct live rigid instances');
        members.set(handle, { start: count, slots: member.slots });
        count += member.slots.length;
      }
      const size = count * targetWords * 4;
      if (size + memberBytes > budget.maxSceneCpuBytes ||
          size > Math.min(budget.maxSceneGpuBytes, device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize)) {
        fail('GPU pose mapping exceeds the scene budget');
      }
      const scopes: ErrorScopeStack = { count: 0 };
      let target: GPUBuffer | undefined;
      try {
        device.pushErrorScope('out-of-memory'); scopes.count++;
        device.pushErrorScope('validation'); scopes.count++;
        const compute = pipeline ?? device.createComputePipeline({ label: 'Terra GPU poses', layout: 'auto',
          compute: { module: device.createShaderModule({ code: poseShader(modelStride) }), entryPoint: 'prepare' } });
        target = device.createBuffer({ label: 'Terra GPU pose targets', size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
          mappedAtCreation: true });
        const group = device.createBindGroup({ layout: compute.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer, offset: start, size: end - start } },
          { binding: 1, resource: { buffer: target } }, { binding: 2, resource: { buffer: models } },
        ] });
        const errors = await lifetime.raceDeviceLoss(popErrorScopes(device, scopes));
        const error = errors.find(Boolean);
        if (error) fail('Could not bind GPU poses: ' + error.message);
        assertReady();
        const mapped = target.getMappedRange();
        const ids = new Uint32Array(mapped), values = new Float32Array(mapped);
        let row = 0, sourceWord = (byteOffset - start) / 4;
        for (const [handle, range] of members) {
          if (find(handle)?.slots !== range.slots || owners.has(handle)) fail('GPU pose binding changed during preparation');
          for (const slot of range.slots) {
            const dest = row++ * targetWords, base = slot * (modelStride / 4);
            ids[dest] = slot;
            ids[dest + 1] = sourceWord;
            values.set(staging.subarray(base, base + 32), dest + 4);
          }
          sourceWord += byteStride / 4;
        }
        target.unmap();
        const stream: Stream = { buffer: target, count, group, members, bounds };
        pipeline = compute;
        streams.add(stream);
        for (const handle of members.keys()) owners.set(handle, stream);
        bytes += size;
        cpuBytes += memberBytes;
        target = undefined;
        return { dispose() { release(stream); } };
      } finally {
        if (scopes.count) await popErrorScopes(device, scopes).catch(() => undefined);
        target?.destroy();
      }
    },
    encode(encoder: GPUCommandEncoder): boolean {
      if (!streams.size) return false;
      const pass = encoder.beginComputePass({ label: 'Terra GPU instance poses' });
      pass.setPipeline(pipeline!);
      for (const stream of streams) {
        pass.setBindGroup(0, stream.group);
        pass.dispatchWorkgroups(Math.ceil(stream.count / 64));
      }
      pass.end();
      return true;
    },
    expandWorldBounds(min: number[], max: number[]) {
      for (const { bounds } of streams) {
        if (!bounds) fail('Supply worldBounds for CPU bounds queries on GPU-driven poses');
        for (let axis = 0; axis < 3; axis++) {
          min[axis] = Math.min(min[axis]!, bounds.min[axis]!);
          max[axis] = Math.max(max[axis]!, bounds.max[axis]!);
        }
      }
    },
    dispose() { for (const stream of streams) release(stream); },
  };
}
