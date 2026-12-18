import { bindNodePoses, getNodeHierarchyRevision, Node, nodeLocalPose } from '../../scene/scene-graph.ts';
import { PoseScatter, scatterBytes } from './static-renderer-pose-scatter.ts';
import type { SceneAssetLimits, TerraSceneInstanceHandle } from './static-renderer-mixed-scene.ts';

export interface NodePlacement {
  node: Node;
  handle: TerraSceneInstanceHandle;
  slot?: number;
  worldMatrix: Float32Array;
  worldRevision?: number;
}

const noParent = 0xffffffff;
const maxDepth = 8;

function shader(stride: number) {
  return /* wgsl */ `
struct Model { world: mat4x4f, normal: mat4x4f, @size(${stride - 128}) flags: vec4f }
@group(0) @binding(0) var<storage, read> rotations: array<vec4f>;
@group(0) @binding(1) var<storage, read> placements: array<vec4f>;
@group(0) @binding(2) var<storage, read> links: array<u32>;
@group(0) @binding(3) var<storage, read_write> models: array<Model>;
fn local(i: u32) -> mat4x4f {
  let q = rotations[i];
  let p = placements[i];
  let a = vec3f(1.-2.*(q.y*q.y+q.z*q.z), 2.*(q.x*q.y+q.z*q.w), 2.*(q.x*q.z-q.y*q.w));
  let b = vec3f(2.*(q.x*q.y-q.z*q.w), 1.-2.*(q.x*q.x+q.z*q.z), 2.*(q.y*q.z+q.x*q.w));
  let c = vec3f(2.*(q.x*q.z+q.y*q.w), 2.*(q.y*q.z-q.x*q.w), 1.-2.*(q.x*q.x+q.y*q.y));
  return mat4x4f(vec4f(a*p.w,0), vec4f(b*p.w,0), vec4f(c*p.w,0), vec4f(p.xyz,1));
}
@compute @workgroup_size(64)
fn prepare(@builtin(global_invocation_id) id: vec3u) {
  let count = arrayLength(&rotations);
  let link = count + id.x * 2u;
  if (link >= arrayLength(&links)) { return; }
  let slot = links[link];
  let leaf = links[link + 1u];
  let parent = links[leaf];
  var world = local(leaf);
  if (parent != 0xffffffffu) {
    var parentWorld = local(parent);
    var ancestor = links[parent];
    if (ancestor != 0xffffffffu) {
      // Match the scene graph's root-to-leaf composition order on deeper chains.
      var chain: array<u32, ${maxDepth - 2}>;
      var depth = 0u;
      while (ancestor != 0xffffffffu && depth < ${maxDepth - 2}u) {
        chain[depth] = ancestor; depth++; ancestor = links[ancestor];
      }
      depth--;
      var prefix = local(chain[depth]);
      while (depth > 0u) { depth--; prefix = prefix * local(chain[depth]); }
      parentWorld = prefix * parentWorld;
    }
    world = parentWorld * world;
  }
  let a = world[0].xyz; let b = world[1].xyz; let c = world[2].xyz;
  let bc = cross(b,c);
  let invDet = 1. / dot(a,bc);
  models[slot].world = world;
  models[slot].flags.x = 1.;
  models[slot].normal = mat4x4f(vec4f(bc*invDet,0), vec4f(cross(c,a)*invDet,0),
    vec4f(cross(a,b)*invDet,0), vec4f(0,0,0,1));
}`;
}

function supportsGpuPose(placement: NodePlacement): boolean {
  if (placement.slot === undefined) return false;
  let depth = 0;
  for (let n: Node | null = placement.node; n; n = n.parent) {
    if (++depth > maxDepth || !n[nodeLocalPose]?.gpuSafe) return false;
  }
  return true;
}

const sparseRowLimit = 64;

// Stream directly into the upload array while each local transform is hot.
// Keep a short list for scattered edits, switching to a single bounded range for dense animation.
class PoseUpload {
  private readonly data: Float32Array;
  private first: number;
  private end = 0;
  private readonly rows: Uint32Array;
  private edits = 0;

  constructor(private readonly count: number, capacity = sparseRowLimit) {
    this.rows = new Uint32Array(capacity);
    this.first = count;
    this.data = new Float32Array(count * 4);
  }

  set(row: number, x: number, y: number, z: number, w: number) {
    const word = row * 4, data = this.data;
    data[word] = x; data[word + 1] = y; data[word + 2] = z; data[word + 3] = w;
    if (row < this.first) this.first = row;
    if (row >= this.end) this.end = row + 1;
    if (this.edits < this.rows.length) this.rows[this.edits] = row;
    this.edits++;
  }

  get dirty() { return this.end > 0; }
  get dense() { return this.edits >= this.count / 2; }

  invalidate() {
    this.first = 0;
    this.end = this.count;
    this.edits = this.rows.length + 1;
  }

  upload(queue: GPUQueue, buffer: GPUBuffer, limit: number, scatter?: PoseScatter, placement = false) {
    let end = Math.min(this.end, limit);
    if (this.first >= end) return;
    let first = this.first;
    const span = end - first;
    if (this.edits <= this.rows.length && span > 256) {
      const rows = this.rows.subarray(0, this.edits).sort();
      // During a CPU trial only the prefix is resident on the GPU.
      let length = rows.length;
      while (rows[length - 1]! >= end) length--;
      end = rows[length - 1]! + 1;
      // For a few clusters, copying up to 4 KiB of gaps saves a dispatch.
      // Bound the write count even when the device has no budget for scatter.
      const gap = scatter ? 256 : Math.max(256, Math.ceil(span / 8));
      if (scatter) {
        let ranges = 1, wasted = 0;
        for (let i = 1; i < length; i++) {
          const distance = rows[i]! - rows[i - 1]!;
          if (distance >= gap) ranges++;
          else if (distance > 1) wasted += distance - 1;
          if (ranges > 8 || wasted > 256) {
            scatter.append(rows, length, this.data, placement);
            return;
          }
        }
      }
      let last = first;
      for (let i = 1; i < length; i++) {
        const row = rows[i]!;
        if (row - last >= gap) {
          queue.writeBuffer(buffer, first * 16, this.data.buffer, first * 16, (last + 1 - first) * 16);
          first = row;
        }
        last = row;
      }
    }
    queue.writeBuffer(buffer, first * 16, this.data.buffer, first * 16, (end - first) * 16);
  }

  clear() {
    this.first = this.count;
    this.end = this.edits = 0;
  }
}

// Trial a bounded CPU tail only for sustained, bursty animation. Regular display-paced
// frames and steady GPU-bound workloads stay on the original device path.
class NodeTransformBalance {
  private previous = -1;
  private baseline = 0;
  private elapsed = 0;
  private samples = 0;
  private fast = 0;
  private slow = 0;
  private done = false;

  observe(dense: boolean, now: number): 'split' | 'restore' | undefined {
    if (this.done) return;
    const dt = now - this.previous;
    const start = this.previous < 0;
    this.previous = now;
    if (!dense || (!start && dt > 100)) {
      this.done = true;
      return this.baseline ? 'restore' : undefined;
    }
    if (start || dt <= 0) return;
    this.elapsed += dt;
    if (dt < 4) this.fast++;
    if (dt > 12) this.slow++;
    if (++this.samples < 48) return;
    if (this.baseline) {
      this.done = true;
      if (this.elapsed > this.baseline * 0.8) return 'restore';
    } else if (this.fast >= 24 && this.slow >= 8 && this.elapsed < this.samples * (1000 / 75)) {
      this.baseline = this.elapsed;
      this.samples = this.elapsed = 0;
      this.previous = -1;
      return 'split';
    } else this.done = true;
  }
}

/** Keep topology and placements resident. Independent channels let rotation-only animation upload one vec4 per node. */
export function createNodeHierarchy(device: GPUDevice, modelBuffer: GPUBuffer, stride: number,
  targets: ReadonlyMap<TerraSceneInstanceHandle, NodePlacement>, budget: SceneAssetLimits, cachedPipeline?: GPUComputePipeline) {
  if (targets.size < 64 || device.limits.maxStorageBuffersPerShaderStage < 4) return;
  const gpuPlacements: NodePlacement[] = [], cpuPlacements: NodePlacement[] = [];
  for (const placement of targets.values()) {
    if (supportsGpuPose(placement)) gpuPlacements.push(placement);
    else cpuPlacements.push(placement);
  }
  const workgroups = Math.ceil(gpuPlacements.length / 64);
  if (gpuPlacements.length < 64 || workgroups > device.limits.maxComputeWorkgroupsPerDimension) return;
  // A CPU trial must fit one contiguous upload and leave a full workgroup on the device.
  // Reserve a vec4 per placement for the active GPU stream. Large scenes stay GPU-only.
  const transferBudget = 512 * 1024;
  const rowBudget = Math.max(0, Math.floor((transferBudget - gpuPlacements.length * 16) / stride));
  const splitGroups = Math.max(1, Math.ceil((gpuPlacements.length - rowBudget) / 64));
  const splitIndex = splitGroups * 64;
  let contiguous = !cpuPlacements.length && splitIndex < gpuPlacements.length;
  for (let i = splitIndex + 1; contiguous && i < gpuPlacements.length; i++) {
    contiguous = gpuPlacements[i]!.slot === gpuPlacements[i - 1]!.slot! + 1;
  }
  const nodes: Node[] = [];
  const indices = new Map<NonNullable<Node[typeof nodeLocalPose]>, number>();
  let prefix = 0;
  for (let i = 0; i < gpuPlacements.length; i++) {
    // All ancestors for the device-owned prefix have already been visited at the split.
    if (i === splitIndex) {
      prefix = nodes.length;
      if (prefix * 16 + (gpuPlacements.length - splitIndex) * stride > transferBudget) contiguous = false;
    }
    const node = gpuPlacements[i]!.node;
    for (let n: Node | null = node; n; n = n.parent) {
      const pose = n[nodeLocalPose]!;
      if (indices.has(pose)) break;
      indices.set(pose, nodes.length);
      nodes.push(n);
    }
  }
  const count = nodes.length;
  const linkBytes = (count + gpuPlacements.length * 2) * 4;
  let gpuBytes = count * 32 + linkBytes;
  let cpuBytes = count * 160 + linkBytes + targets.size * 8 +
    (contiguous ? (gpuPlacements.length - splitIndex) * 8 : 0) + sparseRowLimit * 2 * Uint32Array.BYTES_PER_ELEMENT;
  if (gpuBytes > budget.maxSceneGpuBytes || cpuBytes > budget.maxSceneCpuBytes ||
      Math.max(count * 16, linkBytes) > Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize)) return;
  // Reserve bounded scratch for both channels without displacing an otherwise valid hierarchy.
  let capacity = sparseRowLimit;
  let scatter: PoseScatter | undefined;
  if (count >= 4096) {
    const rows = Math.min(4096, Math.floor(count / 16));
    const bytes = scatterBytes(rows);
    const extraCpu = bytes + (rows - capacity) * 2 * Uint32Array.BYTES_PER_ELEMENT;
    if (cpuBytes + extraCpu <= budget.maxSceneCpuBytes && gpuBytes + bytes <= budget.maxSceneGpuBytes &&
        bytes <= Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize) &&
        Math.ceil(2 * rows / 64) <= device.limits.maxComputeWorkgroupsPerDimension) {
      capacity = rows;
      cpuBytes += extraCpu;
      gpuBytes += bytes;
      scatter = new PoseScatter(bytes);
    }
  }
  const links = new Uint32Array(linkBytes / 4);
  const parents = nodes.map((node, i) => {
    const parent = node.parent;
    links[i] = parent ? indices.get(parent[nodeLocalPose]!)! : noParent;
    return parent;
  });
  let offset = count;
  for (const { node, slot } of gpuPlacements) {
    links[offset++] = slot!; links[offset++] = indices.get(node[nodeLocalPose]!)!;
  }
  const poses = nodes.map(node => node[nodeLocalPose]!);
  const rotations = new PoseUpload(count, capacity), placements = new PoseUpload(count, capacity);
  const buffers: GPUBuffer[] = [];
  function buffer(label: string, size: number, contents?: Uint32Array) {
    const result = device.createBuffer({ label, size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      mappedAtCreation: !!contents });
    buffers.push(result);
    if (contents) { new Uint32Array(result.getMappedRange()).set(contents); result.unmap(); }
    return result;
  }
  try {
    const pipeline = cachedPipeline ?? device.createComputePipeline({ label: 'Terra scene node transforms', layout: 'auto',
      compute: { module: device.createShaderModule({ code: shader(stride) }), entryPoint: 'prepare' } });
    const rotationBuffer = buffer('Terra node rotations', count * 16);
    const placementBuffer = buffer('Terra node translations and scales', count * 16);
    const linkBuffer = buffer('Terra node hierarchy', linkBytes, links);
    const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries:
      [rotationBuffer, placementBuffer, linkBuffer, modelBuffer].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    let pending = true;
    let topologyRevision = getNodeHierarchyRevision();
    const unbind = bindNodePoses(poses, { rotations, placements });
    let groups = workgroups, uploadLimit = count;
    const balance = contiguous ? new NodeTransformBalance() : undefined;

    return {
      cpuBytes, gpuBytes, pipeline, gpuPlacements, cpuPlacements,
      sync(markCpuRow?: (slot: number) => void, now?: number) {
        // Check topology first. A failed sync must never publish a partially updated hierarchy.
        if (topologyRevision !== getNodeHierarchyRevision()) {
          for (let i = 0; i < count; i++) {
            const node = nodes[i]!, pose = poses[i]!;
            if (node.parent !== parents[i] || node[nodeLocalPose] !== pose || !pose.gpuSafe) return false;
          }
          if (!balance && cpuPlacements.some(supportsGpuPose)) return false;
          topologyRevision = getNodeHierarchyRevision();
        }
        if (balance && markCpuRow) {
          const action = balance.observe(rotations.dense || placements.dense, now ?? performance.now());
          if (action === 'split') {
            groups = splitGroups;
            uploadLimit = prefix;
            for (let i = splitIndex; i < gpuPlacements.length; i++) {
              const placement = gpuPlacements[i]!;
              placement.worldRevision = undefined;
              cpuPlacements.push(placement);
              // The GPU may have changed a row even if it matches the last CPU snapshot.
              markCpuRow(placement.slot!);
            }
            pending = true;
          } else if (action === 'restore') {
            groups = workgroups;
            uploadLimit = count;
            // CPU-only rows may have changed in either channel since the last full dispatch.
            rotations.invalidate();
            placements.invalidate();
            cpuPlacements.length = 0;
            pending = true;
          }
        }
        if (rotations.dirty || placements.dirty) {
          // New edits after an abandoned frame must include any packet never submitted.
          if (scatter?.pending) {
            rotations.invalidate();
            placements.invalidate();
            scatter.clear();
          }
          // Clear the mirrors only after every queue write succeeds.
          try {
            rotations.upload(device.queue, rotationBuffer, uploadLimit, scatter);
            placements.upload(device.queue, placementBuffer, uploadLimit, scatter, true);
            scatter?.upload(device, rotationBuffer, placementBuffer);
          } catch (error) {
            scatter?.clear();
            throw error;
          }
          rotations.clear();
          placements.clear();
          pending = true;
        }
        return true;
      },
      encode(encoder: GPUCommandEncoder) {
        if (!pending) return false;
        const pass = encoder.beginComputePass({ label: 'Terra scene node transforms' });
        scatter?.encode(pass);
        pass.setPipeline(pipeline); pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(groups); pass.end();
        return true;
      },
      submitted() { pending = false; scatter?.clear(); },
      dispose() {
        unbind();
        scatter?.dispose();
        for (const buffer of buffers) buffer.destroy();
      },
    };
  } catch (error) {
    for (const buffer of buffers) buffer.destroy();
    throw error;
  }
}
