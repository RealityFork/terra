import { primitiveBounds } from './static-renderer-picking.ts';
import { mixedLodMaxLevels } from './static-renderer-mixed-lod.ts';
import type { DrawPrimitive } from './static-renderer-state.ts';

export interface MixedFrustumBatch {
  readonly source: DrawPrimitive;
  readonly first: number;
  readonly count: number;
}

const instancesPerWorkgroup = 64;
const batchBytes = 80;
const workgroupBytes = 8;
const commandBytes = 20;
const frustumBytes = 272;

function frustumShader(modelStride: number, maxLevels: number): string {
  return /* wgsl */ `
struct ModelRow { @size(${modelStride}) transform: mat4x4<f32> }
struct Batch {
  lower: vec4<f32>,
  upper: vec4<f32>,
  first: u32,
  visibleFirst: u32,
  count: u32,
  canCull: u32,
  errors: vec4<f32>,
  commandFirst: u32,
  visibleStride: u32,
  levelCount: u32,
  padding: u32,
}
struct Workgroup { batch: u32, first: u32 }
struct DrawCommand {
  indexCount: u32,
  instanceCount: atomic<u32>,
  firstIndex: u32,
  baseVertex: i32,
  firstInstance: u32,
}

struct Frustum {
  planes: array<vec4<f32>, 6>,
  magnitudes: array<vec4<f32>, 6>,
  clipFromWorld: mat4x4<f32>,
  lodViewport: vec4<f32>,
}
@group(0) @binding(0) var<uniform> frustum: Frustum;
@group(0) @binding(1) var<storage, read> models: array<ModelRow>;
@group(0) @binding(2) var<storage, read> sourceSlots: array<u32>;
@group(0) @binding(3) var<storage, read> batches: array<Batch>;
@group(0) @binding(4) var<storage, read> workgroups: array<Workgroup>;
@group(0) @binding(5) var<storage, read_write> visibleSlots: array<u32>;
@group(0) @binding(6) var<storage, read_write> commands: array<DrawCommand>;

var<workgroup> visibleCounts: array<atomic<u32>, ${maxLevels}>;
var<workgroup> visibleStarts: array<u32, ${maxLevels}>;

fn visible(batch: Batch, model: mat4x4<f32>) -> bool {
  if (batch.canCull == 0u) { return true; }
  let lo = batch.lower.xyz;
  let hi = batch.upper.xyz;
  let extent = max(abs(lo), abs(hi));
  for (var i = 0u; i < 6u; i++) {
    let plane = frustum.planes[i];
    let localPlane = plane * model;
    let support = select(lo, hi, localPlane.xyz >= vec3<f32>(0.0));
    let maximum = dot(localPlane, vec4<f32>(support, 1.0));
    if (maximum < 0.0) {
      // Bound intermediate products as well as the final dot product.
      let worldMagnitude = abs(model[0]) * extent.x + abs(model[1]) * extent.y +
        abs(model[2]) * extent.z + abs(model[3]);
      let margin = max(1.0, dot(frustum.magnitudes[i], worldMagnitude)) * 0.00002;
      if (maximum < -margin) { return false; }
    }
  }
  return true;
}

// Largest singular value from the diagonal and off-diagonal entries of a 2x2 Gram matrix.
fn maxPixelStretch(xx: f32, yy: f32, xy: f32) -> f32 {
  let spread = length(vec2<f32>(xx - yy, 2.0 * xy));
  return sqrt(0.5 * (xx + yy + spread));
}

fn chooseLod(batch: Batch, model: mat4x4<f32>) -> u32 {
  if (${maxLevels} == 1 || batch.levelCount <= 1u || batch.canCull == 0u) { return 0u; }
  let rows = transpose(frustum.clipFromWorld * model);
  let center = vec4<f32>(0.5 * batch.lower.xyz + 0.5 * batch.upper.xyz, 1.0);
  let extent = 0.5 * batch.upper.xyz - 0.5 * batch.lower.xyz;
  let minimumW = dot(rows[3], center) - dot(abs(rows[3].xyz), extent);
  let minimumZ = dot(rows[2], center) - dot(abs(rows[2].xyz), extent);
  if (!(minimumW > 0.00001 && minimumZ > 0.00001)) { return 0u; }
  let zLength = length(rows[2].xyz);
  if (all(rows[3].xyz == vec3<f32>(0.0))) {
    // Exact maximum magnification of the 2×3 orthographic pixel transform.
    let xAxis = rows[0].xyz * (frustum.lodViewport.x * 0.5 / minimumW);
    let yAxis = rows[1].xyz * (frustum.lodViewport.y * 0.5 / minimumW);
    let xx = dot(xAxis, xAxis);
    let yy = dot(yAxis, yAxis);
    let xy = dot(xAxis, yAxis);
    let pixelScale = maxPixelStretch(xx, yy, xy);
    for (var level = batch.levelCount - 1u; level > 0u; level -= 1u) {
      let error = batch.errors[level - 1u];
      if (minimumZ - error * zLength > 0.00001 && pixelScale * error <= frustum.lodViewport.z) { return level; }
    }
    return 0u;
  }
  let upperNdc = vec2<f32>(
    abs(dot(rows[0], center)) + dot(abs(rows[0].xyz), extent),
    abs(dot(rows[1], center)) + dot(abs(rows[1].xyz), extent)
  ) / minimumW;
  // For a displacement d, the pixel delta has rows (x - pixel.x*w, y - pixel.y*w)
  // applied to d, divided by the displaced clip W. Bound the Gram entries over
  // the entire AABB, including off-axis perspective, shear and nonuniform scale.
  let halfViewport = frustum.lodViewport.xy * 0.5;
  let x = rows[0].xyz * halfViewport.x;
  let y = rows[1].xyz * halfViewport.y;
  let w = rows[3].xyz;
  let p = upperNdc * halfViewport;
  let ww = dot(w, w);
  let xw = abs(dot(x, w));
  let yw = abs(dot(y, w));
  let xx = dot(x, x) + 2.0 * p.x * xw + p.x * p.x * ww;
  let yy = dot(y, y) + 2.0 * p.y * yw + p.y * p.y * ww;
  let xy = abs(dot(x, y)) + p.x * yw + p.y * xw + p.x * p.y * ww;
  let pixelStretch = maxPixelStretch(xx, yy, xy) * 1.00001;
  let wLength = sqrt(ww);
  for (var level = batch.levelCount - 1u; level > 0u; level -= 1u) {
    let error = batch.errors[level - 1u];
    let deltaW = error * wLength;
    let safeW = minimumW - deltaW;
    if (!(safeW > 0.00001 && minimumZ - error * zLength > 0.00001)) { continue; }
    if (error * pixelStretch / safeW <= frustum.lodViewport.z) { return level; }
  }
  return 0u;
}

@compute @workgroup_size(${instancesPerWorkgroup})
fn cull(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let workIndex = group.y * grid.x + group.x;
  if (workIndex >= u32(frustum.lodViewport.w)) { return; }
  let work = workgroups[workIndex];
  let batch = batches[work.batch];
  if (lane < batch.levelCount) { atomicStore(&visibleCounts[lane], 0u); }
  workgroupBarrier();
  let item = work.first + lane;
  var slot = 0u;
  var localIndex = 0u;
  var level = 0u;
  var kept = false;
  if (item < batch.count) {
    slot = sourceSlots[batch.first + item];
    let model = models[slot].transform;
    if (visible(batch, model)) {
      level = chooseLod(batch, model);
      localIndex = atomicAdd(&visibleCounts[level], 1u);
      kept = true;
    }
  }
  workgroupBarrier();
  if (lane < batch.levelCount) {
    let count = atomicLoad(&visibleCounts[lane]);
    if (count > 0u) {
      visibleStarts[lane] = atomicAdd(&commands[batch.commandFirst + lane].instanceCount, count);
    }
  }
  workgroupBarrier();
  if (kept) { visibleSlots[batch.visibleFirst + level * batch.visibleStride + visibleStarts[level] + localIndex] = slot; }
}
`;
}

/** Planes use WebGPU clip space: -w <= x,y <= w and 0 <= z <= w. */
function writePlanes(planes: Float32Array, matrix: Float32Array): boolean {
  for (let col = 0; col < 4; col++) {
    const offset = col * 4;
    const x = matrix[offset]!, y = matrix[offset + 1]!, z = matrix[offset + 2]!, w = matrix[offset + 3]!;
    planes[col] = w + x;
    planes[4 + col] = w - x;
    planes[8 + col] = w + y;
    planes[12 + col] = w - y;
    planes[16 + col] = z;
    planes[20 + col] = w - z;
    // Track both source rows to cover rounding before they cancel in a plane.
    planes[24 + col] = planes[28 + col] = Math.abs(w) + Math.abs(x);
    planes[32 + col] = planes[36 + col] = Math.abs(w) + Math.abs(y);
    planes[40 + col] = Math.abs(z);
    planes[44 + col] = Math.abs(w) + Math.abs(z);
  }
  for (let i = 0; i < 48; i++) if (!Number.isFinite(planes[i])) return false;
  return true;
}

/** One indirect command per material batch. Storage slices keep firstInstance at zero. */
export function createMixedSceneFrustum(
  device: GPUDevice, capacity: number, stride: number, modelLayout: GPUBindGroupLayout, pixelTolerance?: number, vertexSlots = false,
) {
  const maxLevels = pixelTolerance === undefined ? 1 : mixedLodMaxLevels;
  const maxCommands = capacity * maxLevels;
  const alignment = device.limits.minStorageBufferOffsetAlignment;
  const poolBytes = capacity * (batchBytes + workgroupBytes) + 2 * maxCommands * commandBytes + frustumBytes;
  const batchRows = new ArrayBuffer(capacity * batchBytes);
  const bounds = new Float32Array(batchRows);
  const meta = new Uint32Array(batchRows);
  const workgroups = new Uint32Array(capacity * workgroupBytes / 4);
  const commands = new Uint32Array(maxCommands * commandBytes / 4);
  const firstCommands = new Uint32Array(capacity);
  const planes = new Float32Array(frustumBytes / 4);
  const owned: GPUBuffer[] = [];
  let visibility: GPUBuffer | undefined;
  let visibilityBytes = 0;
  let sourceMap: GPUBuffer;
  let batchBuffer: GPUBuffer;
  let workgroupBuffer: GPUBuffer;
  let initialCommands: GPUBuffer;
  let indirect: GPUBuffer;
  let planeBuffer: GPUBuffer;
  let pipeline: GPUComputePipeline;
  let computeBinding: GPUBindGroup;
  let modelBuffer: GPUBuffer;
  let drawBindings: GPUBindGroup[] = [];
  let commandCount = 0;
  let groupCount = 0;
  // Keep the last uploaded camera in the uniform mirror. Callers may reuse the input array.
  const previousView = planes.subarray(48, 64);
  let cameraUploaded = false;
  let previousWidth = 0, previousHeight = 0;
  let dirty = true;

  function allocate(label: string, size: number, usage: number): GPUBuffer {
    const buffer = device.createBuffer({ label: 'Terra mixed frustum ' + label, size, usage });
    owned.push(buffer);
    return buffer;
  }

  return {
    get gpuBytes() { return poolBytes + visibilityBytes; },
    cpuBytes: batchRows.byteLength + workgroups.byteLength + commands.byteLength + planes.byteLength + firstCommands.byteLength,
    prepare(models: GPUBuffer, sourceSlots: GPUBuffer) {
      const largest = Math.max(batchRows.byteLength, workgroups.byteLength, commands.byteLength);
      if (largest > device.limits.maxBufferSize || largest > device.limits.maxStorageBufferBindingSize) {
        throw new RangeError('Mixed scene visibility pool exceeds device buffer limits');
      }
      const common = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
      modelBuffer = models;
      sourceMap = sourceSlots;
      batchBuffer = allocate('batch bounds', batchRows.byteLength, common);
      workgroupBuffer = allocate('workgroups', workgroups.byteLength, common);
      initialCommands = allocate('reset commands', commands.byteLength, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
      indirect = allocate('draw commands', commands.byteLength, common | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC);
      planeBuffer = allocate('camera planes', frustumBytes, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
      const module = device.createShaderModule({ label: 'Terra mixed frustum shader', code: frustumShader(stride, maxLevels) });
      pipeline = device.createComputePipeline({ label: 'Terra mixed frustum culling', layout: 'auto', compute: { module, entryPoint: 'cull' } });
    },

    setBatches(batches: readonly (Pick<MixedFrustumBatch,'first'|'count'> & {
      readonly source: Pick<DrawPrimitive,'indexCount'|'mixedLod'> & Partial<Pick<DrawPrimitive,'primitive'>>;
    })[], availableGpuBytes = Infinity) {
      commandCount = 0;
      groupCount = 0;
      dirty = true;
      let byteOffset = 0;
      drawBindings = [];
      let required = 0;
      for (const { source, count } of batches) {
        const levels = pixelTolerance === undefined ? 1 : source.mixedLod?.levels.length ?? 1;
        required += Math.ceil(count * 4 / alignment) * alignment * levels;
      }
      if (!required) return true;
      if (required > visibilityBytes) {
        // Both buffers exist during replacement. Keep regular instancing available at the budget limit.
        const limit = Math.min(availableGpuBytes, device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
        if (required > limit) return false;
        const size = Math.max(required, Math.min(visibilityBytes * 2, Math.floor(limit / alignment) * alignment));
        const next = device.createBuffer({ label: 'Terra mixed frustum visible slots', size, usage: GPUBufferUsage.STORAGE | (vertexSlots ? GPUBufferUsage.VERTEX : 0) });
        try {
          computeBinding = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
            entries: [planeBuffer, modelBuffer, sourceMap, batchBuffer, workgroupBuffer, next, indirect]
              .map((buffer, binding) => ({ binding, resource: { buffer } })) });
        } catch (error) {
          next.destroy();
          throw error;
        }
        visibility?.destroy();
        visibility = next;
        visibilityBytes = size;
      }
      for (const [i, { source, first, count }] of batches.entries()) {
        const base = i * batchBytes / 4;
        const lod = pixelTolerance === undefined ? undefined : source.mixedLod;
        const levels = lod?.levels ?? [source];
        const box = lod?.bounds ?? (source.primitive && primitiveBounds(source.primitive));
        if (box) {
          bounds.set(box.slice(0, 3), base);
          bounds.set(box.slice(3), base + 4);
        }
        const size = count * 4;
        const stride = Math.ceil(size / alignment) * alignment;
        meta.set([first, byteOffset / 4, count, Number(box !== undefined)], base + 8);
        meta.set([commandCount, stride / 4, levels.length, 0], base + 16);
        firstCommands[i] = commandCount;
        for (const [level, geometry] of levels.entries()) {
          if (lod && level > 0) bounds[base + 11 + level] = lod.levels[level]!.objectSpaceErrorBound * 1.000002;
          commands[commandCount * commandBytes / 4] = geometry.indexCount;
          drawBindings.push(device.createBindGroup({ layout: modelLayout, entries: [
            { binding: 0, resource: { buffer: modelBuffer } },
            { binding: 1, resource: { buffer: visibility!, offset: byteOffset, size } },
          ] }));
          commandCount++;
          byteOffset += stride;
        }
        for (let chunk = 0; chunk < count; chunk += instancesPerWorkgroup) {
          workgroups[groupCount * 2] = i;
          workgroups[groupCount * 2 + 1] = chunk;
          groupCount++;
        }
      }
      device.queue.writeBuffer(batchBuffer, 0, batchRows, 0, batches.length * batchBytes);
      device.queue.writeBuffer(workgroupBuffer, 0, workgroups.buffer, 0, groupCount * workgroupBytes);
      device.queue.writeBuffer(initialCommands, 0, commands.buffer, 0, commandCount * commandBytes);
      return true;
    },

    invalidateModels() { dirty = true; },

    encode(encoder: GPUCommandEncoder, matrix: Float32Array, width: number, height: number): boolean {
      if (!commandCount) return false;
      const resized = pixelTolerance !== undefined && (width !== previousWidth || height !== previousHeight);
      let moved = resized || !cameraUploaded;
      for (let i = 0; i < 16 && !moved; i++) moved = matrix[i] !== previousView[i];
      if (!moved && !dirty) return true;
      if (moved || planes[67] !== groupCount) {
        cameraUploaded = false;
        if (!writePlanes(planes, matrix)) return false;
        previousView.set(matrix);
        if (pixelTolerance !== undefined) {
          planes[64] = width;
          planes[65] = height;
          planes[66] = pixelTolerance;
        }
        planes[67] = groupCount;
        device.queue.writeBuffer(planeBuffer, 0, planes);
        cameraUploaded = true;
        previousWidth = width;
        previousHeight = height;
      }
      // Keep the result invalid until the parent frame actually submits this encoder.
      dirty = true;
      encoder.copyBufferToBuffer(initialCommands, 0, indirect, 0, commandCount * commandBytes);
      const pass = encoder.beginComputePass({ label: 'Terra mixed frustum culling' });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, computeBinding);
      const rows = Math.ceil(groupCount / device.limits.maxComputeWorkgroupsPerDimension);
      pass.dispatchWorkgroups(Math.ceil(groupCount / rows), rows);
      pass.end();
      return true;
    },

    markSubmitted() { dirty = false; },

    // Snapshot the commands after a submitted frame without stalling the frame path.
    copyDrawCommands(encoder: GPUCommandEncoder, destination: GPUBuffer) {
      if (commandCount) encoder.copyBufferToBuffer(indirect, 0, destination, 0, commandCount * commandBytes);
    },

    draw(pass: GPURenderPassEncoder | GPURenderBundleEncoder, batch: number, level: number, instanceSlotBuffer?: number) {
      const command = firstCommands[batch]! + level;
      if (instanceSlotBuffer !== undefined) {
        const base = batch * batchBytes / 4;
        const offset = meta[base + 9]! + level * meta[base + 17]!;
        pass.setVertexBuffer(instanceSlotBuffer, visibility!, offset * 4, meta[base + 10]! * 4);
      }
      pass.setBindGroup(2, drawBindings[command]!);
      pass.drawIndexedIndirect(indirect, command * commandBytes);
    },

    dispose() {
      for (const buffer of owned) buffer.destroy();
      owned.length = 0;
      visibility?.destroy();
      visibility = undefined;
      visibilityBytes = 0;
      drawBindings = [];
      commandCount = groupCount = 0;
      cameraUploaded = false;
      dirty = true;
    },
  };
}
