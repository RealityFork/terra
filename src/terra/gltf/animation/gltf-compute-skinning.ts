import type { CpuSkinnedVertexData } from './gltf-cpu-skinning.ts';

export class GltfComputeSkinningError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfComputeSkinningError';
  }
}

export interface GltfComputeSkinningInput {
  /** Flat xyz FLOAT positions; glTF accessor decoding is performed by the caller. */
  readonly positions: Float32Array;
  /** Optional flat xyz FLOAT normals. */
  readonly normals?: Float32Array;
  /** Flat VEC4 joint indices, already decoded to numeric values. */
  readonly joints0: ArrayLike<number>;
  /** Flat VEC4 normalized weights, already decoded to Float32 values. */
  readonly weights0: Float32Array;
}

export interface GltfComputeSkinningContext {
  /** Dispatch one pose and return GPU-readback positions/normals. */
  skin(input: GltfComputeSkinningInput, jointMatrices: Float32Array): Promise<CpuSkinnedVertexData>;
}

const WORKGROUP_SIZE = 64;

const SHADER = `
struct Vec4Buffer { values: array<vec4<f32>> };
struct U32Vec4Buffer { values: array<vec4<u32>> };
struct MatrixBuffer { values: array<mat4x4<f32>> };
struct Params { vertexCount: u32, hasNormals: u32, pad0: u32, pad1: u32 };
struct ErrorState { value: atomic<u32> };

@group(0) @binding(0) var<storage, read> positions: Vec4Buffer;
@group(0) @binding(1) var<storage, read> normals: Vec4Buffer;
@group(0) @binding(2) var<storage, read> joints0: U32Vec4Buffer;
@group(0) @binding(3) var<storage, read> weights0: Vec4Buffer;
@group(0) @binding(4) var<storage, read> jointMatrices: MatrixBuffer;
@group(0) @binding(5) var<storage, read_write> outputPositions: Vec4Buffer;
@group(0) @binding(6) var<storage, read_write> outputNormals: Vec4Buffer;
@group(0) @binding(7) var<uniform> params: Params;
@group(0) @binding(8) var<storage, read_write> errorState: ErrorState;

fn finite3(value: vec3<f32>) -> bool {
  return all(value == value) && all(abs(value) <= vec3<f32>(3.402823e38));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let vertex = id.x;
  if (vertex >= params.vertexCount) { return; }

  let indices = joints0.values[vertex];
  let weights = weights0.values[vertex];
  var blended = mat4x4<f32>(
    vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0)
  );
  var totalWeight = 0.0;
  for (var k = 0u; k < 4u; k += 1u) {
    let weight = weights[k];
    if (weight > 0.0) {
      let matrix = jointMatrices.values[indices[k]];
      blended[0] += matrix[0] * weight;
      blended[1] += matrix[1] * weight;
      blended[2] += matrix[2] * weight;
      blended[3] += matrix[3] * weight;
      totalWeight += weight;
    }
  }
  if (!(totalWeight > 0.0) || !finite3(vec3<f32>(totalWeight, 0.0, 0.0))) {
    atomicStore(&errorState.value, 2u);
    outputPositions.values[vertex] = vec4<f32>(0.0);
    outputNormals.values[vertex] = vec4<f32>(0.0);
    return;
  }
  blended = mat4x4<f32>(
    blended[0] / totalWeight,
    blended[1] / totalWeight,
    blended[2] / totalWeight,
    blended[3] / totalWeight
  );

  let p = blended * vec4<f32>(positions.values[vertex].xyz, 1.0);
  if (!finite3(p.xyz)) {
    atomicStore(&errorState.value, 2u);
    outputPositions.values[vertex] = vec4<f32>(0.0);
  } else {
    outputPositions.values[vertex] = vec4<f32>(p.xyz, 1.0);
  }

  if (params.hasNormals != 0u) {
    let a = blended[0].xyz;
    let b = blended[1].xyz;
    let c = blended[2].xyz;
    let co0 = cross(b, c);
    let co1 = cross(c, a);
    let co2 = cross(a, b);
    let determinant = dot(a, co0);
    let scale = max(max(max(abs(a.x), abs(a.y)), abs(a.z)),
      max(max(max(abs(b.x), abs(b.y)), abs(b.z)),
          max(max(abs(c.x), abs(c.y)), abs(c.z))));
    if (scale == 0.0 || abs(determinant) <= 1e-6 * scale * scale * scale || determinant != determinant) {
      atomicStore(&errorState.value, 1u);
      outputNormals.values[vertex] = vec4<f32>(0.0);
    } else {
      let normalMatrix = mat3x3<f32>(co0 / determinant, co1 / determinant, co2 / determinant);
      let n = normalize(normalMatrix * normals.values[vertex].xyz);
      if (!finite3(n)) {
        atomicStore(&errorState.value, 2u);
        outputNormals.values[vertex] = vec4<f32>(0.0);
      } else {
        outputNormals.values[vertex] = vec4<f32>(n, 0.0);
      }
    }
  } else {
    outputNormals.values[vertex] = vec4<f32>(0.0);
  }
}
`;

function validateInputs(input: GltfComputeSkinningInput, jointMatrices: Float32Array): number {
  const vertexCount = input.positions.length / 3;
  if (!Number.isInteger(vertexCount) || input.positions.length === 0) {
    throw new GltfComputeSkinningError('positions must contain one or more xyz vertices');
  }
  if (input.normals !== undefined && input.normals.length !== input.positions.length) {
    throw new GltfComputeSkinningError('normals count must match positions');
  }
  if (input.joints0.length !== vertexCount * 4 || input.weights0.length !== vertexCount * 4) {
    throw new GltfComputeSkinningError('JOINTS_0 and WEIGHTS_0 must contain one VEC4 per vertex');
  }
  if (jointMatrices.length === 0 || jointMatrices.length % 16 !== 0) {
    throw new GltfComputeSkinningError('jointMatrices must contain packed 4x4 matrices');
  }
  const jointCount = jointMatrices.length / 16;

  const checkFinite = (values: ArrayLike<number>, label: string): void => {
    for (let i = 0; i < values.length; i += 1) {
      if (!Number.isFinite(values[i])) throw new GltfComputeSkinningError(`${label}[${i}] must be finite`);
    }
  };
  checkFinite(input.positions, 'positions');
  if (input.normals !== undefined) checkFinite(input.normals, 'normals');
  checkFinite(input.weights0, 'weights');
  checkFinite(jointMatrices, 'jointMatrices');

  for (let joint = 0; joint < jointCount; joint += 1) {
    const offset = joint * 16;
    if (jointMatrices[offset + 3] !== 0 || jointMatrices[offset + 7] !== 0 || jointMatrices[offset + 11] !== 0 || jointMatrices[offset + 15] !== 1) {
      throw new GltfComputeSkinningError(`joint matrix ${joint} must be affine`);
    }
  }

  const packedJoints = new Uint32Array(input.joints0.length);
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    let weightSum = 0;
    let nonZero = 0;
    for (let influence = 0; influence < 4; influence += 1) {
      const at = vertex * 4 + influence;
      const joint = input.joints0[at]!;
      const weight = input.weights0[at]!;
      if (!Number.isInteger(joint) || joint < 0 || joint >= jointCount) {
        throw new GltfComputeSkinningError(`vertex ${vertex} JOINTS_0 entry ${joint} is out of range`);
      }
      if (weight < 0) throw new GltfComputeSkinningError(`vertex ${vertex} has a negative weight`);
      packedJoints[at] = joint;
      if (weight > 0) {
        weightSum += weight;
        nonZero += 1;
      }
    }
    if (!(weightSum > 0) || Math.abs(weightSum - 1) > 2e-7 * Math.max(nonZero, 1)) {
      throw new GltfComputeSkinningError(`vertex ${vertex} weights must be non-zero and sum to 1`);
    }

    if (input.normals !== undefined) {
      const normalOffset = vertex * 3;
      const nx = input.normals[normalOffset]!;
      const ny = input.normals[normalOffset + 1]!;
      const nz = input.normals[normalOffset + 2]!;
      if (!(Math.hypot(nx, ny, nz) > 0)) {
        throw new GltfComputeSkinningError(`vertex ${vertex} has a zero normal`);
      }
      const blended = new Float64Array(16);
      for (let influence = 0; influence < 4; influence += 1) {
        const at = vertex * 4 + influence;
        const weight = input.weights0[at]!;
        if (weight === 0) continue;
        const matrixOffset = packedJoints[at]! * 16;
        for (let component = 0; component < 16; component += 1) {
          blended[component] += weight * jointMatrices[matrixOffset + component]!;
        }
      }
      for (let component = 0; component < 16; component += 1) blended[component] /= weightSum;
      // Match the shader's conservative f32 normal-matrix singularity guard.
      const a00 = blended[0]!, a01 = blended[4]!, a02 = blended[8]!;
      const a10 = blended[1]!, a11 = blended[5]!, a12 = blended[9]!;
      const a20 = blended[2]!, a21 = blended[6]!, a22 = blended[10]!;
      const c00 = a11 * a22 - a12 * a21;
      const c01 = a12 * a20 - a10 * a22;
      const c02 = a10 * a21 - a11 * a20;
      const determinant = a00 * c00 + a01 * c01 + a02 * c02;
      const scale = Math.max(Math.abs(a00), Math.abs(a01), Math.abs(a02), Math.abs(a10), Math.abs(a11), Math.abs(a12), Math.abs(a20), Math.abs(a21), Math.abs(a22));
      if (scale === 0 || !Number.isFinite(determinant) || Math.abs(determinant) <= 1e-6 * scale * scale * scale) {
        throw new GltfComputeSkinningError(`vertex ${vertex} blended normal transform is singular or unstable for f32 compute`);
      }
    }
  }
  return vertexCount;
}

function packVec3(values: Float32Array): Float32Array {
  const packed = new Float32Array((values.length / 3) * 4);
  for (let vertex = 0; vertex < values.length / 3; vertex += 1) {
    const source = vertex * 3;
    const target = vertex * 4;
    packed[target] = values[source]!;
    packed[target + 1] = values[source + 1]!;
    packed[target + 2] = values[source + 2]!;
    packed[target + 3] = 0;
  }
  return packed;
}

function createBuffer(device: GPUDevice, label: string, data: ArrayBufferView, usage: GPUBufferUsageFlags): GPUBuffer {
  const buffer = device.createBuffer({ label, size: Math.max(16, data.byteLength), usage, mappedAtCreation: true });
  new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
  buffer.unmap();
  return buffer;
}

/**
 * Create a reusable experimental compute context. Inputs are decoded flat
 * attribute arrays and mesh-local joint matrices; glTF accessor validation is
 * the caller's responsibility (the CPU reference helper can do that).
 *
 * Each skin() call validates weights/joint bounds and weighted normal matrices
 * on CPU before dispatch, then maps GPU readback buffers and returns the result.
 * This intentionally favors explicit failures and verifiability over throughput.
 */
export async function createGltfComputeSkinningContext(device: GPUDevice): Promise<GltfComputeSkinningContext> {
  device.pushErrorScope('validation');
  let pipeline: GPUComputePipeline;
  let pipelineScopeOpen = true;
  try {
    const module = device.createShaderModule({ label: 'Terra experimental glTF skinning', code: SHADER });
    pipeline = await device.createComputePipelineAsync({
      label: 'Terra experimental glTF skinning pipeline',
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    pipelineScopeOpen = false;
    const pipelineError = await device.popErrorScope();
    if (pipelineError !== null) {
      throw new GltfComputeSkinningError(`WebGPU validation failed during pipeline creation: ${pipelineError.message}`);
    }
  } catch (error) {
    if (pipelineScopeOpen) {
      const scopeError = await device.popErrorScope();
      if (scopeError !== null) {
        throw new GltfComputeSkinningError(`WebGPU validation failed during pipeline creation: ${scopeError.message}`);
      }
    }
    throw error;
  }

  return {
    async skin(input, jointMatrices): Promise<CpuSkinnedVertexData> {
      const vertexCount = validateInputs(input, jointMatrices);
      const workgroupCount = Math.ceil(vertexCount / WORKGROUP_SIZE);
      const maxStorageBytes = device.limits.maxStorageBufferBindingSize;
      const vec4ByteLength = vertexCount * 16;
      if (workgroupCount > device.limits.maxComputeWorkgroupsPerDimension) {
        throw new GltfComputeSkinningError('vertex count exceeds the device compute workgroup limit');
      }
      if (vec4ByteLength > maxStorageBytes || jointMatrices.byteLength > maxStorageBytes) {
        throw new GltfComputeSkinningError('input or output exceeds the device storage-buffer binding limit');
      }
      const packedPositions = packVec3(input.positions);
      const packedNormals = packVec3(input.normals ?? new Float32Array(input.positions.length));
      const packedJoints = new Uint32Array(input.joints0.length);
      for (let i = 0; i < packedJoints.length; i += 1) packedJoints[i] = input.joints0[i]!;
      const params = new Uint32Array([vertexCount, input.normals === undefined ? 0 : 1, 0, 0]);
      const created: GPUBuffer[] = [];
      const trackBuffer = (buffer: GPUBuffer): GPUBuffer => {
        created.push(buffer);
        return buffer;
      };
      device.pushErrorScope('validation');
      let dispatchScopeOpen = true;
      try {
        const outputPosition = trackBuffer(device.createBuffer({ label: 'skinned positions', size: vec4ByteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }));
        const outputNormal = trackBuffer(device.createBuffer({ label: 'skinned normals', size: vec4ByteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }));
        const errorState = trackBuffer(device.createBuffer({ label: 'skinning error state', size: 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, mappedAtCreation: true }));
        new Uint32Array(errorState.getMappedRange())[0] = 0;
        errorState.unmap();
        const readbackPositions = trackBuffer(device.createBuffer({ label: 'skinned positions readback', size: vec4ByteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }));
        const readbackNormals = trackBuffer(device.createBuffer({ label: 'skinned normals readback', size: vec4ByteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }));
        const readbackError = trackBuffer(device.createBuffer({ label: 'skinning error readback', size: 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }));
        const positionBuffer = trackBuffer(createBuffer(device, 'skin input positions', packedPositions, GPUBufferUsage.STORAGE));
        const normalBuffer = trackBuffer(createBuffer(device, 'skin input normals', packedNormals, GPUBufferUsage.STORAGE));
        const jointsBuffer = trackBuffer(createBuffer(device, 'skin input joints', packedJoints, GPUBufferUsage.STORAGE));
        const weightsBuffer = trackBuffer(createBuffer(device, 'skin input weights', input.weights0, GPUBufferUsage.STORAGE));
        const matrixBuffer = trackBuffer(createBuffer(device, 'skin input joint matrices', jointMatrices, GPUBufferUsage.STORAGE));
        const paramsBuffer = trackBuffer(createBuffer(device, 'skin params', params, GPUBufferUsage.UNIFORM));

        const bindGroup = device.createBindGroup({
          label: 'skin attributes bind group',
          layout: pipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: positionBuffer } },
            { binding: 1, resource: { buffer: normalBuffer } },
            { binding: 2, resource: { buffer: jointsBuffer } },
            { binding: 3, resource: { buffer: weightsBuffer } },
            { binding: 4, resource: { buffer: matrixBuffer } },
            { binding: 5, resource: { buffer: outputPosition } },
            { binding: 6, resource: { buffer: outputNormal } },
            { binding: 7, resource: { buffer: paramsBuffer } },
            { binding: 8, resource: { buffer: errorState } },
          ],
        });
        const encoder = device.createCommandEncoder({ label: 'skin compute encoder' });
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(Math.ceil(vertexCount / WORKGROUP_SIZE));
        pass.end();
        encoder.copyBufferToBuffer(outputPosition, 0, readbackPositions, 0, vec4ByteLength);
        encoder.copyBufferToBuffer(outputNormal, 0, readbackNormals, 0, vec4ByteLength);
        encoder.copyBufferToBuffer(errorState, 0, readbackError, 0, 4);
        device.queue.submit([encoder.finish()]);
        dispatchScopeOpen = false;
        const dispatchError = await device.popErrorScope();
        if (dispatchError !== null) {
          throw new GltfComputeSkinningError(`WebGPU validation failed during dispatch encoding: ${dispatchError.message}`);
        }

        await Promise.all([
          readbackPositions.mapAsync(GPUMapMode.READ),
          readbackNormals.mapAsync(GPUMapMode.READ),
          readbackError.mapAsync(GPUMapMode.READ),
        ]);
        const errorCode = new Uint32Array(readbackError.getMappedRange())[0]!;
        if (errorCode !== 0) {
          throw new GltfComputeSkinningError(errorCode === 1 ? 'GPU detected singular blended normal transform' : 'GPU detected non-finite result');
        }
        const packedPositionResult = new Float32Array(readbackPositions.getMappedRange().slice(0));
        const packedNormalResult = new Float32Array(readbackNormals.getMappedRange().slice(0));
        const positions = new Float32Array(vertexCount * 3);
        const normals = input.normals === undefined ? undefined : new Float32Array(vertexCount * 3);
        for (let vertex = 0; vertex < vertexCount; vertex += 1) {
          for (let component = 0; component < 3; component += 1) {
            positions[vertex * 3 + component] = packedPositionResult[vertex * 4 + component]!;
            if (normals !== undefined) normals[vertex * 3 + component] = packedNormalResult[vertex * 4 + component]!;
          }
        }
        readbackPositions.unmap();
        readbackNormals.unmap();
        readbackError.unmap();
        return { positions, normals };
      } finally {
        if (dispatchScopeOpen) {
          dispatchScopeOpen = false;
          try { await device.popErrorScope(); } catch { /* Keep the original failure. */ }
        }
        for (const buffer of created) {
          if (buffer.mapState === 'mapped') {
            try { buffer.unmap(); } catch { /* Destroy below even if unmapping fails. */ }
          }
          buffer.destroy();
        }
      }
    },
  };
}
