import { skinVertexAttributesCpu } from '../../../../src/terra/gltf/animation/gltf-cpu-skinning.ts';

export class GltfRealtimeSkinningDemoError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfRealtimeSkinningDemoError';
  }
}

export interface GltfRealtimeSkinningStats {
  readonly vertexCount: number;
  readonly triangleCount: number;
  readonly matrixUploadBytesPerFrame: number;
  readonly frameReadbacks: 0;
}

export interface GltfRealtimeSkinningDemo {
  readonly stats: GltfRealtimeSkinningStats;
  /** Start compute + render animation. Does not map/read buffers in the frame loop. */
  start(): void;
  stop(): void;
  /** One-time setup verification using a staging readback and the CPU reference. */
  verifyAgainstCpuReference(): Promise<{ maxPositionError: number; maxNormalError: number }>;
  dispose(): void;
}

interface Geometry {
  positions: Float32Array;
  normals: Float32Array;
  joints: Uint8Array;
  weights: Float32Array;
  colors: Float32Array;
  indices: Uint32Array;
}

const COMPUTE_SHADER = `
struct Vec4Buffer { values: array<vec4<f32>> };
struct U32Vec4Buffer { values: array<vec4<u32>> };
struct MatrixBuffer { values: array<mat4x4<f32>> };
struct Params { vertexCount: u32, pad0: u32, pad1: u32, pad2: u32 };

@group(0) @binding(0) var<storage, read> inputPositions: Vec4Buffer;
@group(0) @binding(1) var<storage, read> inputNormals: Vec4Buffer;
@group(0) @binding(2) var<storage, read> joints0: U32Vec4Buffer;
@group(0) @binding(3) var<storage, read> weights0: Vec4Buffer;
@group(0) @binding(4) var<storage, read> jointMatrices: MatrixBuffer;
@group(0) @binding(5) var<storage, read_write> outputPositions: Vec4Buffer;
@group(0) @binding(6) var<storage, read_write> outputNormals: Vec4Buffer;
@group(0) @binding(7) var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let vertex = id.x;
  if (vertex >= params.vertexCount) { return; }

  let joints = joints0.values[vertex];
  let weights = weights0.values[vertex];
  var blend = mat4x4<f32>(
    vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0)
  );
  var totalWeight = 0.0;
  for (var k = 0u; k < 4u; k += 1u) {
    if (weights[k] > 0.0) {
      let matrix = jointMatrices.values[joints[k]];
      blend[0] += matrix[0] * weights[k];
      blend[1] += matrix[1] * weights[k];
      blend[2] += matrix[2] * weights[k];
      blend[3] += matrix[3] * weights[k];
      totalWeight += weights[k];
    }
  }
  blend = mat4x4<f32>(
    blend[0] / totalWeight, blend[1] / totalWeight,
    blend[2] / totalWeight, blend[3] / totalWeight
  );

  let position = blend * vec4<f32>(inputPositions.values[vertex].xyz, 1.0);
  outputPositions.values[vertex] = vec4<f32>(position.xyz, 1.0);

  let a = blend[0].xyz;
  let b = blend[1].xyz;
  let c = blend[2].xyz;
  let co0 = cross(b, c);
  let co1 = cross(c, a);
  let co2 = cross(a, b);
  let determinant = dot(a, co0);
  let normalMatrix = mat3x3<f32>(co0 / determinant, co1 / determinant, co2 / determinant);
  let normal = normalize(normalMatrix * inputNormals.values[vertex].xyz);
  outputNormals.values[vertex] = vec4<f32>(normal, 0.0);
}
`;

const RENDER_SHADER = `
struct VertexOutput {
  @builtin(position) clipPosition: vec4<f32>,
  @location(0) color: vec3<f32>,
  @location(1) normal: vec3<f32>,
};

@vertex
fn vertexMain(
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) color: vec4<f32>
) -> VertexOutput {
  var output: VertexOutput;
  output.clipPosition = vec4<f32>(position.x / 2.6, position.y / 1.55, 0.5 + position.z * 0.04, 1.0);
  output.color = color.rgb;
  output.normal = normalize(normal);
  return output;
}

@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4<f32> {
  let lightDirection = normalize(vec3<f32>(0.3, 0.5, 1.0));
  let diffuse = max(dot(normalize(input.normal), lightDirection), 0.0);
  let lighting = 0.32 + 0.68 * diffuse;
  return vec4<f32>(input.color * lighting, 1.0);
}
`;

function makeRibbon(): Geometry {
  const segments = 52;
  const across = 8;
  const vertexCount = (segments + 1) * (across + 1);
  const positions = new Float32Array(vertexCount * 3);
  const normals = new Float32Array(vertexCount * 3);
  const joints = new Uint8Array(vertexCount * 4);
  const weights = new Float32Array(vertexCount * 4);
  const colors = new Float32Array(vertexCount * 4);
  const indices = new Uint32Array(segments * across * 6);

  let vertex = 0;
  for (let i = 0; i <= segments; i += 1) {
    const u = i / segments;
    const x = -2.2 + u * 4.4;
    for (let j = 0; j <= across; j += 1) {
      const v = j / across * 2 - 1;
      const y = v * 0.48;
      const z = 0.16 * Math.sin(x * 1.8) * (1 - 0.22 * v * v);
      const dzdx = 0.288 * Math.cos(x * 1.8) * (1 - 0.22 * v * v);
      const dzdy = -0.16 * Math.sin(x * 1.8) * 0.44 * v / 0.48;
      const nx = -dzdx;
      const ny = -dzdy;
      const nz = 1;
      const normalLength = Math.hypot(nx, ny, nz);

      const offset = vertex * 3;
      positions[offset] = x;
      positions[offset + 1] = y;
      positions[offset + 2] = z;
      normals[offset] = nx / normalLength;
      normals[offset + 1] = ny / normalLength;
      normals[offset + 2] = nz / normalLength;

      const boneBlend = Math.max(0, Math.min(1, (1.1 - x) / 2.2));
      const jointOffset = vertex * 4;
      joints[jointOffset] = 0;
      joints[jointOffset + 1] = 1;
      joints[jointOffset + 2] = 0;
      joints[jointOffset + 3] = 0;
      weights[jointOffset] = boneBlend;
      weights[jointOffset + 1] = 1 - boneBlend;
      weights[jointOffset + 2] = 0;
      weights[jointOffset + 3] = 0;

      const colorOffset = vertex * 4;
      colors[colorOffset] = 0.12 + 0.74 * u;
      colors[colorOffset + 1] = 0.34 + 0.35 * (1 - Math.abs(v));
      colors[colorOffset + 2] = 0.92 - 0.56 * u;
      colors[colorOffset + 3] = 1;
      vertex += 1;
    }
  }

  let index = 0;
  for (let i = 0; i < segments; i += 1) {
    for (let j = 0; j < across; j += 1) {
      const a = i * (across + 1) + j;
      const b = (i + 1) * (across + 1) + j;
      const c = a + 1;
      const d = b + 1;
      indices[index++] = a;
      indices[index++] = b;
      indices[index++] = c;
      indices[index++] = b;
      indices[index++] = d;
      indices[index++] = c;
    }
  }
  return { positions, normals, joints, weights, colors, indices };
}

function packVec3(values: Float32Array): Float32Array {
  const output = new Float32Array(values.length / 3 * 4);
  for (let vertex = 0; vertex < values.length / 3; vertex += 1) {
    const source = vertex * 3;
    const target = vertex * 4;
    output[target] = values[source]!;
    output[target + 1] = values[source + 1]!;
    output[target + 2] = values[source + 2]!;
  }
  return output;
}

function writeJointMatrices(matrices: Float32Array<ArrayBuffer>, angle0: number, angle1: number): void {
  const pivots = [-0.9, 0.9];
  const angles = [angle0, angle1];
  matrices.fill(0);
  for (let joint = 0; joint < 2; joint += 1) {
    const pivot = pivots[joint]!;
    const angle = angles[joint]!;
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    const o = joint * 16;
    matrices[o] = c;
    matrices[o + 1] = s;
    matrices[o + 4] = -s;
    matrices[o + 5] = c;
    matrices[o + 10] = 1;
    matrices[o + 12] = pivot - c * pivot;
    matrices[o + 13] = -s * pivot;
    matrices[o + 15] = 1;
  }
}

function makeJointMatrices(angle0: number, angle1: number): Float32Array<ArrayBuffer> {
  const matrices = new Float32Array(new ArrayBuffer(32 * Float32Array.BYTES_PER_ELEMENT));
  writeJointMatrices(matrices, angle0, angle1);
  return matrices;
}

function addCpuAccessor(
  chunks: Uint8Array[],
  bufferViews: Record<string, number>[],
  accessors: Record<string, unknown>[],
  values: ArrayBufferView,
  componentType: number,
  type: string,
  count: number,
): number {
  const bytes = new Uint8Array(values.buffer, values.byteOffset, values.byteLength).slice();
  const byteOffset = chunks.reduce((sum, chunk) => sum + chunk.byteLength, 0);
  const bufferView = bufferViews.length;
  bufferViews.push({ buffer: 0, byteOffset, byteLength: bytes.byteLength });
  accessors.push({ bufferView, componentType, type, count });
  chunks.push(bytes);
  return accessors.length - 1;
}

function makeCpuReferenceDocument(geometry: Geometry): {
  document: unknown;
  binary: Uint8Array;
  accessors: { position: number; normal: number; joints0: number; weights0: number };
} {
  const chunks: Uint8Array[] = [];
  const bufferViews: Record<string, number>[] = [];
  const accessors: Record<string, unknown>[] = [];
  const count = geometry.positions.length / 3;
  const position = addCpuAccessor(chunks, bufferViews, accessors, geometry.positions, 5126, 'VEC3', count);
  const normal = addCpuAccessor(chunks, bufferViews, accessors, geometry.normals, 5126, 'VEC3', count);
  const joints0 = addCpuAccessor(chunks, bufferViews, accessors, geometry.joints, 5121, 'VEC4', count);
  const weights0 = addCpuAccessor(chunks, bufferViews, accessors, geometry.weights, 5126, 'VEC4', count);
  const byteLength = chunks.reduce((sum, chunk) => sum + chunk.byteLength, 0);
  const binary = new Uint8Array(byteLength);
  let offset = 0;
  for (const chunk of chunks) {
    binary.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return {
    document: { buffers: [{ byteLength }], bufferViews, accessors },
    binary,
    accessors: { position, normal, joints0, weights0 },
  };
}

function maxDifference(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== b.length) return Number.POSITIVE_INFINITY;
  let maximum = 0;
  for (let i = 0; i < a.length; i += 1) maximum = Math.max(maximum, Math.abs(a[i]! - b[i]!));
  return maximum;
}

function assertAffineAndStable(matrices: Float32Array, geometry: Geometry): void {
  for (let joint = 0; joint < 2; joint += 1) {
    const o = joint * 16;
    for (let component = 0; component < 16; component += 1) {
      if (!Number.isFinite(matrices[o + component])) {
        throw new GltfRealtimeSkinningDemoError(`joint matrix ${joint} is non-finite`);
      }
    }
    if (matrices[o + 3] !== 0 || matrices[o + 7] !== 0 || matrices[o + 11] !== 0 || matrices[o + 15] !== 1) {
      throw new GltfRealtimeSkinningDemoError(`joint matrix ${joint} is not affine`);
    }
  }
  for (let vertex = 0; vertex < geometry.positions.length / 3; vertex += 1) {
    let a00 = 0, a01 = 0, a02 = 0;
    let a10 = 0, a11 = 0, a12 = 0;
    let a20 = 0, a21 = 0, a22 = 0;
    for (let influence = 0; influence < 2; influence += 1) {
      const weight = geometry.weights[vertex * 4 + influence]!;
      const matrix = geometry.joints[vertex * 4 + influence]! * 16;
      a00 += matrices[matrix]! * weight; a01 += matrices[matrix + 4]! * weight; a02 += matrices[matrix + 8]! * weight;
      a10 += matrices[matrix + 1]! * weight; a11 += matrices[matrix + 5]! * weight; a12 += matrices[matrix + 9]! * weight;
      a20 += matrices[matrix + 2]! * weight; a21 += matrices[matrix + 6]! * weight; a22 += matrices[matrix + 10]! * weight;
    }
    const determinant = a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) + a02 * (a10 * a21 - a11 * a20);
    if (!Number.isFinite(determinant) || Math.abs(determinant) < 1e-5) {
      throw new GltfRealtimeSkinningDemoError(`vertex ${vertex} has a singular or unstable blended transform`);
    }
  }
}

function createMappedBuffer(device: GPUDevice, label: string, bytes: ArrayBufferView, usage: GPUBufferUsageFlags): GPUBuffer {
  const buffer = device.createBuffer({ label, size: Math.max(16, bytes.byteLength), usage, mappedAtCreation: true });
  new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength));
  buffer.unmap();
  return buffer;
}

export async function createGltfRealtimeSkinningRibbonDemo(
  device: GPUDevice,
  canvas: HTMLCanvasElement,
  format: GPUTextureFormat,
): Promise<GltfRealtimeSkinningDemo> {
  const context = canvas.getContext('webgpu');
  if (!context) throw new GltfRealtimeSkinningDemoError('Canvas WebGPU context is unavailable');

  const geometry = makeRibbon();
  // The animated angles are bounded to +/-0.78 rad; validate the worst blend once,
  // not by scanning the vertices during every animation frame.
  assertAffineAndStable(makeJointMatrices(0.78, -0.78), geometry);
  const frameMatrices = makeJointMatrices(0, 0);
  const vertexCount = geometry.positions.length / 3;
  const triangleCount = geometry.indices.length / 3;
  const storageBytes = vertexCount * 16;
  if (storageBytes > device.limits.maxStorageBufferBindingSize || 32 * 4 > device.limits.maxStorageBufferBindingSize) {
    throw new GltfRealtimeSkinningDemoError('Ribbon exceeds this device storage-buffer binding limit');
  }
  if (Math.ceil(vertexCount / 64) > device.limits.maxComputeWorkgroupsPerDimension) {
    throw new GltfRealtimeSkinningDemoError('Ribbon exceeds this device compute dispatch limit');
  }
  if (geometry.indices.length > device.limits.maxBufferSize / 4) {
    throw new GltfRealtimeSkinningDemoError('Ribbon index buffer exceeds this device buffer limit');
  }

  const canvasRect = canvas.getBoundingClientRect();
  const pixelRatio = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.max(1, Math.floor(canvasRect.width * pixelRatio));
  canvas.height = Math.max(1, Math.floor(canvasRect.height * pixelRatio));
  context.configure({ device, format, alphaMode: 'opaque' });

  const created: GPUBuffer[] = [];
  let depthTexture: GPUTexture | undefined;
  let frameRequest = 0;
  let disposed = false;

  device.pushErrorScope('validation');
  let scopeOpen = true;
  let computePipeline: GPUComputePipeline;
  let renderPipeline: GPURenderPipeline;
  let computeBindGroup: GPUBindGroup;
  let inputPosition: GPUBuffer;
  let inputNormal: GPUBuffer;
  let jointIndexBuffer: GPUBuffer;
  let weightBuffer: GPUBuffer;
  let jointMatrixBuffer: GPUBuffer;
  let outputPosition: GPUBuffer;
  let outputNormal: GPUBuffer;
  let colorBuffer: GPUBuffer;
  let indexBuffer: GPUBuffer;
  let paramsBuffer: GPUBuffer;
  let verifyPositionStaging: GPUBuffer;
  let verifyNormalStaging: GPUBuffer;

  try {
    inputPosition = createMappedBuffer(device, 'ribbon bind positions', packVec3(geometry.positions), GPUBufferUsage.STORAGE);
    created.push(inputPosition);
    inputNormal = createMappedBuffer(device, 'ribbon bind normals', packVec3(geometry.normals), GPUBufferUsage.STORAGE);
    created.push(inputNormal);
    const packedJointIndices = new Uint32Array(geometry.joints);
    jointIndexBuffer = createMappedBuffer(device, 'ribbon joint indices', packedJointIndices, GPUBufferUsage.STORAGE);
    created.push(jointIndexBuffer);
    weightBuffer = createMappedBuffer(device, 'ribbon joint weights', geometry.weights, GPUBufferUsage.STORAGE);
    created.push(weightBuffer);
    jointMatrixBuffer = createMappedBuffer(device, 'ribbon joint matrices', makeJointMatrices(0, 0), GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    created.push(jointMatrixBuffer);
    outputPosition = device.createBuffer({
      label: 'ribbon skinned positions',
      size: storageBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_SRC,
    });
    created.push(outputPosition);
    outputNormal = device.createBuffer({
      label: 'ribbon skinned normals',
      size: storageBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_SRC,
    });
    created.push(outputNormal);
    colorBuffer = createMappedBuffer(device, 'ribbon colors', geometry.colors, GPUBufferUsage.VERTEX);
    created.push(colorBuffer);
    indexBuffer = createMappedBuffer(device, 'ribbon indices', geometry.indices, GPUBufferUsage.INDEX);
    created.push(indexBuffer);
    paramsBuffer = createMappedBuffer(device, 'ribbon parameters', new Uint32Array([vertexCount, 0, 0, 0]), GPUBufferUsage.UNIFORM);
    created.push(paramsBuffer);

    verifyPositionStaging = device.createBuffer({
      label: 'one-time CPU reference positions',
      size: storageBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    created.push(verifyPositionStaging);
    verifyNormalStaging = device.createBuffer({
      label: 'one-time CPU reference normals',
      size: storageBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    created.push(verifyNormalStaging);

    const computeModule = device.createShaderModule({ label: 'ribbon skin compute shader', code: COMPUTE_SHADER });
    computePipeline = await device.createComputePipelineAsync({
      label: 'ribbon skin compute pipeline',
      layout: 'auto',
      compute: { module: computeModule, entryPoint: 'main' },
    });
    const renderModule = device.createShaderModule({ label: 'ribbon lighting render shader', code: RENDER_SHADER });
    renderPipeline = await device.createRenderPipelineAsync({
      label: 'ribbon render pipeline',
      layout: 'auto',
      vertex: {
        module: renderModule,
        entryPoint: 'vertexMain',
        buffers: [
          { arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] },
          { arrayStride: 16, attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x3' }] },
          { arrayStride: 16, attributes: [{ shaderLocation: 2, offset: 0, format: 'float32x4' }] },
        ],
      },
      fragment: {
        module: renderModule,
        entryPoint: 'fragmentMain',
        targets: [{ format }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });
    computeBindGroup = device.createBindGroup({
      label: 'ribbon compute inputs/outputs',
      layout: computePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: inputPosition } },
        { binding: 1, resource: { buffer: inputNormal } },
        { binding: 2, resource: { buffer: jointIndexBuffer } },
        { binding: 3, resource: { buffer: weightBuffer } },
        { binding: 4, resource: { buffer: jointMatrixBuffer } },
        { binding: 5, resource: { buffer: outputPosition } },
        { binding: 6, resource: { buffer: outputNormal } },
        { binding: 7, resource: { buffer: paramsBuffer } },
      ],
    });
    scopeOpen = false;
    const validationError = await device.popErrorScope();
    if (validationError !== null) {
      throw new GltfRealtimeSkinningDemoError(`WebGPU setup validation failed: ${validationError.message}`);
    }
  } catch (error) {
    if (scopeOpen) {
      scopeOpen = false;
      try { await device.popErrorScope(); } catch { /* Preserve the original setup failure. */ }
    }
    for (const buffer of created) buffer.destroy();
    context.unconfigure();
    throw error;
  }

  const recreateDepth = (): void => {
    depthTexture?.destroy();
    depthTexture = device.createTexture({
      label: 'ribbon depth',
      size: [canvas.width, canvas.height, 1],
      format: 'depth24plus',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
  };
  recreateDepth();

  const stats: GltfRealtimeSkinningStats = {
    vertexCount,
    triangleCount,
    matrixUploadBytesPerFrame: 2 * 16 * 4,
    frameReadbacks: 0,
  };

  const verifyAgainstCpuReference = async (): Promise<{ maxPositionError: number; maxNormalError: number }> => {
    if (disposed) throw new GltfRealtimeSkinningDemoError('Demo has been disposed');
    const matrices = makeJointMatrices(0.48, -0.62);
    assertAffineAndStable(matrices, geometry);
    device.queue.writeBuffer(jointMatrixBuffer, 0, matrices);
    const encoder = device.createCommandEncoder({ label: 'one-time skin reference readback' });
    const computePass = encoder.beginComputePass();
    computePass.setPipeline(computePipeline);
    computePass.setBindGroup(0, computeBindGroup);
    computePass.dispatchWorkgroups(Math.ceil(vertexCount / 64));
    computePass.end();
    encoder.copyBufferToBuffer(outputPosition, 0, verifyPositionStaging, 0, storageBytes);
    encoder.copyBufferToBuffer(outputNormal, 0, verifyNormalStaging, 0, storageBytes);
    device.queue.submit([encoder.finish()]);
    await Promise.all([
      verifyPositionStaging.mapAsync(GPUMapMode.READ),
      verifyNormalStaging.mapAsync(GPUMapMode.READ),
    ]);
    const packedGpuPositions = new Float32Array(verifyPositionStaging.getMappedRange().slice(0));
    const packedGpuNormals = new Float32Array(verifyNormalStaging.getMappedRange().slice(0));
    verifyPositionStaging.unmap();
    verifyNormalStaging.unmap();

    const reference = makeCpuReferenceDocument(geometry);
    const cpu = skinVertexAttributesCpu(reference.document, [reference.binary], reference.accessors, matrices);
    const gpuPositions = new Float32Array(vertexCount * 3);
    const gpuNormals = new Float32Array(vertexCount * 3);
    for (let vertex = 0; vertex < vertexCount; vertex += 1) {
      for (let component = 0; component < 3; component += 1) {
        gpuPositions[vertex * 3 + component] = packedGpuPositions[vertex * 4 + component]!;
        gpuNormals[vertex * 3 + component] = packedGpuNormals[vertex * 4 + component]!;
      }
    }
    const maxPositionError = maxDifference(gpuPositions, cpu.positions);
    const maxNormalError = maxDifference(gpuNormals, cpu.normals!);
    if (maxPositionError > 2e-4 || maxNormalError > 2e-4) {
      throw new GltfRealtimeSkinningDemoError(`GPU/CPU mismatch: position error ${maxPositionError}, normal error ${maxNormalError}`);
    }
    return { maxPositionError, maxNormalError };
  };

  const renderFrame = (timeSeconds: number): void => {
    if (disposed) return;
    const angle0 = 0.72 * Math.sin(timeSeconds * 1.25);
    const angle1 = 0.78 * Math.sin(timeSeconds * 1.08 + 0.82);
    writeJointMatrices(frameMatrices, angle0, angle1);
    device.queue.writeBuffer(jointMatrixBuffer, 0, frameMatrices);

    if (canvas.width !== Math.floor(canvas.getBoundingClientRect().width * Math.min(2, window.devicePixelRatio || 1))
      || canvas.height !== Math.floor(canvas.getBoundingClientRect().height * Math.min(2, window.devicePixelRatio || 1))) {
      const rect = canvas.getBoundingClientRect();
      const ratio = Math.min(2, window.devicePixelRatio || 1);
      canvas.width = Math.max(1, Math.floor(rect.width * ratio));
      canvas.height = Math.max(1, Math.floor(rect.height * ratio));
      context.configure({ device, format, alphaMode: 'opaque' });
      recreateDepth();
    }

    const encoder = device.createCommandEncoder({ label: 'ribbon compute and render frame' });
    const computePass = encoder.beginComputePass();
    computePass.setPipeline(computePipeline);
    computePass.setBindGroup(0, computeBindGroup);
    computePass.dispatchWorkgroups(Math.ceil(vertexCount / 64));
    computePass.end();

    const view = context.getCurrentTexture().createView();
    const renderPass = encoder.beginRenderPass({
      colorAttachments: [{
        view,
        clearValue: { r: 0.035, g: 0.055, b: 0.09, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: depthTexture!.createView(),
        depthClearValue: 1,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    renderPass.setPipeline(renderPipeline);
    renderPass.setVertexBuffer(0, outputPosition);
    renderPass.setVertexBuffer(1, outputNormal);
    renderPass.setVertexBuffer(2, colorBuffer);
    renderPass.setIndexBuffer(indexBuffer, 'uint32');
    renderPass.drawIndexed(geometry.indices.length);
    renderPass.end();
    device.queue.submit([encoder.finish()]);
  };

  const tick = (timestampMilliseconds: number): void => {
    if (disposed) return;
    renderFrame(timestampMilliseconds / 1000);
    frameRequest = requestAnimationFrame(tick);
  };

  return {
    stats,
    start(): void {
      if (disposed || frameRequest !== 0) return;
      frameRequest = requestAnimationFrame(tick);
    },
    stop(): void {
      if (frameRequest !== 0) cancelAnimationFrame(frameRequest);
      frameRequest = 0;
    },
    verifyAgainstCpuReference,
    dispose(): void {
      if (disposed) return;
      disposed = true;
      if (frameRequest !== 0) cancelAnimationFrame(frameRequest);
      frameRequest = 0;
      depthTexture?.destroy();
      for (const buffer of created) {
        if (buffer.mapState === 'mapped') buffer.unmap();
        buffer.destroy();
      }
      context.unconfigure();
    },
  };
}
