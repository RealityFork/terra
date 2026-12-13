import { parseGLB, type GLTFDocument } from '../../../../src/terra/gltf/glb.ts';
import { readAccessor, AccessorError } from '../../../../src/terra/gltf/gltf-accessor.ts';
import {
  prepareGltfGpuMorphPrimitive,
  type GltfGpuMorphAdapterOptions,
  type PreparedGltfGpuMorphPrimitive,
} from '../../../../src/terra/gltf/animation/gltf-morph-gltf-adapter.ts';
import {
  prepareGltfMorphWeightsChannel,
  type PreparedGltfMorphWeightsChannel,
} from '../../../../src/terra/gltf/animation/gltf-morph-weights-animation.ts';
import { morphVertexAttributesCpu } from '../../../../src/terra/gltf/animation/gltf-morph-cpu.ts';
import { createGltfGpuMorphDeformer, GltfGpuMorphStatus, type GltfGpuMorphDeformer } from '../../../../src/terra/gltf/animation/gltf-morph-gpu.ts';

const POSITION_NORMAL_WGSL = `
struct VertexOut { @builtin(position) clip: vec4<f32>, @location(0) normal: vec3<f32> };
@vertex fn vertexMain(@location(0) position: vec4<f32>, @location(1) normal: vec4<f32>) -> VertexOut {
  var output: VertexOut;
  output.clip = vec4<f32>(position.xyz, 1.0);
  output.normal = normalize(normal.xyz);
  return output;
}
@fragment fn fragmentMain(input: VertexOut) -> @location(0) vec4<f32> {
  let light = normalize(vec3<f32>(-0.25, 0.45, 1.0));
  let diffuse = max(dot(normalize(input.normal), light), 0.0);
  return vec4<f32>(vec3<f32>(0.12, 0.58, 0.82) * (0.28 + 0.72 * diffuse), 1.0);
}
`;

export class GltfMorphDemoError extends Error {
  constructor(message: string) { super(message); this.name = 'GltfMorphDemoError'; }
}

export interface PreparedMorphDemoFixture {
  readonly document: GLTFDocument;
  readonly binary: Uint8Array;
  readonly preparedPrimitive: PreparedGltfGpuMorphPrimitive;
  readonly weightAnimation: PreparedGltfMorphWeightsChannel;
  readonly indices: Uint16Array | Uint32Array;
  readonly indexFormat: GPUIndexFormat;
  readonly indexCount: number;
}

/** Generate a small original GLB with indexed grid geometry, two targets and a LINEAR weights channel. */
export function buildMorphAnimationDemoGLB(): Uint8Array {
  const positions = new Float32Array(9 * 3);
  const normals = new Float32Array(9 * 3);
  const target0Position = new Float32Array(9 * 3);
  const target0Normal = new Float32Array(9 * 3);
  const target1Position = new Float32Array(9 * 3);
  const target1Normal = new Float32Array(9 * 3);
  const indices = new Uint16Array(24);
  let indexOffset = 0;
  for (let row = 0; row < 3; row += 1) {
    for (let column = 0; column < 3; column += 1) {
      const vertex = row * 3 + column;
      positions[vertex * 3] = -0.65 + column * 0.65;
      positions[vertex * 3 + 1] = -0.62 + row * 0.62;
      normals[vertex * 3 + 2] = 1;
    }
  }
  const center = 4;
  target0Position[center * 3 + 1] = 0.62;
  target0Position[center * 3 + 2] = 0.25;
  target0Normal[center * 3] = 0.15;
  for (const vertex of [0, 3, 6]) {
    target1Position[vertex * 3] = -0.24;
    target1Position[vertex * 3 + 2] = -0.08;
    target1Normal[vertex * 3 + 1] = 0.1;
  }
  for (let row = 0; row < 2; row += 1) {
    for (let column = 0; column < 2; column += 1) {
      const a = row * 3 + column;
      const b = a + 1;
      const c = a + 3;
      const d = c + 1;
      indices[indexOffset++] = a; indices[indexOffset++] = b; indices[indexOffset++] = c;
      indices[indexOffset++] = b; indices[indexOffset++] = d; indices[indexOffset++] = c;
    }
  }
  const times = new Float32Array([0, 1, 2]);
  const weightOutputs = new Float32Array([
    -0.5, 0.25,
    1.0, 1.0,
    -0.25, 0.7,
  ]);
  const chunks: ArrayBufferView[] = [
    positions, normals, indices,
    target0Position, target0Normal, target1Position, target1Normal,
    times, weightOutputs,
  ];
  const binaryLength = chunks.reduce((sum, chunk) => sum + chunk.byteLength, 0);
  const binary = new Uint8Array(binaryLength);
  const bufferViews: Array<Record<string, unknown>> = [];
  let byteOffset = 0;
  for (const chunk of chunks) {
    binary.set(new Uint8Array(chunk.buffer as ArrayBuffer, chunk.byteOffset, chunk.byteLength), byteOffset);
    bufferViews.push({ buffer: 0, byteOffset, byteLength: chunk.byteLength });
    byteOffset += chunk.byteLength;
  }
  const accessors = [
    { bufferView: 0, componentType: 5126, count: 9, type: 'VEC3', min: [-0.65, -0.62, 0], max: [0.65, 0.62, 0] },
    { bufferView: 1, componentType: 5126, count: 9, type: 'VEC3' },
    { bufferView: 2, componentType: 5123, count: 24, type: 'SCALAR' },
    { bufferView: 3, componentType: 5126, count: 9, type: 'VEC3', min: [0, 0, 0], max: [0, 0.62, 0.25] },
    { bufferView: 4, componentType: 5126, count: 9, type: 'VEC3' },
    { bufferView: 5, componentType: 5126, count: 9, type: 'VEC3', min: [-0.24, 0, -0.08], max: [0, 0, 0] },
    { bufferView: 6, componentType: 5126, count: 9, type: 'VEC3' },
    { bufferView: 7, componentType: 5126, count: 3, type: 'SCALAR', min: [0], max: [2] },
    { bufferView: 8, componentType: 5126, count: 6, type: 'SCALAR' },
  ];
  const document = {
    asset: { version: '2.0', generator: 'Terra position-only morph demo fixture' },
    buffers: [{ byteLength: binary.byteLength }],
    bufferViews,
    accessors,
    meshes: [{
      weights: [0.25, 0.5],
      primitives: [{
        attributes: { POSITION: 0, NORMAL: 1 },
        indices: 2,
        mode: 4,
        targets: [
          { POSITION: 3, NORMAL: 4 },
          { POSITION: 5, NORMAL: 6 },
        ],
      }],
    }],
    nodes: [{ mesh: 0, weights: [-0.5, 0.25] }],
    animations: [{
      samplers: [{ input: 7, output: 8, interpolation: 'LINEAR' }],
      channels: [{ sampler: 0, target: { node: 0, path: 'weights' } }],
    }],
  };
  const jsonBytes = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = (jsonBytes.byteLength + 3) & ~3;
  const binLength = (binary.byteLength + 3) & ~3;
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const glb = new Uint8Array(totalLength);
  const view = new DataView(glb.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + jsonLength);
  glb.set(jsonBytes, 20);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  glb.set(binary, binHeader + 8);
  return glb;
}

/** Parse the GLB container, then prepare its chosen primitive and weights channel. */
export function prepareMorphDemoFixture(
  input: ArrayBuffer | Uint8Array = buildMorphAnimationDemoGLB(),
  options: GltfGpuMorphAdapterOptions = {},
): PreparedMorphDemoFixture {
  const parsed = parseGLB(input);
  if (parsed.bin === undefined) throw new GltfMorphDemoError('generated morph GLB is missing its BIN chunk');
  const buffers = [parsed.bin];
  const preparedPrimitive = prepareGltfGpuMorphPrimitive(parsed.json, buffers, {
    meshIndex: 0,
    primitiveIndex: 0,
    nodeIndex: 0,
  }, options);
  const weightAnimation = prepareGltfMorphWeightsChannel(parsed.json, buffers, {
    animationIndex: 0,
    nodeIndex: 0,
    meshIndex: 0,
  });
  const meshes = parsed.json.meshes;
  const mesh = Array.isArray(meshes) ? meshes[0] : undefined;
  const primitives = mesh !== null && typeof mesh === 'object' && !Array.isArray(mesh)
    ? (mesh as Record<string, unknown>).primitives
    : undefined;
  const primitive = Array.isArray(primitives) ? primitives[0] : undefined;
  if (primitive === null || typeof primitive !== 'object' || Array.isArray(primitive)) {
    throw new GltfMorphDemoError('selected mesh primitive must be an object');
  }
  const primitiveRecord = primitive as Record<string, unknown>;
  const primitiveMode = primitiveRecord.mode ?? 4;
  if (primitiveMode !== 4) {
    throw new GltfMorphDemoError(`demo only supports TRIANGLES primitives (mode 4), got mode ${String(primitiveMode)}`);
  }
  const indexAccessor = primitiveRecord.indices;
  if (typeof indexAccessor !== 'number' || !Number.isSafeInteger(indexAccessor) || indexAccessor < 0) {
    throw new GltfMorphDemoError('demo requires an indexed primitive with a valid indices accessor');
  }

  let indexData;
  try {
    indexData = readAccessor(parsed.json, buffers, indexAccessor as number);
  } catch (error) {
    if (error instanceof AccessorError) throw new GltfMorphDemoError(`primitive indices: ${error.message}`);
    throw error;
  }
  if (indexData.type !== 'SCALAR' || indexData.normalized ||
      (indexData.componentType !== 5123 && indexData.componentType !== 5125)) {
    throw new GltfMorphDemoError('primitive indices must be an unnormalized unsigned SHORT or UNSIGNED INT SCALAR accessor');
  }
  const indices = indexData.componentType === 5123
    ? new Uint16Array(indexData.values.length)
    : new Uint32Array(indexData.values.length);
  for (let i = 0; i < indexData.values.length; i += 1) {
    const value = indexData.values[i]!;
    if (!Number.isSafeInteger(value) || value < 0 || value >= preparedPrimitive.vertexCount) {
      throw new GltfMorphDemoError(`primitive index ${i} is out of range`);
    }
    indices[i] = value;
  }
  if (indices.length === 0 || indices.length % 3 !== 0) {
    throw new GltfMorphDemoError('demo primitive must contain indexed triangles');
  }
  return {
    document: parsed.json,
    binary: parsed.bin,
    preparedPrimitive,
    weightAnimation,
    indices,
    indexFormat: indexData.componentType === 5123 ? 'uint16' : 'uint32',
    indexCount: indices.length,
  };
}

export interface MorphDemoVerification {
  readonly bindPosePositionError: number;
  readonly bindPoseNormalError: number;
  readonly animatedPosePositionError: number;
  readonly animatedPoseNormalError: number;
  readonly changedPixelBytes: number;
  readonly frameReadbacks: 0;
}

export interface MorphAnimationDemo {
  readonly fixture: PreparedMorphDemoFixture;
  readonly verification: MorphDemoVerification;
  play(): void;
  pause(): void;
  reset(): void;
  start(): void;
  dispose(): void;
}

function bytesOf(view: ArrayBufferView): Uint8Array<ArrayBuffer> {
  const bytes = new Uint8Array(view.byteLength);
  bytes.set(new Uint8Array(view.buffer as ArrayBuffer, view.byteOffset, view.byteLength));
  return bytes;
}

function staticBuffer(device: GPUDevice, label: string, view: ArrayBufferView, usage: GPUBufferUsageFlags): GPUBuffer {
  const data = bytesOf(view);
  const buffer = device.createBuffer({ label, size: Math.max(4, data.byteLength), usage, mappedAtCreation: true });
  new Uint8Array(buffer.getMappedRange()).set(data);
  buffer.unmap();
  return buffer;
}

function maxDifference(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== b.length) return Infinity;
  let maximum = 0;
  for (let i = 0; i < a.length; i += 1) maximum = Math.max(maximum, Math.abs(a[i]! - b[i]!));
  return maximum;
}

function maxPixelByteDifference(a: Uint8Array, b: Uint8Array): number {
  let changed = 0;
  for (let i = 0; i < a.length; i += 1) if (Math.abs(a[i]! - b[i]!) > 4) changed += 1;
  return changed;
}

function unpackVec4(packed: Float32Array, vertexCount: number): Float32Array {
  const xyz = new Float32Array(vertexCount * 3);
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    xyz[vertex * 3] = packed[vertex * 4]!;
    xyz[vertex * 3 + 1] = packed[vertex * 4 + 1]!;
    xyz[vertex * 3 + 2] = packed[vertex * 4 + 2]!;
  }
  return xyz;
}

export async function createMorphAnimationDemo(
  device: GPUDevice,
  canvas: HTMLCanvasElement,
  format: GPUTextureFormat,
  onStatus: (message: string) => void,
): Promise<MorphAnimationDemo> {
  const fixture = prepareMorphDemoFixture();
  const { source, initialWeights } = fixture.preparedPrimitive;
  const vertexCount = fixture.preparedPrimitive.vertexCount;
  const outputBytes = vertexCount * 16;
  const buffers: GPUBuffer[] = [];
  let disposed = false;
  let deformer: GltfGpuMorphDeformer | undefined;
  const context = canvas.getContext('webgpu');
  if (!context) throw new GltfMorphDemoError('Canvas WebGPU context is unavailable');
  const pixelRatio = Math.min(2, window.devicePixelRatio || 1);
  const resize = (): void => {
    const rect = canvas.getBoundingClientRect();
    canvas.width = Math.max(1, Math.floor(rect.width * pixelRatio));
    canvas.height = Math.max(1, Math.floor(rect.height * pixelRatio));
  };
  resize();
  context.configure({ device, format, alphaMode: 'opaque' });

  let verificationTarget: GPUTexture | undefined;
  let indexBuffer: GPUBuffer;
  let stagePositions: GPUBuffer;
  let stageNormals: GPUBuffer;
  let stagePixels: GPUBuffer;
  let stageStatus: GPUBuffer;
  let renderPipeline: GPURenderPipeline;
  let errorScopeOpen = true;
  device.pushErrorScope('validation');
  try {
    deformer = await createGltfGpuMorphDeformer(device, source);
    indexBuffer = staticBuffer(device, 'morph demo indexed grid', fixture.indices, GPUBufferUsage.INDEX);
    buffers.push(indexBuffer);

    const shader = device.createShaderModule({ label: 'position/normal morph demo render shader', code: POSITION_NORMAL_WGSL });
    renderPipeline = await device.createRenderPipelineAsync({
      label: 'position/normal morph demo render pipeline',
      layout: 'auto',
      vertex: {
        module: shader,
        entryPoint: 'vertexMain',
        buffers: [
          { arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] },
          { arrayStride: 16, attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x4' }] },
        ],
      },
      fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    verificationTarget = device.createTexture({
      label: 'morph demo verification target',
      size: { width: 64, height: 64, depthOrArrayLayers: 1 },
      format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    stagePositions = device.createBuffer({
      label: 'morph demo setup positions readback',
      size: outputBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    stageNormals = device.createBuffer({
      label: 'morph demo setup normals readback',
      size: outputBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    stagePixels = device.createBuffer({
      label: 'morph demo setup pixels readback',
      size: 64 * 256,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    stageStatus = device.createBuffer({
      label: 'morph demo setup status readback',
      size: 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    buffers.push(stagePositions, stageNormals, stagePixels, stageStatus);
    const validationError = await device.popErrorScope();
    errorScopeOpen = false;
    if (validationError) throw new GltfMorphDemoError(`WebGPU morph demo setup failed: ${validationError.message}`);
  } catch (error) {
    if (errorScopeOpen) {
      errorScopeOpen = false;
      try { await device.popErrorScope(); } catch { /* Preserve original error. */ }
    }
    for (const buffer of buffers) buffer.destroy();
    verificationTarget?.destroy();
    deformer?.dispose();
    context.unconfigure();
    throw error;
  }

  const encodeScene = (encoder: GPUCommandEncoder, view: GPUTextureView, width: number, height: number): void => {
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view,
        clearValue: { r: 0.025, g: 0.045, b: 0.075, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    pass.setPipeline(renderPipeline);
    pass.setVertexBuffer(0, deformer!.positionsBuffer);
    pass.setVertexBuffer(1, deformer!.normalsBuffer);
    pass.setIndexBuffer(indexBuffer, fixture.indexFormat);
    pass.setViewport(0, 0, width, height, 0, 1);
    pass.drawIndexed(fixture.indexCount);
    pass.end();
  };

  const readSetupPose = async (weights: Float32Array): Promise<{
    positions: Float32Array;
    normals: Float32Array;
    pixels: Uint8Array;
    status: number;
  }> => {
    deformer!.updateWeights(weights);
    const encoder = device.createCommandEncoder({ label: 'morph demo CPU/GPU and pixel setup verification' });
    deformer!.encode(encoder);
    encodeScene(encoder, verificationTarget!.createView(), 64, 64);
    deformer!.copyValidationStatus(encoder, stageStatus);
    encoder.copyBufferToBuffer(deformer!.positionsBuffer, 0, stagePositions, 0, outputBytes);
    encoder.copyBufferToBuffer(deformer!.normalsBuffer, 0, stageNormals, 0, outputBytes);
    encoder.copyTextureToBuffer(
      { texture: verificationTarget! },
      { buffer: stagePixels, bytesPerRow: 256, rowsPerImage: 64 },
      { width: 64, height: 64, depthOrArrayLayers: 1 },
    );
    device.queue.submit([encoder.finish()]);
    await Promise.all([
      stagePositions.mapAsync(GPUMapMode.READ),
      stageNormals.mapAsync(GPUMapMode.READ),
      stagePixels.mapAsync(GPUMapMode.READ),
      stageStatus.mapAsync(GPUMapMode.READ),
    ]);
    const packedPositions = new Float32Array(stagePositions.getMappedRange().slice(0));
    const packedNormals = new Float32Array(stageNormals.getMappedRange().slice(0));
    const result = {
      positions: unpackVec4(packedPositions, vertexCount),
      normals: unpackVec4(packedNormals, vertexCount),
      pixels: new Uint8Array(stagePixels.getMappedRange().slice(0)),
      status: new Uint32Array(stageStatus.getMappedRange().slice(0))[0]!,
    };
    for (const buffer of [stagePositions, stageNormals, stagePixels, stageStatus]) buffer.unmap();
    return result;
  };

  let bindPosePositionError: number;
  let bindPoseNormalError: number;
  let animatedPosePositionError: number;
  let animatedPoseNormalError: number;
  let changedPixelBytes: number;
  try {
    const bindWeights = fixture.weightAnimation.sample(0);
    if (maxDifference(bindWeights, initialWeights) > 1e-6) {
      throw new GltfMorphDemoError('GLB node weights do not match the first animation key');
    }
    const animatedWeights = fixture.weightAnimation.sample(1);
    const bind = await readSetupPose(bindWeights);
    const animated = await readSetupPose(animatedWeights);
    if (bind.status !== 0 || animated.status !== 0) {
      throw new GltfMorphDemoError(`GPU morph setup verification failed (status ${bind.status}/${animated.status})`);
    }
    const bindCpu = morphVertexAttributesCpu(
      fixture.document,
      [fixture.binary],
      { position: 0, normal: 1, targets: [{ position: 3, normal: 4 }, { position: 5, normal: 6 }] },
      bindWeights,
    );
    const animatedCpu = morphVertexAttributesCpu(
      fixture.document,
      [fixture.binary],
      { position: 0, normal: 1, targets: [{ position: 3, normal: 4 }, { position: 5, normal: 6 }] },
      animatedWeights,
    );
    bindPosePositionError = maxDifference(bind.positions, bindCpu.positions);
    bindPoseNormalError = maxDifference(bind.normals, bindCpu.normals!);
    animatedPosePositionError = maxDifference(animated.positions, animatedCpu.positions);
    animatedPoseNormalError = maxDifference(animated.normals, animatedCpu.normals!);
    if (bindPosePositionError > 5e-4 || bindPoseNormalError > 5e-4 ||
        animatedPosePositionError > 5e-4 || animatedPoseNormalError > 5e-4) {
      throw new GltfMorphDemoError('CPU/GPU setup position or normal comparison exceeded tolerance');
    }
    changedPixelBytes = maxPixelByteDifference(bind.pixels, animated.pixels);
    if (changedPixelBytes < 24) {
      throw new GltfMorphDemoError(`morphing did not change enough captured pixel bytes (${changedPixelBytes})`);
    }
  } catch (error) {
    for (const buffer of buffers) {
      if (buffer.mapState === 'mapped') buffer.unmap();
      buffer.destroy();
    }
    verificationTarget?.destroy();
    deformer?.dispose();
    context.unconfigure();
    throw error;
  }

  const resizeObserver = new ResizeObserver(() => resize());
  resizeObserver.observe(canvas);
  let raf = 0;
  let playing = false;
  let elapsed = 0;
  let lastTimestamp = 0;
  let frameCount = 0;
  let asyncStatusError: string | undefined;
  const statusSlots: Array<{ buffer: GPUBuffer; busy: boolean }> = [];
  for (let slotIndex = 0; slotIndex < 2; slotIndex += 1) {
    const buffer = device.createBuffer({
      label: `morph demo async status slot ${slotIndex}`,
      size: 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    buffers.push(buffer);
    statusSlots.push({ buffer, busy: false });
  }

  const pollStatus = (slot: { buffer: GPUBuffer; busy: boolean }): void => {
    slot.busy = true;
    void slot.buffer.mapAsync(GPUMapMode.READ).then(() => {
      const status = new Uint32Array(slot.buffer.getMappedRange().slice(0))[0]!;
      slot.buffer.unmap();
      if (disposed) return;
      asyncStatusError = status === 0 ? undefined : `GPU morph status=${status}; invalid vertex was written as safe zero, draw continues`;
      onStatus(asyncStatusError ?? 'GPU morph status valid (asynchronous check)');
    }).catch((error: unknown) => {
      if (!disposed) {
        onStatus(`GPU status readback failed: ${error instanceof Error ? error.message : String(error)}`);
      }
    }).finally(() => {
      slot.busy = false;
    });
  };

  const draw = (timestamp: number): void => {
    if (disposed) return;
    if (playing) {
      if (lastTimestamp !== 0) elapsed += Math.max(0, (timestamp - lastTimestamp) / 1000);
      lastTimestamp = timestamp;
    }
    const animationTime = fixture.weightAnimation.duration > 0
      ? elapsed % fixture.weightAnimation.duration
      : 0;
    const weights = fixture.weightAnimation.sample(animationTime);
    try {
      deformer!.updateWeights(weights);
      const encoder = device.createCommandEncoder({ label: 'morph demo compute and render' });
      deformer!.encode(encoder);
      encodeScene(encoder, context.getCurrentTexture().createView(), canvas.width, canvas.height);
      let slot: { buffer: GPUBuffer; busy: boolean } | undefined;
      if (frameCount % 60 === 0) {
        slot = statusSlots.find((entry) => !entry.busy);
        if (slot) deformer!.copyValidationStatus(encoder, slot.buffer);
      }
      frameCount += 1;
      device.queue.submit([encoder.finish()]);
      if (slot) pollStatus(slot);
      onStatus(`${playing ? 'playing' : 'paused'} · ${animationTime.toFixed(2)}s · weights [${[...weights].map((value) => value.toFixed(2)).join(', ')}]${asyncStatusError ? ` · ${asyncStatusError}` : ''}`);
    } catch (error) {
      onStatus(`morph frame failed: ${error instanceof Error ? error.message : String(error)}`);
    }
    raf = requestAnimationFrame(draw);
  };

  return {
    fixture,
    verification: {
      bindPosePositionError,
      bindPoseNormalError,
      animatedPosePositionError,
      animatedPoseNormalError,
      changedPixelBytes,
      frameReadbacks: 0,
    },
    play(): void {
      if (disposed) return;
      playing = true;
      lastTimestamp = 0;
      onStatus('playing');
    },
    pause(): void {
      if (disposed) return;
      playing = false;
      lastTimestamp = 0;
      onStatus('paused');
    },
    reset(): void {
      if (disposed) return;
      elapsed = 0;
      lastTimestamp = 0;
      playing = false;
      onStatus('reset · t=0.00s');
    },
    start(): void {
      if (!disposed && raf === 0) raf = requestAnimationFrame(draw);
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      if (raf !== 0) cancelAnimationFrame(raf);
      raf = 0;
      resizeObserver.disconnect();
      verificationTarget?.destroy();
      for (const buffer of buffers) buffer.destroy();
      deformer?.dispose();
      context.unconfigure();
    },
  };
}
