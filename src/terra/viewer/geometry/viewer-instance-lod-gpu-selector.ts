import type { LocalBoundingSphere } from '../../geometry/instance-position-lod.ts';

export const VIEWER_INSTANCE_LOD_GPU_MAX_LEVELS = 8;
export const VIEWER_INSTANCE_LOD_GPU_MAX_INSTANCES = 4096;
export const VIEWER_INSTANCE_LOD_GPU_DEFAULT_MAX_BYTES = 16 * 1024 * 1024;
export const VIEWER_INSTANCE_LOD_GPU_INDIRECT_STRIDE_BYTES = 20;

export interface ViewerInstanceLodGpuLevel {
  readonly indexCount: number;
  readonly triangleCount: number;
  readonly objectSpaceErrorBound: number;
}

export interface ViewerInstanceLodGpuInstance {
  /** Column-major affine local-to-camera transform; camera forward is -Z. */
  readonly modelView: ArrayLike<number>;
  readonly localSphere: LocalBoundingSphere;
}

export interface ViewerInstanceLodGpuFrameInput {
  readonly instances: readonly ViewerInstanceLodGpuInstance[];
  readonly verticalFovRadians: number;
  readonly viewportHeightPixels: number;
  readonly nearPlane: number;
  readonly pixelTolerance: number;
}

export interface ViewerInstanceLodGpuFrame {
  readonly commandsBuffer: GPUBuffer;
  readonly selectedLevelBuffer: GPUBuffer;
  readonly instanceCount: number;
  readonly levelCount: number;
  /** Must be called after every GPU consumer of these buffers has been submitted. */
  releaseAfter(completion: Promise<unknown>): Promise<void>;
}

export interface ViewerInstanceLodGpuSelector {
  readonly levels: readonly ViewerInstanceLodGpuLevel[];
  readonly maxInstances: number;
  readonly commandByteLength: number;
  /** Submit a compute dispatch that updates GPU-only selected levels and indirect args. */
  dispatch(frame: ViewerInstanceLodGpuFrameInput, timestampWrites?: GPUComputePassTimestampWrites): ViewerInstanceLodGpuFrame;
  /** Encode selection once per submission. Submit synchronously in queue order before another encode or disposal. */
  encodeQueueOrdered(encoder: GPUCommandEncoder, frame: ViewerInstanceLodGpuFrameInput): GPUBuffer;
  /**
   * Waits for the current frame's registered completion fence before destroying
   * buffers. Rejects without destroying if a frame is still leased and has not
   * registered releaseAfter(); the caller may register it and retry disposal.
   */
  dispose(): Promise<void>;
}

export interface ViewerInstanceLodGpuSelectorOptions {
  readonly maxInstances?: number;
  readonly maxTotalBytes?: number;
}

export class ViewerInstanceLodGpuSelectorError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerInstanceLodGpuSelectorError';
  }
}

const WGSL = /* wgsl */`
struct InstanceInput {
  modelView: mat4x4<f32>,
  sphere: vec4<f32>,
};
struct LodLevel {
  indexCount: u32,
  triangleCount: u32,
  errorBound: f32,
  padding: u32,
};
struct DrawIndexedIndirectArgs {
  indexCount: u32,
  instanceCount: u32,
  firstIndex: u32,
  baseVertex: i32,
  firstInstance: u32,
};
struct Params {
  instanceCount: u32,
  levelCount: u32,
  viewportHeight: f32,
  verticalFovRadians: f32,
  nearPlane: f32,
  pixelTolerance: f32,
  padding: vec2<f32>,
};
@group(0) @binding(0) var<storage, read> instances: array<InstanceInput>;
@group(0) @binding(1) var<storage, read> levels: array<LodLevel>;
@group(0) @binding(2) var<storage, read_write> commands: array<DrawIndexedIndirectArgs>;
@group(0) @binding(3) var<storage, read_write> selectedLevels: array<u32>;
@group(0) @binding(4) var<uniform> params: Params;

fn finite3(v: vec3<f32>) -> bool {
  return all(v == v) && all(abs(v) <= vec3<f32>(3.402823e+38));
}

fn projectedError(errorBound: f32, center: vec3<f32>, radius: f32, stretch: f32) -> f32 {
  let worldError = errorBound * stretch;
  let centerDepth = -center.z;
  let expandedRadius = radius + worldError +
    (abs(center.x) + abs(center.y) + abs(center.z) + radius + worldError + 1.0) * 0.00001;
  let farthestDepth = centerDepth + expandedRadius;
  if (farthestDepth <= params.nearPlane) { return 0.0; }
  let nearestDepth = centerDepth - expandedRadius;
  if (nearestDepth <= params.nearPlane) { return 3.402823e+38; }
  if (worldError == 0.0) { return 0.0; }
  let farthestX = abs(center.x) + expandedRadius;
  let farthestY = abs(center.y) + expandedRadius;
  let focal = params.viewportHeight / (2.0 * tan(params.verticalFovRadians * 0.5));
  let numerator = sqrt(farthestDepth * farthestDepth + farthestX * farthestX + farthestY * farthestY);
  let pixels = focal * worldError * numerator / (nearestDepth * nearestDepth);
  return pixels * 1.00002 + 0.00001;
}

@compute @workgroup_size(64, 1, 1)
fn selectLod(@builtin(global_invocation_id) gid: vec3<u32>) {
  let instanceIndex = gid.x;
  // Guard even corrupted uniforms against unbounded loops or buffer access.
  let levelCount = min(params.levelCount, min(arrayLength(&levels), 8u));
  if (levelCount == 0u || instanceIndex >= params.instanceCount ||
      instanceIndex >= arrayLength(&instances) || instanceIndex >= arrayLength(&selectedLevels) ||
      instanceIndex >= arrayLength(&commands) / levelCount) { return; }

  let input = instances[instanceIndex];
  let matrix = input.modelView;
  let localCenter = input.sphere.xyz;
  let camera4 = matrix * vec4<f32>(localCenter, 1.0);
  let center = camera4.xyz;
  let a00 = abs(matrix[0][0]); let a01 = abs(matrix[1][0]); let a02 = abs(matrix[2][0]);
  let a10 = abs(matrix[0][1]); let a11 = abs(matrix[1][1]); let a12 = abs(matrix[2][1]);
  let a20 = abs(matrix[0][2]); let a21 = abs(matrix[1][2]); let a22 = abs(matrix[2][2]);
  let norm1 = max(a00 + a10 + a20, max(a01 + a11 + a21, a02 + a12 + a22));
  let normInf = max(a00 + a01 + a02, max(a10 + a11 + a12, a20 + a21 + a22));
  let stretch = sqrt(norm1 * normInf) * 1.00002;
  let centerMagnitude = max(
    abs(matrix[0][0] * localCenter.x) + abs(matrix[1][0] * localCenter.y) +
      abs(matrix[2][0] * localCenter.z) + abs(matrix[3][0]),
    max(
      abs(matrix[0][1] * localCenter.x) + abs(matrix[1][1] * localCenter.y) +
        abs(matrix[2][1] * localCenter.z) + abs(matrix[3][1]),
      abs(matrix[0][2] * localCenter.x) + abs(matrix[1][2] * localCenter.y) +
        abs(matrix[2][2] * localCenter.z) + abs(matrix[3][2]),
    ),
  );
  let roundingRadius = centerMagnitude * 0.00002 + 0.000001;
  let radius = input.sphere.w * stretch + roundingRadius;
  let valid = finite3(center) && stretch >= 0.0 && stretch <= 3.402823e+38 &&
    radius >= 0.0 && radius <= 3.402823e+38;
  let centerDepth = -center.z;
  let fullyBeforeNear = valid && centerDepth + radius <= params.nearPlane;
  let canSelectCoarse = valid && !fullyBeforeNear;
  var selected = 0u;
  if (canSelectCoarse) {
    for (var levelIndex = 1u; levelIndex < levelCount; levelIndex += 1u) {
      let errorBound = levels[levelIndex].errorBound;
      let pixels = projectedError(errorBound, center, radius, stretch);
      if (pixels <= params.pixelTolerance) { selected = levelIndex; }
    }
  }
  selectedLevels[instanceIndex] = selected;
  // Numeric overflow while evaluating a transform falls back to source geometry;
  // only a proven fully-before-near sphere suppresses the source draw.
  let drawVisible = !fullyBeforeNear;
  for (var levelIndex = 0u; levelIndex < levelCount; levelIndex += 1u) {
    let outputIndex = instanceIndex * levelCount + levelIndex;
    commands[outputIndex].indexCount = levels[levelIndex].indexCount;
    commands[outputIndex].instanceCount = select(0u, 1u, drawVisible && levelIndex == selected);
    commands[outputIndex].firstIndex = 0u;
    commands[outputIndex].baseVertex = 0;
    commands[outputIndex].firstInstance = 0u;
  }
}
`;

const INSTANCE_BYTES = 80;
const LEVEL_BYTES = 16;
const PARAM_BYTES = 32;
const WORKGROUP_SIZE = 64;

const f32RoundingView = new DataView(new ArrayBuffer(4));

function adjacentPositiveF32(value: number, direction: 'up' | 'down'): number {
  f32RoundingView.setFloat32(0, value, true);
  const bits = f32RoundingView.getUint32(0, true);
  f32RoundingView.setUint32(0, direction === 'up' ? bits + 1 : bits - 1, true);
  return f32RoundingView.getFloat32(0, true);
}

function roundF32Outward(value: number, label: string, direction: 'up' | 'down', allowZero = false): number {
  if (!Number.isFinite(value) || value < 0 || (!allowZero && value === 0)) {
    throw new ViewerInstanceLodGpuSelectorError(label + ' must be finite and ' + (allowZero ? 'non-negative' : 'positive'));
  }
  if (value === 0) return 0;
  let rounded = Math.fround(value);
  if (!Number.isFinite(rounded)) {
    throw new ViewerInstanceLodGpuSelectorError(label + ' must be representable as a finite f32');
  }
  if (direction === 'up' && rounded < value) rounded = adjacentPositiveF32(rounded, 'up');
  if (direction === 'down' && rounded > value) rounded = adjacentPositiveF32(rounded, 'down');
  if (!Number.isFinite(rounded) || rounded <= 0) {
    throw new ViewerInstanceLodGpuSelectorError(label + ' must be representable as a positive finite f32');
  }
  return rounded;
}

function snapshotLevels(levels: readonly ViewerInstanceLodGpuLevel[]): readonly ViewerInstanceLodGpuLevel[] {
  if (!Array.isArray(levels) || levels.length < 1 || levels.length > VIEWER_INSTANCE_LOD_GPU_MAX_LEVELS) {
    throw new ViewerInstanceLodGpuSelectorError('levels must contain between 1 and ' + VIEWER_INSTANCE_LOD_GPU_MAX_LEVELS + ' entries');
  }
  const result: ViewerInstanceLodGpuLevel[] = [];
  let previousTriangles = Number.POSITIVE_INFINITY;
  let previousError = -1;
  for (let index = 0; index < levels.length; index += 1) {
    const level = levels[index]!;
    if (!level || !Number.isSafeInteger(level.indexCount) || level.indexCount < 3 ||
        level.indexCount % 3 !== 0 || level.indexCount > 0xffffffff ||
        !Number.isSafeInteger(level.triangleCount) || level.triangleCount !== level.indexCount / 3 ||
        level.triangleCount >= previousTriangles ||
        !Number.isFinite(level.objectSpaceErrorBound) || level.objectSpaceErrorBound < 0 ||
        level.objectSpaceErrorBound < previousError || (index === 0 && level.objectSpaceErrorBound !== 0)) {
      throw new ViewerInstanceLodGpuSelectorError('LOD metadata must have source-first zero error and descending actual triangle counts');
    }
    roundF32Outward(level.objectSpaceErrorBound, 'LOD error bound', 'up', true);
    result.push(Object.freeze({
      indexCount: level.indexCount,
      triangleCount: level.triangleCount,
      objectSpaceErrorBound: level.objectSpaceErrorBound,
    }));
    previousTriangles = level.triangleCount;
    previousError = level.objectSpaceErrorBound;
  }
  return Object.freeze(result);
}

function validateFrame(
  frame: ViewerInstanceLodGpuFrameInput,
  maxInstances: number,
  levelCount: number,
): { packedInstances: Float32Array; params: Float32Array; instanceCount: number } {
  if (!frame || !Array.isArray(frame.instances) || frame.instances.length < 1 || frame.instances.length > maxInstances) {
    throw new ViewerInstanceLodGpuSelectorError('frame must contain a bounded non-empty instance array');
  }
  if (!Number.isSafeInteger(levelCount) || levelCount < 1 || levelCount > VIEWER_INSTANCE_LOD_GPU_MAX_LEVELS) {
    throw new ViewerInstanceLodGpuSelectorError('invalid level count');
  }
  const nearestFov = Math.fround(frame.verticalFovRadians);
  if (!Number.isFinite(nearestFov) || nearestFov >= Math.PI) {
    throw new ViewerInstanceLodGpuSelectorError('verticalFovRadians must remain below PI after f32 rounding');
  }
  const fov = roundF32Outward(frame.verticalFovRadians, 'verticalFovRadians', 'down');
  const viewportHeight = roundF32Outward(frame.viewportHeightPixels, 'viewportHeightPixels', 'up');
  const nearPlane = roundF32Outward(frame.nearPlane, 'nearPlane', 'up');
  const pixelTolerance = roundF32Outward(frame.pixelTolerance, 'pixelTolerance', 'down', true);
  const packed = new Float32Array(frame.instances.length * INSTANCE_BYTES / 4);
  for (let instanceIndex = 0; instanceIndex < frame.instances.length; instanceIndex += 1) {
    const instance = frame.instances[instanceIndex]!;
    if (!instance || !instance.modelView || instance.modelView.length !== 16) {
      throw new ViewerInstanceLodGpuSelectorError('instance ' + instanceIndex + ' requires a 16-value modelView matrix');
    }
    const matrixOffset = instanceIndex * (INSTANCE_BYTES / 4);
    for (let component = 0; component < 16; component += 1) {
      const value = instance.modelView[component]!;
      if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
        throw new ViewerInstanceLodGpuSelectorError('instance ' + instanceIndex + ' matrix must contain finite f32 values');
      }
      packed[matrixOffset + component] = value;
    }
    if (packed[matrixOffset + 3] !== 0 || packed[matrixOffset + 7] !== 0 ||
        packed[matrixOffset + 11] !== 0 || packed[matrixOffset + 15] !== 1) {
      throw new ViewerInstanceLodGpuSelectorError('instance modelView must be affine in column-major form');
    }
    const sphere = instance.localSphere;
    if (!sphere || !Array.isArray(sphere.center) || sphere.center.length !== 3 ||
        !sphere.center.every((value: number) => Number.isFinite(value) && Number.isFinite(Math.fround(value)))) {
      throw new ViewerInstanceLodGpuSelectorError('instance ' + instanceIndex + ' requires a finite local sphere center');
    }
    if (!Number.isFinite(sphere.radius) || sphere.radius < 0 || !Number.isFinite(Math.fround(sphere.radius))) {
      throw new ViewerInstanceLodGpuSelectorError('instance ' + instanceIndex + ' requires a nonnegative finite f32 sphere radius');
    }
    const sphereOffset = matrixOffset + 16;
    packed[sphereOffset] = sphere.center[0];
    packed[sphereOffset + 1] = sphere.center[1];
    packed[sphereOffset + 2] = sphere.center[2];
    const deltaX = sphere.center[0] - packed[sphereOffset]!;
    const deltaY = sphere.center[1] - packed[sphereOffset + 1]!;
    const deltaZ = sphere.center[2] - packed[sphereOffset + 2]!;
    const col0 = Math.abs(packed[matrixOffset]!) + Math.abs(packed[matrixOffset + 1]!) + Math.abs(packed[matrixOffset + 2]!);
    const col1 = Math.abs(packed[matrixOffset + 4]!) + Math.abs(packed[matrixOffset + 5]!) + Math.abs(packed[matrixOffset + 6]!);
    const col2 = Math.abs(packed[matrixOffset + 8]!) + Math.abs(packed[matrixOffset + 9]!) + Math.abs(packed[matrixOffset + 10]!);
    const row0 = Math.abs(packed[matrixOffset]!) + Math.abs(packed[matrixOffset + 4]!) + Math.abs(packed[matrixOffset + 8]!);
    const row1 = Math.abs(packed[matrixOffset + 1]!) + Math.abs(packed[matrixOffset + 5]!) + Math.abs(packed[matrixOffset + 9]!);
    const row2 = Math.abs(packed[matrixOffset + 2]!) + Math.abs(packed[matrixOffset + 6]!) + Math.abs(packed[matrixOffset + 10]!);
    const localCenterCorrection = Math.hypot(deltaX, deltaY, deltaZ) *
      Math.sqrt(Math.max(col0, col1, col2) * Math.max(row0, row1, row2)) * (1 + 1e-5) + 1e-7;
    packed[sphereOffset + 3] = roundF32Outward(
      sphere.radius + localCenterCorrection,
      'sphere radius with center-rounding margin',
      'up',
      true,
    );
    if (![packed[sphereOffset], packed[sphereOffset + 1], packed[sphereOffset + 2], packed[sphereOffset + 3]]
        .every(Number.isFinite)) {
      throw new ViewerInstanceLodGpuSelectorError('instance ' + instanceIndex + ' sphere must fit finite f32 values');
    }
  }
  const params = new Float32Array(PARAM_BYTES / 4);
  const uintParams = new Uint32Array(params.buffer);
  uintParams[0] = frame.instances.length;
  uintParams[1] = levelCount;
  params[2] = viewportHeight;
  params[3] = fov;
  params[4] = nearPlane;
  params[5] = pixelTolerance;
  return { packedInstances: packed, params, instanceCount: frame.instances.length };
}

export async function createViewerInstanceLodGpuSelector(
  device: GPUDevice,
  levelMetadata: readonly ViewerInstanceLodGpuLevel[],
  options: ViewerInstanceLodGpuSelectorOptions = {},
): Promise<ViewerInstanceLodGpuSelector> {
  if (!device || typeof device !== 'object') throw new ViewerInstanceLodGpuSelectorError('device is required');
  const levels = snapshotLevels(levelMetadata);
  const maxInstances = options.maxInstances ?? VIEWER_INSTANCE_LOD_GPU_MAX_INSTANCES;
  const maxTotalBytes = options.maxTotalBytes ?? VIEWER_INSTANCE_LOD_GPU_DEFAULT_MAX_BYTES;
  if (!Number.isSafeInteger(maxInstances) || maxInstances < 1 || maxInstances > VIEWER_INSTANCE_LOD_GPU_MAX_INSTANCES) {
    throw new ViewerInstanceLodGpuSelectorError('maxInstances is outside supported bounds');
  }
  if (!Number.isSafeInteger(maxTotalBytes) || maxTotalBytes < 1) {
    throw new ViewerInstanceLodGpuSelectorError('maxTotalBytes must be a positive safe integer');
  }
  const commandByteLength = maxInstances * levels.length * VIEWER_INSTANCE_LOD_GPU_INDIRECT_STRIDE_BYTES;
  const allocatedBytes = maxInstances * INSTANCE_BYTES + levels.length * LEVEL_BYTES +
    commandByteLength + maxInstances * 4 + PARAM_BYTES;
  if (!Number.isSafeInteger(allocatedBytes) || allocatedBytes > maxTotalBytes) {
    throw new ViewerInstanceLodGpuSelectorError('GPU selector buffers exceed maxTotalBytes');
  }
  const limits = device.limits;
  if (maxInstances * INSTANCE_BYTES > limits.maxStorageBufferBindingSize ||
      levels.length * LEVEL_BYTES > limits.maxStorageBufferBindingSize ||
      commandByteLength > limits.maxStorageBufferBindingSize ||
      commandByteLength > limits.maxBufferSize ||
      maxInstances * INSTANCE_BYTES > limits.maxBufferSize ||
      levels.length * LEVEL_BYTES > limits.maxBufferSize ||
      maxInstances * 4 > limits.maxStorageBufferBindingSize ||
      maxInstances * 4 > limits.maxBufferSize ||
      PARAM_BYTES > limits.maxUniformBufferBindingSize) {
    throw new ViewerInstanceLodGpuSelectorError('GPU selector exceeds device buffer binding limits');
  }

  const buffers: GPUBuffer[] = [];
  let validationScopes = 0;
  let memoryScopes = 0;
  let internalScopes = 0;
  const popScopes = async (): Promise<(GPUError | null)[]> => {
    const pops: Promise<GPUError | null>[] = [];
    while (internalScopes > 0) { internalScopes -= 1; pops.push(device.popErrorScope()); }
    while (memoryScopes > 0) { memoryScopes -= 1; pops.push(device.popErrorScope()); }
    while (validationScopes > 0) { validationScopes -= 1; pops.push(device.popErrorScope()); }
    return Promise.all(pops);
  };
  let lost = false;
  const loss = device.lost.then(() => { lost = true; }).catch(() => undefined);

  try {
    device.pushErrorScope('validation'); validationScopes += 1;
    device.pushErrorScope('out-of-memory'); memoryScopes += 1;
    device.pushErrorScope('internal'); internalScopes += 1;
    const instanceBuffer = device.createBuffer({
      label: 'Per-instance GPU LOD inputs',
      size: maxInstances * INSTANCE_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    }); buffers.push(instanceBuffer);
    const levelsBuffer = device.createBuffer({
      label: 'Per-level GPU LOD metadata',
      size: levels.length * LEVEL_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    }); buffers.push(levelsBuffer);
    const commandsBuffer = device.createBuffer({
      label: 'Per-instance per-level indexed indirect args',
      size: commandByteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    }); buffers.push(commandsBuffer);
    const selectedLevelBuffer = device.createBuffer({
      label: 'Selected LOD level readback/diagnostics buffer',
      size: maxInstances * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    }); buffers.push(selectedLevelBuffer);
    const paramsBuffer = device.createBuffer({
      label: 'Per-instance GPU LOD camera parameters',
      size: PARAM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    }); buffers.push(paramsBuffer);
    const shader = device.createShaderModule({ label: 'Per-instance screen-space LOD selector', code: WGSL });
    const bindGroupLayout = device.createBindGroupLayout({
      label: 'Per-instance screen-space LOD bindings',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      ],
    });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
    const pipeline = device.createComputePipeline({
      label: 'Per-instance screen-space LOD compute pipeline',
      layout: pipelineLayout,
      compute: { module: shader, entryPoint: 'selectLod' },
    });
    const bindGroup = device.createBindGroup({
      label: 'Per-instance screen-space LOD resources',
      layout: bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: instanceBuffer } },
        { binding: 1, resource: { buffer: levelsBuffer } },
        { binding: 2, resource: { buffer: commandsBuffer } },
        { binding: 3, resource: { buffer: selectedLevelBuffer } },
        { binding: 4, resource: { buffer: paramsBuffer } },
      ],
    });
    device.queue.writeBuffer(levelsBuffer, 0, packLevels(levels));
    const errors = await popScopes();
    const error = errors.find((value) => value !== null);
    if (error) throw new ViewerInstanceLodGpuSelectorError('GPU LOD selector setup failed: ' + error.message);
    if (lost) throw new ViewerInstanceLodGpuSelectorError('GPU device was lost during selector setup');

    let disposed = false;
    let activeFrame = false;
    let activeReleasePromise: Promise<void> | undefined;
    let disposePromise: Promise<void> | undefined;
    let buffersDestroyed = false;
    const destroyBuffers = (): void => {
      if (buffersDestroyed) return;
      buffersDestroyed = true;
      for (const buffer of buffers) buffer.destroy();
    };
    function record(encoder: GPUCommandEncoder, frame: ViewerInstanceLodGpuFrameInput, timestampWrites?: GPUComputePassTimestampWrites) {
      if (disposed || lost) throw new ViewerInstanceLodGpuSelectorError('cannot dispatch with a disposed or lost GPU selector');
      if (activeFrame) throw new ViewerInstanceLodGpuSelectorError('previous frame outputs must be released before another dispatch');
      const validatedFrame = validateFrame(frame, maxInstances, levels.length);
      device.queue.writeBuffer(instanceBuffer, 0, validatedFrame.packedInstances.buffer as ArrayBuffer);
      device.queue.writeBuffer(paramsBuffer, 0, validatedFrame.params.buffer as ArrayBuffer);
      // Early shader exits must never reuse old indirect draws.
      encoder.clearBuffer(commandsBuffer);
      const pass = encoder.beginComputePass({ label: 'Select a conservative LOD per instance',
        ...(timestampWrites ? { timestampWrites } : {}) });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(Math.ceil(frame.instances.length / WORKGROUP_SIZE));
      pass.end();
    }
    const result: ViewerInstanceLodGpuSelector = {
      levels,
      maxInstances,
      commandByteLength,
      encodeQueueOrdered(encoder, frame) {
        record(encoder, frame);
        return commandsBuffer;
      },
      dispatch(frame, timestampWrites): ViewerInstanceLodGpuFrame {
        const encoder = device.createCommandEncoder({ label: 'Per-instance screen-space LOD selection' });
        record(encoder, frame, timestampWrites);
        device.queue.submit([encoder.finish()]);
        activeFrame = true;
        let releasePromise: Promise<void> | undefined;
        const frameHandle: ViewerInstanceLodGpuFrame = Object.freeze({
          commandsBuffer,
          selectedLevelBuffer,
          instanceCount: frame.instances.length,
          levelCount: levels.length,
          releaseAfter(completion: Promise<unknown>): Promise<void> {
            if (releasePromise) return releasePromise;
            releasePromise = Promise.resolve(completion).then(
              () => undefined,
              (error: unknown) => { throw error; },
            ).finally(() => {
              activeFrame = false;
              activeReleasePromise = undefined;
            });
            activeReleasePromise = releasePromise;
            return releasePromise;
          },
        });
        return frameHandle;
      },
      dispose(): Promise<void> {
        if (disposePromise) return disposePromise;
        if (activeFrame && !activeReleasePromise && !lost) {
          return Promise.reject(new ViewerInstanceLodGpuSelectorError(
            'cannot dispose while a frame lease is active without releaseAfter completion',
          ));
        }
        disposed = true;
        disposePromise = (async () => {
          try {
            if (activeFrame) await Promise.race([activeReleasePromise ?? loss, loss]);
          } finally {
            destroyBuffers();
          }
        })();
        return disposePromise;
      },
    };
    const weak = new WeakRef(result);
    void device.lost.then(() => weak.deref()?.dispose().catch(() => undefined)).catch(() => undefined);
    return result;
  } catch (error) {
    try { await popScopes(); } catch { /* retain the allocation/setup error */ }
    for (const buffer of buffers) buffer.destroy();
    if (error instanceof ViewerInstanceLodGpuSelectorError) throw error;
    throw new ViewerInstanceLodGpuSelectorError('Could not create per-instance GPU LOD selector: ' +
      (error instanceof Error ? error.message : String(error)));
  }
}

function packLevels(levels: readonly ViewerInstanceLodGpuLevel[]): ArrayBuffer {
  const bytes = new ArrayBuffer(levels.length * LEVEL_BYTES);
  const view = new DataView(bytes);
  for (let index = 0; index < levels.length; index += 1) {
    const level = levels[index]!;
    const offset = index * LEVEL_BYTES;
    view.setUint32(offset, level.indexCount, true);
    view.setUint32(offset + 4, level.triangleCount, true);
    view.setFloat32(offset + 8,
      roundF32Outward(level.objectSpaceErrorBound, 'LOD error bound', 'up', true), true);
    view.setUint32(offset + 12, 0, true);
  }
  return bytes;
}
