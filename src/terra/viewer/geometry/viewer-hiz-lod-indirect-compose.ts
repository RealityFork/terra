import {
  VIEWER_INSTANCE_LOD_GPU_INDIRECT_STRIDE_BYTES,
  type ViewerInstanceLodGpuFrame,
} from './viewer-instance-lod-gpu-selector.ts';

export const VIEWER_HIZ_LOD_COMPOSE_STRIDE_BYTES = VIEWER_INSTANCE_LOD_GPU_INDIRECT_STRIDE_BYTES;
const MAX_INSTANCES = 4096;
const MAX_LEVELS = 8;
const DEFAULT_MAX_BYTES = 8 * 1024 * 1024;
const PARAM_BYTES = 16;

export class ViewerHiZLodComposeError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerHiZLodComposeError';
  }
}

export interface ViewerHiZLodFrameSnapshotInput {
  readonly timestampSeconds: number;
  readonly projectionFromView: ArrayLike<number>;
  readonly viewFromWorld: ArrayLike<number>;
  readonly worldMatrices: readonly ArrayLike<number>[];
  readonly localSpheres: readonly { readonly center: ArrayLike<number>; readonly radius: number }[];
  readonly verticalFovRadians: number;
  readonly viewportHeightPixels: number;
  readonly nearPlane: number;
  readonly pixelTolerance: number;
}

export interface ViewerHiZLodFrameSnapshot {
  readonly timestampSeconds: number;
  readonly clipFromWorld: Float32Array;
  readonly worldMatrices: readonly Float32Array[];
  readonly selectorInput: {
    readonly instances: readonly {
      readonly modelView: Float32Array;
      readonly localSphere: { readonly center: readonly [number, number, number]; readonly radius: number };
    }[];
    readonly verticalFovRadians: number;
    readonly viewportHeightPixels: number;
    readonly nearPlane: number;
    readonly pixelTolerance: number;
  };
}

function copyF32Matrix(source: ArrayLike<number>, label: string): Float32Array {
  if (source === null || source === undefined || typeof source.length !== 'number' || source.length !== 16) {
    throw new ViewerHiZLodComposeError(label + ' must contain 16 components');
  }
  const result = new Float32Array(16);
  for (let index = 0; index < 16; index += 1) {
    const value = Number(source[index]);
    const rounded = Math.fround(value);
    if (!Number.isFinite(value) || !Number.isFinite(rounded)) {
      throw new ViewerHiZLodComposeError(label + ' must contain finite Float32-representable values');
    }
    result[index] = rounded;
  }
  return result;
}

/** Shared Float32 snapshot multiplication for matching depth and color clip matrices. */
export function multiplyViewerHiZMatrices(a: ArrayLike<number>, b: ArrayLike<number>): Float32Array {
  const result = new Float32Array(16);
  for (let column = 0; column < 4; column += 1) {
    for (let row = 0; row < 4; row += 1) {
      const value =
        a[row]! * b[column * 4]! +
        a[4 + row]! * b[column * 4 + 1]! +
        a[8 + row]! * b[column * 4 + 2]! +
        a[12 + row]! * b[column * 4 + 3]!;
      const rounded = Math.fround(value);
      if (!Number.isFinite(value) || !Number.isFinite(rounded)) {
        throw new ViewerHiZLodComposeError('view/world matrix product must fit finite Float32 values');
      }
      result[column * 4 + row] = rounded;
    }
  }
  return result;
}

/** Capture Float32 camera/world values once; use these values for both selector and current-frame Hi-Z inputs. */
export function snapshotViewerHiZLodFrame(input: ViewerHiZLodFrameSnapshotInput): ViewerHiZLodFrameSnapshot {
  if (!input || typeof input !== 'object' ||
      !Array.isArray(input.worldMatrices) || !Array.isArray(input.localSpheres) ||
      input.worldMatrices.length === 0 || input.worldMatrices.length !== input.localSpheres.length ||
      input.worldMatrices.length > MAX_INSTANCES) {
    throw new ViewerHiZLodComposeError('worldMatrices and localSpheres must be equally sized bounded arrays');
  }
  const projectionFromView = copyF32Matrix(input.projectionFromView, 'projectionFromView');
  const viewFromWorld = copyF32Matrix(input.viewFromWorld, 'viewFromWorld');
  const clipFromWorld = multiplyViewerHiZMatrices(projectionFromView, viewFromWorld);
  if (!Number.isFinite(input.timestampSeconds)) {
    throw new ViewerHiZLodComposeError('timestampSeconds must be finite');
  }
  const camera = [input.verticalFovRadians, input.viewportHeightPixels, input.nearPlane, input.pixelTolerance];
  const cameraF32 = camera.map(Math.fround);
  const f32Fov = Math.fround(input.verticalFovRadians);
  if (!(input.verticalFovRadians > 0 && input.verticalFovRadians < Math.PI) ||
      !(f32Fov > 0 && f32Fov < Math.PI) ||
      !(input.viewportHeightPixels > 0) || !(input.nearPlane > 0) || !(input.pixelTolerance > 0) ||
      !camera.every((value) => Number.isFinite(value) && Number.isFinite(Math.fround(value))) ||
      cameraF32.some((value) => value <= 0)) {
    throw new ViewerHiZLodComposeError('camera values must be positive finite Float32 values and FOV must be below PI');
  }
  const worldMatrices: Float32Array[] = [];
  const instances: ViewerHiZLodFrameSnapshot['selectorInput']['instances'][number][] = [];
  for (let index = 0; index < input.worldMatrices.length; index += 1) {
    const world = copyF32Matrix(input.worldMatrices[index]!, 'world matrix ' + index);
    const sphere = input.localSpheres[index]!;
    if (!sphere || typeof sphere !== 'object' || !sphere.center || sphere.center.length < 3 ||
        !Number.isFinite(sphere.radius) || sphere.radius < 0) {
      throw new ViewerHiZLodComposeError('local sphere ' + index + ' is invalid');
    }
    const center = [Number(sphere.center[0]), Number(sphere.center[1]), Number(sphere.center[2])] as const;
    if (!center.every((value) => Number.isFinite(value) && Number.isFinite(Math.fround(value))) ||
        !Number.isFinite(Math.fround(sphere.radius))) {
      throw new ViewerHiZLodComposeError('local sphere ' + index + ' must fit finite Float32 values');
    }
    worldMatrices.push(world);
    instances.push(Object.freeze({
      modelView: multiplyViewerHiZMatrices(viewFromWorld, world),
      localSphere: Object.freeze({ center, radius: sphere.radius }),
    }));
  }
  return Object.freeze({
    timestampSeconds: input.timestampSeconds,
    clipFromWorld,
    worldMatrices: Object.freeze(worldMatrices),
    selectorInput: Object.freeze({
      instances: Object.freeze(instances),
      verticalFovRadians: cameraF32[0]!,
      viewportHeightPixels: cameraF32[1]!,
      nearPlane: cameraF32[2]!,
      pixelTolerance: cameraF32[3]!,
    }),
  });
}

export interface ViewerHiZLodIndirectComposerFrame {
  readonly commandsBuffer: GPUBuffer;
  readonly instanceCount: number;
  readonly levelCount: number;
  readonly commandCount: number;
  readonly getByteOffset: (instanceIndex: number, levelIndex: number) => number;
  releaseAfter(completion: Promise<unknown>): Promise<void>;
}

/**
 * Bounded one-slot GPU join for a selector's one-hot per-instance/per-level
 * indirect args and the current-frame Hi-Z filter's one command per instance.
 * The Hi-Z query bounds supplied by the caller must conservatively enclose all
 * candidate LOD geometry (for example, the union bounds of every prepared
 * level). The composer fails closed on shape mismatches and performs no readback.
 */
export interface ViewerHiZLodIndirectComposer {
  readonly maxInstances: number;
  readonly maxLevels: number;
  readonly commandByteLength: number;
  /** Encode after Hi-Z filtering and before draws, in the same command encoder. */
  encode(
    encoder: GPUCommandEncoder,
    selectorFrame: ViewerInstanceLodGpuFrame,
    hiZCommands: GPUBuffer,
    hiZInstanceCount: number,
    /** First command in the shared per-scene Hi-Z command buffer for this primitive group. */
    hiZFirstCommandIndex?: number,
    timestampWrites?: GPUComputePassTimestampWrites,
  ): ViewerHiZLodIndirectComposerFrame;
  dispose(): Promise<void>;
}

export interface ViewerHiZLodIndirectComposerOptions {
  readonly maxInstances?: number;
  readonly maxLevels?: number;
  readonly maxTotalBytes?: number;
}

const GATE_SHADER = /* wgsl */`
struct Args {
  indexCount: u32,
  instanceCount: u32,
  firstIndex: u32,
  baseVertex: i32,
  firstInstance: u32,
};
@group(0) @binding(0) var<storage, read> lodCommands: array<Args>;
@group(0) @binding(1) var<storage, read> hizCommands: array<Args>;
@group(0) @binding(2) var<storage, read_write> outputCommands: array<Args>;
@group(0) @binding(3) var<uniform> params: vec4<u32>;
@compute @workgroup_size(64, 1, 1)
fn gate(@builtin(global_invocation_id) gid: vec3<u32>) {
  let commandIndex = gid.x;
  let instanceCount = params.x;
  let levelCount = params.y;
  if (commandIndex >= instanceCount * levelCount) { return; }
  let instanceIndex = commandIndex / levelCount;
  let lod = lodCommands[commandIndex];
  let visible = hizCommands[instanceIndex + params.z].instanceCount != 0u;
  outputCommands[commandIndex].indexCount = lod.indexCount;
  outputCommands[commandIndex].instanceCount = select(0u, lod.instanceCount, visible);
  outputCommands[commandIndex].firstIndex = lod.firstIndex;
  outputCommands[commandIndex].baseVertex = lod.baseVertex;
  outputCommands[commandIndex].firstInstance = lod.firstInstance;
}
`;

export async function createViewerHiZLodIndirectComposer(
  device: GPUDevice,
  options: ViewerHiZLodIndirectComposerOptions = {},
): Promise<ViewerHiZLodIndirectComposer> {
  const maxInstances = options.maxInstances ?? MAX_INSTANCES;
  const maxLevels = options.maxLevels ?? MAX_LEVELS;
  const maxTotalBytes = options.maxTotalBytes ?? DEFAULT_MAX_BYTES;
  if (!device || typeof device !== 'object') throw new ViewerHiZLodComposeError('device is required');
  if (!Number.isSafeInteger(maxInstances) || maxInstances < 1 || maxInstances > MAX_INSTANCES ||
      !Number.isSafeInteger(maxLevels) || maxLevels < 1 || maxLevels > MAX_LEVELS) {
    throw new ViewerHiZLodComposeError('composer instance/level limits are invalid');
  }
  if (!Number.isSafeInteger(maxTotalBytes) || maxTotalBytes < 1) {
    throw new ViewerHiZLodComposeError('maxTotalBytes must be a positive safe integer');
  }
  const commandByteLength = maxInstances * maxLevels * 20;
  const allocationBytes = commandByteLength + PARAM_BYTES;
  const limits = device.limits;
  const maxDispatchWorkgroups = Math.ceil((maxInstances * maxLevels) / 64);
  if (allocationBytes > maxTotalBytes ||
      commandByteLength > limits.maxBufferSize ||
      commandByteLength > limits.maxStorageBufferBindingSize ||
      PARAM_BYTES > limits.maxUniformBufferBindingSize ||
      maxDispatchWorkgroups > limits.maxComputeWorkgroupsPerDimension) {
    throw new ViewerHiZLodComposeError('composer buffers exceed configured or device limits');
  }

  const buffers: GPUBuffer[] = [];
  let scopes = 0;
  const popAll = (): Promise<(GPUError | null)[]> => {
    const pops: Promise<GPUError | null>[] = [];
    while (scopes > 0) {
      scopes -= 1;
      pops.push(device.popErrorScope());
    }
    return Promise.all(pops);
  };
  try {
    device.pushErrorScope('validation'); scopes += 1;
    device.pushErrorScope('out-of-memory'); scopes += 1;
    device.pushErrorScope('internal'); scopes += 1;
    const outputCommands = device.createBuffer({
      label: 'LOD × Hi-Z gated indexed indirect arguments',
      size: commandByteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC,
    }); buffers.push(outputCommands);
    const paramsBuffer = device.createBuffer({
      label: 'LOD × Hi-Z gate parameters',
      size: PARAM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    }); buffers.push(paramsBuffer);
    const module = device.createShaderModule({ label: 'LOD × Hi-Z indirect gate WGSL', code: GATE_SHADER });
    const layout = device.createBindGroupLayout({
      label: 'LOD × Hi-Z indirect gate layout',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', minBindingSize: PARAM_BYTES } },
      ],
    });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    const pipeline = device.createComputePipeline({
      label: 'LOD × Hi-Z indirect gate',
      layout: pipelineLayout,
      compute: { module, entryPoint: 'gate' },
    });

    const errors = await popAll();
    const error = errors.find((value) => value !== null);
    if (error) throw new ViewerHiZLodComposeError('composer setup failed: ' + error.message);
    let disposed = false;
    let active = false;
    let activeRelease: Promise<void> | undefined;
    let disposePromise: Promise<void> | undefined;
    let buffersDestroyed = false;
    const destroy = (): void => {
      if (buffersDestroyed) return;
      buffersDestroyed = true;
      for (const buffer of buffers) buffer.destroy();
    };
    let lost = false;
    const loss = device.lost.then(() => { lost = true; }).catch(() => undefined);
    const result: ViewerHiZLodIndirectComposer = {
      maxInstances,
      maxLevels,
      commandByteLength,
      encode(encoder, selectorFrame, hiZCommands, hiZInstanceCount, hiZFirstCommandIndex = 0, timestampWrites) {
        if (disposed) throw new ViewerHiZLodComposeError('composer is disposed');
        if (active) throw new ViewerHiZLodComposeError('previous composition output must be released before reuse');
        if (!encoder || typeof encoder !== 'object' || !selectorFrame || !hiZCommands) {
          throw new ViewerHiZLodComposeError('encoder, selector frame, and Hi-Z commands are required');
        }
        if (!Number.isSafeInteger(selectorFrame.instanceCount) || selectorFrame.instanceCount < 1 ||
            selectorFrame.instanceCount > maxInstances || !Number.isSafeInteger(selectorFrame.levelCount) ||
            selectorFrame.levelCount < 1 || selectorFrame.levelCount > maxLevels ||
            !Number.isSafeInteger(hiZInstanceCount) || hiZInstanceCount < 1 || hiZInstanceCount > MAX_INSTANCES ||
            !Number.isSafeInteger(hiZFirstCommandIndex) || hiZFirstCommandIndex < 0 ||
            hiZFirstCommandIndex + selectorFrame.instanceCount > hiZInstanceCount) {
          throw new ViewerHiZLodComposeError('Hi-Z command range must contain one visibility command per selector instance');
        }
        const lodBytes = selectorFrame.instanceCount * selectorFrame.levelCount * 20;
        const hizBytes = hiZInstanceCount * 20;
        if (selectorFrame.commandsBuffer.size < lodBytes ||
            (selectorFrame.commandsBuffer.usage & GPUBufferUsage.STORAGE) === 0 ||
            hiZCommands.size < hizBytes ||
            (hiZCommands.usage & GPUBufferUsage.STORAGE) === 0) {
          throw new ViewerHiZLodComposeError('selector and Hi-Z inputs must be sufficiently sized STORAGE buffers');
        }
        const params = new Uint32Array(new ArrayBuffer(PARAM_BYTES));
        params[0] = selectorFrame.instanceCount;
        params[1] = selectorFrame.levelCount;
        params[2] = hiZFirstCommandIndex;
        device.queue.writeBuffer(paramsBuffer, 0, params.buffer as ArrayBuffer);
        const bindGroup = device.createBindGroup({
          label: 'LOD × Hi-Z per-frame gate bindings',
          layout,
          entries: [
            { binding: 0, resource: { buffer: selectorFrame.commandsBuffer, size: lodBytes } },
            { binding: 1, resource: { buffer: hiZCommands, size: hizBytes } },
            { binding: 2, resource: { buffer: outputCommands, size: lodBytes } },
            { binding: 3, resource: { buffer: paramsBuffer } },
          ],
        });
        const pass = encoder.beginComputePass({ label: 'Gate selected LOD commands with current-frame Hi-Z visibility', ...(timestampWrites ? { timestampWrites } : {}) });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(Math.ceil((selectorFrame.instanceCount * selectorFrame.levelCount) / 64));
        pass.end();
        active = true;
        let released: Promise<void> | undefined;
        return Object.freeze({
          commandsBuffer: outputCommands,
          instanceCount: selectorFrame.instanceCount,
          levelCount: selectorFrame.levelCount,
          commandCount: selectorFrame.instanceCount * selectorFrame.levelCount,
          getByteOffset(instanceIndex: number, levelIndex: number): number {
            if (!Number.isSafeInteger(instanceIndex) || instanceIndex < 0 || instanceIndex >= selectorFrame.instanceCount ||
                !Number.isSafeInteger(levelIndex) || levelIndex < 0 || levelIndex >= selectorFrame.levelCount) {
              throw new ViewerHiZLodComposeError('draw instance/level index is outside this frame');
            }
            return (instanceIndex * selectorFrame.levelCount + levelIndex) * 20;
          },
          releaseAfter(completion: Promise<unknown>): Promise<void> {
            if (released) return released;
            released = Promise.resolve(completion).then(() => undefined).finally(() => {
              active = false;
              activeRelease = undefined;
            });
            activeRelease = released;
            return released;
          },
        });
      },
      dispose(): Promise<void> {
        if (disposePromise) return disposePromise;
        if (active && !activeRelease && !lost) return Promise.reject(new ViewerHiZLodComposeError('cannot dispose active composition without releaseAfter fence'));
        disposed = true;
        disposePromise = (async () => {
          try { if (active) await Promise.race([activeRelease!, loss]); }
          finally { destroy(); }
        })();
        return disposePromise;
      },
    };
    const weak = new WeakRef(result);
    void device.lost.then(() => weak.deref()?.dispose().catch(() => undefined)).catch(() => undefined);
    return result;
  } catch (error) {
    try { await popAll(); } catch { /* keep primary setup error */ }
    for (const buffer of buffers) buffer.destroy();
    if (error instanceof ViewerHiZLodComposeError) throw error;
    throw new ViewerHiZLodComposeError(error instanceof Error ? error.message : String(error));
  }
}

export interface ViewerHiZLodIndirectDiagnostic {
  readonly visibleDrawCount: number;
  readonly drawnTriangleInstances: number;
  readonly selectedLevelByVisibleInstance: readonly number[];
}

/** Summarize an explicitly requested asynchronous readback, not a synchronous frame-path operation. */
export function summarizeViewerHiZLodIndirectReadback(
  bytes: ArrayBuffer,
  instanceCount: number,
  levelTriangleCounts: readonly number[],
): ViewerHiZLodIndirectDiagnostic {
  if (!(bytes instanceof ArrayBuffer) || !Number.isSafeInteger(instanceCount) || instanceCount < 1 ||
      !Array.isArray(levelTriangleCounts) || levelTriangleCounts.length < 1 || levelTriangleCounts.length > MAX_LEVELS ||
      bytes.byteLength !== instanceCount * levelTriangleCounts.length * 20 ||
      levelTriangleCounts.some((count) => !Number.isSafeInteger(count) || count < 0)) {
    throw new ViewerHiZLodComposeError('readback has invalid dimensions or level triangle metadata');
  }
  const view = new DataView(bytes);
  let visibleDrawCount = 0;
  let drawnTriangleInstances = 0;
  const selectedLevelByVisibleInstance: number[] = [];
  for (let instance = 0; instance < instanceCount; instance += 1) {
    let visibleLevel = -1;
    for (let level = 0; level < levelTriangleCounts.length; level += 1) {
      const offset = (instance * levelTriangleCounts.length + level) * 20;
      const instances = view.getUint32(offset + 4, true);
      const indices = view.getUint32(offset, true);
      if (instances > 1 || indices !== levelTriangleCounts[level]! * 3) {
        throw new ViewerHiZLodComposeError('readback contains malformed indirect arguments');
      }
      if (instances === 1) {
        if (visibleLevel !== -1) throw new ViewerHiZLodComposeError('readback has multiple active LOD levels for one instance');
        visibleLevel = level;
      }
    }
    if (visibleLevel >= 0) {
      visibleDrawCount += 1;
      drawnTriangleInstances += levelTriangleCounts[visibleLevel]!;
    }
    selectedLevelByVisibleInstance.push(visibleLevel);
  }
  return Object.freeze({
    visibleDrawCount,
    drawnTriangleInstances,
    selectedLevelByVisibleInstance: Object.freeze(selectedLevelByVisibleInstance),
  });
}
