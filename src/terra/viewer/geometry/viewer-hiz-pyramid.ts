export interface ViewerHiZLevelPlan {
  readonly width: number;
  readonly height: number;
  readonly byteLength: number;
}

export interface ViewerHiZPlanLimits {
  readonly maxDimension?: number;
  readonly maxBufferSize?: number;
  readonly maxStorageBufferBindingSize?: number;
  readonly maxTotalBytes?: number;
}

export interface ViewerHiZPyramidPlan {
  readonly width: number;
  readonly height: number;
  readonly levels: readonly ViewerHiZLevelPlan[];
  readonly totalBytes: number;
}

export interface ViewerHiZDepthLevel {
  readonly width: number;
  readonly height: number;
  readonly data: Float32Array;
}

export class ViewerHiZError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerHiZError';
  }
}

const DEFAULT_TOTAL_BYTE_CAP = 64 * 1024 * 1024;
const WORKGROUP_SIZE = 8;

function positiveLimit(value: number | undefined, fallback: number, label: string): number {
  const resolved = value ?? fallback;
  if (!Number.isSafeInteger(resolved) || resolved <= 0) {
    throw new ViewerHiZError(label + ' must be a positive safe integer');
  }
  return resolved;
}

/**
 * Plan a forward-Z [0,1] maximum-reduction pyramid. Odd dimensions use ceil
 * halving so edge texels are retained at every level. Byte caps include every
 * level's storage buffer but exclude small uniform/bind-group bookkeeping.
 */
export function planViewerHiZPyramid(
  width: number,
  height: number,
  limits: ViewerHiZPlanLimits = {},
): ViewerHiZPyramidPlan {
  if (!Number.isSafeInteger(width) || width <= 0 ||
      !Number.isSafeInteger(height) || height <= 0) {
    throw new ViewerHiZError('width and height must be positive safe integers');
  }
  const maxDimension = positiveLimit(limits.maxDimension, 8192, 'maxDimension');
  const maxBufferSize = positiveLimit(limits.maxBufferSize, 256 * 1024 * 1024, 'maxBufferSize');
  const maxStorageBufferBindingSize = positiveLimit(
    limits.maxStorageBufferBindingSize, 128 * 1024 * 1024, 'maxStorageBufferBindingSize',
  );
  const maxTotalBytes = positiveLimit(limits.maxTotalBytes, DEFAULT_TOTAL_BYTE_CAP, 'maxTotalBytes');
  if (width > maxDimension || height > maxDimension) {
    throw new ViewerHiZError('depth dimensions exceed maxDimension');
  }

  const levels: ViewerHiZLevelPlan[] = [];
  let currentWidth = width;
  let currentHeight = height;
  let totalBytes = 0;
  for (let levelIndex = 0; levelIndex < 32; levelIndex += 1) {
    const texels = currentWidth * currentHeight;
    const byteLength = texels * Float32Array.BYTES_PER_ELEMENT;
    if (!Number.isSafeInteger(texels) || !Number.isSafeInteger(byteLength) ||
        byteLength > maxBufferSize || byteLength > maxStorageBufferBindingSize) {
      throw new ViewerHiZError('a pyramid level exceeds the GPU buffer size limits');
    }
    totalBytes += byteLength;
    if (!Number.isSafeInteger(totalBytes) || totalBytes > maxTotalBytes) {
      throw new ViewerHiZError('pyramid buffers exceed maxTotalBytes');
    }
    levels.push(Object.freeze({ width: currentWidth, height: currentHeight, byteLength }));
    if (currentWidth === 1 && currentHeight === 1) {
      return Object.freeze({
        width,
        height,
        levels: Object.freeze(levels),
        totalBytes,
      });
    }
    currentWidth = Math.max(1, Math.ceil(currentWidth / 2));
    currentHeight = Math.max(1, Math.ceil(currentHeight / 2));
  }
  throw new ViewerHiZError('pyramid level count exceeds the safe maximum');
}

/**
 * CPU oracle for the GPU's conservative max reduction. Level zero is a copy of
 * the input; each later texel is the maximum of its in-bounds 2x2 source block.
 * Depth input must be finite forward-Z values in [0,1].
 */
export function buildViewerHiZDepthPyramid(
  width: number,
  height: number,
  inputDepth: Float32Array,
): ViewerHiZDepthLevel[] {
  const plan = planViewerHiZPyramid(width, height, {
    maxDimension: Number.MAX_SAFE_INTEGER,
    maxBufferSize: Number.MAX_SAFE_INTEGER,
    maxStorageBufferBindingSize: Number.MAX_SAFE_INTEGER,
    maxTotalBytes: Number.MAX_SAFE_INTEGER,
  });
  if (!(inputDepth instanceof Float32Array) || inputDepth.length !== width * height) {
    throw new ViewerHiZError('inputDepth must contain exactly width*height Float32 values');
  }
  for (let index = 0; index < inputDepth.length; index += 1) {
    const value = inputDepth[index]!;
    if (!Number.isFinite(value) || value < 0 || value > 1) {
      throw new ViewerHiZError('inputDepth values must be finite forward-Z values in [0,1]');
    }
  }
  const result: ViewerHiZDepthLevel[] = [{
    width,
    height,
    data: new Float32Array(inputDepth),
  }];
  for (let levelIndex = 1; levelIndex < plan.levels.length; levelIndex += 1) {
    const source = result[levelIndex - 1]!;
    const targetPlan = plan.levels[levelIndex]!;
    const data = new Float32Array(targetPlan.width * targetPlan.height);
    for (let y = 0; y < targetPlan.height; y += 1) {
      for (let x = 0; x < targetPlan.width; x += 1) {
        let maximum = 0;
        const sourceX = x * 2;
        const sourceY = y * 2;
        for (let dy = 0; dy < 2; dy += 1) {
          for (let dx = 0; dx < 2; dx += 1) {
            const sampleX = sourceX + dx;
            const sampleY = sourceY + dy;
            if (sampleX < source.width && sampleY < source.height) {
              maximum = Math.max(maximum, source.data[sampleY * source.width + sampleX]!);
            }
          }
        }
        data[y * targetPlan.width + x] = maximum;
      }
    }
    result.push({ width: targetPlan.width, height: targetPlan.height, data });
  }
  return result;
}

const LEVEL_ZERO_SHADER = /* wgsl */`
struct Params {
  width: u32,
  height: u32,
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var sourceDepth: texture_depth_2d;
@group(0) @binding(1) var<storage, read_write> outputDepth: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) { return; }
  let value = textureLoad(sourceDepth, vec2<i32>(gid.xy), 0);
  outputDepth[gid.y * params.width + gid.x] = value;
}
`;

const REDUCE_SHADER = /* wgsl */`
struct Params {
  sourceWidth: u32,
  sourceHeight: u32,
  targetWidth: u32,
  targetHeight: u32,
};

@group(0) @binding(0) var<storage, read> sourceDepth: array<f32>;
@group(0) @binding(1) var<storage, read_write> targetDepth: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.targetWidth || gid.y >= params.targetHeight) { return; }
  let sourceBase = gid.xy * 2u;
  var maximum = 0.0;
  for (var y = 0u; y < 2u; y += 1u) {
    for (var x = 0u; x < 2u; x += 1u) {
      let sx = sourceBase.x + x;
      let sy = sourceBase.y + y;
      if (sx < params.sourceWidth && sy < params.sourceHeight) {
        maximum = max(maximum, sourceDepth[sy * params.sourceWidth + sx]);
      }
    }
  }
  targetDepth[gid.y * params.targetWidth + gid.x] = maximum;
}
`;

export interface ViewerHiZPyramidOptions {
  readonly maxTotalBytes?: number;
}

/** Output level buffer is tightly packed row-major R32 Float depth. */
export interface ViewerHiZGpuLevel extends ViewerHiZLevelPlan {
  readonly buffer: GPUBuffer;
}

export interface ViewerHiZPyramid {
  readonly width: number;
  readonly height: number;
  readonly totalBytes: number;
  readonly levels: readonly ViewerHiZGpuLevel[];
  /** Encode all levels from the fixed source depth view. */
  encode(encoder: GPUCommandEncoder, timestampWrites?: GPUComputePassTimestampWrites): void;
  dispose(): void;
}

function writeUintParams(device: GPUDevice, buffer: GPUBuffer, values: readonly number[]): void {
  const bytes = new ArrayBuffer(16);
  const view = new DataView(bytes);
  values.forEach((value, index) => view.setUint32(index * 4, value, true));
  device.queue.writeBuffer(buffer, 0, bytes);
}

/**
 * Create a bounded GPU pyramid for a depth32float-compatible depth view. The
 * caller owns the depth texture/view and must provide TEXTURE_BINDING usage.
 * The helper owns and destroys its storage/uniform buffers. It performs only
 * max reduction; it does not perform visibility tests or integrate culling.
 */
export async function createViewerHiZPyramid(
  device: GPUDevice,
  width: number,
  height: number,
  sourceDepthView: GPUTextureView,
  options: ViewerHiZPyramidOptions = {},
): Promise<ViewerHiZPyramid> {
  if (device === null || typeof device !== 'object') throw new ViewerHiZError('device is required');
  if (sourceDepthView === null || typeof sourceDepthView !== 'object') {
    throw new ViewerHiZError('sourceDepthView is required');
  }
  if (options === null || typeof options !== 'object') throw new ViewerHiZError('options must be an object');
  const plan = planViewerHiZPyramid(width, height, {
    maxDimension: device.limits.maxTextureDimension2D,
    maxBufferSize: device.limits.maxBufferSize,
    maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
    maxTotalBytes: options.maxTotalBytes ?? DEFAULT_TOTAL_BYTE_CAP,
  });

  const buffers: GPUBuffer[] = [];
  let disposed = false;
  let validationScopeOpen = false;
  let outOfMemoryScopeOpen = false;
  let internalScopeOpen = false;

  const closeScopes = (): Promise<(GPUError | null)[]> => {
    const pending: Promise<GPUError | null>[] = [];
    if (validationScopeOpen) {
      validationScopeOpen = false;
      pending.push(device.popErrorScope());
    }
    if (outOfMemoryScopeOpen) {
      outOfMemoryScopeOpen = false;
      pending.push(device.popErrorScope());
    }
    if (internalScopeOpen) {
      internalScopeOpen = false;
      pending.push(device.popErrorScope());
    }
    return Promise.all(pending);
  };

  try {
    device.pushErrorScope('internal');
    internalScopeOpen = true;
    device.pushErrorScope('out-of-memory');
    outOfMemoryScopeOpen = true;
    device.pushErrorScope('validation');
    validationScopeOpen = true;

    const levelZeroModule = device.createShaderModule({ label: 'Viewer Hi-Z depth copy WGSL', code: LEVEL_ZERO_SHADER });
    const reduceModule = device.createShaderModule({ label: 'Viewer Hi-Z max reduction WGSL', code: REDUCE_SHADER });
    const levelZeroBindGroupLayout = device.createBindGroupLayout({
      label: 'Viewer Hi-Z depth copy layout',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'depth', viewDimension: '2d' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage', minBindingSize: plan.levels[0]!.byteLength } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', minBindingSize: 16 } },
      ],
    });
    const reduceBindGroupLayout = device.createBindGroupLayout({
      label: 'Viewer Hi-Z reduce layout',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', minBindingSize: 16 } },
      ],
    });
    const levelZeroPipelineLayout = device.createPipelineLayout({
      label: 'Viewer Hi-Z depth copy pipeline layout',
      bindGroupLayouts: [levelZeroBindGroupLayout],
    });
    const reducePipelineLayout = device.createPipelineLayout({
      label: 'Viewer Hi-Z reduce pipeline layout',
      bindGroupLayouts: [reduceBindGroupLayout],
    });
    const levelZeroPipeline = device.createComputePipeline({
      label: 'Viewer Hi-Z depth copy pipeline',
      layout: levelZeroPipelineLayout,
      compute: { module: levelZeroModule, entryPoint: 'main' },
    });
    const reducePipeline = device.createComputePipeline({
      label: 'Viewer Hi-Z max reduce pipeline',
      layout: reducePipelineLayout,
      compute: { module: reduceModule, entryPoint: 'main' },
    });

    const gpuLevels: ViewerHiZGpuLevel[] = [];
    const paramsBuffers: GPUBuffer[] = [];
    for (let index = 0; index < plan.levels.length; index += 1) {
      const level = plan.levels[index]!;
      const buffer = device.createBuffer({
        label: `Viewer Hi-Z level ${index} (${level.width}x${level.height})`,
        size: level.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      buffers.push(buffer);
      gpuLevels.push(Object.freeze({ ...level, buffer }));
      if (index > 0) {
        const params = device.createBuffer({
          label: `Viewer Hi-Z level ${index} params`,
          size: 16,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        buffers.push(params);
        paramsBuffers.push(params);
        const previous = plan.levels[index - 1]!;
        writeUintParams(device, params, [previous.width, previous.height, level.width, level.height]);
      }
    }
    const levelZeroParams = device.createBuffer({
      label: 'Viewer Hi-Z level zero params',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    buffers.push(levelZeroParams);
    writeUintParams(device, levelZeroParams, [width, height, 0, 0]);

    const levelZeroBindGroup = device.createBindGroup({
      label: 'Viewer Hi-Z depth copy bind group',
      layout: levelZeroBindGroupLayout,
      entries: [
        { binding: 0, resource: sourceDepthView },
        { binding: 1, resource: { buffer: gpuLevels[0]!.buffer } },
        { binding: 2, resource: { buffer: levelZeroParams } },
      ],
    });
    const reduceBindGroups: GPUBindGroup[] = [];
    for (let index = 1; index < gpuLevels.length; index += 1) {
      reduceBindGroups.push(device.createBindGroup({
        label: `Viewer Hi-Z level ${index} reduce bind group`,
        layout: reduceBindGroupLayout,
        entries: [
          { binding: 0, resource: { buffer: gpuLevels[index - 1]!.buffer } },
          { binding: 1, resource: { buffer: gpuLevels[index]!.buffer } },
          { binding: 2, resource: { buffer: paramsBuffers[index - 1]! } },
        ],
      }));
    }

    const errors = await closeScopes();
    const scopeError = errors.find((error) => error !== null);
    if (scopeError) throw new ViewerHiZError('WebGPU Hi-Z setup failed: ' + scopeError.message);

    const result: ViewerHiZPyramid = {
      width,
      height,
      totalBytes: plan.totalBytes,
      levels: Object.freeze(gpuLevels),
      encode(encoder: GPUCommandEncoder, timestampWrites?: GPUComputePassTimestampWrites): void {
        if (disposed) throw new ViewerHiZError('cannot encode a disposed Hi-Z pyramid');
        if (encoder === null || typeof encoder !== 'object') throw new ViewerHiZError('encoder is required');
        const pass = encoder.beginComputePass({ label: 'Viewer Hi-Z forward-Z max pyramid', ...(timestampWrites ? { timestampWrites } : {}) });
        pass.setPipeline(levelZeroPipeline);
        pass.setBindGroup(0, levelZeroBindGroup);
        pass.dispatchWorkgroups(
          Math.ceil(width / WORKGROUP_SIZE),
          Math.ceil(height / WORKGROUP_SIZE),
          1,
        );
        for (let index = 1; index < gpuLevels.length; index += 1) {
          const level = gpuLevels[index]!;
          pass.setPipeline(reducePipeline);
          pass.setBindGroup(0, reduceBindGroups[index - 1]!);
          pass.dispatchWorkgroups(
            Math.ceil(level.width / WORKGROUP_SIZE),
            Math.ceil(level.height / WORKGROUP_SIZE),
            1,
          );
        }
        pass.end();
      },
      dispose(): void {
        if (disposed) return;
        disposed = true;
        for (const buffer of buffers) buffer.destroy();
      },
    };
    const weak = new WeakRef(result);
    void device.lost.then(() => weak.deref()?.dispose()).catch(() => undefined);
    return result;
  } catch (error) {
    if (validationScopeOpen || outOfMemoryScopeOpen || internalScopeOpen) {
      const pending = closeScopes();
      await Promise.allSettled([pending]);
    }
    for (const buffer of buffers) buffer.destroy();
    if (error instanceof ViewerHiZError) throw error;
    throw new ViewerHiZError('Could not create WebGPU Hi-Z pyramid: ' +
      (error instanceof Error ? error.message : String(error)));
  }
}
