import type { ViewerHiZDepthLevel, ViewerHiZPyramid } from './viewer-hiz-pyramid.ts';

export interface ViewerHiZScreenBounds {
  /** Conservative continuous pixel-space bounds; right/bottom are exclusive. */
  readonly minX: number;
  readonly minY: number;
  readonly maxX: number;
  readonly maxY: number;
  /** Conservative nearest depth in forward-Z [0,1] (lower is nearer). */
  readonly nearestDepth: number;
  /** Set when the bound intersects or approaches the near plane ambiguously. */
  readonly crossesNearPlane?: boolean;
}

export type ViewerHiZOcclusionReason =
  | 'occluded'
  | 'depth-visible'
  | 'near-plane'
  | 'invalid-bounds'
  | 'outside-viewport'
  | 'invalid-depth'
  | 'pyramid-mismatch';

export interface ViewerHiZOcclusionResult {
  readonly visible: boolean;
  readonly reason: ViewerHiZOcclusionReason;
  readonly mipLevel?: number;
  readonly maximumOccluderDepth?: number;
}

export interface ViewerHiZOcclusionOptions {
  /** Extra forward-Z separation required before declaring a candidate occluded. */
  readonly depthBias?: number;
  readonly maxCandidateCount?: number;
  /** Includes candidate, result and per-level parameter buffers. */
  readonly maxTotalBytes?: number;
}

export class ViewerHiZOcclusionError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerHiZOcclusionError';
  }
}

const DEFAULT_CANDIDATE_CAP = 65_536;
const DEFAULT_TOTAL_BYTES = 8 * 1024 * 1024;
const QUERY_STRIDE = 32;
const PARAM_STRIDE = 32;
const WORKGROUP_SIZE = 64;
/** Extra margin absorbs f32 rounding in the GPU comparison. */
const GPU_DEPTH_ROUNDING_GUARD = 1e-6;

interface PreparedQuery {
  readonly xStart: number;
  readonly yStart: number;
  readonly xEnd: number;
  readonly yEnd: number;
  readonly nearestDepth: number;
  readonly mipLevel: number;
  readonly valid: boolean;
  readonly reason: ViewerHiZOcclusionReason;
}

function positiveSafeInteger(value: number, label: string): number {
  if (!Number.isSafeInteger(value) || value <= 0) {
    throw new ViewerHiZOcclusionError(label + ' must be a positive safe integer');
  }
  return value;
}

function validDepthBias(value: number | undefined): number {
  const bias = value ?? 0;
  if (typeof bias !== 'number' || !Number.isFinite(bias) || bias < 0 || bias > 1) {
    throw new ViewerHiZOcclusionError('depthBias must be finite and in [0,1]');
  }
  return Math.fround(bias);
}

function depthRoundDown(value: number): number {
  let rounded = Math.fround(value);
  if (rounded <= value || rounded === 0) return rounded;
  const bits = new DataView(new ArrayBuffer(4));
  bits.setFloat32(0, rounded, true);
  bits.setUint32(0, bits.getUint32(0, true) - 1, true);
  rounded = bits.getFloat32(0, true);
  return rounded;
}

function isDepthLevel(value: unknown): value is ViewerHiZDepthLevel {
  if (value === null || typeof value !== 'object') return false;
  const level = value as ViewerHiZDepthLevel;
  return Number.isSafeInteger(level.width) && level.width > 0 &&
    Number.isSafeInteger(level.height) && level.height > 0 &&
    level.data instanceof Float32Array && level.data.length === level.width * level.height;
}

function hasValidLevelChain(
  levels: readonly { readonly width: number; readonly height: number }[],
  width: number,
  height: number,
): boolean {
  if (levels.length === 0 || levels[0]!.width !== width || levels[0]!.height !== height) return false;
  for (let index = 1; index < levels.length; index += 1) {
    const previous = levels[index - 1]!;
    const current = levels[index]!;
    if (current.width !== Math.max(1, Math.ceil(previous.width / 2)) ||
        current.height !== Math.max(1, Math.ceil(previous.height / 2))) return false;
  }
  return true;
}

function prepareQuery(
  bounds: ViewerHiZScreenBounds | null | undefined,
  viewportWidth: number,
  viewportHeight: number,
  levelCount: number,
): PreparedQuery {
  const invalid = (reason: ViewerHiZOcclusionReason): PreparedQuery => ({
    xStart: 0, yStart: 0, xEnd: 0, yEnd: 0,
    nearestDepth: 0, mipLevel: 0, valid: false, reason,
  });
  if (!bounds || typeof bounds !== 'object') return invalid('invalid-bounds');
  if (bounds.crossesNearPlane === true) return invalid('near-plane');
  const { minX, minY, maxX, maxY, nearestDepth } = bounds;
  if (![minX, minY, maxX, maxY].every((value) => typeof value === 'number' && Number.isFinite(value)) ||
      minX < 0 || minY < 0 || maxX <= minX || maxY <= minY) {
    return invalid('invalid-bounds');
  }
  if (maxX > viewportWidth || maxY > viewportHeight) return invalid('outside-viewport');
  if (typeof nearestDepth !== 'number' || !Number.isFinite(nearestDepth) ||
      nearestDepth < 0 || nearestDepth > 1) {
    return invalid('invalid-depth');
  }
  if (bounds.crossesNearPlane !== undefined && typeof bounds.crossesNearPlane !== 'boolean') {
    return invalid('near-plane');
  }
  const xStart = Math.floor(minX);
  const yStart = Math.floor(minY);
  const xEnd = Math.ceil(maxX);
  const yEnd = Math.ceil(maxY);
  if (xEnd <= xStart || yEnd <= yStart) return invalid('invalid-bounds');

  let mipLevel = Math.max(0, levelCount - 1);
  for (let mip = 0; mip < levelCount; mip += 1) {
    const scale = 2 ** mip;
    const cellWidth = Math.ceil(xEnd / scale) - Math.floor(xStart / scale);
    const cellHeight = Math.ceil(yEnd / scale) - Math.floor(yStart / scale);
    if (cellWidth > 0 && cellHeight > 0 && cellWidth <= 2 && cellHeight <= 2) {
      mipLevel = mip;
      break;
    }
  }
  return {
    xStart, yStart, xEnd, yEnd,
    nearestDepth: depthRoundDown(nearestDepth),
    mipLevel,
    valid: true,
    reason: 'depth-visible',
  };
}

function maximumDepthForQuery(levels: readonly ViewerHiZDepthLevel[], query: PreparedQuery): number | undefined {
  const level = levels[query.mipLevel];
  if (!level) return undefined;
  const scale = 2 ** query.mipLevel;
  const cellX0 = Math.floor(query.xStart / scale);
  const cellY0 = Math.floor(query.yStart / scale);
  const cellX1 = Math.ceil(query.xEnd / scale);
  const cellY1 = Math.ceil(query.yEnd / scale);
  if (cellX0 < 0 || cellY0 < 0 || cellX1 > level.width || cellY1 > level.height ||
      cellX1 <= cellX0 || cellY1 <= cellY0 ||
      cellX1 - cellX0 > 2 || cellY1 - cellY0 > 2) return undefined;
  let maximum = 0;
  for (let y = cellY0; y < cellY1; y += 1) {
    for (let x = cellX0; x < cellX1; x += 1) {
      const depth = level.data[y * level.width + x]!;
      if (!Number.isFinite(depth) || depth < 0 || depth > 1) return undefined;
      maximum = Math.max(maximum, depth);
    }
  }
  return maximum;
}

/**
 * CPU oracle for the conservative GPU predicate. Screen-space rectangles must
 * already conservatively enclose the projected cluster, including any jitter
 * expansion needed by the caller. Any malformed, out-of-viewport, or near-plane
 * ambiguous input fails open (visible). A candidate is hidden only when its
 * conservative nearest depth is farther than every covered Hi-Z texel plus bias.
 */
export function evaluateViewerHiZOcclusion(
  viewportWidth: number,
  viewportHeight: number,
  levels: readonly ViewerHiZDepthLevel[],
  candidates: readonly (ViewerHiZScreenBounds | null | undefined)[],
  options: Pick<ViewerHiZOcclusionOptions, 'depthBias'> = {},
): ViewerHiZOcclusionResult[] {
  positiveSafeInteger(viewportWidth, 'viewportWidth');
  positiveSafeInteger(viewportHeight, 'viewportHeight');
  const bias = validDepthBias(options.depthBias);
  if (!Array.isArray(levels) || levels.length === 0 || levels.some((level) => !isDepthLevel(level)) ||
      !hasValidLevelChain(levels, viewportWidth, viewportHeight)) {
    return candidates.map(() => ({ visible: true, reason: 'pyramid-mismatch' }));
  }
  const queryResults: ViewerHiZOcclusionResult[] = [];
  for (const candidate of candidates) {
    const query = prepareQuery(candidate, viewportWidth, viewportHeight, levels.length);
    if (!query.valid) {
      queryResults.push({ visible: true, reason: query.reason });
      continue;
    }
    const maximum = maximumDepthForQuery(levels, query);
    if (maximum === undefined) {
      queryResults.push({ visible: true, reason: 'pyramid-mismatch' });
      continue;
    }
    const threshold = Math.fround(
      Math.fround(maximum + bias) + Math.fround(GPU_DEPTH_ROUNDING_GUARD),
    );
    const occluded = query.nearestDepth > threshold;
    queryResults.push({
      visible: !occluded,
      reason: occluded ? 'occluded' : 'depth-visible',
      mipLevel: query.mipLevel,
      maximumOccluderDepth: maximum,
    });
  }
  return queryResults;
}

function packQueries(
  viewportWidth: number,
  viewportHeight: number,
  levelCount: number,
  candidates: readonly (ViewerHiZScreenBounds | null | undefined)[],
): ArrayBuffer {
  const bytes = new ArrayBuffer(candidates.length * QUERY_STRIDE);
  const view = new DataView(bytes);
  for (let index = 0; index < candidates.length; index += 1) {
    const query = prepareQuery(candidates[index], viewportWidth, viewportHeight, levelCount);
    const offset = index * QUERY_STRIDE;
    view.setUint32(offset, query.xStart, true);
    view.setUint32(offset + 4, query.yStart, true);
    view.setUint32(offset + 8, query.xEnd, true);
    view.setUint32(offset + 12, query.yEnd, true);
    view.setFloat32(offset + 16, query.nearestDepth, true);
    view.setUint32(offset + 20, query.mipLevel, true);
    view.setUint32(offset + 24, query.valid ? 1 : 0, true);
    view.setUint32(offset + 28, 0, true);
  }
  return bytes;
}

const OCCLUSION_SHADER = /* wgsl */`
struct Query {
  xStart: u32,
  yStart: u32,
  xEnd: u32,
  yEnd: u32,
  nearestDepth: f32,
  mipLevel: u32,
  flags: u32,
  pad: u32,
};

struct Params {
  viewportWidth: u32,
  viewportHeight: u32,
  levelWidth: u32,
  levelHeight: u32,
  queryCount: u32,
  mipLevel: u32,
  depthBias: f32,
  pad: f32,
};

@group(0) @binding(0) var<storage, read> hizDepth: array<f32>;
@group(0) @binding(1) var<storage, read> queries: array<Query>;
@group(0) @binding(2) var<storage, read_write> results: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let index = gid.x;
  if (index >= params.queryCount) { return; }
  let query = queries[index];
  if (query.mipLevel != params.mipLevel) { return; }

  // Result codes: 0 = visible/fail-open, 1 = occluded.
  if (query.flags != 1u ||
      query.xStart >= query.xEnd || query.yStart >= query.yEnd ||
      query.xEnd > params.viewportWidth || query.yEnd > params.viewportHeight ||
      query.nearestDepth != query.nearestDepth ||
      query.nearestDepth < 0.0 || query.nearestDepth > 1.0) {
    results[index] = 0u;
    return;
  }

  let scale = 1u << params.mipLevel;
  let cellStart = vec2<u32>(query.xStart, query.yStart) / scale;
  let pixelEnd = vec2<u32>(query.xEnd, query.yEnd);
  let cellEnd = (pixelEnd + vec2<u32>(scale - 1u)) / scale;
  if (cellEnd.x > params.levelWidth || cellEnd.y > params.levelHeight ||
      cellEnd.x <= cellStart.x || cellEnd.y <= cellStart.y ||
      cellEnd.x - cellStart.x > 2u || cellEnd.y - cellStart.y > 2u) {
    results[index] = 0u;
    return;
  }

  var maximum = 0.0;
  for (var y = 0u; y < 2u; y += 1u) {
    for (var x = 0u; x < 2u; x += 1u) {
      let sx = cellStart.x + x;
      let sy = cellStart.y + y;
      if (sx < cellEnd.x && sy < cellEnd.y) {
        let depth = hizDepth[sy * params.levelWidth + sx];
        if (!(depth >= 0.0 && depth <= 1.0)) {
          results[index] = 0u;
          return;
        }
        maximum = max(maximum, depth);
      }
    }
  }

  let threshold = maximum + params.depthBias + 0.000001;
  results[index] = select(0u, 1u, query.nearestDepth > threshold);
}
`;

export interface ViewerHiZOcclusionPassOptions extends ViewerHiZOcclusionOptions {}

export interface ViewerHiZOcclusionPass {
  readonly queryCount: number;
  readonly resultBuffer: GPUBuffer;
  readonly resultByteLength: number;
  /** Upload current screen-space bounds and encode one compute dispatch per pyramid level. */
  encode(encoder: GPUCommandEncoder, candidates: readonly (ViewerHiZScreenBounds | null | undefined)[], timestampWrites?: GPUComputePassTimestampWrites): void;
  dispose(): void;
}

/**
 * Create a bounded compute predicate for a previously generated forward-Z max
 * pyramid. Call pyramid.encode(encoder) before this pass in the same command
 * encoder. Results are u32 (0 visible, 1 occluded). Invalid/offscreen and
 * near-plane-crossing bounds always remain visible. This is a predicate only;
 * it does not compact or draw clusters.
 */
export async function createViewerHiZOcclusionPass(
  device: GPUDevice,
  pyramid: Pick<ViewerHiZPyramid, 'width' | 'height' | 'levels'>,
  candidates: readonly (ViewerHiZScreenBounds | null | undefined)[],
  options: ViewerHiZOcclusionPassOptions = {},
): Promise<ViewerHiZOcclusionPass> {
  if (!device || typeof device !== 'object') throw new ViewerHiZOcclusionError('device is required');
  if (!pyramid || typeof pyramid !== 'object' || !Array.isArray(pyramid.levels) || pyramid.levels.length === 0) {
    throw new ViewerHiZOcclusionError('pyramid with GPU levels is required');
  }
  if (!Array.isArray(candidates) || candidates.length === 0) {
    throw new ViewerHiZOcclusionError('candidates must be a non-empty array');
  }
  if (!options || typeof options !== 'object') throw new ViewerHiZOcclusionError('options must be an object');
  const maxCandidateCount = positiveSafeInteger(
    options.maxCandidateCount ?? DEFAULT_CANDIDATE_CAP, 'maxCandidateCount',
  );
  const maxTotalBytes = positiveSafeInteger(options.maxTotalBytes ?? DEFAULT_TOTAL_BYTES, 'maxTotalBytes');
  const bias = validDepthBias(options.depthBias);
  if (candidates.length > maxCandidateCount) throw new ViewerHiZOcclusionError('candidate count exceeds maxCandidateCount');

  positiveSafeInteger(pyramid.width, 'pyramid.width');
  positiveSafeInteger(pyramid.height, 'pyramid.height');
  if (pyramid.levels[0]!.width !== pyramid.width || pyramid.levels[0]!.height !== pyramid.height) {
    throw new ViewerHiZOcclusionError('pyramid level zero dimensions do not match viewport');
  }
  if (pyramid.levels.length > 32) throw new ViewerHiZOcclusionError('pyramid has too many levels');
  for (let index = 0; index < pyramid.levels.length; index += 1) {
    const level = pyramid.levels[index]!;
    if (!level || !level.buffer || !Number.isSafeInteger(level.width) || level.width <= 0 ||
        !Number.isSafeInteger(level.height) || level.height <= 0 ||
        level.byteLength !== level.width * level.height * 4) {
      throw new ViewerHiZOcclusionError('pyramid contains a malformed GPU level');
    }
    if (index > 0) {
      const previous = pyramid.levels[index - 1]!;
      if (level.width !== Math.max(1, Math.ceil(previous.width / 2)) ||
          level.height !== Math.max(1, Math.ceil(previous.height / 2))) {
        throw new ViewerHiZOcclusionError('pyramid levels do not follow ceil-halved NPOT dimensions');
      }
    }
  }
  const queryBytes = candidates.length * QUERY_STRIDE;
  const resultBytes = candidates.length * 4;
  const uniformBytes = pyramid.levels.length * PARAM_STRIDE;
  const totalBytes = queryBytes + resultBytes + uniformBytes;
  if (!Number.isSafeInteger(totalBytes) || totalBytes > maxTotalBytes) {
    throw new ViewerHiZOcclusionError('occlusion pass buffers exceed maxTotalBytes');
  }
  const maxBufferSize = device.limits.maxBufferSize;
  const maxStorageBindingSize = device.limits.maxStorageBufferBindingSize;
  if (queryBytes > maxBufferSize || queryBytes > maxStorageBindingSize ||
      resultBytes > maxBufferSize || resultBytes > maxStorageBindingSize ||
      uniformBytes / pyramid.levels.length > maxBufferSize) {
    throw new ViewerHiZOcclusionError('occlusion pass exceeds GPU buffer limits');
  }
  const dispatchCount = Math.ceil(candidates.length / WORKGROUP_SIZE);
  if (dispatchCount > device.limits.maxComputeWorkgroupsPerDimension) {
    throw new ViewerHiZOcclusionError('candidate count exceeds maxComputeWorkgroupsPerDimension');
  }

  const queryBufferBytes = packQueries(pyramid.width, pyramid.height, pyramid.levels.length, candidates);
  const ownedBuffers: GPUBuffer[] = [];
  let validationOpen = false;
  let memoryOpen = false;
  let internalOpen = false;
  const closeScopes = (): Promise<(GPUError | null)[]> => {
    const pending: Promise<GPUError | null>[] = [];
    if (validationOpen) { validationOpen = false; pending.push(device.popErrorScope()); }
    if (memoryOpen) { memoryOpen = false; pending.push(device.popErrorScope()); }
    if (internalOpen) { internalOpen = false; pending.push(device.popErrorScope()); }
    return Promise.all(pending);
  };

  try {
    device.pushErrorScope('internal'); internalOpen = true;
    device.pushErrorScope('out-of-memory'); memoryOpen = true;
    device.pushErrorScope('validation'); validationOpen = true;
    const queryBuffer = device.createBuffer({
      label: 'Viewer Hi-Z occlusion query records',
      size: queryBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    ownedBuffers.push(queryBuffer);
    device.queue.writeBuffer(queryBuffer, 0, queryBufferBytes);
    const resultBuffer = device.createBuffer({
      label: 'Viewer Hi-Z occlusion results',
      size: resultBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    ownedBuffers.push(resultBuffer);

    const shaderModule = device.createShaderModule({ label: 'Viewer Hi-Z occlusion WGSL', code: OCCLUSION_SHADER });
    const bindGroupLayout = device.createBindGroupLayout({
      label: 'Viewer Hi-Z occlusion layout',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage', minBindingSize: 4 } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage', minBindingSize: QUERY_STRIDE } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage', minBindingSize: 4 } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', minBindingSize: PARAM_STRIDE } },
      ],
    });
    const pipelineLayout = device.createPipelineLayout({
      label: 'Viewer Hi-Z occlusion pipeline layout',
      bindGroupLayouts: [bindGroupLayout],
    });
    const pipeline = device.createComputePipeline({
      label: 'Viewer Hi-Z occlusion pipeline',
      layout: pipelineLayout,
      compute: { module: shaderModule, entryPoint: 'main' },
    });

    const paramsBuffers: GPUBuffer[] = [];
    const bindGroups: GPUBindGroup[] = [];
    for (let mipLevel = 0; mipLevel < pyramid.levels.length; mipLevel += 1) {
      const level = pyramid.levels[mipLevel]!;
      const params = device.createBuffer({
        label: `Viewer Hi-Z occlusion L${mipLevel} params`,
        size: PARAM_STRIDE,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      ownedBuffers.push(params);
      paramsBuffers.push(params);
      const bytes = new ArrayBuffer(PARAM_STRIDE);
      const view = new DataView(bytes);
      view.setUint32(0, pyramid.width, true);
      view.setUint32(4, pyramid.height, true);
      view.setUint32(8, level.width, true);
      view.setUint32(12, level.height, true);
      view.setUint32(16, candidates.length, true);
      view.setUint32(20, mipLevel, true);
      view.setFloat32(24, bias, true);
      view.setFloat32(28, 0, true);
      device.queue.writeBuffer(params, 0, bytes);
      bindGroups.push(device.createBindGroup({
        label: `Viewer Hi-Z occlusion L${mipLevel} bind group`,
        layout: bindGroupLayout,
        entries: [
          { binding: 0, resource: { buffer: level.buffer } },
          { binding: 1, resource: { buffer: queryBuffer } },
          { binding: 2, resource: { buffer: resultBuffer } },
          { binding: 3, resource: { buffer: params } },
        ],
      }));
    }
    const errors = await closeScopes();
    const scopeError = errors.find((error) => error !== null);
    if (scopeError) throw new ViewerHiZOcclusionError('WebGPU Hi-Z occlusion setup failed: ' + scopeError.message);

    let disposed = false;
    const result: ViewerHiZOcclusionPass = {
      queryCount: candidates.length,
      resultBuffer,
      resultByteLength: resultBytes,
      encode(encoder: GPUCommandEncoder, currentCandidates, timestampWrites): void {
        if (disposed) throw new ViewerHiZOcclusionError('cannot encode a disposed occlusion pass');
        if (!Array.isArray(currentCandidates) || currentCandidates.length !== candidates.length) {
          throw new ViewerHiZOcclusionError('candidate count must stay constant for this pass');
        }
        if (!encoder || typeof encoder !== 'object') throw new ViewerHiZOcclusionError('encoder is required');
        const packed = packQueries(pyramid.width, pyramid.height, pyramid.levels.length, currentCandidates);
        device.queue.writeBuffer(queryBuffer, 0, packed);
        const pass = encoder.beginComputePass({ label: 'Viewer Hi-Z conservative cluster occlusion', ...(timestampWrites ? { timestampWrites } : {}) });
        pass.setPipeline(pipeline);
        for (let mipLevel = 0; mipLevel < bindGroups.length; mipLevel += 1) {
          pass.setBindGroup(0, bindGroups[mipLevel]!);
          pass.dispatchWorkgroups(dispatchCount, 1, 1);
        }
        pass.end();
      },
      dispose(): void {
        if (disposed) return;
        disposed = true;
        for (const buffer of ownedBuffers) buffer.destroy();
      },
    };
    const weak = new WeakRef(result);
    void device.lost.then(() => weak.deref()?.dispose()).catch(() => undefined);
    return result;
  } catch (error) {
    if (validationOpen || memoryOpen || internalOpen) await Promise.allSettled([closeScopes()]);
    for (const buffer of ownedBuffers) buffer.destroy();
    if (error instanceof ViewerHiZOcclusionError) throw error;
    throw new ViewerHiZOcclusionError('Could not create WebGPU Hi-Z occlusion pass: ' +
      (error instanceof Error ? error.message : String(error)));
  }
}
