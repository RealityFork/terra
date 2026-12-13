/**
 * CPU reference for temporal accumulation of caller-provided noisy linear radiance.
 * This is a temporal filter only: it does not estimate GI, add ambient light, or
 * provide a GPU implementation. Caller supplies per-current-pixel history UVs
 * (normalized coordinates in the prior frame); omitted UVs use normalized identity.
 */
export interface TerraTemporalRadianceFrame {
  readonly width: number;
  readonly height: number;
  /** Linear RGB radiance and straight alpha, tightly packed RGBA Float32. */
  readonly radiance: Float32Array;
  /** Finite comparable depth values in [0, 1]; history is compared directly after reprojection. */
  readonly depth: Float32Array;
  /** Finite normals in a shared current/history coordinate space, tightly packed xyz Float32. */
  readonly normals: Float32Array;
}

export interface TerraTemporalAccumulationInput {
  readonly current: TerraTemporalRadianceFrame;
  readonly history?: TerraTemporalRadianceFrame;
  /** Per current pixel normalized UV into history (2 floats per pixel). */
  readonly historyUv?: Float32Array;
}

export interface TerraTemporalAccumulationOptions {
  /** History contribution, deliberately bounded below 1 to retain current-frame response. */
  readonly historyWeight?: number;
  /** Maximum absolute depth difference for history acceptance, in input depth units. */
  readonly depthThreshold?: number;
  /** Minimum normalized normal dot product for history acceptance. */
  readonly normalDotThreshold?: number;
  /** Absolute linear-radiance expansion outside the current 3x3 min/max neighborhood. */
  readonly neighborhoodClampExpansion?: number;
}

export interface TerraTemporalAccumulationResult {
  readonly radiance: Float32Array;
  /** 1 where history passed bounds/depth/normal rejection, otherwise 0. */
  readonly acceptedHistory: Uint8Array;
}

const MAX_PIXELS = 4_194_304;
const DEFAULT_OPTIONS: Required<TerraTemporalAccumulationOptions> = {
  historyWeight: 0.9,
  depthThreshold: 0.02,
  normalDotThreshold: 0.8,
  neighborhoodClampExpansion: 0.1,
};

function assertFrame(frame: TerraTemporalRadianceFrame, label: string): number {
  if (!frame || typeof frame !== 'object' ||
      !Number.isSafeInteger(frame.width) || frame.width < 1 ||
      !Number.isSafeInteger(frame.height) || frame.height < 1) {
    throw new RangeError(label + ' width and height must be positive safe integers');
  }
  const pixels = frame.width * frame.height;
  if (!Number.isSafeInteger(pixels) || pixels > MAX_PIXELS) {
    throw new RangeError(label + ' pixel count exceeds ' + MAX_PIXELS);
  }
  if (!(frame.radiance instanceof Float32Array) || frame.radiance.length !== pixels * 4) {
    throw new RangeError(label + ' radiance must be tightly packed Float32 RGBA');
  }
  if (!(frame.depth instanceof Float32Array) || frame.depth.length !== pixels) {
    throw new RangeError(label + ' depth must contain one Float32 value per pixel');
  }
  if (!(frame.normals instanceof Float32Array) || frame.normals.length !== pixels * 3) {
    throw new RangeError(label + ' normals must contain tightly packed Float32 xyz values');
  }
  for (let i = 0; i < pixels; i += 1) {
    const rgba = i * 4;
    for (let channel = 0; channel < 3; channel += 1) {
      const value = frame.radiance[rgba + channel]!;
      if (!Number.isFinite(value) || value < 0) throw new RangeError(label + ' RGB radiance must be finite and non-negative');
    }
    const alpha = frame.radiance[rgba + 3]!;
    if (!Number.isFinite(alpha) || alpha < 0 || alpha > 1) throw new RangeError(label + ' alpha must be finite and in [0, 1]');
    const depth = frame.depth[i]!;
    if (!Number.isFinite(depth) || depth < 0 || depth > 1) throw new RangeError(label + ' depth must be finite and in [0, 1]');
    const n = i * 3;
    for (let axis = 0; axis < 3; axis += 1) {
      if (!Number.isFinite(frame.normals[n + axis]!)) throw new RangeError(label + ' normals must be finite');
    }
  }
  return pixels;
}

function normalizedNormal(normals: Float32Array, pixel: number): [number, number, number] | undefined {
  const i = pixel * 3;
  const x = normals[i]!, y = normals[i + 1]!, z = normals[i + 2]!;
  const scale = Math.max(Math.abs(x), Math.abs(y), Math.abs(z));
  if (!Number.isFinite(scale) || scale <= 0) return undefined;
  const sx = Math.fround(x / scale), sy = Math.fround(y / scale), sz = Math.fround(z / scale);
  const squaredLength = Math.fround(
    Math.fround(Math.fround(sx * sx) + Math.fround(sy * sy)) + Math.fround(sz * sz),
  );
  const length = Math.fround(Math.sqrt(squaredLength));
  if (!Number.isFinite(length) || length <= 0 || scale <= 1e-12 / length) return undefined;
  return [Math.fround(sx / length), Math.fround(sy / length), Math.fround(sz / length)];
}

function readOptions(options: TerraTemporalAccumulationOptions): Required<TerraTemporalAccumulationOptions> {
  const result = { ...DEFAULT_OPTIONS, ...options };
  if (!Number.isFinite(result.historyWeight) || result.historyWeight < 0 || result.historyWeight > 0.98) {
    throw new RangeError('historyWeight must be finite and in [0, 0.98]');
  }
  if (!Number.isFinite(result.depthThreshold) || result.depthThreshold < 0 || result.depthThreshold > 1) {
    throw new RangeError('depthThreshold must be finite and in [0, 1]');
  }
  if (!Number.isFinite(result.normalDotThreshold) || result.normalDotThreshold < -1 || result.normalDotThreshold > 1) {
    throw new RangeError('normalDotThreshold must be finite and in [-1, 1]');
  }
  if (!Number.isFinite(result.neighborhoodClampExpansion) || result.neighborhoodClampExpansion < 0) {
    throw new RangeError('neighborhoodClampExpansion must be finite and non-negative');
  }
  const float32Options = {
    historyWeight: Math.fround(result.historyWeight),
    depthThreshold: Math.fround(result.depthThreshold),
    normalDotThreshold: Math.fround(result.normalDotThreshold),
    neighborhoodClampExpansion: Math.fround(result.neighborhoodClampExpansion),
  };
  if (Object.values(float32Options).some((value) => !Number.isFinite(value))) {
    throw new RangeError('temporal options must be representable as finite Float32 values');
  }
  return float32Options;
}

function neighborhoodBounds(current: TerraTemporalRadianceFrame, x: number, y: number, channel: number, expansion: number): [number, number] {
  let minimum = Number.POSITIVE_INFINITY;
  let maximum = Number.NEGATIVE_INFINITY;
  for (let oy = -1; oy <= 1; oy += 1) {
    const py = y + oy;
    if (py < 0 || py >= current.height) continue;
    for (let ox = -1; ox <= 1; ox += 1) {
      const px = x + ox;
      if (px < 0 || px >= current.width) continue;
      const value = current.radiance[(py * current.width + px) * 4 + channel]!;
      minimum = Math.min(minimum, value);
      maximum = Math.max(maximum, value);
    }
  }
  return [
    Math.max(0, Math.fround(minimum - expansion)),
    Math.fround(maximum + expansion),
  ];
}

/**
 * Reproject and accumulate history after depth/normal rejection and current-frame 3x3 clamp.
 * Arithmetic at shader decision points is rounded to Float32 to mirror WGSL behavior.
 */
export function accumulateTerraTemporalRadiance(
  input: TerraTemporalAccumulationInput,
  options: TerraTemporalAccumulationOptions = {},
): TerraTemporalAccumulationResult {
  const current = input.current;
  const pixelCount = assertFrame(current, 'current');
  const settings = readOptions(options);
  if (input.historyUv !== undefined &&
      (!(input.historyUv instanceof Float32Array) || input.historyUv.length !== pixelCount * 2)) {
    throw new RangeError('historyUv must contain two Float32 coordinates per current pixel');
  }
  if (input.history !== undefined) assertFrame(input.history, 'history');
  if (input.historyUv !== undefined && input.history === undefined) {
    throw new RangeError('historyUv requires a history frame');
  }

  const output = current.radiance.slice();
  const acceptedHistory = new Uint8Array(pixelCount);
  const history = input.history;
  if (!history || settings.historyWeight === 0) return { radiance: output, acceptedHistory };

  const currentIdentity = input.historyUv === undefined;
  for (let pixel = 0; pixel < pixelCount; pixel += 1) {
    const x = pixel % current.width;
    const y = Math.floor(pixel / current.width);
    const uvIndex = pixel * 2;
    const u = currentIdentity ? (x + 0.5) / current.width : input.historyUv![uvIndex]!;
    const v = currentIdentity ? (y + 0.5) / current.height : input.historyUv![uvIndex + 1]!;
    if (!Number.isFinite(u) || !Number.isFinite(v) || u < 0 || v < 0 || u >= 1 || v >= 1) continue;
    // Match the WGSL f32 UV×dimension operation before floor().
    const hx = Math.floor(Math.fround(Math.fround(u) * Math.fround(history.width)));
    const hy = Math.floor(Math.fround(Math.fround(v) * Math.fround(history.height)));
    if (hx < 0 || hy < 0 || hx >= history.width || hy >= history.height) continue;
    const historyPixel = hy * history.width + hx;
    // Match WGSL f32 subtraction and comparison rather than JS double precision.
    const depthDelta = Math.fround(Math.abs(Math.fround(current.depth[pixel]! - history.depth[historyPixel]!)));
    if (depthDelta > settings.depthThreshold) continue;
    const currentNormal = normalizedNormal(current.normals, pixel);
    const historyNormal = normalizedNormal(history.normals, historyPixel);
    if (!currentNormal || !historyNormal) continue;
    const dotXY = Math.fround(
      Math.fround(currentNormal[0] * historyNormal[0]) +
      Math.fround(currentNormal[1] * historyNormal[1]),
    );
    const normalDot = Math.fround(dotXY + Math.fround(currentNormal[2] * historyNormal[2]));
    if (normalDot < settings.normalDotThreshold) continue;

    acceptedHistory[pixel] = 1;
    const currentOffset = pixel * 4;
    const historyOffset = historyPixel * 4;
    for (let channel = 0; channel < 3; channel += 1) {
      const [minimum, maximum] = neighborhoodBounds(current, x, y, channel, settings.neighborhoodClampExpansion);
      const clampedHistory = Math.min(maximum, Math.max(minimum, history.radiance[historyOffset + channel]!));
      const currentWeight = Math.fround(1 - settings.historyWeight);
      const currentTerm = Math.fround(current.radiance[currentOffset + channel]! * currentWeight);
      const historyTerm = Math.fround(clampedHistory * settings.historyWeight);
      output[currentOffset + channel] = Math.fround(currentTerm + historyTerm);
    }
    // Preserve the current frame's straight alpha; temporal blending only affects RGB.
    output[currentOffset + 3] = current.radiance[currentOffset + 3]!;
  }
  return { radiance: output, acceptedHistory };
}
