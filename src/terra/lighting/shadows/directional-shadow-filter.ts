/**
 * Small fixed-tap directional shadow PCF reference and WGSL.
 *
 * The receiver coordinates use WebGPU normalized UV and [0,1] depth. Bias is
 * a non-negative normalized depth amount subtracted from receiver depth before
 * a less-equal comparison. This is distinct from raster depth bias.
 *
 * Samples use nearest comparison and clamp-to-edge addressing. Receivers
 * outside UV/depth bounds are treated as fully lit. The CPU reference is for
 * bounded numerical fixtures; it validates the full depth array on each call.
 */
export const TERRA_DIRECTIONAL_SHADOW_PCF_MAX_TEXELS = 16_777_216;

export type TerraDirectionalShadowPcfPattern = 'cross5' | 'box9';

export interface TerraDirectionalShadowPcfInput {
  readonly width: number;
  readonly height: number;
  readonly depth: ArrayLike<number>;
  readonly u: number;
  readonly v: number;
  readonly receiverDepth: number;
  readonly receiverBias: number;
  readonly pattern: TerraDirectionalShadowPcfPattern;
}

const PATTERN_OFFSETS: Readonly<Record<TerraDirectionalShadowPcfPattern, readonly (readonly [number, number])[]>> = {
  cross5: [[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]],
  box9: [
    [-1, -1], [0, -1], [1, -1],
    [-1, 0], [0, 0], [1, 0],
    [-1, 1], [0, 1], [1, 1],
  ],
};

function requireFinite(value: number, label: string): void {
  if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
    throw new RangeError(label + ' must be finite Float32');
  }
}

function validateDepthMap(width: number, height: number, depth: ArrayLike<number>): number {
  if (!Number.isSafeInteger(width) || width <= 0 || !Number.isSafeInteger(height) || height <= 0) {
    throw new RangeError('depth map dimensions must be positive safe integers');
  }
  const texels = width * height;
  if (!Number.isSafeInteger(texels) || texels > TERRA_DIRECTIONAL_SHADOW_PCF_MAX_TEXELS) {
    throw new RangeError('depth map exceeds the bounded PCF reference texel limit');
  }
  if (depth.length !== texels) {
    throw new RangeError('depth map array length must equal width * height');
  }
  for (let index = 0; index < texels; index += 1) {
    const value = depth[index];
    if (value === undefined || !Number.isFinite(value) || !Number.isFinite(Math.fround(value)) ||
        value < 0 || value > 1) {
      throw new RangeError('depth map values must be finite and in WebGPU [0,1] range');
    }
  }
  return texels;
}

function validatePattern(pattern: TerraDirectionalShadowPcfPattern): void {
  if (pattern !== 'cross5' && pattern !== 'box9') {
    throw new RangeError('PCF pattern must be cross5 or box9');
  }
}

/** Evaluate one bounded fixed-tap PCF query against a row-major depth map. */
export function evaluateTerraDirectionalShadowPcf(input: TerraDirectionalShadowPcfInput): number {
  validateDepthMap(input.width, input.height, input.depth);
  validatePattern(input.pattern);
  requireFinite(input.u, 'u');
  requireFinite(input.v, 'v');
  requireFinite(input.receiverDepth, 'receiverDepth');
  requireFinite(input.receiverBias, 'receiverBias');
  if (input.receiverBias < 0 || input.receiverBias > 1) {
    throw new RangeError('receiverBias must be in [0,1] normalized depth units');
  }

  const u = Math.fround(input.u);
  const v = Math.fround(input.v);
  const receiverDepth = Math.fround(input.receiverDepth);
  const receiverBias = Math.fround(input.receiverBias);
  if (u < 0 || u > 1 || v < 0 || v > 1 || receiverDepth < 0 || receiverDepth > 1) {
    return 1;
  }
  const compareDepth = Math.fround(receiverDepth - receiverBias);
  const taps = PATTERN_OFFSETS[input.pattern];
  let visibility = 0;
  const inverseWidth = Math.fround(1 / input.width);
  const inverseHeight = Math.fround(1 / input.height);
  for (const [offsetX, offsetY] of taps) {
    const tapU = Math.fround(u + Math.fround(offsetX * inverseWidth));
    const tapV = Math.fround(v + Math.fround(offsetY * inverseHeight));
    const x = Math.max(0, Math.min(input.width - 1, Math.floor(Math.fround(tapU * input.width))));
    const y = Math.max(0, Math.min(input.height - 1, Math.floor(Math.fround(tapV * input.height))));
    const storedDepth = Math.fround(input.depth[y * input.width + x]!);
    visibility = Math.fround(visibility + (compareDepth <= storedDepth ? 1 : 0));
  }
  return Math.fround(visibility / taps.length);
}

/** Receiver WGSL. Bind a depth texture and a clamp-to-edge nearest comparison sampler. */
export const terraDirectionalShadowSoftPcfWgsl = /* wgsl */ `
@group(0) @binding(0) var terraSoftShadowDepth: texture_depth_2d;
@group(0) @binding(1) var terraSoftShadowCompare: sampler_comparison;

fn terraSoftShadowReceiverInside(uv: vec2<f32>, depth: f32) -> bool {
  return !any(uv < vec2<f32>(0.0)) && !any(uv > vec2<f32>(1.0)) &&
    depth >= 0.0 && depth <= 1.0;
}
fn terraSoftShadowCompareTap(uv: vec2<f32>, receiverDepth: f32, receiverBias: f32) -> f32 {
  return textureSampleCompareLevel(
    terraSoftShadowDepth, terraSoftShadowCompare, uv, receiverDepth - receiverBias);
}
// Five fixed taps: center and four cardinal neighbors, one texel apart.
fn terraDirectionalShadowPcfCross5(uv: vec2<f32>, receiverDepth: f32, receiverBias: f32) -> f32 {
  if (!terraSoftShadowReceiverInside(uv, receiverDepth)) { return 1.0; }
  let texel = 1.0 / vec2<f32>(textureDimensions(terraSoftShadowDepth));
  var visibility = terraSoftShadowCompareTap(uv, receiverDepth, receiverBias);
  visibility += terraSoftShadowCompareTap(uv + vec2<f32>(-texel.x, 0.0), receiverDepth, receiverBias);
  visibility += terraSoftShadowCompareTap(uv + vec2<f32>( texel.x, 0.0), receiverDepth, receiverBias);
  visibility += terraSoftShadowCompareTap(uv + vec2<f32>(0.0, -texel.y), receiverDepth, receiverBias);
  visibility += terraSoftShadowCompareTap(uv + vec2<f32>(0.0,  texel.y), receiverDepth, receiverBias);
  return visibility / 5.0;
}
// Nine fixed taps: a 3x3 box, one texel apart.
fn terraDirectionalShadowPcfBox9(uv: vec2<f32>, receiverDepth: f32, receiverBias: f32) -> f32 {
  if (!terraSoftShadowReceiverInside(uv, receiverDepth)) { return 1.0; }
  let texel = 1.0 / vec2<f32>(textureDimensions(terraSoftShadowDepth));
  var visibility = 0.0;
  for (var y: i32 = -1; y <= 1; y++) {
    for (var x: i32 = -1; x <= 1; x++) {
      visibility += terraSoftShadowCompareTap(
        uv + vec2<f32>(f32(x), f32(y)) * texel, receiverDepth, receiverBias);
    }
  }
  return visibility / 9.0;
}
`;

/** Create the sampler contract expected by terraDirectionalShadowSoftPcfWgsl. */
export function createTerraDirectionalShadowPcfSampler(device: GPUDevice): GPUSampler {
  return device.createSampler({
    compare: 'less-equal',
    addressModeU: 'clamp-to-edge',
    addressModeV: 'clamp-to-edge',
    magFilter: 'nearest',
    minFilter: 'nearest',
    mipmapFilter: 'nearest',
  });
}
