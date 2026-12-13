/**
 * Small original FXAA-like experiment for tone-mapped LDR images.
 * This is not an implementation of the FXAA algorithm.
 *
 * Pixels are tightly packed RGBA Float32 values in [0, 1]. Input RGB is
 * declared as either linear-light or sRGB-encoded LDR; alpha is linear coverage,
 * and RGB is straight (unassociated) color. RGB filtering interpolates in linear
 * light, then stores values in the declared color space. Alpha is preserved
 * verbatim; filtering is skipped unless the center and its cardinal neighbors
 * meet alphaThreshold (default 0.999).
 */
export type EdgeAaColorSpace = 'linear' | 'srgb';
export interface EdgeAaImage {
  readonly width: number;
  readonly height: number;
  readonly pixels: Float32Array;
  readonly colorSpace: EdgeAaColorSpace;
}
export interface EdgeAaOptions {
  readonly strength?: number;
  readonly edgeThreshold?: number;
  readonly alphaThreshold?: number;
}
export class EdgeAaValidationError extends Error {
  constructor(message: string) { super(message); this.name = 'EdgeAaValidationError'; }
}
const DEFAULT_STRENGTH = 0.25;
const DEFAULT_THRESHOLD = 0.045;
const DEFAULT_ALPHA_THRESHOLD = 0.999;
export const EDGE_AA_MAX_PIXELS = 4_194_304;
function validate(image: EdgeAaImage, options: EdgeAaOptions): void {
  if (!Number.isInteger(image.width) || image.width < 1 || !Number.isInteger(image.height) || image.height < 1) throw new EdgeAaValidationError('width and height must be positive integers');
  const pixelCount = image.width * image.height;
  if (!Number.isSafeInteger(pixelCount) || pixelCount > EDGE_AA_MAX_PIXELS) throw new EdgeAaValidationError(`pixel count exceeds limit ${EDGE_AA_MAX_PIXELS}`);
  if (!(image.pixels instanceof Float32Array) || image.pixels.length !== pixelCount * 4) throw new EdgeAaValidationError('pixels must be a tightly packed Float32 RGBA array');
  if (image.colorSpace !== 'linear' && image.colorSpace !== 'srgb') throw new EdgeAaValidationError('colorSpace must be explicitly linear or srgb');
  for (let i = 0; i < image.pixels.length; i += 1) {
    const value = image.pixels[i]!;
    if (!Number.isFinite(value) || value < 0 || value > 1) throw new EdgeAaValidationError(`pixel component ${i} must be finite and in [0, 1]`);
  }
  const strength = options.strength ?? DEFAULT_STRENGTH;
  const threshold = options.edgeThreshold ?? DEFAULT_THRESHOLD;
  const alpha = options.alphaThreshold ?? DEFAULT_ALPHA_THRESHOLD;
  if (!Number.isFinite(strength) || strength < 0 || strength > 0.5) throw new EdgeAaValidationError('strength must be in [0, 0.5]');
  if (!Number.isFinite(threshold) || threshold < 0 || threshold > 1) throw new EdgeAaValidationError('edgeThreshold must be in [0, 1]');
  if (!Number.isFinite(alpha) || alpha < 0 || alpha > 1) throw new EdgeAaValidationError('alphaThreshold must be in [0, 1]');
}
function toLinear(value: number, colorSpace: EdgeAaColorSpace): number {
  if (colorSpace === 'linear') return value;
  return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
}
function fromLinear(value: number, colorSpace: EdgeAaColorSpace): number {
  if (colorSpace === 'linear') return value;
  return value <= 0.0031308 ? value * 12.92 : 1.055 * value ** (1 / 2.4) - 0.055;
}
function pixelLuma(pixels: Float32Array, offset: number, colorSpace: EdgeAaColorSpace): number {
  return 0.2126 * toLinear(pixels[offset]!, colorSpace) + 0.7152 * toLinear(pixels[offset + 1]!, colorSpace) + 0.0722 * toLinear(pixels[offset + 2]!, colorSpace);
}
function clampedIndex(x: number, y: number, width: number, height: number): number {
  return (Math.min(height - 1, Math.max(0, y)) * width + Math.min(width - 1, Math.max(0, x))) * 4;
}
export function edgeAaCpu(image: EdgeAaImage, options: EdgeAaOptions = {}): Float32Array {
  validate(image, options);
  const { width, height, pixels, colorSpace } = image;
  const strength = options.strength ?? DEFAULT_STRENGTH;
  const threshold = options.edgeThreshold ?? DEFAULT_THRESHOLD;
  const alphaThreshold = options.alphaThreshold ?? DEFAULT_ALPHA_THRESHOLD;
  const output = pixels.slice();
  for (let y = 0; y < height; y += 1) for (let x = 0; x < width; x += 1) {
    const center = clampedIndex(x, y, width, height);
    if (pixels[center + 3]! < alphaThreshold) continue;
    const left = clampedIndex(x - 1, y, width, height), right = clampedIndex(x + 1, y, width, height);
    const up = clampedIndex(x, y - 1, width, height), down = clampedIndex(x, y + 1, width, height);
    if (pixels[left + 3]! < alphaThreshold || pixels[right + 3]! < alphaThreshold || pixels[up + 3]! < alphaThreshold || pixels[down + 3]! < alphaThreshold) continue;
    const lc = pixelLuma(pixels, center, colorSpace), ll = pixelLuma(pixels, left, colorSpace), lr = pixelLuma(pixels, right, colorSpace);
    const lu = pixelLuma(pixels, up, colorSpace), ld = pixelLuma(pixels, down, colorSpace);
    const gx = Math.abs(lr - ll), gy = Math.abs(ld - lu);
    const contrast = Math.max(lc, ll, lr, lu, ld) - Math.min(lc, ll, lr, lu, ld);
    if (contrast < threshold) continue;
    const a = gx >= gy ? up : left, b = gx >= gy ? down : right;
    if (pixels[a + 3]! < alphaThreshold || pixels[b + 3]! < alphaThreshold) continue;
    const edgeFactor = Math.min(1, Math.max(0, (contrast - threshold) / Math.max(contrast, 1e-6)));
    const amount = strength * edgeFactor;
    for (let channel = 0; channel < 3; channel += 1) {
      const current = toLinear(pixels[center + channel]!, colorSpace);
      const first = toLinear(pixels[a + channel]!, colorSpace);
      const second = toLinear(pixels[b + channel]!, colorSpace);
      const neighborMean = (first + second) * 0.5;
      const lo = Math.min(current, first, second);
      const hi = Math.max(current, first, second);
      const candidate = Math.min(hi, Math.max(lo, current + (neighborMean - current) * amount));
      output[center + channel] = fromLinear(candidate, colorSpace);
    }
  }
  return output;
}
export const EDGE_AA_WGSL = `
struct Params { width: u32, height: u32, strength: f32, threshold: f32, alphaThreshold: f32, srgb: u32, _pad0: u32, _pad1: u32, };
@group(0) @binding(0) var<storage, read> source: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> outputPixels: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> params: Params;
fn indexAt(x: i32, y: i32) -> u32 {
  let cx = clamp(x, 0, i32(params.width) - 1); let cy = clamp(y, 0, i32(params.height) - 1);
  return u32(cy) * params.width + u32(cx);
}
fn linearChannel(v: f32) -> f32 {
  if (params.srgb == 0u) { return v; }
  if (v <= 0.04045) { return v / 12.92; }
  return pow((v + 0.055) / 1.055, 2.4);
}
fn storedChannel(v: f32) -> f32 {
  if (params.srgb == 0u) { return v; }
  if (v <= 0.0031308) { return v * 12.92; }
  return 1.055 * pow(v, 1.0 / 2.4) - 0.055;
}
fn luma(c: vec4<f32>) -> f32 { return dot(vec3<f32>(linearChannel(c.r), linearChannel(c.g), linearChannel(c.b)), vec3<f32>(0.2126, 0.7152, 0.0722)); }
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) { return; }
  let centerIndex = gid.y * params.width + gid.x; let c = source[centerIndex]; var result = c;
  if (c.a >= params.alphaThreshold) {
    let x = i32(gid.x); let y = i32(gid.y);
    let l = source[indexAt(x - 1, y)]; let r = source[indexAt(x + 1, y)];
    let u = source[indexAt(x, y - 1)]; let d = source[indexAt(x, y + 1)];
    if (l.a >= params.alphaThreshold && r.a >= params.alphaThreshold && u.a >= params.alphaThreshold && d.a >= params.alphaThreshold) {
      let lc = luma(c); let ll = luma(l); let lr = luma(r); let lu = luma(u); let ld = luma(d);
      let gx = abs(lr - ll); let gy = abs(ld - lu);
      let contrast = max(max(max(lc, ll), max(lr, lu)), ld) - min(min(min(lc, ll), min(lr, lu)), ld);
      if (contrast >= params.threshold) {
        var a = l; var b = r; if (gx >= gy) { a = u; b = d; }
        if (a.a >= params.alphaThreshold && b.a >= params.alphaThreshold) {
          let edgeFactor = clamp((contrast - params.threshold) / max(contrast, 1e-6), 0.0, 1.0);
          let centerLinear = vec3<f32>(linearChannel(c.r), linearChannel(c.g), linearChannel(c.b));
          let aLinear = vec3<f32>(linearChannel(a.r), linearChannel(a.g), linearChannel(a.b));
          let bLinear = vec3<f32>(linearChannel(b.r), linearChannel(b.g), linearChannel(b.b));
          let meanLinear = (aLinear + bLinear) * 0.5;
          let candidate = clamp(centerLinear + (meanLinear - centerLinear) * (params.strength * edgeFactor), min(centerLinear, min(aLinear, bLinear)), max(centerLinear, max(aLinear, bLinear)));
          result = vec4<f32>(storedChannel(candidate.r), storedChannel(candidate.g), storedChannel(candidate.b), c.a);
        }
      }
    }
  }
  outputPixels[centerIndex] = result;
}
`;
