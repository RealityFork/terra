/**
 * Minimal, defensive Radiance RGBE decoder for static environment inputs.
 *
 * Supported subset: ASCII #?RADIANCE or #?RGBE header, exactly
 * FORMAT=32-bit_rle_rgbe, Y-major resolution strings such as "-Y h +X w",
 * and modern per-scanline channel RLE (the 2,2,width marker, width 8..32767).
 * Decoding follows Radiance colrval: (mantissa + 0.5) * 2^(exponent-136),
 * with exponent zero mapped to black. Cumulative EXPOSURE and COLORCORR
 * header values are inverted to recover the original linear radiance.
 * PRIMARIES and PIXASPECT metadata are rejected because downstream equirectangular
 * SH projection assumes Radiance standard RGB primaries and square pixels.
 * Output is top-to-bottom, left-to-right linear RGB Float32 with no tone mapping.
 * Legacy flat RGBE and old run-marker RLE, X-major layouts, XYZE, and other
 * transfer formats are intentionally rejected.
 */
export interface TerraRgbeImage {
  readonly width: number;
  readonly height: number;
  /** Packed row-major linear RGB. Pixel (0,0) is the top-left pixel. */
  readonly pixels: Float32Array;
}
export interface TerraRgbeLimits {
  readonly maxInputBytes?: number;
  readonly maxDimension?: number;
  readonly maxPixels?: number;
  readonly maxOutputBytes?: number;
}
export class TerraRgbeError extends Error {
  constructor(message: string) { super(message); this.name = 'TerraRgbeError'; }
}
const DEFAULTS = {
  maxInputBytes: 256 * 1024 * 1024,
  maxDimension: 16384,
  maxPixels: 8 * 1024 * 1024,
  maxOutputBytes: 96 * 1024 * 1024,
  maxHeaderBytes: 64 * 1024,
} as const;

function fail(message: string): never { throw new TerraRgbeError(message); }
function lineAt(data: Uint8Array, start: number, limit: number): { text: string; next: number } {
  let end = start;
  while (end < data.length && end - start <= limit && data[end] !== 10) end++;
  if (end >= data.length || end - start > limit) fail('truncated or overlong HDR header line');
  let stop = end;
  if (stop > start && data[stop - 1] === 13) stop--;
  let text = '';
  for (let i = start; i < stop; i++) {
    const byte = data[i]!;
    if (byte > 127 || byte === 0) fail('HDR header must contain ASCII text only');
    text += String.fromCharCode(byte);
  }
  return { text, next: end + 1 };
}
function readByte(data: Uint8Array, cursor: { value: number }): number {
  if (cursor.value >= data.length) fail('truncated RGBE scanline data');
  return data[cursor.value++]!;
}
function decodePlane(data: Uint8Array, cursor: { value: number }, width: number, target: Uint8Array): void {
  let written = 0;
  while (written < width) {
    const code = readByte(data, cursor);
    if (code === 0) fail('invalid zero-length RGBE RLE packet');
    if (code > 128) {
      const count = code - 128;
      if (count > width - written) fail('RGBE RLE run exceeds scanline width');
      const value = readByte(data, cursor);
      target.fill(value, written, written + count);
      written += count;
    } else {
      const count = code;
      if (count > width - written) fail('RGBE RLE literal exceeds scanline width');
      if (cursor.value + count > data.length) fail('truncated RGBE RLE literal');
      target.set(data.subarray(cursor.value, cursor.value + count), written);
      cursor.value += count;
      written += count;
    }
  }
}

/** Decode the supported Radiance RGBE subset into linear, top-left-origin RGB. */
export function decodeTerraRgbe(input: ArrayBuffer | Uint8Array, limits: TerraRgbeLimits = {}): TerraRgbeImage {
  const data = input instanceof Uint8Array ? input : new Uint8Array(input);
  const maxInputBytes = limits.maxInputBytes ?? DEFAULTS.maxInputBytes;
  const maxDimension = limits.maxDimension ?? DEFAULTS.maxDimension;
  const maxPixels = limits.maxPixels ?? DEFAULTS.maxPixels;
  const maxOutputBytes = limits.maxOutputBytes ?? DEFAULTS.maxOutputBytes;
  if (data.byteLength > maxInputBytes) fail('HDR input exceeds maxInputBytes');
  if (![maxInputBytes, maxDimension, maxPixels, maxOutputBytes].every((n) => Number.isSafeInteger(n) && n > 0)) {
    fail('decoder limits must be positive safe integers');
  }
  let cursor = 0;
  const first = lineAt(data, cursor, DEFAULTS.maxHeaderBytes); cursor = first.next;
  if (first.text !== '#?RADIANCE' && first.text !== '#?RGBE') fail('unsupported or missing Radiance signature');
  let formatCount = 0;
  let exposure = 1;
  const colorCorrection = [1, 1, 1];
  let headerBytes = cursor;
  let blank = false;
  while (cursor < data.length) {
    const line = lineAt(data, cursor, DEFAULTS.maxHeaderBytes); cursor = line.next;
    headerBytes = cursor;
    if (headerBytes > DEFAULTS.maxHeaderBytes) fail('HDR header exceeds maxHeaderBytes');
    if (line.text === '') { blank = true; break; }
    if (line.text.startsWith('FORMAT=')) {
      formatCount++;
      if (line.text !== 'FORMAT=32-bit_rle_rgbe') fail(`unsupported HDR format: ${line.text}`);
    } else if (line.text.startsWith('EXPOSURE=')) {
      const value = Number(line.text.slice('EXPOSURE='.length).trim());
      if (!Number.isFinite(value) || value <= 0) fail('EXPOSURE metadata must be a finite positive number');
      exposure *= value;
      if (!Number.isFinite(exposure) || exposure <= 0) fail('cumulative EXPOSURE metadata is outside the supported range');
    } else if (line.text.startsWith('PRIMARIES=')) {
      fail('PRIMARIES metadata is unsupported; only Radiance standard RGB primaries are accepted');
    } else if (line.text.startsWith('PIXASPECT=')) {
      fail('PIXASPECT metadata is unsupported; equirectangular pixels must be square');
    } else if (line.text.startsWith('COLORCORR=')) {
      const parts = line.text.slice('COLORCORR='.length).trim().split(/\s+/);
      if (parts.length !== 3) fail('COLORCORR metadata must contain exactly three positive numbers');
      for (let channel = 0; channel < 3; channel++) {
        const value = Number(parts[channel]);
        if (!Number.isFinite(value) || value <= 0) fail('COLORCORR metadata values must be finite and positive');
        colorCorrection[channel] *= value;
        if (!Number.isFinite(colorCorrection[channel]) || colorCorrection[channel]! <= 0) {
          fail('cumulative COLORCORR metadata is outside the supported range');
        }
      }
    }
  }
  if (!blank) fail('missing blank line after HDR header');
  if (formatCount !== 1) fail('HDR header must contain exactly one FORMAT=32-bit_rle_rgbe line');
  const resolution = lineAt(data, cursor, DEFAULTS.maxHeaderBytes); cursor = resolution.next;
  const match = /^([+-])Y ([1-9][0-9]*) ([+-])X ([1-9][0-9]*)$/.exec(resolution.text);
  if (!match) fail('unsupported resolution or orientation; expected signed Y-major then signed X axes');
  const ySign = match[1]!, height = Number(match[2]), xSign = match[3]!, width = Number(match[4]);
  if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) ||
      width > Math.min(maxDimension, 32767) || height > maxDimension) fail('HDR dimensions exceed supported limits');
  const pixelCount = width * height;
  const outputBytes = pixelCount * 3 * 4;
  if (!Number.isSafeInteger(pixelCount) || pixelCount > maxPixels || outputBytes > maxOutputBytes) {
    fail('HDR decoded image exceeds configured memory limits');
  }
  if (width < 8) fail('modern RGBE RLE scanlines require width of at least 8');
  const pixels = new Float32Array(pixelCount * 3);
  const planes = [new Uint8Array(width), new Uint8Array(width), new Uint8Array(width), new Uint8Array(width)];
  for (let row = 0; row < height; row++) {
    const state = { value: cursor };
    const marker0 = readByte(data, state), marker1 = readByte(data, state);
    const hi = readByte(data, state), lo = readByte(data, state);
    cursor = state.value;
    if (marker0 !== 2 || marker1 !== 2 || (hi & 0x80) !== 0 || ((hi << 8) | lo) !== width) {
      fail('unsupported RGBE scanline encoding or mismatched RLE width');
    }
    const rleCursor = { value: cursor };
    for (let channel = 0; channel < 4; channel++) decodePlane(data, rleCursor, width, planes[channel]!);
    cursor = rleCursor.value;
    const destY = ySign === '-' ? row : height - 1 - row;
    for (let fileX = 0; fileX < width; fileX++) {
      const destX = xSign === '+' ? fileX : width - 1 - fileX;
      const sourceExponent = planes[3]![fileX]!;
      const scale = sourceExponent === 0 ? 0 : 2 ** (sourceExponent - 136);
      const dst = (destY * width + destX) * 3;
      pixels[dst] = (planes[0]![fileX]! + 0.5) * scale / exposure / colorCorrection[0]!;
      pixels[dst + 1] = (planes[1]![fileX]! + 0.5) * scale / exposure / colorCorrection[1]!;
      pixels[dst + 2] = (planes[2]![fileX]! + 0.5) * scale / exposure / colorCorrection[2]!;
      if (sourceExponent === 0) pixels.fill(0, dst, dst + 3);
      if (!Number.isFinite(pixels[dst]!) || !Number.isFinite(pixels[dst + 1]!) || !Number.isFinite(pixels[dst + 2]!)) {
        fail('RGBE conversion produced non-finite Float32 output');
      }
    }
  }
  if (cursor !== data.length) fail('unexpected trailing bytes after RGBE image data');
  return { width, height, pixels };
}
