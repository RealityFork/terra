import assert from 'node:assert/strict';
import test from 'node:test';
import { decodeTerraRgbe, TerraRgbeError } from '../src/terra/lighting/environment/rgbe.ts';

function file(width: number, height: number, resolution: string, rows: number[][][], packet: 'literal' | 'run' = 'literal', metadata = ''): Uint8Array {
  const header = new TextEncoder().encode(`#?RADIANCE\n${metadata}FORMAT=32-bit_rle_rgbe\n\n${resolution}\n`);
  const parts: number[] = [...header];
  for (const row of rows) {
    parts.push(2, 2, (width >> 8) & 255, width & 255);
    for (let c = 0; c < 4; c++) {
      const values = row.map((p) => p[c]!);
      if (packet === 'run' && values.every((v) => v === values[0])) parts.push(128 + width, values[0]!);
      else { parts.push(width, ...values); }
    }
  }
  return new Uint8Array(parts);
}
const row = (values: number[][]) => values;

test('decodes modern literal RLE to row-major linear RGB and preserves HDR above one', () => {
  const pixels = Array.from({ length: 8 }, (_, i) => [128 + i, 64, 32, 130]);
  const decoded = decodeTerraRgbe(file(8, 1, '-Y 1 +X 8', [row(pixels)]));
  assert.equal(decoded.width, 8); assert.equal(decoded.height, 1);
  assert.ok(decoded.pixels[0]! > 1);
  assert.equal(decoded.pixels[0], 128.5 * 2 ** (130 - 136));
  assert.equal(decoded.pixels[1], 64.5 * 2 ** (130 - 136));
  assert.equal(decoded.pixels[2], 32.5 * 2 ** (130 - 136));
  assert.equal(decoded.pixels[3], 129.5 * 2 ** (130 - 136));
});
test('accepts repeated-value RLE packets across all four channels', () => {
  const repeated = Array.from({ length: 8 }, () => [200, 100, 50, 130]);
  const decoded = decodeTerraRgbe(file(8, 1, '-Y 1 +X 8', [row(repeated)], 'run'));
  for (let i = 0; i < 8; i++) assert.deepEqual([...decoded.pixels.slice(i * 3, i * 3 + 3)], [200.5, 100.5, 50.5].map((v) => v * 2 ** (130 - 136)));
});
test('normalizes signed X/Y orientation to top-left output coordinates', () => {
  const rows = [
    Array.from({ length: 8 }, (_, x) => [10 + x, 20, 30, 136]),
    Array.from({ length: 8 }, (_, x) => [40 + x, 50, 60, 136]),
  ];
  const decoded = decodeTerraRgbe(file(8, 2, '+Y 2 -X 8', rows));
  assert.equal(decoded.pixels[0], 47.5); // file row 1, file x 7 becomes top-left.
  assert.equal(decoded.pixels[(7 * 3)], 40.5); // same row, file x 0 becomes output x 7.
  assert.equal(decoded.pixels[(8 * 3)], 17.5); // file row 0 is the bottom output row.
});
test('decodes zero exponent as black and bounds dimensions, output and input allocations', () => {
  const black = Array.from({ length: 8 }, () => [255, 255, 255, 0]);
  assert.deepEqual([...decodeTerraRgbe(file(8, 1, '-Y 1 +X 8', [row(black)])).pixels], new Array(24).fill(0));
  const src = file(8, 1, '-Y 1 +X 8', [row(black)]);
  assert.throws(() => decodeTerraRgbe(src, { maxInputBytes: 4 }), /maxInputBytes/);
  assert.throws(() => decodeTerraRgbe(src, { maxPixels: 4 }), /memory limits/);
  assert.throws(() => decodeTerraRgbe(src, { maxOutputBytes: 4 }), /memory limits/);
});
test('rejects unsupported signatures, formats, resolution layouts and too-narrow RLE', () => {
  const valid = file(8, 1, '-Y 1 +X 8', [row(Array.from({ length: 8 }, () => [1, 2, 3, 136]))]);
  const replace = (input: Uint8Array, from: string, to: string) => {
    const text = new TextDecoder().decode(input); return new TextEncoder().encode(text.replace(from, to));
  };
  assert.throws(() => decodeTerraRgbe(replace(valid, '#?RADIANCE', '#?OTHER')), TerraRgbeError);
  assert.throws(() => decodeTerraRgbe(replace(valid, '32-bit_rle_rgbe', '32-bit_rle_xyze')), /unsupported HDR format/);
  assert.throws(() => decodeTerraRgbe(replace(valid, '-Y 1 +X 8', '+X 8 -Y 1')), /unsupported resolution/);
  const narrowHeader = new TextEncoder().encode('#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 4\n');
  assert.throws(() => decodeTerraRgbe(narrowHeader), /width of at least 8/);
});
test('rejects malformed, overflowing and truncated RLE packets', () => {
  const prefix = [...new TextEncoder().encode('#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 8\n'), 2, 2, 0, 8];
  assert.throws(() => decodeTerraRgbe(new Uint8Array([...prefix, 0])), /zero-length/);
  assert.throws(() => decodeTerraRgbe(new Uint8Array([...prefix, 137, 1])), /exceeds scanline width/);
  assert.throws(() => decodeTerraRgbe(new Uint8Array([...prefix, 8, 1, 2])), /truncated RGBE RLE literal/);
  assert.throws(() => decodeTerraRgbe(new Uint8Array([...prefix, 136])), /truncated RGBE scanline/);
  assert.throws(() => decodeTerraRgbe(new Uint8Array(prefix)), /truncated RGBE scanline/);
  const complete = file(8, 1, '-Y 1 +X 8', [Array.from({ length: 8 }, () => [1, 2, 3, 136])]);
  assert.throws(() => decodeTerraRgbe(new Uint8Array([...complete, 99])), /trailing bytes/);
});
test('matches Radiance colrval half-unit bias and keeps exponent zero exactly black', () => {
  const encoded = Array.from({ length: 8 }, () => [128, 64, 32, 129]);
  const decoded = decodeTerraRgbe(file(8, 1, '-Y 1 +X 8', [encoded]));
  assert.deepEqual([...decoded.pixels.slice(0, 3)], [1.00390625, 0.50390625, 0.25390625]);
  const black = file(8, 1, '-Y 1 +X 8', [Array.from({ length: 8 }, () => [255, 127, 64, 0])]);
  assert.deepEqual([...decodeTerraRgbe(black).pixels], new Array(24).fill(0));
});
test('inverts cumulative EXPOSURE and per-channel COLORCORR metadata', () => {
  const encoded = Array.from({ length: 8 }, () => [128, 64, 32, 129]);
  const adjusted = file(8, 1, '-Y 1 +X 8', [encoded], 'literal',
    'EXPOSURE=2\nEXPOSURE=4\nCOLORCORR=2 0.5 4\n');
  assert.deepEqual([...decodeTerraRgbe(adjusted).pixels.slice(0, 3)], [
    1.00390625 / 16, 0.50390625 / 4, 0.25390625 / 32,
  ]);
  assert.throws(() => decodeTerraRgbe(file(8, 1, '-Y 1 +X 8', [encoded], 'literal', 'EXPOSURE=0\n')), /EXPOSURE metadata/);
  assert.throws(() => decodeTerraRgbe(file(8, 1, '-Y 1 +X 8', [encoded], 'literal', 'COLORCORR=1 2\n')), /exactly three/);
  assert.throws(() => decodeTerraRgbe(file(8, 1, '-Y 1 +X 8', [encoded], 'literal', 'PRIMARIES=0.64 0.33 0.29\n')), /PRIMARIES metadata is unsupported/);
  assert.throws(() => decodeTerraRgbe(file(8, 1, '-Y 1 +X 8', [encoded], 'literal', 'PIXASPECT=1.2\n')), /PIXASPECT metadata is unsupported/);
});
