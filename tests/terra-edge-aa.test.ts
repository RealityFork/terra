import assert from 'node:assert/strict';
import test from 'node:test';
import { edgeAaCpu, EDGE_AA_MAX_PIXELS, type EdgeAaImage } from '../src/terra/postprocess/edge-aa.ts';

function image(width: number, height: number, pixel: (x: number, y: number) => readonly [number, number, number, number], colorSpace: 'linear' | 'srgb' = 'linear'): EdgeAaImage {
  const pixels = new Float32Array(width * height * 4);
  for (let y = 0; y < height; y += 1) for (let x = 0; x < width; x += 1) pixels.set(pixel(x, y), (y * width + x) * 4);
  return { width, height, pixels, colorSpace };
}
test('leaves flat LDR fields unchanged', () => {
  const source = image(7, 5, () => [0.3, 0.5, 0.8, 1]);
  assert.deepEqual(edgeAaCpu(source), source.pixels);
});
test('makes a bounded change around a stepped diagonal while retaining original colors elsewhere', () => {
  const source = image(9, 9, (x, y) => x > y ? [1, 1, 1, 1] : [0, 0, 0, 1]);
  const result = edgeAaCpu(source);
  assert.notDeepEqual(result, source.pixels, 'diagonal stair edge receives a smoothing adjustment');
  for (let i = 0; i < result.length; i += 4) {
    for (let c = 0; c < 3; c += 1) assert.ok(result[i + c]! >= 0 && result[i + c]! <= 1);
    assert.equal(result[i + 3], source.pixels[i + 3], 'alpha is copied without filtering');
  }
  const changedPixels = Array.from({ length: 81 }, (_, i) => i).filter(i => result[i * 4] !== source.pixels[i * 4]).length;
  assert.ok(changedPixels > 0 && changedPixels < 45, `changed only an edge band, got ${changedPixels}`);
});
test('preserves alpha edges and any pixel touching a transparent sample', () => {
  const source = image(5, 5, (x, y) => x < 2 ? [0, 0, 0, 1] : [1, 1, 1, x === 2 && y === 2 ? 0.5 : 1]);
  const result = edgeAaCpu(source);
  const transparentCenter = (2 * 5 + 2) * 4;
  assert.equal(result[transparentCenter + 3], 0.5);
  assert.deepEqual(Array.from(result.slice(transparentCenter, transparentCenter + 3)), [1, 1, 1]);
  for (const [x, y] of [[1, 2], [3, 2], [2, 1], [2, 3]] as const) {
    const offset = (y * 5 + x) * 4;
    assert.deepEqual(
      Array.from(result.slice(offset, offset + 3)),
      Array.from(source.pixels.slice(offset, offset + 3)),
      'RGB of cardinal neighbors touching transparency remains unfiltered',
    );
  }
});
test('uses clamped reads at frame borders and never produces non-finite output', () => {
  const source = image(3, 2, (x, y) => x === 2 || y === 1 ? [1, 0.2, 0.1, 1] : [0.05, 0.03, 0.02, 1]);
  const result = edgeAaCpu(source);
  assert.equal(result.length, source.pixels.length);
  assert.ok(Array.from(result).every(Number.isFinite));
  assert.deepEqual(result.slice(0, 4), source.pixels.slice(0, 4));
});
test('degenerate one-pixel dimensions use replicated borders without inventing an edge sample', () => {
  for (const [width, height] of [[1, 1], [1, 7], [8, 1]] as const) {
    const source = image(width, height, (x, y) => {
      const high = (width === 1 ? y >= Math.floor(height / 2) : x >= Math.floor(width / 2));
      return high ? [0.92, 0.38, 0.11, 1] : [0.04, 0.12, 0.27, 1];
    });
    const result = edgeAaCpu(source);
    assert.deepEqual(result, source.pixels, width + 'x' + height + ' has no edge-parallel neighbor span');
    assert.ok(Array.from(result).every(Number.isFinite));
  }
});
test('requires an explicit supported color space and validates its LDR input', () => {
  assert.throws(() => edgeAaCpu({ ...image(1, 1, () => [0, 0, 0, 1]), colorSpace: 'gamma' as never }), /colorSpace/);
  assert.throws(() => edgeAaCpu(image(1, 1, () => [2, 0, 0, 1])), /finite and in/);
});
test('rejects images above the explicit pixel budget before reading pixel data', () => {
  assert.throws(() => edgeAaCpu({ width: EDGE_AA_MAX_PIXELS + 1, height: 1, pixels: new Float32Array(), colorSpace: 'linear' }), /pixel count exceeds limit/);
});
test('explicit sRGB decoding changes edge contrast weighting and filters in linear light', () => {
  const source = image(9, 9, (x, y) => (x > y ? [0.5, 0.5, 0.5, 1] : [0.2, 0.2, 0.2, 1] as const));
  const linear = edgeAaCpu({ ...source, colorSpace: 'linear' }, { edgeThreshold: 0.1 });
  const srgb = edgeAaCpu({ ...source, colorSpace: 'srgb' }, { edgeThreshold: 0.1 });
  assert.notDeepEqual(linear, srgb);
});
