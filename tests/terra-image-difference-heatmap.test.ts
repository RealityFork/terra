import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraRgbaDifferenceHeatmap,
  TerraImageDifferenceHeatmapError,
} from './support/terra/image-difference-heatmap.ts';
import type { TerraRgbaImageView } from './support/terra/image-comparison.ts';

function image(
  width: number,
  height: number,
  data: Uint8Array | Float32Array,
  colorSpace: 'linear' | 'srgb' = 'linear',
): TerraRgbaImageView {
  return { width, height, data, colorSpace, alphaRepresentation: 'straight' };
}

function heatAt(data: Uint8Array, pixel: number): readonly number[] {
  const offset = pixel * 4;
  return [data[offset]!, data[offset + 1]!, data[offset + 2]!, data[offset + 3]!];
}

test('known RGB max error maps through the explicit linear scale to opaque grayscale RGBA8', () => {
  const reference = image(2, 1, new Float32Array([
    0, 0, 0, 1,
    0.1, 0.2, 0.3, 1,
  ]));
  const candidate = image(2, 1, new Float32Array([
    0.25, 0.1, 0.2, 1,
    0.1, 0.2, 0.3, 1,
  ]));
  const data = createTerraRgbaDifferenceHeatmap(reference, candidate, {
    scale: 0.5,
    channel: 'max',
    alpha: 'ignore',
  });
  assert.equal(data.length, 2 * 1 * 4);
  assert.deepEqual(heatAt(data, 0), [188, 188, 188, 255]);
  assert.deepEqual(heatAt(data, 1), [0, 0, 0, 255]);
});

test('channel selection isolates RGB components and Rec.709 luma', () => {
  const reference = image(1, 1, new Float32Array([0.2, 0.2, 0.2, 1]));
  const candidate = image(1, 1, new Float32Array([0.7, 0.2, 0.2, 1]));
  const red = createTerraRgbaDifferenceHeatmap(reference, candidate, {
    scale: 0.5, channel: 'red', alpha: 'ignore',
  });
  const green = createTerraRgbaDifferenceHeatmap(reference, candidate, {
    scale: 0.5, channel: 'green', alpha: 'ignore',
  });
  const luma = createTerraRgbaDifferenceHeatmap(reference, candidate, {
    scale: 0.5, channel: 'luma', alpha: 'ignore',
  });
  assert.deepEqual(heatAt(red, 0), [255, 255, 255, 255]);
  assert.deepEqual(heatAt(green, 0), [0, 0, 0, 255]);
  assert.deepEqual(heatAt(luma, 0), [127, 127, 127, 255]);
});

test('alpha policy can ignore or max-combine alpha error and offers alpha-only channel', () => {
  const reference = image(1, 1, new Float32Array([0, 0, 0, 0]));
  const candidate = image(1, 1, new Float32Array([0, 0, 0, 0.25]));
  const ignored = createTerraRgbaDifferenceHeatmap(reference, candidate, {
    scale: 0.5, channel: 'max', alpha: 'ignore',
  });
  const included = createTerraRgbaDifferenceHeatmap(reference, candidate, {
    scale: 0.5, channel: 'max', alpha: 'include',
  });
  const alphaOnly = createTerraRgbaDifferenceHeatmap(reference, candidate, {
    scale: 0.5, channel: 'alpha', alpha: 'include',
  });
  assert.deepEqual(heatAt(ignored, 0), [0, 0, 0, 255]);
  assert.deepEqual(heatAt(included, 0), [188, 188, 188, 255]);
  assert.deepEqual(alphaOnly, included);
});

test('uses image-comparison sRGB decode, premultiplied semantics, and transparent-zero convention', () => {
  const encoded = image(1, 1, new Uint8Array([128, 128, 128, 128]), 'srgb');
  const linearValue = ((128 / 255 + 0.055) / 1.055) ** 2.4;
  const linear = image(1, 1, new Float32Array([linearValue, linearValue, linearValue, 128 / 255]));
  const same = createTerraRgbaDifferenceHeatmap(encoded, linear, {
    scale: 0.1, channel: 'max', alpha: 'include',
  });
  assert.deepEqual(heatAt(same, 0), [0, 0, 0, 255]);

  const transparentA = image(1, 1, new Uint8Array([255, 0, 50, 0]));
  const transparentB = image(1, 1, new Uint8Array([0, 100, 0, 0]));
  const transparent = createTerraRgbaDifferenceHeatmap(transparentA, transparentB, {
    scale: 0.1, channel: 'max', alpha: 'include',
  });
  assert.deepEqual(heatAt(transparent, 0), [0, 0, 0, 255]);

  const premultiplied = {
    width: 1, height: 1,
    data: new Float32Array([0.2, 0.1, 0.05, 0.25]),
    colorSpace: 'linear' as const,
    alphaRepresentation: 'premultiplied' as const,
  };
  const straight = image(1, 1, new Float32Array([0.8, 0.4, 0.2, 0.25]));
  const premulHeat = createTerraRgbaDifferenceHeatmap(straight, premultiplied, {
    scale: 0.1, channel: 'max', alpha: 'include',
  });
  assert.deepEqual(heatAt(premulHeat, 0), [0, 0, 0, 255]);
});

test('scale saturates at white and errors for invalid scale, channel, alpha, and image extents', () => {
  const a = image(1, 1, new Float32Array([0, 0, 0, 1]));
  const b = image(1, 1, new Float32Array([1, 0, 0, 1]));
  const saturated = createTerraRgbaDifferenceHeatmap(a, b, {
    scale: 0.1, channel: 'red', alpha: 'ignore',
  });
  assert.deepEqual(heatAt(saturated, 0), [255, 255, 255, 255]);
  assert.throws(() => createTerraRgbaDifferenceHeatmap(a, b, {
    scale: 0, channel: 'red', alpha: 'ignore',
  }), /scale/);
  assert.throws(() => createTerraRgbaDifferenceHeatmap(a, b, {
    scale: Number.NaN, channel: 'red', alpha: 'ignore',
  }), /scale/);
  assert.throws(() => createTerraRgbaDifferenceHeatmap(a, b, {
    scale: 1, channel: 'alpha', alpha: 'ignore',
  }), /requires alpha: include/);
  assert.throws(() => createTerraRgbaDifferenceHeatmap(
    a,
    image(2, 1, new Float32Array(8)),
    { scale: 1, channel: 'red', alpha: 'ignore' },
  ), /dimensions must match/);
});

test('bounded pixel cap and source image validation are inherited from image-comparison', () => {
  assert.throws(() => createTerraRgbaDifferenceHeatmap(
    { width: 5000, height: 5000, data: new Uint8Array(4), colorSpace: 'linear', alphaRepresentation: 'straight' },
    image(1, 1, new Uint8Array(4)),
    { scale: 1, channel: 'red', alpha: 'ignore' },
  ), TerraImageDifferenceHeatmapError);
  assert.throws(() => createTerraRgbaDifferenceHeatmap(
    image(1, 1, new Float32Array([0, 0, 0, 1.1])),
    image(1, 1, new Float32Array([0, 0, 0, 1])),
    { scale: 1, channel: 'red', alpha: 'ignore' },
  ), /outside its finite/);
});
