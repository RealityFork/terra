import assert from 'node:assert/strict';
import test from 'node:test';
import {
  compareTerraRgbaImages,
  TerraImageComparisonError,
  type TerraRgbaImageView,
} from './support/terra/image-comparison.ts';

function image(
  data: Uint8Array | Float32Array,
  colorSpace: 'linear' | 'srgb' = 'linear',
  alphaRepresentation: 'straight' | 'premultiplied' = 'straight',
): TerraRgbaImageView {
  return { width: 1, height: 1, data, colorSpace, alphaRepresentation };
}

function srgbToLinear(value: number): number {
  return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
}

test('identical aligned images report zero error and infinite PSNR', () => {
  const result = compareTerraRgbaImages(
    image(new Uint8Array([0, 100, 255, 70]), 'srgb'),
    image(new Uint8Array([0, 100, 255, 70]), 'srgb'),
  );
  assert.equal(result.pixelCount, 1);
  assert.equal(result.componentCount, 3);
  assert.equal(result.alphaIncluded, false);
  assert.equal(result.colorSpace, 'linear-light');
  assert.equal(result.mae, 0);
  assert.equal(result.rmse, 0);
  assert.equal(result.psnrDb, Number.POSITIVE_INFINITY);
  assert.equal(result.passesThresholds, true);
});

test('sRGB RGB values decode to linear light while alpha is not gamma-decoded', () => {
  const srgbByte = 128 / 255;
  const linear = srgbToLinear(srgbByte);
  const fromSrgb = image(new Uint8Array([128, 128, 128, 128]), 'srgb');
  const fromLinear = image(new Float32Array([linear, linear, linear, 128 / 255]), 'linear');
  const result = compareTerraRgbaImages(fromSrgb, fromLinear, { includeAlpha: true });
  assert.ok(result.mae < 1e-7);
  assert.ok(result.rmse < 1e-7);
  assert.ok(result.psnrDb > 100);
});

test('alpha can be included or ignored; zero-alpha hidden RGB is defined as zero', () => {
  const left = image(new Uint8Array([255, 10, 30, 0]));
  const right = image(new Uint8Array([0, 200, 80, 0]));
  const rgbOnly = compareTerraRgbaImages(left, right);
  const withAlpha = compareTerraRgbaImages(left, right, { includeAlpha: true });
  assert.equal(rgbOnly.mae, 0);
  assert.equal(rgbOnly.psnrDb, Number.POSITIVE_INFINITY);
  assert.equal(withAlpha.mae, 0);

  const alphaChanged = compareTerraRgbaImages(
    image(new Uint8Array([0, 0, 0, 0])),
    image(new Uint8Array([0, 0, 0, 64])),
  );
  assert.equal(alphaChanged.mae, 0);
  const alphaIncluded = compareTerraRgbaImages(
    image(new Uint8Array([0, 0, 0, 0])),
    image(new Uint8Array([0, 0, 0, 64])),
    { includeAlpha: true },
  );
  assert.ok(Math.abs(alphaIncluded.mae - (64 / 255) / 4) < 1e-12);
  assert.equal(alphaIncluded.componentCount, 4);
});

test('premultiplied linear input is unpremultiplied for comparison', () => {
  const straight = image(new Float32Array([0.8, 0.4, 0.2, 0.5]), 'linear', 'straight');
  const premultiplied = image(new Float32Array([0.4, 0.2, 0.1, 0.5]), 'linear', 'premultiplied');
  const result = compareTerraRgbaImages(straight, premultiplied, { includeAlpha: true });
  assert.ok(result.mae < 1e-8);
  assert.ok(result.rmse < 1e-8);
});

test('thresholds use inclusive MAE/RMSE maxima and PSNR minimum', () => {
  const left = image(new Float32Array([0, 0, 0, 1]));
  const right = image(new Float32Array([0.25, 0.25, 0.25, 1]));
  const pass = compareTerraRgbaImages(left, right, {
    thresholds: { maxMae: 0.25, maxRmse: 0.25, minPsnrDb: 10 },
  });
  assert.equal(pass.mae, 0.25);
  assert.equal(pass.rmse, 0.25);
  assert.equal(pass.passesThresholds, true);
  const fail = compareTerraRgbaImages(left, right, {
    thresholds: { maxMae: 0.249 },
  });
  assert.equal(fail.passesThresholds, false);
  const exact = compareTerraRgbaImages(left, left, { thresholds: { minPsnrDb: 1000 } });
  assert.equal(exact.passesThresholds, true);
});

test('rejects misalignment, oversized dimensions, malformed data, and unsupported alpha encoding', () => {
  assert.throws(
    () => compareTerraRgbaImages(
      image(new Uint8Array([0, 0, 0, 0])),
      { ...image(new Uint8Array(8)), width: 2 },
    ),
    /dimensions must match/,
  );
  assert.throws(
    () => compareTerraRgbaImages(
      { width: 5000, height: 5000, data: new Uint8Array(4), colorSpace: 'linear', alphaRepresentation: 'straight' },
      image(new Uint8Array(4)),
    ),
    /pixel count exceeds/,
  );
  assert.throws(() => compareTerraRgbaImages(image(new Uint8Array(3)), image(new Uint8Array(3))), /data length/);
  assert.throws(
    () => compareTerraRgbaImages(
      image(new Float32Array([0, 0, Number.NaN, 1])),
      image(new Float32Array([0, 0, 0, 1])),
    ),
    /finite/,
  );
  assert.throws(
    () => compareTerraRgbaImages(
      image(new Uint8Array([0, 0, 0, 0]), 'srgb', 'premultiplied'),
      image(new Uint8Array([0, 0, 0, 0])),
    ),
    /premultiplied RGB must use linear/,
  );
  assert.throws(
    () => compareTerraRgbaImages(
      image(new Float32Array([0.6, 0, 0, 0.5]), 'linear', 'premultiplied'),
      image(new Float32Array([0, 0, 0, 0.5])),
    ),
    /premultiplied/,
  );
});

test('rejects invalid thresholds and option values', () => {
  const a = image(new Uint8Array([0, 0, 0, 255]));
  assert.throws(() => compareTerraRgbaImages(a, a, { thresholds: { maxMae: -0.01 } }), /maxMae/);
  assert.throws(() => compareTerraRgbaImages(a, a, { thresholds: { maxRmse: Number.NaN } }), /maxRmse/);
  assert.throws(() => compareTerraRgbaImages(a, a, { thresholds: { minPsnrDb: Number.POSITIVE_INFINITY } }), /minPsnrDb/);
  assert.throws(
    () => compareTerraRgbaImages(a, a, { includeAlpha: 'yes' as unknown as boolean }),
    /includeAlpha/,
  );
  assert.throws(
    () => compareTerraRgbaImages(null as unknown as TerraRgbaImageView, a),
    /reference must be an image object/,
  );
});
