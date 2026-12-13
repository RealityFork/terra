import assert from 'node:assert/strict';
import test from 'node:test';
import { convertRadianceStandardRgbToLinearSrgb } from '../src/terra/lighting/environment/radiance-color.ts';

const close = (actual: number, expected: number, tolerance = 1e-12) =>
  assert.ok(Math.abs(actual - expected) <= tolerance, `expected ${actual} ≈ ${expected}`);

test('maps Radiance equal-energy white to linear sRGB while preserving XYZ without adaptation', () => {
  const [red, green, blue] = convertRadianceStandardRgbToLinearSrgb([1, 1, 1]);
  close(red!, 1.2049760040414248);
  close(green!, 0.9482789226340166);
  close(blue!, 0.908624635050896);
});

test('converts Radiance primary signals using the published chromaticities', () => {
  const converted = convertRadianceStandardRgbToLinearSrgb([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  close(converted[0]!, 1.246741250596391);
  close(converted[1]!, 0);
  close(converted[2]!, 0);
  close(converted[3]!, -0.041765246554966266);
  close(converted[4]!, 0.9482789226340166);
  close(converted[5]!, 0.011183412053371838);
  close(converted[6]!, 0);
  close(converted[7]!, 0);
  close(converted[8]!, 0.8974412229975242);
});

test('does not clamp negative out-of-gamut values or HDR values above one', () => {
  const converted = convertRadianceStandardRgbToLinearSrgb([0, 1, 0, 4, 0, 0]);
  assert.ok(converted[0]! < 0);
  assert.ok(converted[3]! > 1);
  assert.deepEqual(
    Array.from(convertRadianceStandardRgbToLinearSrgb([-2, 0, 0])),
    [-2 * 1.246741250596391, 0, 0],
  );
});

test('validates triplet shape, finite inputs and finite output', () => {
  assert.throws(() => convertRadianceStandardRgbToLinearSrgb([1, 2]), /multiple of three/);
  assert.throws(() => convertRadianceStandardRgbToLinearSrgb([1, Number.NaN, 0]), /must be finite/);
  assert.throws(() => convertRadianceStandardRgbToLinearSrgb([Number.MAX_VALUE, Number.MAX_VALUE, 0]), /overflowed/);
});
