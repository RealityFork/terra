import assert from "node:assert/strict";
import test from "node:test";
import { convertRadianceStandardRgbToLinearSrgb } from "../src/terra/lighting/environment/radiance-color.ts";
import {
  SpecularIblGamutPolicyError,
  clipNegativeLinearSrgbForSpecularIbl,
} from "../src/terra/lighting/environment/specular-ibl-gamut-policy.ts";

test("explicit clipping handles an out-of-sRGB Radiance green without mutating converted input", () => {
  const converted = convertRadianceStandardRgbToLinearSrgb([0, 1, 0]);
  assert.ok(converted[0]! < 0);
  const clipped = clipNegativeLinearSrgbForSpecularIbl({
    width: 1,
    height: 1,
    rgb: converted,
  });
  assert.notEqual(clipped.rgb, converted);
  assert.ok(converted[0]! < 0, "conversion array is preserved");
  assert.deepEqual(Array.from(clipped.rgb), [0, Math.fround(converted[1]!), Math.fround(converted[2]!)]);
});

test("policy clips only negative channels and preserves in-gamut and HDR values above one", () => {
  const converted = convertRadianceStandardRgbToLinearSrgb([
    0, 1, 0,
    0.1, 1, 0,
    4, 0, 0,
  ]);
  const clipped = clipNegativeLinearSrgbForSpecularIbl({
    width: 3,
    height: 1,
    rgb: converted,
  });
  assert.equal(clipped.rgb[0], 0, "negative red from saturated Radiance green is clipped");
  assert.ok(clipped.rgb[3]! > 0, "red channel remains when inside linear-sRGB gamut");
  assert.ok(clipped.rgb[6]! > 1, "HDR radiance above one is retained");
  assert.equal(clipped.rgb[7], 0);
  assert.equal(clipped.rgb[8], 0);
});

test("rgba16float boundary is accepted, and positive values above it are rejected", () => {
  const atLimit = clipNegativeLinearSrgbForSpecularIbl({
    width: 1,
    height: 1,
    rgb: new Float64Array([65504, 0, 0]),
  });
  assert.equal(atLimit.rgb[0], 65504);
  assert.throws(
    () => clipNegativeLinearSrgbForSpecularIbl({
      width: 1,
      height: 1,
      rgb: new Float64Array([65504.001, 0, 0]),
    }),
    SpecularIblGamutPolicyError,
  );
});

test("non-finite values and malformed dimensions or triplets are rejected", () => {
  for (const invalid of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
    assert.throws(
      () => clipNegativeLinearSrgbForSpecularIbl({ width: 1, height: 1, rgb: [invalid, 0, 0] }),
      SpecularIblGamutPolicyError,
    );
  }
  assert.throws(
    () => clipNegativeLinearSrgbForSpecularIbl({ width: 0, height: 1, rgb: [] }),
    SpecularIblGamutPolicyError,
  );
  assert.throws(
    () => clipNegativeLinearSrgbForSpecularIbl({ width: 1, height: 1, rgb: [0, 0] }),
    SpecularIblGamutPolicyError,
  );
});
