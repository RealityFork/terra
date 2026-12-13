import assert from 'node:assert/strict';
import test from 'node:test';
import { evaluateDiffuseIrradianceSH } from '../src/terra/lighting/environment/diffuse-ibl.ts';
import { projectTerraRgbeDiffuseEnvironment, TerraRgbeDiffuseError } from '../src/terra/lighting/environment/rgbe-diffuse-ibl.ts';

function hdr(width: number, height: number, pixel: (x: number, y: number) => [number, number, number, number]): Uint8Array {
  const bytes = [...new TextEncoder().encode(`#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y ${height} +X ${width}\n`)];
  for (let y = 0; y < height; y++) {
    bytes.push(2, 2, width >> 8, width & 255);
    for (let c = 0; c < 4; c++) {
      const values = Array.from({ length: width }, (_, x) => pixel(x, y)[c]!);
      let start = 0;
      while (start < width) {
        let end = start + 1;
        while (end < width && values[end] === values[start] && end - start < 127) end++;
        if (end - start >= 2) {
          bytes.push(128 + end - start, values[start]!);
          start = end;
        } else {
          const literalStart = start++;
          while (start < width && start - literalStart < 128) {
            if (start + 1 < width && values[start] === values[start + 1]) break;
            start++;
          }
          bytes.push(start - literalStart, ...values.slice(literalStart, start));
        }
      }
    }
  }
  return new Uint8Array(bytes);
}
const encoded = (r: number, g: number, b: number, exponent = 136): [number, number, number, number] => [r, g, b, exponent];

test('constant HDR bytes project to known linear sRGB SH coefficients', () => {
  const width = 32, height = 16;
  const image = hdr(width, height, () => encoded(128, 32, 255, 137));
  const sh = projectTerraRgbeDiffuseEnvironment(image);
  assert.equal(sh.sourceWidth, width); assert.equal(sh.sourceHeight, height);
  assert.equal(sh.yawRadians, 0);
  const expectedLinearSrgbRadiance = [317.6977603771997, 61.63812997121108, 459.319386735204];
  const shConstant = Math.sqrt(1 / (4 * Math.PI));
  const expected = expectedLinearSrgbRadiance.map((c) => c * shConstant * 4 * Math.PI);
  for (let channel = 0; channel < 3; channel++) {
    assert.ok(Math.abs(sh.coefficients[channel]! - expected[channel]!) < 1e-9);
  }
});
test('directional bright patch produces finite SH and optional yaw is passed through', () => {
  const width = 32, height = 16;
  const source = hdr(width, height, (x, y) => x === 18 && y === 7 ? encoded(255, 150, 50, 145) : encoded(0, 0, 0, 0));
  const base = projectTerraRgbeDiffuseEnvironment(source);
  const yawed = projectTerraRgbeDiffuseEnvironment(source, { yawRadians: Math.PI / 3 });
  assert.equal(yawed.yawRadians, Math.PI / 3);
  assert.ok([...base.coefficients, ...yawed.coefficients].every(Number.isFinite));
  assert.ok(Math.abs(base.coefficients[0]! - yawed.coefficients[0]!) < 1e-10);
  assert.ok([...base.coefficients].some((v, i) => i % 3 === 0 && Math.abs(v - yawed.coefficients[i]!) > 1e-3));
});
test('HDR exposure scaling remains linear in projected SH', () => {
  const width = 32, height = 16;
  const dim = hdr(width, height, () => encoded(100, 50, 10, 137));
  const bright = hdr(width, height, () => encoded(100, 50, 10, 138));
  const a = projectTerraRgbeDiffuseEnvironment(dim);
  const b = projectTerraRgbeDiffuseEnvironment(bright);
  for (let i = 0; i < a.coefficients.length; i++) {
    assert.ok(Math.abs(b.coefficients[i]! - 2 * a.coefficients[i]!) < 1e-9);
  }
});
test('rejects non-2:1 maps and invalid yaw', () => {
  assert.throws(
    () => projectTerraRgbeDiffuseEnvironment(hdr(32, 8, () => encoded(1, 1, 1))),
    /must be equirectangular 2:1/,
  );
  assert.throws(
    () => projectTerraRgbeDiffuseEnvironment(hdr(32, 16, () => encoded(1, 1, 1)), { yawRadians: Infinity }),
    /yaw must be finite/,
  );
});
test('enforces the stricter projector pixel budget during decode, before projection allocation', () => {
  const source = hdr(32, 16, () => encoded(1, 1, 1));
  assert.throws(
    () => projectTerraRgbeDiffuseEnvironment(source, { limits: { maxPixels: 100 } }),
    (error: unknown) => error instanceof TerraRgbeDiffuseError && /rejected before RGB allocation/.test(error.message),
  );
});
