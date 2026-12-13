import assert from 'node:assert/strict';
import test from 'node:test';
import { projectDiffuseEnvironmentSH } from '../src/terra/lighting/environment/diffuse-ibl.ts';
import { convertRadianceStandardRgbToLinearSrgb } from '../src/terra/lighting/environment/radiance-color.ts';
import { decodeTerraRgbe } from '../src/terra/lighting/environment/rgbe.ts';
import { projectTerraRgbeDiffuseEnvironment } from '../src/terra/lighting/environment/rgbe-diffuse-ibl.ts';

type Rgbe = readonly [number, number, number, number];

function encodeRgbe(width: number, height: number, pixel: (x: number, y: number) => Rgbe): Uint8Array {
  const bytes = [...new TextEncoder().encode(
    `#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y ${height} +X ${width}\n`,
  )];
  for (let y = 0; y < height; y += 1) {
    bytes.push(2, 2, width >> 8, width & 255);
    for (let channel = 0; channel < 4; channel += 1) {
      const values = Array.from({ length: width }, (_, x) => pixel(x, y)[channel]!);
      let start = 0;
      while (start < width) {
        let end = start + 1;
        while (end < width && values[end] === values[start] && end - start < 127) end++;
        if (end - start >= 2) {
          bytes.push(128 + end - start, values[start]!);
          start = end;
          continue;
        }
        const literalStart = start++;
        while (start < width && start - literalStart < 128) {
          if (start + 1 < width && values[start] === values[start + 1]) break;
          start++;
        }
        bytes.push(start - literalStart, ...values.slice(literalStart, start));
      }
    }
  }
  return new Uint8Array(bytes);
}

function makePattern(kind: number): (x: number, y: number) => Rgbe {
  return (x, y) => {
    const band = (x * (kind + 3) + y * (kind + 5)) % 11;
    const hot = (x + 2 * y + kind) % (7 + kind) === 0;
    const scale = hot ? 2 + kind : 1;
    const red = 12 + ((band * (17 + kind * 3)) % 190);
    const green = 8 + (((10 - band) * (13 + kind * 5)) % 210);
    const blue = 5 + (((band * 7 + y * 3 + kind) * 11) % 220);
    // Exponent 137 yields finite, nonnegative linear HDR radiance above one.
    return [red * scale % 256, green * scale % 256, blue * scale % 256, 137];
  };
}

test('Radiance RGB to linear sRGB conversion commutes with signed SH projection across HDR maps and yaw', () => {
  const width = 32;
  const height = 16;
  for (let kind = 0; kind < 4; kind += 1) {
    const encoded = encodeRgbe(width, height, makePattern(kind));
    const decoded = decodeTerraRgbe(encoded);
    assert.ok(decoded.pixels.every((value) => Number.isFinite(value) && value >= 0));

    const convertedPixels = new Float32Array(
      convertRadianceStandardRgbToLinearSrgb(decoded.pixels),
    );
    for (const yawRadians of [0, Math.PI / 5, -Math.PI / 2]) {
      const convertedAfterProjection = projectTerraRgbeDiffuseEnvironment(encoded, { yawRadians });
      const projectedAfterConversion = projectDiffuseEnvironmentSH(
        convertedPixels,
        width,
        height,
        { yawRadians },
      );
      const coefficients = convertedAfterProjection.coefficients;
      assert.ok(coefficients.some((value) => value < -1e-4), 'fixture should exercise signed SH coefficients');

      for (let index = 0; index < coefficients.length; index += 1) {
        const expected = projectedAfterConversion.coefficients[index]!;
        const actual = coefficients[index]!;
        const tolerance = 2e-5 * Math.max(1, Math.abs(actual), Math.abs(expected));
        assert.ok(
          Math.abs(actual - expected) <= tolerance,
          `pattern=${kind}, yaw=${yawRadians}, coefficient=${index}: after=${actual}, before=${expected}, tolerance=${tolerance}`,
        );
      }
    }
  }
});
