import assert from 'node:assert/strict';
import test from 'node:test';
import {
  MAX_DIFFUSE_ENVIRONMENT_PIXELS,
  createTerraProceduralDiffuseEnvironment,
  equirectangularPixelDirection,
  equirectangularTexelSolidAngle,
  evaluateDiffuseIrradianceSH,
  evaluateLambertianEnvironmentRadiance,
  projectDiffuseEnvironmentSH,
  type Vec3,
} from '../src/terra/lighting/environment/diffuse-ibl.ts';

function environment(
  width: number,
  height: number,
  radiance: (direction: Vec3) => readonly [number, number, number],
): Float32Array {
  const data = new Float32Array(width * height * 3);
  for (let row = 0; row < height; row += 1) {
    for (let column = 0; column < width; column += 1) {
      const rgb = radiance(equirectangularPixelDirection(column, row, width, height));
      const index = (row * width + column) * 3;
      data[index] = rgb[0];
      data[index + 1] = rgb[1];
      data[index + 2] = rgb[2];
    }
  }
  return data;
}

function maxUniformIrradianceError(width: number, height: number): number {
  const expected = [0.25, 1.5, 4] as const;
  const data = new Float32Array(width * height * 3);
  for (let pixel = 0; pixel < width * height; pixel += 1) {
    data.set(expected, pixel * 3);
  }
  const sh = projectDiffuseEnvironmentSH(data, width, height);
  const normals: readonly Vec3[] = [
    [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
  ];
  let error = 0;
  for (const normal of normals) {
    const actual = evaluateDiffuseIrradianceSH(sh, normal);
    for (let channel = 0; channel < 3; channel += 1) {
      error = Math.max(error, Math.abs(actual[channel]! - Math.PI * expected[channel]!));
    }
  }
  return error;
}

function directHemisphericalIntegral(
  linearRgb: Float32Array,
  width: number,
  height: number,
  normal: Vec3,
): Float64Array {
  const length = Math.hypot(...normal);
  const n = normal.map((value) => value / length) as unknown as Vec3;
  const sum = new Float64Array(3);
  for (let row = 0; row < height; row += 1) {
    const weight = equirectangularTexelSolidAngle(row, width, height);
    for (let column = 0; column < width; column += 1) {
      const direction = equirectangularPixelDirection(column, row, width, height);
      const cosine = Math.max(
        n[0] * direction[0] + n[1] * direction[1] + n[2] * direction[2],
        0,
      );
      const source = (row * width + column) * 3;
      for (let channel = 0; channel < 3; channel += 1) {
        sum[channel] += linearRgb[source + channel]! * cosine * weight;
      }
    }
  }
  return sum;
}

test('exact equirectangular texel areas sum to 4 pi at small and large resolutions', () => {
  for (const [width, height] of [[1, 1], [8, 4], [32, 16], [256, 128]] as const) {
    let total = 0;
    for (let row = 0; row < height; row += 1) {
      total += equirectangularTexelSolidAngle(row, width, height) * width;
    }
    assert.ok(Math.abs(total - 4 * Math.PI) < 2e-12, `${width}x${height}: total area=${total}`);
  }
});

test('uniform linear radiance converges to pi times radiance as midpoint resolution increases', () => {
  const coarse = maxUniformIrradianceError(16, 8);
  const medium = maxUniformIrradianceError(64, 32);
  const fine = maxUniformIrradianceError(256, 128);
  assert.ok(medium < coarse, `medium error ${medium} should be below coarse ${coarse}`);
  assert.ok(fine < medium, `fine error ${fine} should be below medium ${medium}`);
  assert.ok(fine < 0.002, `fine finite-grid error is ${fine}`);
});

test('analytic constant-plus-axis radiance checks SH axes and Y rotation', () => {
  const width = 256;
  const height = 128;
  const amplitude = 0.6;
  const data = environment(width, height, ([x]) => {
    const value = 1 + amplitude * x;
    return [value, value * 0.5, value * 0.25];
  });
  const evaluateAt = (yaw: number, normal: Vec3) => {
    const sh = projectDiffuseEnvironmentSH(data, width, height, { yawRadians: yaw });
    return evaluateDiffuseIrradianceSH(sh, normal);
  };
  const tolerance = 0.006;
  const expected = (axisDot: number, channelScale: number) =>
    (Math.PI + (2 * Math.PI / 3) * amplitude * axisDot) * channelScale;

  const positiveX = evaluateAt(0, [1, 0, 0]);
  const negativeX = evaluateAt(0, [-1, 0, 0]);
  const positiveY = evaluateAt(0, [0, 1, 0]);
  for (const [actual, axisDot] of [[positiveX, 1], [negativeX, -1], [positiveY, 0]] as const) {
    for (let channel = 0; channel < 3; channel += 1) {
      const scale = [1, 0.5, 0.25][channel]!;
      assert.ok(Math.abs(actual[channel]! - expected(axisDot, scale)) < tolerance);
    }
  }

  const yawedNegativeZ = evaluateAt(Math.PI / 2, [0, 0, -1]);
  const yawedPositiveZ = evaluateAt(Math.PI / 2, [0, 0, 1]);
  assert.ok(Math.abs(yawedNegativeZ[0]! - expected(1, 1)) < tolerance);
  assert.ok(Math.abs(yawedPositiveZ[0]! - expected(-1, 1)) < tolerance);
});

test('zero and bright HDR maps preserve linear scale without tone mapping or normalization', () => {
  const width = 128;
  const height = 64;
  const zero = projectDiffuseEnvironmentSH(new Float32Array(width * height * 3), width, height);
  assert.deepEqual(Array.from(evaluateDiffuseIrradianceSH(zero, [0.3, 0.8, -0.4])), [0, 0, 0]);

  const bright = new Float32Array(width * height * 3);
  for (let pixel = 0; pixel < width * height; pixel += 1) {
    bright.set([4000, 32, 0.125], pixel * 3);
  }
  const sh = projectDiffuseEnvironmentSH(bright, width, height);
  const result = evaluateDiffuseIrradianceSH(sh, [0, 1, 0]);
  for (let channel = 0; channel < 3; channel += 1) {
    const expected = [4000, 32, 0.125][channel]! * Math.PI;
    assert.ok(Math.abs(result[channel]! - expected) < expected * 0.0002);
  }
});

test('SH diffuse estimate is compared with an independent cosine-hemisphere integration oracle', () => {
  const width = 256;
  const height = 128;
  const data = environment(width, height, ([x, y, z]) => [
    1.1 + 0.2 * x + 0.1 * y,
    0.7 + 0.1 * y - 0.12 * z,
    0.4 + 0.13 * z + 0.06 * x,
  ]);
  const sh = projectDiffuseEnvironmentSH(data, width, height);
  for (const normal of [[0, 1, 0], [1, 0, 0], [0, 0, -1], [0.3, 0.8, 0.4]] as const) {
    const approximate = evaluateDiffuseIrradianceSH(sh, normal);
    const oracle = directHemisphericalIntegral(data, width, height, normal);
    for (let channel = 0; channel < 3; channel += 1) {
      assert.ok(
        Math.abs(approximate[channel]! - oracle[channel]!) < 0.015,
        `n=${normal}, channel=${channel}, SH=${approximate[channel]}, oracle=${oracle[channel]}`,
      );
    }
  }
});

test('high-frequency sun lobe exposes signed ringing while Lambertian shading clamps it explicitly', () => {
  const width = 128;
  const height = 64;
  const data = new Float32Array(width * height * 3);
  const sourceRow = 31;
  const sourceColumn = 64;
  data.set([10000, 5000, 1000], (sourceRow * width + sourceColumn) * 3);
  const sh = projectDiffuseEnvironmentSH(data, width, height);
  const sourceDirection = equirectangularPixelDirection(sourceColumn, sourceRow, width, height);
  const up: Vec3 = [0, 1, 0];
  const projection = sourceDirection[1];
  const perpendicularRaw: Vec3 = [
    up[0] - projection * sourceDirection[0],
    up[1] - projection * sourceDirection[1],
    up[2] - projection * sourceDirection[2],
  ];
  const perpendicularLength = Math.hypot(...perpendicularRaw);
  const perpendicular: Vec3 = perpendicularRaw.map((value) => value / perpendicularLength) as unknown as Vec3;
  const ringingNormal: Vec3 = [
    -0.5 * sourceDirection[0] + Math.sqrt(0.75) * perpendicular[0],
    -0.5 * sourceDirection[1] + Math.sqrt(0.75) * perpendicular[1],
    -0.5 * sourceDirection[2] + Math.sqrt(0.75) * perpendicular[2],
  ];

  const raw = evaluateDiffuseIrradianceSH(sh, ringingNormal);
  assert.ok(raw[0]! < 0, `expected a negative lobe, got ${Array.from(raw)}`);
  assert.ok(raw[1]! < 0);
  assert.deepEqual(
    Array.from(evaluateLambertianEnvironmentRadiance(sh, ringingNormal, [1, 1, 1])),
    [0, 0, 0],
  );
});

test('viewer procedural diffuse environment is deterministic linear HDR radiance', () => {
  const first = createTerraProceduralDiffuseEnvironment(32, 16);
  const second = createTerraProceduralDiffuseEnvironment(32, 16);
  assert.equal(first.width, 32);
  assert.equal(first.height, 16);
  assert.equal(first.linearRgb.length, 32 * 16 * 3);
  assert.deepEqual(first.linearRgb, second.linearRgb);
  assert.ok(first.linearRgb.every((value) => Number.isFinite(value) && value >= 0));
  assert.ok(Math.max(...first.linearRgb) > 1, 'procedural source should exercise HDR radiance');
});

test('validation rejects malformed dimensions, unsafe allocations and invalid radiance', () => {
  assert.throws(() => projectDiffuseEnvironmentSH(new Float32Array(0), 0, 1), /positive safe integers/);
  assert.throws(
    () => projectDiffuseEnvironmentSH(new Float32Array(0), MAX_DIFFUSE_ENVIRONMENT_PIXELS + 1, 1),
    /safety limit/,
  );
  assert.throws(() => projectDiffuseEnvironmentSH(new Float32Array(2), 1, 1), /expected 3 RGB floats/);
  assert.throws(() => projectDiffuseEnvironmentSH([-1, 0, 0] as unknown as Float32Array, 1, 1), /Float32Array/);
  assert.throws(() => projectDiffuseEnvironmentSH(new Float32Array([0, Number.NaN, 0]), 1, 1), /finite and non-negative/);
  assert.throws(() => projectDiffuseEnvironmentSH(new Float32Array([0, -0.1, 0]), 1, 1), /finite and non-negative/);
  assert.throws(() => projectDiffuseEnvironmentSH(new Float32Array([0, 0, 0]), 1, 1, { yawRadians: Infinity }), /yaw must be finite/);
});
