import assert from "node:assert/strict";
import test from "node:test";
import {
  HALF_FLOAT_MAX,
  MAX_SPECULAR_ENVIRONMENT_PIXELS,
  assertHalfFloatRadianceRange,
  cubeTexelDirection,
  estimateSpecularGpuBytes,
  evaluateSpecularSplitSum,
  equirectangularDirection,
  ggxDistribution,
  integrateSpecularBrdfLut,
  prefilterSpecularEnvironment,
  specularHammersley,
  type LinearEnvironment,
  type Vec3,
} from "../src/terra/lighting/environment/specular-ibl.ts";

function constantEnvironment(width: number, height: number, rgb: readonly [number, number, number]): LinearEnvironment {
  const data = new Float32Array(width * height * 3);
  for (let i = 0; i < width * height; i += 1) data.set(rgb, i * 3);
  return { width, height, rgb: data };
}

function hotSpotEnvironment(width: number, height: number): LinearEnvironment {
  const rgb = new Float32Array(width * height * 3);
  for (let row = 0; row < height; row += 1) {
    const theta = Math.PI * (row + 0.5) / height;
    for (let column = 0; column < width; column += 1) {
      const phi = 2 * Math.PI * (column + 0.5) / width - Math.PI;
      const direction: Vec3 = [
        Math.sin(theta) * Math.cos(phi),
        Math.cos(theta),
        Math.sin(theta) * Math.sin(phi),
      ];
      const cosine = Math.max(direction[0] * 0.98 + direction[1] * 0.12, 0);
      const light = Math.pow(cosine, 80) * 80;
      const i = (row * width + column) * 3;
      rgb[i] = 0.08 + light;
      rgb[i + 1] = 0.12 + light * 0.65;
      rgb[i + 2] = 0.2 + light * 0.35;
    }
  }
  return { width, height, rgb };
}

function independentDirectUniformSpecular(
  noV: number,
  roughness: number,
  f0: number,
  stepsZ = 128,
  stepsPhi = 256,
): number {
  const alpha = Math.max(roughness * roughness, 1e-4);
  const vx = Math.sqrt(1 - noV * noV);
  let integral = 0;
  const dOmega = 2 * Math.PI / (stepsZ * stepsPhi);
  for (let zi = 0; zi < stepsZ; zi += 1) {
    const noL = (zi + 0.5) / stepsZ;
    const sinL = Math.sqrt(1 - noL * noL);
    for (let pi = 0; pi < stepsPhi; pi += 1) {
      const phi = 2 * Math.PI * (pi + 0.5) / stepsPhi;
      const lx = sinL * Math.cos(phi);
      const ly = sinL * Math.sin(phi);
      const lz = noL;
      const hx0 = vx + lx;
      const hy0 = ly;
      const hz0 = noV + lz;
      const hLength = Math.hypot(hx0, hy0, hz0);
      const hx = hx0 / hLength;
      const hy = hy0 / hLength;
      const hz = hz0 / hLength;
      const voH = Math.max(vx * hx + noV * hz, 0);
      const noH = Math.max(hz, 0);
      const ndfDenominator = noH * noH * (alpha * alpha - 1) + 1;
      const D = alpha * alpha / (Math.PI * ndfDenominator * ndfDenominator);
      const lambdaV = 0.5 * (Math.sqrt(1 + alpha * alpha * (1 - noV * noV) / (noV * noV)) - 1);
      const lambdaL = 0.5 * (Math.sqrt(1 + alpha * alpha * (1 - lz * lz) / (lz * lz)) - 1);
      const G2 = 1 / (1 + lambdaV + lambdaL);
      const fresnel = f0 + (1 - f0) * Math.pow(1 - voH, 5);
      const brdf = D * G2 * fresnel / (4 * noV * noL);
      integral += brdf * noL * dOmega;
    }
  }
  return integral;
}

function nearestLut(lut: ReturnType<typeof integrateSpecularBrdfLut>, noV: number, roughness: number): [number, number] {
  const x = Math.max(0, Math.min(lut.width - 1, Math.round(noV * lut.width - 0.5)));
  const y = Math.max(0, Math.min(lut.height - 1, Math.round(roughness * (lut.height - 1))));
  const offset = (y * lut.width + x) * 2;
  return [lut.ab[offset]!, lut.ab[offset + 1]!];
}

test("constant HDR input stays unchanged by positive-normalized GGX prefilter", () => {
  const environment = constantEnvironment(8, 4, [0.25, 2.5, 32]);
  const result = prefilterSpecularEnvironment(environment, { faceSize: 8, sampleCount: 32 });
  assert.equal(result.levels.length, 4);
  for (const level of result.levels) {
    for (const face of level.faces) {
      for (let i = 0; i < face.length; i += 3) {
        assert.ok(Math.abs(face[i]! - 0.25) < 2e-6);
        assert.ok(Math.abs(face[i + 1]! - 2.5) < 2e-5);
        assert.ok(Math.abs(face[i + 2]! - 32) < 2e-4);
      }
    }
  }
});

test("roughness zero is direct and output is deterministic, finite and positive", () => {
  const environment = hotSpotEnvironment(32, 16);
  const a = prefilterSpecularEnvironment(environment, { faceSize: 8, sampleCount: 64 });
  const b = prefilterSpecularEnvironment(environment, { faceSize: 8, sampleCount: 64 });
  const baseA = a.levels[0]!;
  const baseB = b.levels[0]!;
  for (let face = 0; face < 6; face += 1) {
    assert.deepEqual(baseA.faces[face], baseB.faces[face]);
    assert.ok(baseA.faces[face]!.every((v) => Number.isFinite(v) && v >= 0));
  }
  const hotCenter = baseA.faces[0]!.slice((4 * 8 + 4) * 3, (4 * 8 + 4) * 3 + 3);
  assert.ok(hotCenter[0]! > 1, "direct +X sample should preserve the HDR lobe, got " + hotCenter);
  const coarse = a.levels.at(-1)!;
  assert.ok(coarse.faces.flatMap((face) => Array.from(face)).every((v) => Number.isFinite(v) && v >= 0));
});

test("broader roughness spreads a positive HDR hotspot and lowers its peak", () => {
  const result = prefilterSpecularEnvironment(hotSpotEnvironment(64, 32), { faceSize: 16, sampleCount: 128 });
  const maxPerLevel = result.levels.map((level) =>
    Math.max(...level.faces.map((face) => {
      let max = 0;
      for (let i = 0; i < face.length; i += 3) max = Math.max(max, face[i]!);
      return max;
    })),
  );
  assert.ok(maxPerLevel[2]! < maxPerLevel[0]!, "roughness should broaden hotspot: " + maxPerLevel);
  assert.ok(maxPerLevel.at(-1)! >= 0);
});

test("uniform environment split-sum agrees with independent full GGX hemisphere integration", () => {
  const lut = integrateSpecularBrdfLut({ width: 64, height: 64, sampleCount: 1024 });
  for (const roughness of [0.25, 0.5, 0.8]) {
    for (const noV of [0.25, 0.5, 0.9]) {
      const [A, B] = nearestLut(lut, noV, roughness);
      for (const f0 of [0, 0.04, 0.8, 1]) {
        const split = f0 * A + B;
        const direct = independentDirectUniformSpecular(noV, roughness, f0);
        const error = Math.abs(split - direct);
        assert.ok(error < 0.035, "r=" + roughness + ", NoV=" + noV + ", F0=" + f0 + ": split=" + split + ", direct=" + direct + ", error=" + error);
      }
    }
  }
});

test("LUT preserves zero and HDR scales and yields distinct material Fresnel response", () => {
  const lut = integrateSpecularBrdfLut({ width: 32, height: 32, sampleCount: 256 });
  const zero = evaluateSpecularSplitSum(lut, 0.7, 0.4, [0, 0, 0]);
  assert.ok(zero.every((value) => Number.isFinite(value) && value >= 0));
  const dielectric = evaluateSpecularSplitSum(lut, 0.7, 0.4, [0.04, 0.04, 0.04]);
  const metal = evaluateSpecularSplitSum(lut, 0.7, 0.4, [0.8, 0.6, 0.3]);
  assert.ok(metal[0] > dielectric[0]);
  for (const invalidCoefficient of [Number.NaN, Number.POSITIVE_INFINITY, -0.01, 1.01]) {
    const invalidLut = { ...lut, ab: new Float32Array(lut.ab) };
    invalidLut.ab[0] = invalidCoefficient;
    assert.throws(
      () => evaluateSpecularSplitSum(invalidLut, 0, 0, [0.04, 0.04, 0.04]),
      /BRDF LUT coefficient/,
    );
  }
  assert.throws(() => evaluateSpecularSplitSum(lut, -0.1, 0.4, [0.04, 0.04, 0.04]), /NoV and roughness/);
  assert.throws(() => evaluateSpecularSplitSum(lut, 0.7, 0.4, [0.04, 0.04] as unknown as Vec3), /F0 in/);
  assert.throws(() => evaluateSpecularSplitSum(lut, 0.7, 0.4, [0.04, 0.04, 0.04, 0.1] as unknown as Vec3), /F0 in/);
  assert.throws(() => evaluateSpecularSplitSum({ ...lut, width: 1 }, 0.7, 0.4, [0.04, 0.04, 0.04]), /valid A\/B LUT/);
  assert.throws(() => evaluateSpecularSplitSum({ ...lut, height: 1 }, 0.7, 0.4, [0.04, 0.04, 0.04]), /valid A/);
  assert.throws(() => equirectangularDirection(Number.POSITIVE_INFINITY, 0.5), /coordinates must be finite/);
  assert.throws(() => equirectangularDirection(0.5, Number.NaN), /coordinates must be finite/);
  assert.throws(() => ggxDistribution(1.01, 0.5), /NoH and roughness/);
  const environment = constantEnvironment(4, 2, [100, 25, 2]);
  const prefilter = prefilterSpecularEnvironment(environment, { faceSize: 2, sampleCount: 16, mipCount: 2 });
  assert.ok(prefilter.levels[0]!.faces[0]![0]! > 1);
  assert.ok(Number.isFinite(ggxDistribution(0.8, 0.5)));
});

test("cubemap face directions are normalized and oriented on all six axes", () => {
  const expected: readonly Vec3[] = [
    [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
  ];
  for (let face = 0; face < 6; face += 1) {
    const direction = cubeTexelDirection(face, 1, 1, 3);
    assert.ok(Math.hypot(...direction.map((v, i) => v - expected[face]![i]!)) < 1e-6);
  }
});

test("precompute reports texel and byte estimates without allocator overhead", () => {
  const prefilter = prefilterSpecularEnvironment(constantEnvironment(4, 2, [1, 1, 1]), {
    faceSize: 4,
    sampleCount: 16,
  });
  const lut = integrateSpecularBrdfLut({ width: 8, height: 8, sampleCount: 16 });
  assert.equal(prefilter.byteLength, prefilter.texelCount * 3 * 4);
  assert.equal(estimateSpecularGpuBytes(prefilter, lut), prefilter.byteLength + lut.byteLength);
});

test("smooth environment remains continuous across matching cubemap face edges", () => {
  const width = 64;
  const height = 32;
  const rgb = new Float32Array(width * height * 3);
  for (let y = 0; y < height; y += 1) {
    const theta = Math.PI * (y + 0.5) / height;
    for (let x = 0; x < width; x += 1) {
      const phi = 2 * Math.PI * (x + 0.5) / width - Math.PI;
      const direction = [Math.sin(theta) * Math.cos(phi), Math.cos(theta), Math.sin(theta) * Math.sin(phi)];
      const offset = (y * width + x) * 3;
      rgb[offset] = 2 + 0.4 * direction[0]!;
      rgb[offset + 1] = 2 + 0.3 * direction[1]!;
      rgb[offset + 2] = 2 + 0.2 * direction[2]!;
    }
  }
  const cube = prefilterSpecularEnvironment({ width, height, rgb }, { faceSize: 16, sampleCount: 128 });
  for (const level of cube.levels.filter((candidate) => candidate.size >= 4)) {
    const right = level.faces[0]!;
    const left = level.faces[5]!;
    for (let y = 0; y < level.size; y += 1) {
      const rightOffset = (y * level.size + level.size - 1) * 3;
      const leftOffset = (y * level.size) * 3;
      for (let channel = 0; channel < 3; channel += 1) {
        assert.ok(
          Math.abs(right[rightOffset + channel]! - left[leftOffset + channel]!) < 0.14,
          "face-edge discontinuity at size=" + level.size + ", row=" + y + ", channel=" + channel,
        );
      }
    }
  }
});

test("validation rejects malformed dimensions, non-radiometric values, samples and half-float overflow", () => {
  assert.throws(() => prefilterSpecularEnvironment({ width: 0, height: 1, rgb: new Float32Array(0) }), /dimensions/);
  assert.throws(() => prefilterSpecularEnvironment({ width: MAX_SPECULAR_ENVIRONMENT_PIXELS + 1, height: 1, rgb: new Float32Array(0) }), /pixel safety/);
  assert.throws(() => prefilterSpecularEnvironment({ width: 1, height: 1, rgb: new Float32Array([0, -1, 0]) }), /non-negative/);
  assert.throws(() => prefilterSpecularEnvironment({ width: 1, height: 1, rgb: new Float32Array([0, Number.NaN, 0]) }), /non-negative/);
  assert.throws(() => prefilterSpecularEnvironment(constantEnvironment(1, 1, [1, 1, 1]), { sampleCount: 0 }), /sample count/);
  assert.throws(() => integrateSpecularBrdfLut({ width: 1, height: 8 }), /BRDF LUT width/);
  assert.throws(() => integrateSpecularBrdfLut({ width: 8, height: 1 }), /BRDF LUT height/);
  assert.throws(() => specularHammersley(3, 3), /sample index/);
  assert.throws(() => assertHalfFloatRadianceRange(constantEnvironment(1, 1, [HALF_FLOAT_MAX + 1, 0, 0])), /65504/);
  assert.doesNotThrow(() => assertHalfFloatRadianceRange(constantEnvironment(1, 1, [HALF_FLOAT_MAX, 0, 0])));
});
