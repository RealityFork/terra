import assert from "node:assert/strict";
import test from "node:test";
import {
  evaluateSpecularSplitSum,
  integrateSpecularBrdfLut,
} from "../src/terra/lighting/environment/specular-ibl.ts";

test("specular split-sum accepts linear F0 endpoints and rejects invalid RGB components", () => {
  const lut = integrateSpecularBrdfLut({ width: 2, height: 2, sampleCount: 1 });

  for (const f0 of [[0, 0, 0], [1, 1, 1]] as const) {
    const result = evaluateSpecularSplitSum(lut, 0.5, 0.5, f0);
    assert.ok(result.every((value) => Number.isFinite(value) && value >= 0));
  }

  const invalidComponents = [
    Number.NaN,
    Number.POSITIVE_INFINITY,
    Number.NEGATIVE_INFINITY,
    -Number.EPSILON,
    1 + Number.EPSILON,
  ];

  for (const invalid of invalidComponents) {
    for (let channel = 0; channel < 3; channel += 1) {
      const f0: [number, number, number] = [0.04, 0.04, 0.04];
      f0[channel] = invalid;
      assert.throws(
        () => evaluateSpecularSplitSum(lut, 0.5, 0.5, f0),
        /F0/,
        `expected invalid F0 channel ${channel} value ${String(invalid)} to be rejected`,
      );
    }
  }
});
