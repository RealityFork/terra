import assert from 'node:assert/strict';
import test from 'node:test';
import { terraSrgbOetf, terraToneMapSrgbChannel } from './support/terra/tone-map-test-oracle.ts';

function close(actual: number, expected: number, tolerance = 1e-12): void {
  assert.ok(Math.abs(actual - expected) <= tolerance, actual + ' differs from ' + expected);
}

test('matches exact piecewise sRGB OETF at black, breakpoint, and representative values', () => {
  assert.equal(terraSrgbOetf(0), 0);
  close(terraSrgbOetf(0.0031308), 0.040449936);
  close(terraSrgbOetf(0.001), 0.01292);
  close(terraSrgbOetf(0.18), 0.4613561295, 1e-9);
  close(terraSrgbOetf(1), 1);
});

test('tone maps linear HDR once with Reinhard before sRGB encoding', () => {
  assert.equal(terraToneMapSrgbChannel(0), 0);
  close(terraToneMapSrgbChannel(0.001), 12.92 * (0.001 / 1.001));
  close(terraToneMapSrgbChannel(1), 0.7353569830524495);
  close(terraToneMapSrgbChannel(8), 0.949474, 1e-5);
  assert.equal(terraToneMapSrgbChannel(-1), 0);
  assert.throws(() => terraToneMapSrgbChannel(Number.NaN), /finite/);
});
