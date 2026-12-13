import { test } from 'node:test';
import { deepStrictEqual } from 'node:assert';
import { hdrExposureOracle } from './terra-public-hdr-exposure-oracle.ts';

test('exposure oracle maps linear HDR and blended colors through Reinhard and sRGB', () => {
  const marker = [1, 2, 4] as const;
  const blend = [2.075, 1.65, 0.725] as const;
  const expected = [
    [0, [0, 0, 0], [0, 0, 0]],
    [0.5, [156, 188, 213], [189, 179, 141]],
    [1, [188, 213, 231], [214, 207, 173]],
    [2, [213, 231, 242], [232, 227, 202]],
  ] as const;
  for (const [exposure, markerRgb, blendRgb] of expected) {
    deepStrictEqual(hdrExposureOracle(marker, exposure), markerRgb);
    deepStrictEqual(hdrExposureOracle(blend, exposure), blendRgb);
  }
});
