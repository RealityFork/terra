import test from 'node:test';
import assert from 'node:assert/strict';
import { compareScaleRgbPixels } from './terra-public-gpu-lod-scale-image-difference.ts';

test('compares RGB channel differences and counts changed pixels, ignoring alpha', () => {
  const a = new Uint8Array([10, 20, 30, 255, 100, 100, 100, 255]);
  const b = new Uint8Array([12, 19, 30, 0, 100, 100, 110, 255]);
  assert.deepEqual(compareScaleRgbPixels(a, b), {
    pixelCount: 2, meanAbsoluteRgbByteDifference: 13 / 6,
    maxAbsoluteRgbByteDifference: 10, changedPixels: 2,
  });
  assert.equal(compareScaleRgbPixels(a, new Uint8Array([10, 20, 30, 0, 100, 100, 100, 1])).changedPixels, 0);
  assert.throws(() => compareScaleRgbPixels(a, new Uint8Array(4)), /same nonzero/);
  assert.throws(() => compareScaleRgbPixels(new Uint8Array(0), new Uint8Array(0)), /same nonzero/);
});
