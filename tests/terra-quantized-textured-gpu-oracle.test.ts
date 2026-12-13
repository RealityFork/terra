import test from 'node:test';
import assert from 'node:assert/strict';

// Independent analytic coordinates for the 32x32 diagnostic render: the
// source triangle is (-1,0), (1,0), (0,1) with UVs (0,0), (1,0), (0,1).
test('readback probes hit distinct authored PNG texels after the fixture transform', () => {
  const sample = (x: number, y: number) => {
    const clipX = 2 * (x + 0.5) / 32 - 1;
    const v = 1 - (y + 0.5) / 32;
    const u = (clipX + 1 - v) / 2;
    assert.ok(u > 0 && v > 0 && u + v < 1, 'probe is inside the triangle');
    const transformedU = 0.25 - 0.5 * v;
    const transformedV = 0.25 + 0.5 * u;
    return [Math.max(0, Math.min(3, Math.floor(transformedU * 4))),
      Math.max(0, Math.min(3, Math.floor(transformedV * 4)))];
  };
  assert.deepEqual(sample(10, 24), [0, 1]);
  assert.deepEqual(sample(23, 24), [0, 2]);
});
