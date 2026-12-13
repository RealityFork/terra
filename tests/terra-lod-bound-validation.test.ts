import assert from 'node:assert/strict';
import test from 'node:test';
import { selectMeshLod } from '../src/terra/geometry/lod.ts';

test('reported perspective bound covers sampled 3D displacements, including off-axis views', () => {
  let seed = 0x3ac815f3;
  const random = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 0x100000000;
  };
  const range = () => random() * 2 - 1;
  const focal = 1080 / (2 * Math.tan(Math.PI / 6));
  for (let scenario = 0; scenario < 24; scenario++) {
    const sphere = {
      centerX: range() * 15,
      centerY: range() * 8,
      centerDepth: 8 + random() * 50,
      radius: 1.5,
    };
    const error = 0.3;
    const choice = selectMeshLod(
      { errorSpace: 'world', levels: [
        { errorBound: 0, triangleCount: 1000 },
        { errorBound: error, triangleCount: 500 },
      ] },
      sphere,
      { verticalFovRadians: Math.PI / 3, viewportHeightPixels: 1080, nearPlane: 0.1 },
      { pixelTolerance: 1e12 },
    );
    assert.equal(choice.levelIndex, 1);
    for (let sample = 0; sample < 100; sample++) {
      // Uniform angular direction is unnecessary here; all samples satisfy
      // the geometric preconditions for the reported bound.
      const pDir = [range(), range(), range()];
      const pNorm = Math.hypot(...pDir) || 1;
      const dDir = [range(), range(), range()];
      const dNorm = Math.hypot(...dDir) || 1;
      const radius = random() * sphere.radius;
      const displacement = random() * error;
      const p = [
        sphere.centerX + pDir[0] / pNorm * radius,
        sphere.centerY + pDir[1] / pNorm * radius,
        sphere.centerDepth + pDir[2] / pNorm * radius,
      ];
      const q = p.map((value, index) => value + dDir[index] / dNorm * displacement);
      const observed = focal * Math.hypot(p[0] / p[2] - q[0] / q[2], p[1] / p[2] - q[1] / q[2]);
      assert.ok(observed <= choice.screenSpaceErrorBound + 1e-9,
        `observed ${observed}, bound ${choice.screenSpaceErrorBound}`);
    }
  }
});
