import assert from 'node:assert/strict';
import test from 'node:test';
import {
  packTerraPatchGiPatches,
  packTerraPatchGiTriangles,
  solveTerraDiffusePatchGiCpu,
  type TerraDiffusePatch,
  type TerraGiTriangle,
} from '../src/terra/gi/patch/patch-diffuse-gi.ts';

const longRangeFacingPatches: readonly TerraDiffusePatch[] = [
  {
    center: [0, 0, 0],
    area: 1,
    normal: [0, 0, 1],
    albedo: [1, 1, 1],
    radiance: [1, 1, 1],
  },
  {
    center: [0, 0, 10_000],
    area: 1,
    normal: [0, 0, -1],
    albedo: [1, 1, 1],
    radiance: [0, 0, 0],
  },
];

function planeAtZ(z: number): TerraGiTriangle {
  return {
    a: [-1, -1, z],
    b: [1, -1, z],
    c: [0, 1, z],
  };
}

test('world-distance endpoint tolerance keeps a blocker 0.05 units from a source over a 10000-unit segment', () => {
  const clear = solveTerraDiffusePatchGiCpu(longRangeFacingPatches);
  const blocked = solveTerraDiffusePatchGiCpu(longRangeFacingPatches, [planeAtZ(0.05)]);

  assert.ok(clear[3]! > 0, 'unoccluded receiver should receive positive diffuse radiance');
  assert.ok(clear[4]! > 0 && clear[5]! > 0);
  assert.deepEqual(Array.from(blocked), [0, 0, 0, 0, 0, 0]);
});

test('blocker and source that coincide after Float32 packing are indistinguishable inputs', () => {
  const patches: readonly TerraDiffusePatch[] = [
    {
      ...longRangeFacingPatches[0]!,
      center: [0, 0, 10_000],
      normal: [0, 0, -1],
    },
    {
      ...longRangeFacingPatches[1]!,
      center: [0, 0, 9_999],
      normal: [0, 0, 1],
    },
  ];
  // This blocker is distinct in JavaScript number precision, but its z value
  // packs to the same f32 as the source center. No CPU/GPU test can expect the
  // uploaded representation to preserve which side of that plane it occupies.
  const blocker = planeAtZ(9_999.9998);
  const packedPatches = packTerraPatchGiPatches(patches);
  const packedBlocker = packTerraPatchGiTriangles([blocker]);
  assert.equal(packedPatches[2], 10_000);
  assert.equal(packedBlocker[2], packedPatches[2]);

  const withBlocker = solveTerraDiffusePatchGiCpu(patches, [blocker]);
  const withoutBlocker = solveTerraDiffusePatchGiCpu(patches);
  assert.deepEqual(Array.from(withBlocker), Array.from(withoutBlocker));
  assert.ok(withoutBlocker[3]! > 0, 'the quantized coincident blocker cannot be distinguished from the source endpoint');
});
