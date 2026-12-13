import assert from 'node:assert/strict';
import test from 'node:test';
import {
  packTerraPatchGiPatches,
  solveTerraDiffusePatchGiCpu,
  type TerraDiffusePatch,
  type TerraGiTriangle,
} from '../src/terra/gi/patch/patch-diffuse-gi.ts';

const DISTANCES = [2, 4, 8, 16] as const;
const receiverBase: TerraDiffusePatch = {
  center: [0, 0, 0],
  area: 0.25,
  normal: [0, 0, 1],
  albedo: [0.5, 0.25, 1],
  radiance: [0, 0, 0],
};
const sourceBase: TerraDiffusePatch = {
  center: [0, 0, 0],
  area: 0.5,
  normal: [0, 0, -1],
  albedo: [0.8, 0.7, 0.6],
  radiance: [2, 1, 0.25],
};

function pairAt(distance: number): readonly [TerraDiffusePatch, TerraDiffusePatch] {
  return [
    receiverBase,
    { ...sourceBase, center: [0, 0, distance] },
  ];
}
function blockerAt(z: number): TerraGiTriangle {
  return { a: [-100, -100, z], b: [100, -100, z], c: [0, 100, z] };
}
function close(actual: number, expected: number, tolerance: number, label: string): void {
  assert.ok(Number.isFinite(actual), label + ' must be finite');
  assert.ok(Math.abs(actual - expected) <= tolerance,
    label + ': expected ' + expected + ', got ' + actual + ', tolerance ' + tolerance);
}

test('independent diffuse pair formula has bounded positive exchange and inverse-square falloff', () => {
  const scaledByDistanceSquared: number[][] = [];
  for (const distance of DISTANCES) {
    const patches = pairAt(distance);
    const result = solveTerraDiffusePatchGiCpu(patches);
    const area = Math.fround(sourceBase.area);
    const d = Math.fround(distance);
    const transfer = Math.min(1, area / (Math.PI * d * d));
    const expected = [
      Math.fround(Math.fround(receiverBase.albedo[0]) * Math.fround(sourceBase.radiance[0]) * transfer),
      Math.fround(Math.fround(receiverBase.albedo[1]) * Math.fround(sourceBase.radiance[1]) * transfer),
      Math.fround(Math.fround(receiverBase.albedo[2]) * Math.fround(sourceBase.radiance[2]) * transfer),
    ];
    for (let channel = 0; channel < 3; channel += 1) {
      close(result[channel]!, expected[channel]!, 2e-7, 'distance ' + distance + ' channel ' + channel);
    }
    assert.ok(result[0]! > 0 && result[1]! > 0 && result[2]! > 0);
    scaledByDistanceSquared.push([result[0]! * d * d, result[1]! * d * d, result[2]! * d * d]);
  }
  for (let index = 1; index < scaledByDistanceSquared.length; index += 1) {
    for (let channel = 0; channel < 3; channel += 1) {
      close(scaledByDistanceSquared[index]![channel]!, scaledByDistanceSquared[0]![channel]!, 2e-6,
        'distance-squared invariant channel ' + channel);
    }
  }
});

test('zero receiver albedo or zero source radiance produces exactly zero exchange', () => {
  for (const distance of DISTANCES) {
    const [receiver, source] = pairAt(distance);
    const zeroAlbedo = solveTerraDiffusePatchGiCpu([
      { ...receiver, albedo: [0, 0, 0] },
      source,
    ]);
    const zeroSource = solveTerraDiffusePatchGiCpu([
      receiver,
      { ...source, radiance: [0, 0, 0] },
    ]);
    assert.deepEqual(Array.from(zeroAlbedo.slice(0, 3)), [0, 0, 0]);
    assert.deepEqual(Array.from(zeroSource.slice(0, 3)), [0, 0, 0]);
  }
});

test('a finite triangle covering each pair segment removes its exchange', () => {
  for (const distance of DISTANCES) {
    const patches = pairAt(distance);
    const clear = solveTerraDiffusePatchGiCpu(patches);
    const blocked = solveTerraDiffusePatchGiCpu(patches, [blockerAt(distance / 2)]);
    assert.ok(clear[0]! > 0, 'unblocked source must contribute at distance ' + distance);
    assert.deepEqual(Array.from(blocked), [0, 0, 0, 0, 0, 0],
      'covered centroid segment must reject all exchange at distance ' + distance);
  }
});

test('either back-facing receiver or back-facing source removes the exchange', () => {
  for (const distance of DISTANCES) {
    const [receiver, source] = pairAt(distance);
    const receiverBackface = solveTerraDiffusePatchGiCpu([
      { ...receiver, normal: [0, 0, -1] },
      source,
    ]);
    const sourceBackface = solveTerraDiffusePatchGiCpu([
      receiver,
      { ...source, normal: [0, 0, 1] },
    ]);
    assert.deepEqual(Array.from(receiverBackface), [0, 0, 0, 0, 0, 0]);
    assert.deepEqual(Array.from(sourceBackface), [0, 0, 0, 0, 0, 0]);
  }
});

test('Float32-coincident centroids are an explicit input limit at large world coordinates', () => {
  const receiver: TerraDiffusePatch = {
    ...receiverBase,
    center: [0, 0, 9_999],
  };
  const sourceBelowOneUlp: TerraDiffusePatch = {
    ...sourceBase,
    center: [0, 0, 9_999.0001],
  };
  const packed = packTerraPatchGiPatches([receiver, sourceBelowOneUlp]);
  assert.equal(Math.fround(9_999.0001), Math.fround(9_999));
  assert.equal(packed[2], packed[18], 'packed centroids are indistinguishable');
  assert.deepEqual(
    Array.from(solveTerraDiffusePatchGiCpu([receiver, sourceBelowOneUlp])),
    [0, 0, 0, 0, 0, 0],
    'the quantized coincident pair falls below the solver distance cutoff',
  );

  const sourceAboveOneUlp: TerraDiffusePatch = {
    ...sourceBase,
    center: [0, 0, 9_999.001],
  };
  assert.notEqual(Math.fround(9_999.001), Math.fround(9_999));
  assert.ok(solveTerraDiffusePatchGiCpu([receiver, sourceAboveOneUlp])[0]! > 0,
    'a representably separated facing pair can exchange energy');
});
