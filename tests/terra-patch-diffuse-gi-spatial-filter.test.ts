import assert from 'node:assert/strict';
import test from 'node:test';
import {
  filterTerraPatchGiSpatialCpu,
  TERRA_PATCH_GI_SPATIAL_MAX_RADIANCE,
  TerraPatchGiSpatialFilterError,
  type TerraPatchGiSpatialFilterOptions,
} from '../src/terra/gi/patch/patch-diffuse-gi-spatial-filter.ts';
import {
  solveTerraDiffusePatchGiCpu,
  type TerraDiffusePatch,
  type TerraGiTriangle,
} from '../src/terra/gi/patch/patch-diffuse-gi.ts';

function patch(x: number, y: number, radiance = [0, 0, 0]): TerraDiffusePatch {
  return {
    center: [x, y, 0],
    area: 0.2,
    normal: [0, 0, 1],
    albedo: [1, 1, 1],
    radiance,
  };
}

const wall: TerraGiTriangle[] = [
  { a: [0, -2, -1], b: [0, 2, -1], c: [0, 2, 1] },
  { a: [0, -2, -1], b: [0, 2, 1], c: [0, -2, 1] },
];

function gridPatches(): TerraDiffusePatch[] {
  const result: TerraDiffusePatch[] = [];
  for (let side = 0; side < 2; side += 1) {
    for (let row = 0; row < 6; row += 1) {
      for (let column = 0; column < 3; column += 1) {
        const x = side === 0 ? -0.75 + column * 0.25 : 0.25 + column * 0.25;
        result.push(patch(x, row * 0.25));
      }
    }
  }
  return result;
}

function rng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state ^ (state >>> 15), 1 | state) + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

const options: TerraPatchGiSpatialFilterOptions = { radius: 0.76, minNormalDot: 0.9 };

test('constant positive radiance remains constant and zero channels stay exactly zero', () => {
  const patches = gridPatches();
  const values = new Float32Array(patches.length * 3);
  for (let index = 0; index < patches.length; index += 1) {
    values.set([3, 0, 1.25], index * 3);
  }
  const filtered = filterTerraPatchGiSpatialCpu(patches, values, options, wall);
  for (let index = 0; index < patches.length; index += 1) {
    assert.equal(filtered[index * 3], 3);
    assert.equal(filtered[index * 3 + 1], 0);
    assert.equal(filtered[index * 3 + 2], 1.25);
  }
});

test('missing patches remain zero and are excluded as spatial donors', () => {
  const patches = [patch(-0.25, 0), patch(0.25, 0), patch(-0.5, 0)];
  const values = new Float32Array([
    2, 0, 1,
    Number.NaN, Number.NaN, Number.NaN,
    4, 0, 2,
  ]);
  const validity = new Uint8Array([1, 0, 1]);
  const withMissing = filterTerraPatchGiSpatialCpu(
    patches, values, { radius: 1, minNormalDot: 0.8 }, [], validity,
  );
  const withoutMissing = filterTerraPatchGiSpatialCpu(
    [patches[0]!, patches[2]!], new Float32Array([2, 0, 1, 4, 0, 2]),
    { radius: 1, minNormalDot: 0.8 },
  );
  assert.deepEqual([...withMissing.slice(0, 3)], [...withoutMissing.slice(0, 3)]);
  assert.deepEqual([...withMissing.slice(3, 6)], [0, 0, 0]);
  assert.deepEqual([...withMissing.slice(6, 9)], [...withoutMissing.slice(3, 6)]);
});

test('accepts a valid multi-source one-bounce aggregate above the single-source cap', () => {
  const patches: TerraDiffusePatch[] = [
    { center: [0, 0, 0], area: 1, normal: [0, 0, 1], albedo: [1, 1, 1], radiance: [0, 0, 0] },
    { center: [0.1, 0, 0.1], area: 10_000, normal: [0, 0, -1], albedo: [1, 1, 1], radiance: [10_000, 10_000, 10_000] },
    { center: [-0.1, 0, 0.1], area: 10_000, normal: [0, 0, -1], albedo: [1, 1, 1], radiance: [10_000, 10_000, 10_000] },
  ];
  const solved = solveTerraDiffusePatchGiCpu(patches);
  assert.equal(solved[0], 20_000, 'fixture should contain a valid sum from two bounded source patches');
  assert.ok(solved[0]! > 10_000);
  const filtered = filterTerraPatchGiSpatialCpu(
    patches, solved, { radius: 1, minNormalDot: 0.9 },
  );
  assert.equal(filtered[0], solved[0]);
});

test('CPU option thresholds follow the Float32 values used by WGSL', () => {
  const patches: TerraDiffusePatch[] = [
    { center: [0, 0, 0], area: 1, normal: [0, 0, 1], albedo: [1, 1, 1], radiance: [0, 0, 0] },
    { center: [0.5, 0, 0], area: 1, normal: [0.6, 0, 0.8], albedo: [1, 1, 1], radiance: [0, 0, 0] },
  ];
  const values = new Float32Array([1, 1, 1, 10_000, 10_000, 10_000]);
  const roundedThreshold = filterTerraPatchGiSpatialCpu(
    patches, values, { radius: 1, minNormalDot: 0.80000001 },
  );
  const lowerThreshold = filterTerraPatchGiSpatialCpu(
    patches, values, { radius: 1, minNormalDot: 0.79 },
  );
  assert.equal(roundedThreshold[0], 1, 'threshold rounds to the Float32 dot and rejects the boundary pair');
  assert.ok(lowerThreshold[0]! > 100, 'lower threshold admits the donor');

  const radiusPatches = [patch(0, 0), patch(1, 0)];
  const radiusValues = new Float32Array([1, 1, 1, 1_000_000, 1_000_000, 1_000_000]);
  const roundedRadius = filterTerraPatchGiSpatialCpu(
    radiusPatches, radiusValues, { radius: 1.00000001, minNormalDot: 0 },
  );
  const largerRadius = filterTerraPatchGiSpatialCpu(
    radiusPatches, radiusValues, { radius: 1.000001, minNormalDot: 0 },
  );
  assert.equal(roundedRadius[0], 1, 'radius rounds to 1 and excludes a center at distance 1');
  assert.ok(largerRadius[0]! > 1.01, 'a representably larger radius admits the donor');
});

test('visibility barrier prevents radiance crossing a blocker boundary', () => {
  const patches = [patch(-0.25, 0), patch(0.25, 0), patch(-0.5, 0)];
  const values = new Float32Array([
    1, 1, 1,
    20, 20, 20,
    3, 3, 3,
  ]);
  const masked = new Uint8Array([1, 0, 1]);
  const withWall = filterTerraPatchGiSpatialCpu(patches, values, { radius: 0.8, minNormalDot: 0.9 }, wall);
  const leftOnly = filterTerraPatchGiSpatialCpu(
    patches, values, { radius: 0.8, minNormalDot: 0.9 }, [], masked,
  );
  const withoutWall = filterTerraPatchGiSpatialCpu(patches, values, { radius: 0.8, minNormalDot: 0.9 });
  assert.equal(withWall[0], leftOnly[0], 'the opposite-side donor must be rejected by segment visibility');
  assert.ok(withoutWall[0]! > withWall[0]!, 'the fixture must be sensitive to leakage when the wall is absent');
});

test('scale-aware segment epsilon detects blockers between patches 4e-5 apart', () => {
  const patches = [patch(-2e-5, 0), patch(2e-5, 0)];
  const values = new Float32Array([1, 1, 1, 100, 100, 100]);
  const tinyWall: TerraGiTriangle[] = [
    { a: [0, -1, -1], b: [0, 1, -1], c: [0, 1, 1] },
    { a: [0, -1, -1], b: [0, 1, 1], c: [0, -1, 1] },
  ];
  const withWall = filterTerraPatchGiSpatialCpu(
    patches, values, { radius: 1e-3, minNormalDot: 0.9 }, tinyWall,
  );
  const withoutWall = filterTerraPatchGiSpatialCpu(
    patches, values, { radius: 1e-3, minNormalDot: 0.9 },
  );
  assert.equal(withWall[0], 1, 'the blocker must prevent the opposite-side value from entering');
  assert.ok(withoutWall[0]! > 40, 'fixture should visibly leak when the blocker is absent');
});

test('normal threshold rejects cross-surface donors even if they are close', () => {
  const patches = [
    patch(0, 0),
    { ...patch(0.1, 0), normal: [0, 1, 0] as const },
  ];
  const values = new Float32Array([1, 1, 1, 9, 9, 9]);
  const filtered = filterTerraPatchGiSpatialCpu(
    patches, values, { radius: 1, minNormalDot: 0.8 },
  );
  assert.deepEqual([...filtered], [...values]);
});

test('bounded multi-seed noise test measures lower variance on a smooth region', (t) => {
  const patches = gridPatches();
  const seedCount = 96;
  let inputError = 0;
  let outputError = 0;
  let boundaryError = 0;
  for (let seed = 1; seed <= seedCount; seed += 1) {
    const random = rng(seed);
    const noisy = new Float32Array(patches.length * 3);
    for (let index = 0; index < patches.length; index += 1) {
      const base = index < 18 ? 1 : 4;
      const sample = base + (random() - 0.5) * 0.8;
      noisy.set([sample, sample * 0.8, sample * 0.6], index * 3);
    }
    const filtered = filterTerraPatchGiSpatialCpu(patches, noisy, options, wall);
    for (let index = 0; index < patches.length; index += 1) {
      const base = index < 18 ? 1 : 4;
      for (let channel = 0; channel < 3; channel += 1) {
        const expected = base * [1, 0.8, 0.6][channel]!;
        const before = noisy[index * 3 + channel]! - expected;
        const after = filtered[index * 3 + channel]! - expected;
        inputError += before * before;
        outputError += after * after;
        if (index % 18 === 17 || index % 18 === 0) boundaryError += after * after;
      }
    }
  }
  const ratio = outputError / inputError;
  assert.ok(ratio < 0.4, 'spatial averaging should reduce measured within-side noise; ratio=' + ratio);
  assert.ok(Number.isFinite(boundaryError));
  t.diagnostic(seedCount + ' seeded smooth-area trials; filtered/raw squared-error ratio=' + ratio.toFixed(4));
});

test('rejects malformed radiance, masks, geometry limits and filter settings', () => {
  const patches = [patch(0, 0)];
  assert.throws(() => filterTerraPatchGiSpatialCpu(patches, new Float32Array(2), options), TerraPatchGiSpatialFilterError);
  assert.throws(() => filterTerraPatchGiSpatialCpu(patches, new Float32Array([1, 1, 1]), options, [], new Uint8Array([2])), /0 or 1/);
  assert.throws(() => filterTerraPatchGiSpatialCpu(patches, new Float32Array([Number.NaN, 0, 0]), options), /finite/);
  assert.throws(() => filterTerraPatchGiSpatialCpu(patches, new Float32Array([1, 1, 1]), { radius: 0 }), /radius/);
  assert.throws(() => filterTerraPatchGiSpatialCpu(patches, new Float32Array([1, 1, 1]), { radius: 1, minNormalDot: 1 }), /minNormalDot/);
  const tooMany = Array.from({ length: 129 }, (_, index) => patch(index * 0.1, 0));
  assert.throws(
    () => filterTerraPatchGiSpatialCpu(tooMany, new Float32Array(tooMany.length * 3), { radius: 1 }),
    /patch count/,
  );
});
