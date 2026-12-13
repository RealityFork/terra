import assert from 'node:assert/strict';
import { evaluatePunctualLighting } from '../src/terra/lighting/punctual-lighting.ts';
import test from 'node:test';
import {
  evaluateTerraPointLightAtPatch,
  packTerraPatchGiPatches,
  packTerraPatchGiTriangles,
  solveTerraDiffusePatchGiCpu,
  TERRA_PATCH_DIFFUSE_GI_WGSL,
  TerraPatchGiError,
  validateTerraPatchGiInput,
  type TerraDiffusePatch,
  type TerraGiTriangle,
} from '../src/terra/gi/patch/patch-diffuse-gi.ts';

const facingPatches: TerraDiffusePatch[] = [
  { center: [0, 0, 0], area: 1, normal: [0, 0, 1], albedo: [0.5, 0.25, 1], radiance: [0, 0, 0] },
  { center: [0, 0, 2], area: 1, normal: [0, 0, -1], albedo: [1, 1, 1], radiance: [2, 1, 0.5] },
];

const blocker: TerraGiTriangle = {
  a: [-1, -1, 1],
  b: [1, -1, 1],
  c: [0, 1, 1],
};

const bouncePatch: TerraDiffusePatch = {
  center: [0, 0, 0], area: 0.25, normal: [0, 0, 1],
  albedo: [0.8, 0.4, 0.2], radiance: [0, 0, 0],
};
const receiverPatch: TerraDiffusePatch = {
  center: [0, 0, 2], area: 0.25, normal: [0, 0, -1],
  albedo: [0.5, 0.75, 1], radiance: [0, 0, 0],
};
const sourcePathBlocker: TerraGiTriangle = {
  a: [0.25, -1, -1], b: [0.25, 1, -1], c: [0.25, 0, 1],
};

test('computes one visible diffuse patch exchange with linear radiance and no ambient term', () => {
  const result = solveTerraDiffusePatchGiCpu(facingPatches);
  assert.ok(Math.abs(result[0]! - (0.5 * 2 / (4 * Math.PI))) < 1e-7);
  assert.ok(Math.abs(result[1]! - (0.25 * 1 / (4 * Math.PI))) < 1e-7);
  assert.ok(Math.abs(result[2]! - (1 * 0.5 / (4 * Math.PI))) < 1e-7);
  assert.deepEqual(Array.from(result.slice(3)), [0, 0, 0]);
});

test('point range changes direct patch radiance and actual one-bounce energy', () => {
  const position = [0, 0, 1] as const;
  const intensity = [1, 1, 1] as const;
  const unranged = evaluateTerraPointLightAtPatch(bouncePatch, { position, intensity });
  assert.deepEqual(unranged, [0.8, 0.4, 0.2].map(value => Math.fround(Math.fround(value) / Math.PI)));
  const finite = evaluateTerraPointLightAtPatch(bouncePatch, { position, intensity, range: 2 });
  const expected = evaluatePunctualLighting({ type: 'point', position, color: [1, 1, 1], intensity: 1, range: 2 }, bouncePatch.center);
  assert.ok(Math.abs(finite[0]! - Math.fround(Math.fround(0.8) * expected.attenuation / Math.PI)) < 1e-7);
  assert.ok(finite[0]! > 0 && finite[0]! < unranged[0]!);
  assert.deepEqual(evaluateTerraPointLightAtPatch(bouncePatch, { position, intensity, range: 1 }), [0, 0, 0]);
  assert.deepEqual(evaluateTerraPointLightAtPatch(bouncePatch, { position: [0, 0, 3], intensity, range: 2 }), [0, 0, 0]);
  const bounced = (radiance: [number, number, number]) =>
    solveTerraDiffusePatchGiCpu([{ ...bouncePatch, radiance }, receiverPatch]);
  assert.ok(bounced(finite)[3]! > 0);
  assert.equal(bounced([0, 0, 0])[3], 0);
  assert.throws(() => evaluateTerraPointLightAtPatch(bouncePatch, { position, intensity, range: 1e-4 }), /range/);
});

test('a triangle between patches blocks the one-bounce contribution', () => {
  const result = solveTerraDiffusePatchGiCpu(facingPatches, [blocker]);
  assert.deepEqual(Array.from(result), [0, 0, 0, 0, 0, 0]);
});

test('back-facing patches exchange no energy and isolated patches get no ambient fill', () => {
  const reversed = facingPatches.map((patch) => ({ ...patch, normal: [0, 0, 1] as const }));
  assert.deepEqual(Array.from(solveTerraDiffusePatchGiCpu(reversed)), [0, 0, 0, 0, 0, 0]);
  assert.deepEqual(Array.from(solveTerraDiffusePatchGiCpu([facingPatches[0]!])), [0, 0, 0]);
});

test('validates bounded geometry and packs aligned patch and triangle records', () => {
  assert.throws(() => validateTerraPatchGiInput([], []), TerraPatchGiError);
  assert.throws(() => validateTerraPatchGiInput([{ ...facingPatches[0]!, area: 0 }], []), /area/);
  assert.throws(() => validateTerraPatchGiInput([{ ...facingPatches[0]!, normal: [0, 0, 0] }], []), /nonzero/);
  assert.throws(() => validateTerraPatchGiInput([{ ...facingPatches[0]!, albedo: [1.1, 0, 0] }], []), /albedo/);
  assert.equal(packTerraPatchGiPatches(facingPatches).length, 32);
  assert.equal(packTerraPatchGiTriangles([blocker]).length, 12);
  assert.deepEqual(Array.from(packTerraPatchGiPatches(facingPatches).slice(0, 4)), [0, 0, 0, 1]);
  const sparsePatch = Array(1) as unknown as TerraDiffusePatch[];
  const sparseTriangle = Array(1) as unknown as TerraGiTriangle[];
  assert.throws(() => validateTerraPatchGiInput(sparsePatch, []), /sparse arrays are unsupported/);
  assert.throws(() => validateTerraPatchGiInput([facingPatches[0]!], sparseTriangle), /sparse arrays are unsupported/);
  assert.throws(() => packTerraPatchGiPatches(sparsePatch), /sparse arrays are unsupported/);
  assert.throws(() => packTerraPatchGiTriangles(sparseTriangle), /sparse arrays are unsupported/);
  assert.throws(
    () => evaluateTerraPointLightAtPatch(bouncePatch, { position: [0, 0, 1], intensity: [1, 1, 1] }, sparseTriangle),
    /sparse arrays are unsupported/,
  );
});

test('bounds an individual centroid view factor to one for close large patches', () => {
  const closePair = [
    { ...facingPatches[0]!, albedo: [0.5, 0.25, 1] as const },
    { ...facingPatches[1]!, center: [0, 0, 1] as const, area: 4 },
  ];
  assert.deepEqual(Array.from(solveTerraDiffusePatchGiCpu(closePair).slice(0, 3)), [1, 0.25, 0.5]);
});

test('point-light direct radiance changes with light position and both visibility segments block', () => {
  const intensity = [2, 1, 0.5] as const;
  const first = evaluateTerraPointLightAtPatch(bouncePatch, { position: [0, 0, 1], intensity });
  const second = evaluateTerraPointLightAtPatch(bouncePatch, { position: [0, 0, 0.5], intensity });
  assert.ok(second[0] > first[0] * 3.99 && second[0] < first[0] * 4.01);
  assert.throws(
    () => evaluateTerraPointLightAtPatch(
      bouncePatch,
      { position: [0, 0, 0.00011], intensity: [10000, 10000, 10000] },
    ),
    /direct point-light radiance.*exceeds the supported finite range/,
  );
  const firstBounce = { ...bouncePatch, radiance: first };
  const secondBounce = { ...bouncePatch, radiance: second };
  const firstTransfer = solveTerraDiffusePatchGiCpu([receiverPatch, firstBounce]);
  const secondTransfer = solveTerraDiffusePatchGiCpu([receiverPatch, secondBounce]);
  assert.ok(secondTransfer[0]! > firstTransfer[0]! * 3.99);
  assert.deepEqual(
    evaluateTerraPointLightAtPatch(bouncePatch, { position: [1, 0, 1], intensity }, [sourcePathBlocker]),
    [0, 0, 0],
  );
  assert.ok(evaluateTerraPointLightAtPatch(bouncePatch, { position: [0, 0, 0.5], intensity })[0] > 0);
  assert.deepEqual(
    Array.from(solveTerraDiffusePatchGiCpu([receiverPatch, secondBounce], [blocker]).slice(0, 3)),
    [0, 0, 0],
  );
});

test('uses world-distance endpoint tolerance and quantizes blockers to Float32', () => {
  const farReceiver: TerraDiffusePatch = {
    center: [0, 0, 0], area: 1, normal: [0, 0, 1], albedo: [1, 1, 1], radiance: [0, 0, 0],
  };
  const farSource: TerraDiffusePatch = {
    center: [0, 0, 10000], area: 1, normal: [0, 0, -1], albedo: [1, 1, 1], radiance: [1, 1, 1],
  };
  const nearEndpointBlocker: TerraGiTriangle = {
    a: [-1, -1, 0.05], b: [1, -1, 0.05], c: [0, 1, 0.05],
  };
  assert.deepEqual(
    Array.from(solveTerraDiffusePatchGiCpu([farReceiver, farSource], [nearEndpointBlocker])),
    [0, 0, 0, 0, 0, 0],
  );
  const rounded = validateTerraPatchGiInput([farReceiver], [{
    a: [-1, -1, 9999.9998], b: [1, -1, 9999.9998], c: [0, 1, 9999.9998],
  }]);
  assert.equal(rounded.triangles[0]!.a[2], Math.fround(9999.9998));
});

test('WGSL source keeps a compute entry point and avoids reserved target identifier', () => {
  assert.match(TERRA_PATCH_DIFFUSE_GI_WGSL, /@compute @workgroup_size\(64\)/);
  assert.match(TERRA_PATCH_DIFFUSE_GI_WGSL, /fn main\(/);
  assert.doesNotMatch(TERRA_PATCH_DIFFUSE_GI_WGSL, /\btarget\b/);
  assert.match(TERRA_PATCH_DIFFUSE_GI_WGSL, /fn segmentVisible\(origin: vec3<f32>, endpoint: vec3<f32>\)/);
  assert.match(TERRA_PATCH_DIFFUSE_GI_WGSL, /runtime storage-array lengths must be >= patchCount/);
  assert.match(TERRA_PATCH_DIFFUSE_GI_WGSL, />= triangleCount for triangles/);
  assert.match(TERRA_PATCH_DIFFUSE_GI_WGSL, />= patchCount for outputRadiance/);
});
