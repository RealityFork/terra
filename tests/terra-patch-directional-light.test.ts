import assert from 'node:assert/strict';
import test from 'node:test';
import {
  evaluateTerraDirectionalPatchLightCpu,
  TerraDirectionalPatchLightError,
  validateTerraDirectionalPatchLight,
} from '../src/terra/gi/patch/patch-directional-light.ts';
import type { TerraDiffusePatch, TerraGiTriangle } from '../src/terra/gi/patch/patch-diffuse-gi.ts';

const surfaces: TerraDiffusePatch[] = [
  { center: [0, 0, 0], area: 1, normal: [0, 0, 1], albedo: [0.5, 1, 0.25], radiance: [0, 0, 0] },
  { center: [2, 0, 0], area: 1, normal: [0, 0, -1], albedo: [1, 0.5, 0.25], radiance: [0, 0, 0] },
];
const light = { directionToLight: [0, 0, 4] as const, irradiance: [Math.PI, Math.PI / 2, Math.PI * 4] as const };
const blocker: TerraGiTriangle = { a: [-1, -1, 1], b: [1, -1, 1], c: [0, 1, 1] };

test('direct Lambert term uses normalized direction and linear irradiance', () => {
  const output = evaluateTerraDirectionalPatchLightCpu(surfaces, [], light);
  assert.equal(output.length, 6);
  assert.deepEqual(Array.from(output.slice(0, 3)), [0.5, 0.5, 1]);
  assert.deepEqual(Array.from(output.slice(3, 6)), [0, 0, 0], 'back-facing surfaces receive no direct term');
});

test('opaque blocker triangle rejects only rays that intersect its finite surface', () => {
  const output = evaluateTerraDirectionalPatchLightCpu(surfaces, [blocker], light);
  assert.deepEqual(Array.from(output.slice(0, 3)), [0, 0, 0], 'front-facing patch behind the blocker is occluded');
  assert.deepEqual(Array.from(output.slice(3, 6)), [0, 0, 0], 'back-facing patch remains unlit');
  const below = { a: [-1, -1, -2], b: [1, -1, -2], c: [0, 1, -2] };
  const visible = evaluateTerraDirectionalPatchLightCpu(surfaces.slice(0, 1), [below], light);
  assert.deepEqual(Array.from(visible), [0.5, 0.5, 1], 'triangle behind the surface does not block light');
});

test('angled normals use the normalized direction-to-light cosine', () => {
  const angledPatch: TerraDiffusePatch = {
    center: [0, 0, 0], area: 1, normal: [1, 1, 0], albedo: [0.5, 1, 0.25], radiance: [0, 0, 0],
  };
  const output = evaluateTerraDirectionalPatchLightCpu(
    [angledPatch],
    [],
    { directionToLight: [3, 3, 0], irradiance: [Math.PI, Math.PI / 2, Math.PI * 4] },
  );
  assert.deepEqual(Array.from(output), [0.5, 0.5, 1]);

  const oblique = evaluateTerraDirectionalPatchLightCpu(
    [angledPatch],
    [],
    { directionToLight: [1, 0, 0], irradiance: [Math.PI, Math.PI, Math.PI] },
  );
  assert.ok(Math.abs(oblique[0]! - 0.5 * Math.SQRT1_2) < 1e-7, 'perpendicular lighting is zero and 45 degree response is cosine weighted');
});

test('a blocker at the farthest allowed scene coordinates lies within the bounded ray, while the origin epsilon is honored', () => {
  const extremePatch: TerraDiffusePatch = {
    center: [-10_000, -10_000, -10_000], area: 1, normal: [1, 1, 1], albedo: [1, 1, 1], radiance: [0, 0, 0],
  };
  const extremeBlocker: TerraGiTriangle = {
    a: [10_000, 9_998, 9_999], b: [9_998, 10_000, 9_999], c: [9_999, 9_999, 10_000],
  };
  const extremeLight = { directionToLight: [1, 1, 1] as const, irradiance: [Math.PI, Math.PI, Math.PI] as const };
  assert.deepEqual(
    Array.from(evaluateTerraDirectionalPatchLightCpu([extremePatch], [extremeBlocker], extremeLight)),
    [0, 0, 0],
    'the maximum coordinate span is still less than the documented 40,000 ray bound',
  );
  assert.ok(
    evaluateTerraDirectionalPatchLightCpu([extremePatch], [], extremeLight)[0]! > 0,
    'the same extreme patch remains illuminated when unobstructed',
  );

  const nearOriginBlocker: TerraGiTriangle = {
    a: [-1, -1, 0.00015], b: [1, -1, 0.00015], c: [0, 1, 0.00015],
  };
  assert.ok(
    evaluateTerraDirectionalPatchLightCpu([surfaces[0]!], [nearOriginBlocker], light)[0]! > 0,
    'intersections within the 1e-4 post-offset origin exclusion remain visible by contract',
  );
});

test('directional light inputs reject invalid directions and irradiance', () => {
  assert.throws(() => validateTerraDirectionalPatchLight({
    directionToLight: [0, 0, 0], irradiance: [1, 1, 1],
  }), TerraDirectionalPatchLightError);
  assert.throws(() => validateTerraDirectionalPatchLight({
    directionToLight: [0, Number.NaN, 1], irradiance: [1, 1, 1],
  }), TerraDirectionalPatchLightError);
  assert.throws(() => validateTerraDirectionalPatchLight({
    directionToLight: [0, 0, 1], irradiance: [1, -1, 1],
  }), TerraDirectionalPatchLightError);
  assert.throws(() => validateTerraDirectionalPatchLight({
    directionToLight: [0, 0, 1], irradiance: [1, 10_001, 1],
  }), TerraDirectionalPatchLightError);
  assert.deepEqual(validateTerraDirectionalPatchLight(light).directionToLight, [0, 0, 1]);
});
