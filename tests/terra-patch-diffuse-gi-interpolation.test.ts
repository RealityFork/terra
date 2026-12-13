import assert from 'node:assert/strict';
import test from 'node:test';
import {
  interpolateTerraPatchGiSurfaceSamplesCpu,
  TerraPatchGiInterpolationError,
  type TerraPatchGiSurfaceSample,
} from '../src/terra/gi/patch/patch-diffuse-gi-interpolation.ts';
import {
  solveTerraDiffusePatchGiCpu,
  type TerraDiffusePatch,
  type TerraGiTriangle,
} from '../src/terra/gi/patch/patch-diffuse-gi.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { createViewerPatchGiEmissiveSampleGlb } from './support/terra/viewer/viewer-patch-gi-emissive-sample.ts';
import { prepareViewerPatchGiScene } from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';

function patch(
  center: readonly [number, number, number],
  radiance: readonly [number, number, number],
  normal: readonly [number, number, number] = [0, 0, 1],
): TerraDiffusePatch {
  return { center, area: 1, normal, albedo: [1, 1, 1], radiance };
}

function weightedExpected(
  distances: readonly number[],
  radiance: readonly (readonly [number, number, number])[],
  radius: number,
): [number, number, number] {
  const weights = distances.map(distance => Math.max(0, 1 - distance * distance / radius / radius));
  const total = weights.reduce((sum, value) => sum + value, 0);
  return [0, 1, 2].map(channel =>
    weights.reduce((sum, weight, index) => sum + weight * radiance[index]![channel]!, 0) / total,
  ) as [number, number, number];
}

const blocker: TerraGiTriangle[] = [
  { a: [0, -2, -2], b: [0, 2, -2], c: [0, 2, 2] },
  { a: [0, -2, -2], b: [0, 2, 2], c: [0, -2, 2] },
];

test('interpolates nearby patch values with compact distance and normal weighting', () => {
  const patches = [
    patch([0, 0, 0], [2, 4, 6]),
    patch([1, 0, 0], [8, 10, 12]),
  ];
  const samples: TerraPatchGiSurfaceSample[] = [{ position: [0, 0, 0.2], normal: [0, 0, 1] }];
  const actual = interpolateTerraPatchGiSurfaceSamplesCpu(
    samples, patches, new Float32Array([2, 4, 6, 8, 10, 12]),
    { radius: 2, minNormalDot: 0.5 },
  );
  const expected = weightedExpected([0.2, Math.sqrt(1.04)], [[2, 4, 6], [8, 10, 12]], 2);
  for (let channel = 0; channel < 3; channel += 1) {
    assert.ok(Math.abs(actual[channel]! - expected[channel]!) < 2e-6);
  }

  const wrongNormal = [
    patches[0]!,
    patch([0.1, 0, 0], [100, 100, 100], [0, 1, 0]),
  ];
  const gated = interpolateTerraPatchGiSurfaceSamplesCpu(
    [{ position: [0, 0, 0.2], normal: [0, 0, 1] }],
    wrongNormal,
    new Float32Array([2, 2, 2, 100, 100, 100]),
    { radius: 1, minNormalDot: 0.8 },
  );
  assert.deepEqual([...gated], [2, 2, 2]);
});

test('CPU interpolation uses Float32 distance arithmetic at a radius edge', () => {
  const patches = [
    patch([0.5, 0, 0], [1, 1, 1]),
    patch([1, 0, 0], [10_000, 10_000, 10_000]),
  ];
  const result = interpolateTerraPatchGiSurfaceSamplesCpu(
    [{ position: [1e-8, 0, 0], normal: [0, 0, 1] }],
    patches,
    new Float32Array([1, 1, 1, 10_000, 10_000, 10_000]),
    { radius: 1, minNormalDot: 0 },
  );
  assert.deepEqual([...result], [1, 1, 1], 'Float32 subtraction rounds the far distance to exactly the radius');
});

test('blocker visibility prevents interpolation across a surface boundary', () => {
  const patches = [
    patch([-0.25, 0, 0], [2, 2, 2]),
    patch([0.25, 0, 0], [20, 20, 20]),
  ];
  const samples = [{ position: [-0.4, 0, 0], normal: [0, 0, 1] }] as const;
  const radiance = new Float32Array([2, 2, 2, 20, 20, 20]);
  const withWall = interpolateTerraPatchGiSurfaceSamplesCpu(
    samples, patches, radiance, { radius: 1, minNormalDot: 0.8 }, blocker,
  );
  const withoutWall = interpolateTerraPatchGiSurfaceSamplesCpu(
    samples, patches, radiance, { radius: 1, minNormalDot: 0.8 },
  );
  assert.deepEqual([...withWall], [2, 2, 2]);
  assert.ok(withoutWall[0]! > withWall[0]! + 1);
});

test('no emitters, all-zero radiance and missing donors return exact black', () => {
  const patches = [patch([0, 0, 0], [0, 0, 0]), patch([0.5, 0, 0], [0, 0, 0])];
  const sample = [{ position: [0.1, 0, 0.2], normal: [0, 0, 1] }] as const;
  const zero = interpolateTerraPatchGiSurfaceSamplesCpu(
    sample, patches, new Float32Array(6), { radius: 2 },
  );
  assert.deepEqual([...zero], [0, 0, 0]);

  const hidden = interpolateTerraPatchGiSurfaceSamplesCpu(
    sample,
    [patches[0]!, patch([0.5, 0, 0], [0, 0, 0])],
    new Float32Array([5, 5, 5, Number.NaN, Number.NaN, Number.NaN]),
    { radius: 2 },
    [],
    new Uint8Array([0, 0]),
  );
  assert.deepEqual([...hidden], [0, 0, 0]);
});

test('real emissive GLB adapter and one-bounce output produce finite surface samples; zero-source replay stays black', () => {
  const parsed = parseStaticSceneGLB(
    createViewerPatchGiEmissiveSampleGlb(),
    undefined,
    { emissiveStrengthHandling: 'external' },
  );
  const prepared = prepareViewerPatchGiScene(parsed);
  const bounced = solveTerraDiffusePatchGiCpu(prepared.patches, prepared.blockerTriangles);
  const positivePatch = prepared.patches.findIndex((_, index) =>
    bounced[index * 3]! > 0 || bounced[index * 3 + 1]! > 0 || bounced[index * 3 + 2]! > 0);
  assert.ok(positivePatch >= 0, 'real GLB fixture must have a nonzero one-bounce receiver');

  const triangle = prepared.blockerTriangles[positivePatch]!;
  const normal = prepared.patches[positivePatch]!.normal;
  const position: [number, number, number] = [
    Math.fround(triangle.a[0] * 0.2 + triangle.b[0] * 0.3 + triangle.c[0] * 0.5 + normal[0] * 0.05),
    Math.fround(triangle.a[1] * 0.2 + triangle.b[1] * 0.3 + triangle.c[1] * 0.5 + normal[1] * 0.05),
    Math.fround(triangle.a[2] * 0.2 + triangle.b[2] * 0.3 + triangle.c[2] * 0.5 + normal[2] * 0.05),
  ];
  const interpolated = interpolateTerraPatchGiSurfaceSamplesCpu(
    [{ position, normal }],
    prepared.patches,
    bounced,
    { radius: 100, minNormalDot: 0.5 },
    prepared.blockerTriangles,
  );
  assert.ok(interpolated.some(value => value > 0));
  assert.ok([...interpolated].every(Number.isFinite));

  const noSourcePatches = prepared.patches.map(item => ({ ...item, radiance: [0, 0, 0] as const }));
  const noSourceBounce = solveTerraDiffusePatchGiCpu(noSourcePatches, prepared.blockerTriangles);
  const noSourceResult = interpolateTerraPatchGiSurfaceSamplesCpu(
    [{ position, normal }],
    noSourcePatches,
    noSourceBounce,
    { radius: 100, minNormalDot: 0.5 },
    prepared.blockerTriangles,
  );
  assert.deepEqual([...noSourceResult], [0, 0, 0]);
});

test('rejects unsupported sample shapes, non-finite radiance and work outside caps', () => {
  const patches = [patch([0, 0, 0], [1, 1, 1])];
  assert.throws(
    () => interpolateTerraPatchGiSurfaceSamplesCpu(
      [{ position: [0, 0, 0], normal: [0, 0, 0] }],
      patches, new Float32Array([1, 1, 1]), { radius: 1 },
    ),
    TerraPatchGiInterpolationError,
  );
  assert.throws(
    () => interpolateTerraPatchGiSurfaceSamplesCpu(
      [{ position: [0, 0, 0], normal: [0, 0, 1] }],
      patches, new Float32Array([Number.NaN, 0, 0]), { radius: 1 },
    ),
    /finite/,
  );
  const tooMany = Array.from({ length: 129 }, () => ({ position: [0, 0, 0] as const, normal: [0, 0, 1] as const }));
  assert.throws(
    () => interpolateTerraPatchGiSurfaceSamplesCpu(
      tooMany, patches, new Float32Array([1, 1, 1]), { radius: 1 },
    ),
    /surface sample count/,
  );
});
