import assert from 'node:assert/strict';
import test from 'node:test';
import { equirectangularPixelDirection } from '../src/terra/lighting/environment/diffuse-ibl.ts';
import { convertRadianceStandardRgbToLinearSrgb } from '../src/terra/lighting/environment/radiance-color.ts';
import {
  TERRA_SPECULAR_IBL_COLOR_TRANSFORM_ID,
  rotateTerraSpecularReflectionForEnvironmentYaw,
  withTerraSpecularIbl,
} from '../src/terra/lighting/environment/specular-ibl-shader.ts';
import { terraViewerShader } from '../src/terra/viewer/materials/viewer-shader.ts';

type Rgb = readonly [number, number, number];

function close(actual: number, expected: number, tolerance = 2e-6): void {
  assert.ok(
    Math.abs(actual - expected) <= tolerance * Math.max(1, Math.abs(expected)),
    'expected ' + actual + ' to be within ' + tolerance + ' of ' + expected,
  );
}

function wgslRadianceToLinearSrgb(rgb: Rgb): [number, number, number] {
  const source = withTerraSpecularIbl(terraViewerShader);
  const body = source.match(/fn terraRadianceStandardRgbToLinearSrgb\(radiance: vec3<f32>\) -> vec3<f32> \{([\s\S]*?)\n\}/)?.[1];
  assert.ok(body, 'composed WGSL contains the color transform');

  const dotRows = [...body.matchAll(/dot\(vec3<f32>\(([^)]+)\), radiance\)/g)];
  assert.equal(dotRows.length, 2, 'WGSL keeps both mixed-channel dot products');
  const redRow = dotRows[0]![1]!.split(',').map(Number);
  const blueRow = dotRows[1]![1]!.split(',').map(Number);
  const greenScale = Number(body.match(/([\d.eE+-]+) \* radiance\.y/)?.[1]);
  assert.equal(redRow.length, 3);
  assert.equal(blueRow.length, 3);
  assert.ok(Number.isFinite(greenScale));

  return [
    redRow[0]! * rgb[0] + redRow[1]! * rgb[1] + redRow[2]! * rgb[2],
    greenScale * rgb[1],
    blueRow[0]! * rgb[0] + blueRow[1]! * rgb[1] + blueRow[2]! * rgb[2],
  ];
}

test('WGSL specular conversion matches the unclamped Radiance-to-linear-sRGB CPU matrix', () => {
  assert.equal(
    TERRA_SPECULAR_IBL_COLOR_TRANSFORM_ID,
    'radiance-standard-rgb-to-linear-srgb-preserve-xyz-no-adaptation-v1',
  );

  const samples: Rgb[] = [
    [0, 1, 0],       // out of sRGB gamut: signed red must survive
    [4.25, 0.125, 2.5], // HDR remains above one before the output clamp
    [0.75, 0.5, 0.25],
  ];
  for (const rgb of samples) {
    const expected = convertRadianceStandardRgbToLinearSrgb(rgb);
    const actual = wgslRadianceToLinearSrgb(rgb);
    for (let channel = 0; channel < 3; channel += 1) close(actual[channel]!, expected[channel]!);
  }

  const green = wgslRadianceToLinearSrgb([0, 1, 0]);
  assert.ok(green[0] < 0, 'out-of-gamut red remains signed through the WGSL transform');
  const hdr = wgslRadianceToLinearSrgb([4.25, 0.125, 2.5]);
  assert.ok(hdr.some((value) => value > 1), 'HDR values are not clipped during environment conversion');

  const shader = withTerraSpecularIbl(terraViewerShader);
  assert.match(shader, /let environment = terraRadianceStandardRgbToLinearSrgb\(environmentRadiance\);/);
  assert.match(shader, /linearRadiance \+= terraEvaluateSpecularIbl/);
  assert.doesNotMatch(shader, /return max\(environment|let environment = max\(/);
  assert.ok(
    shader.indexOf('linearRadiance += terraEvaluateSpecularIbl') < shader.indexOf('let linearColor = clamp'),
    'gamut/HDR clipping is deferred to the final color clamp',
  );
});

test('radiance-space filtering and the signed linear color matrix commute within f32 tolerance', () => {
  const radianceSamples: Rgb[] = [
    [0, 1, 0],
    [0.1, 0, 0],
    [0, 0, 0.1],
  ];
  const weights = [0.9, 0.05, 0.05];
  const filtered: [number, number, number] = [0, 0, 0];
  const filteredConverted: [number, number, number] = [0, 0, 0];

  radianceSamples.forEach((sample, sampleIndex) => {
    const converted = wgslRadianceToLinearSrgb(sample);
    for (let channel = 0; channel < 3; channel += 1) {
      filtered[channel] += sample[channel]! * weights[sampleIndex]!;
      filteredConverted[channel] += converted[channel]! * weights[sampleIndex]!;
    }
  });

  const convertAfterFilter = wgslRadianceToLinearSrgb(filtered);
  for (let channel = 0; channel < 3; channel += 1) {
    close(convertAfterFilter[channel]!, filteredConverted[channel]!, 3e-6);
  }
  assert.ok(filteredConverted[0] < 0, 'positive weighted filtering does not justify an early gamut clamp');
});

test('diffuse +yaw content rotation and specular inverse lookup share one environment orientation', () => {
  const width = 16;
  const height = 8;
  const column = 11;
  const row = 3;
  const yaw = 0.73;
  const unrotatedDirection = equirectangularPixelDirection(column, row, width, height, 0);
  const diffuseDirection = equirectangularPixelDirection(column, row, width, height, yaw);
  const inverseSpecularLookup = rotateTerraSpecularReflectionForEnvironmentYaw(diffuseDirection, yaw);

  for (let axis = 0; axis < 3; axis += 1) close(inverseSpecularLookup[axis]!, unrotatedDirection[axis]!, 1e-12);

  const shader = withTerraSpecularIbl(terraViewerShader);
  assert.match(shader, /let inverseYaw = -environmentYaw;/);
  assert.match(shader, /cosine \* direction\.x \+ sine \* direction\.z/);
  assert.match(shader, /-sine \* direction\.x \+ cosine \* direction\.z/);
});
