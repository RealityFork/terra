import assert from 'node:assert/strict';
import test from 'node:test';
import { prepareGltfUnlitGpuMaterialInputs, evaluateGltfUnlitMaterial } from '../src/terra/gltf/materials/gltf-unlit-gpu-input.ts';
import {
  compositeTerraWeightedOit,
  estimateTerraWeightedOit,
  terraWeightedOitWeight,
  validateTerraWeightedOitConfig,
} from '../src/terra/materials/weighted-blended-oit.ts';

const limits = {
  maxTextureDimension2D: 8192,
  maxColorAttachments: 8,
  maxColorAttachmentBytesPerSample: 32,
  maxSampledTexturesPerShaderStage: 16,
  maxBindingsPerBindGroup: 8,
};

test('weighted OIT estimates two rgba16float targets and enforces device gates', () => {
  assert.deepEqual(estimateTerraWeightedOit({ width: 64, height: 32 }), {
    attachmentBytesPerPixel: 16,
    targetBytes: 32_768,
  });
  assert.equal(validateTerraWeightedOitConfig({
    width: 64, height: 32, outputFormat: 'rgba8unorm',
  }, limits).targetBytes, 32_768);
  assert.throws(() => validateTerraWeightedOitConfig({
    width: 4096, height: 4096, outputFormat: 'rgba8unorm',
  }, limits), /maxTargetBytes/);
  assert.equal(validateTerraWeightedOitConfig({
    width: 4096, height: 4096, outputFormat: 'rgba8unorm', maxTargetBytes: 256 * 1024 * 1024,
  }, limits).targetBytes, 256 * 1024 * 1024);
  assert.throws(() => validateTerraWeightedOitConfig({
    width: 1, height: 32, outputFormat: 'rgba8unorm',
  }, limits), /dimensions/);
  assert.throws(() => validateTerraWeightedOitConfig({
    width: 64, height: 32, outputFormat: 'rgba8unorm',
  }, { ...limits, maxColorAttachmentBytesPerSample: 8 }), /color attachment limits/);
  assert.throws(() => validateTerraWeightedOitConfig({
    width: 64, height: 32, outputFormat: 'rgba8unorm',
  }, { ...limits, maxColorAttachments: 1 }), /color attachment limits/);
  assert.throws(() => validateTerraWeightedOitConfig({
    width: 64, height: 32, outputFormat: 'rgba8unorm',
  }, { ...limits, maxBindingsPerBindGroup: 2 }), /binding limits/);
  assert.throws(() => validateTerraWeightedOitConfig({
    width: 64, height: 32, outputFormat: 'unknown-format' as GPUTextureFormat,
  }, limits), /core color-format subset/);
});

test('depth weights stay finite and bounded at and beyond clip-depth endpoints', () => {
  assert.ok(Math.abs(terraWeightedOitWeight(0) - 3.01) < 2e-6);
  assert.ok(Math.abs(terraWeightedOitWeight(1) - 0.01) < 2e-6);
  assert.ok(Math.abs(terraWeightedOitWeight(-5) - 3.01) < 2e-6);
  assert.ok(Math.abs(terraWeightedOitWeight(5) - 0.01) < 2e-6);
  assert.throws(() => terraWeightedOitWeight(Number.NaN), /finite/);
});

test('WBOIT resolve is draw-order independent within Float32 accumulation tolerance', () => {
  const opaque: [number, number, number, number] = [0.05, 0.1, 0.2, 1];
  const layers = [
    { color: [1, 0.1, 0.05] as const, alpha: 0.45, depth: 0.2 },
    { color: [0.05, 0.9, 0.15] as const, alpha: 0.6, depth: 0.8 },
    { color: [0.1, 0.2, 1] as const, alpha: 0.25, depth: 0.55 },
  ];
  const forward = compositeTerraWeightedOit(opaque, layers);
  const reverse = compositeTerraWeightedOit(opaque, [...layers].reverse());
  for (let channel = 0; channel < 4; channel += 1) {
    assert.ok(Math.abs(forward[channel]! - reverse[channel]!) < 2e-6,
      'channel ' + channel + ' depends on draw order: ' + forward[channel] + ' vs ' + reverse[channel]);
    assert.ok(Number.isFinite(forward[channel]!));
  }
  assert.ok(forward[0]! > opaque[0]! && forward[1]! > opaque[1]!);
  assert.notDeepEqual(forward.slice(0, 3), opaque.slice(0, 3));
});

test('mixed unlit/PBR BLEND alpha carries factor, sampled texture alpha, and normalized COLOR_0 into WBOIT', () => {
  const unlit = prepareGltfUnlitGpuMaterialInputs({
    sourceIndex: 1,
    baseColorFactor: [1, 0.14, 0.035, 0.68],
    baseColorTexture: { index: 0, texCoord: 0, colorSpace: 'srgb' },
    alphaMode: 'BLEND',
    alphaCutoff: 0.5,
    doubleSided: false,
  }, 1);
  const unlitResult = evaluateGltfUnlitMaterial(unlit, {
    baseColorTextureLinearRgba: [0.72, 0.86, 1, 153 / 255],
    vertexColor: [1, 0.92, 0.88, 0.8],
  });
  const pbrAlpha = Math.fround(Math.fround(0.55) * Math.fround(153 / 255) * Math.fround(0.85));
  const expectedUnlitAlpha = Math.fround(Math.fround(0.68) * Math.fround(153 / 255) * Math.fround(0.8));
  assert.equal(unlitResult.discarded, false);
  assert.ok(Math.abs(unlitResult.rgba[3] - expectedUnlitAlpha) < 1e-7);
  const layers = [
    { color: [unlitResult.rgba[0], unlitResult.rgba[1], unlitResult.rgba[2]] as const, alpha: unlitResult.rgba[3], depth: 0.4 },
    { color: [0.08, 0.25, 0.9] as const, alpha: pbrAlpha, depth: 0.6 },
  ];
  const forward = compositeTerraWeightedOit([0.015, 0.02, 0.03, 1], layers);
  const reverse = compositeTerraWeightedOit([0.015, 0.02, 0.03, 1], [...layers].reverse());
  for (let channel = 0; channel < 4; channel += 1) {
    assert.ok(Math.abs(forward[channel]! - reverse[channel]!) < 2e-6);
  }
  assert.equal(forward[3], 1);
});

test('WBOIT resolve handles an empty transparent layer list as identity and requires an opaque background', () => {
  assert.throws(() => compositeTerraWeightedOit([0.2, 0.4, 0.6, 0.5], []), /alpha exactly 1/);
  const actual = compositeTerraWeightedOit([0.2, 0.4, 0.6, 1], []);
  const expected = [0.2, 0.4, 0.6, 1];
  for (let channel = 0; channel < 4; channel += 1) {
    assert.ok(Math.abs(actual[channel]! - expected[channel]!) < 1e-6);
  }
});

test('WBOIT CPU oracle preserves finite HDR inputs and rejects invalid payloads', () => {
  const hdr = compositeTerraWeightedOit([0, 0, 0, 1], [
    { color: [4, 0.5, 0.25], alpha: 0.5, depth: 0.5 },
  ]);
  assert.ok(hdr[0] > 1);
  assert.throws(() => compositeTerraWeightedOit([0, 0, 0, 1], [
    { color: [1, 0, 0], alpha: 1.1, depth: 0.5 },
  ]), /nonnegative color and normalized alpha/);
  assert.throws(() => compositeTerraWeightedOit([0, 0, 0, 1], [
    { color: [1, Number.POSITIVE_INFINITY, 0], alpha: 0.5, depth: 0.5 },
  ]), /nonnegative color and normalized alpha/);
});
