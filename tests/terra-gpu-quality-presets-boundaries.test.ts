import assert from 'node:assert/strict';
import test from 'node:test';
import { planTerraGpuQualityPresets, type TerraGpuQualityLimits } from '../src/terra/gpu/gpu-quality-presets.ts';

const capableLimits: TerraGpuQualityLimits = {
  maxTextureDimension2D: 8192,
  maxBufferSize: 256 * 1024 * 1024,
  maxStorageBufferBindingSize: 128 * 1024 * 1024,
  maxUniformBufferBindingSize: 64 * 1024,
  maxComputeWorkgroupsPerDimension: 65_535,
  maxStorageBuffersPerShaderStage: 8,
  maxSampledTexturesPerShaderStage: 16,
  maxStorageTexturesPerShaderStage: 4,
};

test('scaled frame sizes round odd dimensions upward and keep every candidate at least one pixel', () => {
  const presets = planTerraGpuQualityPresets(
    { width: 5, height: 3, patchCount: 1, triangleCount: 1 },
    capableLimits,
  );
  assert.deepEqual(presets.map(({ width, height }) => [width, height]), [[3, 2], [4, 3], [5, 3]]);
  assert.ok(presets.every((preset) => preset.features.textureBloom.supported && preset.features.bufferSsao.supported));
  const tiny = planTerraGpuQualityPresets(
    { width: 1, height: 1, patchCount: 1, triangleCount: 1 },
    capableLimits,
  );
  assert.deepEqual(tiny.map(({ width, height }) => [width, height]), [[1, 1], [1, 1], [1, 1]]);
});

test('device texture soft cap is evaluated against each scaled odd frame size', () => {
  const presets = planTerraGpuQualityPresets(
    { width: 1001, height: 601, patchCount: 1, triangleCount: 1 },
    {
      ...capableLimits,
      maxTextureDimension2D: 501,
      maxBufferSize: 8 * 1024 * 1024,
      maxStorageBufferBindingSize: 8 * 1024 * 1024,
      maxComputeWorkgroupsPerDimension: 64,
    },
  );
  assert.deepEqual(presets.map(({ width, height }) => [width, height]), [[501, 301], [751, 451], [1001, 601]]);
  assert.equal(presets[0]!.features.textureBloom.supported, true);
  assert.equal(presets[0]!.features.bufferSsao.supported, true);
  for (const preset of presets.slice(1)) {
    assert.equal(preset.features.textureBloom.supported, false);
    assert.match(preset.features.textureBloom.reasons.join('; '), /maxTextureDimension2D/);
    assert.equal(preset.features.bufferSsao.supported, false);
    assert.match(preset.features.bufferSsao.reasons.join('; '), /maxComputeWorkgroupsPerDimension/);
  }
});
