import assert from 'node:assert/strict';
import test from 'node:test';
import {
  planTerraGpuQualityPresets,
  type TerraGpuQualityLimits,
  type TerraGpuQualityRequest,
} from '../src/terra/gpu/gpu-quality-presets.ts';

const limits: TerraGpuQualityLimits = {
  maxTextureDimension2D: 8192,
  maxBufferSize: 256 * 1024 * 1024,
  maxStorageBufferBindingSize: 128 * 1024 * 1024,
  maxUniformBufferBindingSize: 64 * 1024,
  maxComputeWorkgroupsPerDimension: 65_535,
  maxStorageBuffersPerShaderStage: 8,
  maxSampledTexturesPerShaderStage: 16,
  maxStorageTexturesPerShaderStage: 4,
};

test('returns supported scaled presets without making a frame-rate choice', () => {
  const presets = planTerraGpuQualityPresets(
    { width: 1280, height: 720, patchCount: 12, triangleCount: 24 },
    limits,
  );
  assert.deepEqual(presets.map((preset) => [preset.id, preset.width, preset.height]), [
    ['low', 640, 360],
    ['medium', 960, 540],
    ['high', 1280, 720],
  ]);
  assert.equal(presets.every((preset) => preset.supported), true);
  assert.deepEqual(presets.map((preset) => preset.patchCapacity), [32, 64, 128]);
  assert.equal(presets[2]!.features.bufferSsao.supported, true);
  assert.equal(presets[2]!.features.textureBloom.supported, true);
});

test('minimum usable limits retain the low preset and report higher dispatch failures', () => {
  const presets = planTerraGpuQualityPresets(
    { width: 1024, height: 512, patchCount: 8, triangleCount: 16 },
    {
      maxTextureDimension2D: 1024,
      maxBufferSize: 8 * 1024 * 1024,
      maxStorageBufferBindingSize: 8 * 1024 * 1024,
      maxUniformBufferBindingSize: 160,
      maxComputeWorkgroupsPerDimension: 64,
      maxStorageBuffersPerShaderStage: 3,
      maxSampledTexturesPerShaderStage: 16,
      maxStorageTexturesPerShaderStage: 4,
    },
  );
  assert.equal(presets[0]!.supported, true);
  assert.equal(presets[1]!.features.bufferSsao.supported, false);
  assert.match(presets[1]!.features.bufferSsao.reasons.join('; '), /maxComputeWorkgroupsPerDimension/);
  assert.equal(presets[2]!.features.textureBloom.supported, true);
  assert.equal(presets[2]!.features.bufferSsao.supported, false);
});

test('low limits leave reasons for each unsupported feature', () => {
  const presets = planTerraGpuQualityPresets(
    { width: 4096, height: 2048, patchCount: 40, triangleCount: 90 },
    {
      ...limits,
      maxTextureDimension2D: 1024,
      maxBufferSize: 4096,
      maxStorageBufferBindingSize: 2048,
      maxUniformBufferBindingSize: 64,
      maxComputeWorkgroupsPerDimension: 8,
      maxStorageBuffersPerShaderStage: 2,
    },
  );
  assert.equal(presets[0]!.features.textureBloom.supported, false);
  assert.match(presets[0]!.features.textureBloom.reasons.join('; '), /maxTextureDimension2D/);
  assert.equal(presets[0]!.features.bufferSsao.supported, false);
  assert.match(presets[0]!.features.bufferSsao.reasons.join('; '), /maxBufferSize/);
  assert.match(presets[0]!.features.bufferSsao.reasons.join('; '), /three storage buffers/);
  assert.equal(presets[0]!.features.patchGi.supported, false);
  assert.match(presets[0]!.features.patchGi.reasons.join('; '), /preset capacity/);
  assert.ok(presets.every((preset) => preset.reasons.length > 0));
});

test('honors texture bloom 4M cap and SSAO hard pixel limit', () => {
  const presets = planTerraGpuQualityPresets(
    { width: 4096, height: 2048, patchCount: 1, triangleCount: 1 },
    limits,
  );
  assert.equal(presets[0]!.width * presets[0]!.height, 2_097_152);
  assert.equal(presets[0]!.features.textureBloom.supported, true);
  assert.equal(presets[0]!.features.bufferSsao.supported, true);
  assert.equal(presets[1]!.width * presets[1]!.height, 4_718_592);
  assert.match(presets[1]!.features.textureBloom.reasons.join('; '), /4,194,304-pixel cap/);
  assert.match(presets[1]!.features.bufferSsao.reasons.join('; '), /4,194,304-pixel cap/);
  assert.match(presets[2]!.features.textureBloom.reasons.join('; '), /4,194,304-pixel cap/);
});

test('reports hard patch and triangle ceilings instead of truncating scene inputs', () => {
  const presets = planTerraGpuQualityPresets(
    { width: 64, height: 64, patchCount: 129, triangleCount: 257 },
    limits,
  );
  for (const preset of presets) {
    assert.equal(preset.features.patchGi.supported, false);
    assert.match(preset.features.patchGi.reasons.join('; '), /hard limit 128/);
    assert.match(preset.features.patchGi.reasons.join('; '), /hard limit 256/);
  }
});

test('rejects invalid dimensions, counts, inconsistent scenes, and device limits', () => {
  assert.throws(() => planTerraGpuQualityPresets(
    { width: 0, height: 1, patchCount: 0, triangleCount: 0 }, limits,
  ), /width must be a positive safe integer/);
  assert.throws(() => planTerraGpuQualityPresets(
    { width: 1, height: 1, patchCount: -1, triangleCount: 0 }, limits,
  ), /patchCount must be a non-negative safe integer/);
  assert.throws(() => planTerraGpuQualityPresets(
    { width: 1, height: 1, patchCount: 2, triangleCount: 1 }, limits,
  ), /triangleCount cannot be smaller than patchCount/);
  assert.throws(() => planTerraGpuQualityPresets(
    { width: 1, height: 1, patchCount: 0, triangleCount: 0 },
    { ...limits, maxBufferSize: 0 },
  ), /maxBufferSize must be a positive safe integer/);
});

test('empty scene returns non-supported patch GI reason while image passes remain available', () => {
  const presets = planTerraGpuQualityPresets(
    { width: 320, height: 200, patchCount: 0, triangleCount: 0 },
    limits,
  );
  assert.equal(presets[0]!.features.textureBloom.supported, true);
  assert.equal(presets[0]!.features.bufferSsao.supported, true);
  assert.equal(presets[0]!.features.patchGi.supported, false);
  assert.match(presets[0]!.features.patchGi.reasons[0]!, /at least one patch/);
});

test('reports buffer and texture SSAO support from their own resource limits', () => {
  const [low] = planTerraGpuQualityPresets(
    { width: 16, height: 16, patchCount: 1, triangleCount: 1 },
    {
      ...limits,
      maxBufferSize: 4096,
      maxStorageBufferBindingSize: 512,
      maxStorageBuffersPerShaderStage: 2,
      maxUniformBufferBindingSize: 160,
    },
  );
  assert.equal(low!.features.bufferSsao.supported, false);
  assert.match(low!.features.bufferSsao.reasons.join('; '), /maxStorageBufferBindingSize/);
  assert.match(low!.features.bufferSsao.reasons.join('; '), /three storage buffers/);
  assert.equal(low!.features.textureSsao.supported, true);
});

test('texture SSAO reports texture dimension, texture-slot, uniform and dispatch limits', () => {
  const presets = planTerraGpuQualityPresets(
    { width: 1024, height: 512, patchCount: 1, triangleCount: 1 },
    {
      ...limits,
      maxTextureDimension2D: 512,
      maxUniformBufferBindingSize: 159,
      maxComputeWorkgroupsPerDimension: 32,
      maxSampledTexturesPerShaderStage: 1,
    },
  );
  const high = presets[2]!.features.textureSsao;
  assert.equal(high.supported, false);
  assert.match(high.reasons.join('; '), /maxTextureDimension2D/);
  assert.match(high.reasons.join('; '), /two sampled textures/);
  assert.match(high.reasons.join('; '), /maxUniformBufferBindingSize/);
  assert.match(high.reasons.join('; '), /maxComputeWorkgroupsPerDimension/);
});
