import assert from 'node:assert/strict';
import test from 'node:test';
import { cascadedDirectionalShadowWgsl, TERRA_CSM_GPU_MAX_CASCADES } from '../src/terra/lighting/shadows/cascaded-shadow-gpu.ts';
import { createCascadedDirectionalShadowPcfWgsl } from '../src/terra/lighting/shadows/cascaded-shadow-filter.ts';

for (const cascadeCount of [1, 2, 3, TERRA_CSM_GPU_MAX_CASCADES]) {
  test('drop-in layout and selection ABI for ' + cascadeCount + ' cascades', () => {
    const source = createCascadedDirectionalShadowPcfWgsl(cascadeCount, 'box9');
    for (let index = 0; index < cascadeCount; index += 1) {
      assert.ok(source.includes('@group(0) @binding(' + index + ') var terraCascadeDepth' + index + ': texture_depth_2d;'));
      assert.ok(source.includes('clipPositions[' + index + ']'));
    }
    assert.ok(source.includes('@group(0) @binding(' + cascadeCount + ') var terraCascadeCompare: sampler_comparison;'));
    assert.ok(source.includes('fn terraCascadedDirectionalShadow('));
    if (cascadeCount > 1) assert.ok(source.includes('viewDepth <= splitFarDepths['));
    assert.ok(source.includes('receiverBias: f32'));
    assert.ok(source.includes('terraCascadePcfBox9_0'));
  });
}

test('adapter preserves current CSM coordinate conversion, outside-lit behavior, and bias semantics', () => {
  const adapted = createCascadedDirectionalShadowPcfWgsl(3, 'cross5');
  const baseline = cascadedDirectionalShadowWgsl(3);
  assert.match(adapted, /if \(clip\.w <= 0\.0\) \{ return 1\.0; \}/);
  assert.match(adapted, /0\.5 - ndc\.y \* 0\.5/);
  assert.match(adapted, /ndc\.z < 0\.0 \|\| ndc\.z > 1\.0/);
  assert.match(adapted, /receiverDepth - receiverBias/);
  assert.match(adapted, /terraCascadePcfCross5_0/);
  assert.match(adapted, /return terraCascadePcfCross5_2/);
  assert.match(baseline, /ndc\.z - receiverBias/);
});

test('rejects unsupported cascade counts and pattern names', () => {
  assert.throws(() => createCascadedDirectionalShadowPcfWgsl(0, 'cross5'), /cascadeCount/);
  assert.throws(() => createCascadedDirectionalShadowPcfWgsl(TERRA_CSM_GPU_MAX_CASCADES + 1, 'box9'), /cascadeCount/);
  assert.throws(() => createCascadedDirectionalShadowPcfWgsl(2, 'tent' as never), /PCF pattern/);
});
