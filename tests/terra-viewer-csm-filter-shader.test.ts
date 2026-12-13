import assert from 'node:assert/strict';
import test from 'node:test';
import { terraViewerCsmShadowShader } from '../src/terra/viewer/lighting/viewer-csm-shader.ts';
import {
  createTerraViewerCsmPcfShader,
  createTerraViewerCsmPcfBlendShader,
  terraViewerCsmBox9ShadowShader,
  terraViewerCsmCross5ShadowShader,
} from '../src/terra/viewer/lighting/viewer-csm-filter-shader.ts';

test('box9 is the exact production CSM shader baseline and fallback', () => {
  assert.equal(terraViewerCsmBox9ShadowShader, terraViewerCsmShadowShader);
  assert.equal(createTerraViewerCsmPcfShader('box9'), terraViewerCsmShadowShader);
});

test('cross5 changes only the CSM PCF helper and preserves bindings, shader path and bias', () => {
  const baseline = terraViewerCsmShadowShader;
  const candidate = terraViewerCsmCross5ShadowShader;
  assert.notEqual(candidate, baseline);
  assert.ok(candidate.includes('terraCascadePcfCross5_0'));
  assert.ok(candidate.includes('@group(3) @binding(3) var terraCascadeCompare: sampler_comparison;'));
  assert.ok(candidate.includes('terraCascadedDirectionalShadow(viewDepth, splitFarDepths, clipPositions, 0.001)'));
  assert.ok(candidate.includes('linearRadiance = directionalDirect * visibility;'));
  assert.equal(
    createTerraViewerCsmPcfShader('cross5'),
    candidate,
  );
});

test('overlap source preserves hard shaders at fraction zero and only switches visibility routing when enabled', () => {
  assert.equal(createTerraViewerCsmPcfBlendShader('box9', 0), terraViewerCsmBox9ShadowShader);
  assert.equal(createTerraViewerCsmPcfBlendShader('cross5', 0), terraViewerCsmCross5ShadowShader);
  for (const pattern of ['box9', 'cross5'] as const) {
    const shader = createTerraViewerCsmPcfBlendShader(pattern, 0.5);
    assert.ok(shader.includes('TERRA_CSM_OVERLAP_FRACTION: f32 = 0.5'));
    assert.ok(shader.includes('terraCascadedDirectionalShadowBlended(viewDepth, splitFarDepths, clipPositions, 0.001)'));
    assert.ok(shader.includes('@group(3) @binding(3) var terraCascadeCompare: sampler_comparison;'));
    assert.ok(shader.includes('linearRadiance = directionalDirect * visibility;'));
    assert.ok(!shader.includes('terraCascadedDirectionalShadow(viewDepth, splitFarDepths, clipPositions, 0.001)'));
  }
  assert.throws(() => createTerraViewerCsmPcfBlendShader('box9', 0.5001), /overlap fraction/);
});

test('viewer candidate keeps hard split selection and normalized depth bias semantics', () => {
  for (const shader of [terraViewerCsmBox9ShadowShader, terraViewerCsmCross5ShadowShader]) {
    assert.match(shader, /viewDepth <= splitFarDepths\[0\]/);
    assert.match(shader, /viewDepth <= splitFarDepths\[1\]/);
    assert.match(shader, /if \(clip\.w <= 0\.0\)/);
  }
  assert.match(terraViewerCsmBox9ShadowShader, /ndc\.z - receiverBias/);
  assert.match(terraViewerCsmCross5ShadowShader, /receiverDepth - receiverBias/);
});
