import test from 'node:test';
import assert from 'node:assert/strict';
import { terraViewerShadowShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import { rendererShader } from '../src/terra/renderer/static/static-renderer-extension-pipelines.ts';
import { composeStaticRendererInstancedLodShader } from '../src/terra/renderer/static/static-renderer-instanced-lod-pipeline.ts';
import { withTerraViewerNormalOcclusionTextureUv } from '../src/terra/viewer/materials/viewer-normal-occlusion-texture-uv.ts';
import { withTerraStaticReceiverPlaneShadow } from '../src/terra/renderer/static/static-renderer-receiver-plane-shadow.ts';

test('receiver-plane correction composes before discard for regular and compact PBR shadow receivers', () => {
  const base = rendererShader(withTerraStaticReceiverPlaneShadow(terraViewerShadowShader));
  for (const shader of [base, withTerraViewerNormalOcclusionTextureUv(base), composeStaticRendererInstancedLodShader(true, base)]) {
    const derivative = shader.indexOf('let terraPlaneDx = dpdx(terraPlaneCoord)');
    assert.ok(derivative > shader.indexOf('fn fragmentMain('));
    assert.ok(derivative < shader.indexOf('discard;', derivative));
    assert.match(shader, /textureLoad\(terraShadowDepth, texel, 0\)/);
    assert.match(shader, /terraReceiverPlaneShadow\(shadowClip, 0\.001, terraPlaneDx, terraPlaneDy\)/);
    assert.match(shader, /return terraDirectionalShadow\(clip, receiverBias\)/);
  }
  assert.doesNotMatch(terraViewerShadowShader, /terraReceiverPlaneShadow/);
});

test('receiver-plane composer rejects a missing shader seam', () => {
  assert.throws(() => withTerraStaticReceiverPlaneShadow(''), /seams are missing/);
});
