import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';
import { resolveGltfUnlitMaterialDescriptors } from '../src/terra/gltf/materials/gltf-unlit-materials.ts';
import {
  prepareGltfMaterialDrawPlan,
} from '../src/terra/gltf/materials/gltf-material-pipeline.ts';
import { prepareGltfMaterialCsmPlan } from '../src/terra/gltf/lighting/gltf-material-csm-plan.ts';
import {
  createGltfUnlitCsmCompatibleShader,
  withGltfPbrMaskCsmReceiver,
} from '../src/terra/gltf/lighting/gltf-material-csm-shader.ts';
import { terraViewerShadowShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import { createGltfMixedMaterialPipelineGpuFixtureGlb } from './terra-gltf-unlit-material-gpu.browser.ts';

test('real mixed GLB receives explicit PBR/unlit CSM policy with MASK and double-sided coverage retained', () => {
  const glb = createGltfMixedMaterialPipelineGpuFixtureGlb([1, 2]);
  const parsed = parseGLB(glb);
  const document = parsed.json as Record<string, unknown>;
  const staticScene = parseStaticGLB(glb, {
    sceneHandling: 'external',
    textureHandling: 'external',
    unlitHandling: 'external',
  });
  const descriptors = resolveGltfUnlitMaterialDescriptors(document);
  const materialDraws = prepareGltfMaterialDrawPlan(document, staticScene, descriptors);
  const csm = prepareGltfMaterialCsmPlan(materialDraws, { maskCasterReady: true });

  assert.equal(csm.canSubmitCsmFrame, true);
  assert.deepEqual(csm.draws.slice(0, 4).map(draw => [
    draw.receiver, draw.caster, draw.cullMode, draw.pipelineKey,
  ]), [
    ['unlit', 'mask', 'none', 'unlit:MASK:double'],
    ['pbr-mask-shadow', 'mask', 'none', 'pbr:MASK:double'],
    ['pbr-shadow', 'opaque', 'back', 'pbr:OPAQUE:single'],
    ['unlit', 'none', 'none', 'unlit:BLEND:double'],
  ]);
});

test('missing MASK caster encoding blocks CSM instead of silently omitting alpha silhouettes', () => {
  const glb = createGltfMixedMaterialPipelineGpuFixtureGlb([1, 2]);
  const parsed = parseGLB(glb);
  const document = parsed.json as Record<string, unknown>;
  const staticScene = parseStaticGLB(glb, {
    sceneHandling: 'external',
    textureHandling: 'external',
    unlitHandling: 'external',
  });
  const draws = prepareGltfMaterialDrawPlan(
    document,
    staticScene,
    resolveGltfUnlitMaterialDescriptors(document),
  );
  const csm = prepareGltfMaterialCsmPlan(draws, { maskCasterReady: false });
  assert.equal(csm.canSubmitCsmFrame, false);
  assert.match(csm.fallbackReason ?? '', /MASK casters but no ready alpha-tested MASK depth encoder/);
  assert.equal(csm.draws[0]!.caster, 'mask');
  assert.equal(csm.draws[1]!.caster, 'mask');
});

test('production CSM shader variants retain MASK cutoff, cast alpha coverage, and keep unlit independent', () => {
  const pbrMask = withGltfPbrMaskCsmReceiver();
  assert.match(pbrMask, /alpha < material\.alpha\.y/);
  assert.match(pbrMask, /if \(material\.alpha\.x < 1\.5\) \{/);
  const unlit = createGltfUnlitCsmCompatibleShader();
  const fragment = unlit.slice(unlit.indexOf('@fragment\nfn fragmentMain('));
  assert.match(fragment, /alpha < material\.alpha\.y/);
  assert.match(fragment, /baseColorLinear = material\.baseColorFactor\.rgb \* sampledBaseColor\.rgb \* input\.color\.rgb/);
  assert.doesNotMatch(fragment, /terraDirectionalShadow\(/);
  assert.doesNotMatch(fragment, /terraPbrDirectLighting\(/);
  assert.ok(terraViewerShadowShader.includes('terraDirectionalShadow('));
});
