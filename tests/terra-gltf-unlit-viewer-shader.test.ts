import assert from 'node:assert/strict';
import test from 'node:test';
import { terraViewerShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import {
  GltfUnlitViewerShaderError,
  withGltfUnlitViewerShader,
} from '../src/terra/gltf/materials/gltf-unlit-viewer-shader.ts';

test('production viewer shader variant keeps GLB alpha coverage and baseColor × texture × COLOR_0', () => {
  const shader = withGltfUnlitViewerShader(terraViewerShader);
  const fragment = shader.slice(shader.indexOf('@fragment\nfn fragmentMain('));
  assert.match(fragment, /let alpha = material\.baseColorFactor\.a \* sampledBaseColor\.a \* input\.color\.a;/);
  assert.match(fragment, /alpha < material\.alpha\.y/);
  assert.match(fragment, /let baseColorLinear = material\.baseColorFactor\.rgb \* sampledBaseColor\.rgb \* input\.color\.rgb;/);
  assert.match(fragment, /let outputAlpha = select\(1\.0, alpha, material\.alpha\.x > 1\.5\);/);
  assert.doesNotMatch(fragment, /terraPbrDirectLighting\(/);
  assert.doesNotMatch(fragment, /terraGltfEmissiveRadiance\(/);
  assert.doesNotMatch(fragment, /textureSample\(normalTexture/);
});

test('production unlit variant rejects source shader drift instead of returning a partial shader', () => {
  assert.throws(
    () => withGltfUnlitViewerShader('@fragment fn fragmentMain() {}'),
    GltfUnlitViewerShaderError,
  );
});
