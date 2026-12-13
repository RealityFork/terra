import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import {
  KHR_MATERIALS_EMISSIVE_STRENGTH,
  evaluateGltfEmissiveRadiance,
  resolveGltfEmissiveStrengthDescriptors,
} from '../src/terra/gltf/materials/gltf-emissive-strength.ts';
import { terraViewerShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import { buildViewerEmissiveStrengthFixtureGlb } from './support/terra/fixtures/viewer-emissive-strength-fixture.ts';
import { packViewerEmissiveFactor } from '../src/terra/viewer/materials/viewer-emissive-strength.ts';

test('viewer emissive-strength fixture is a static GLB with an sRGB emissive texture and parsed strength', () => {
  const bytes = buildViewerEmissiveStrengthFixtureGlb();
  const parsed = parseGLB(bytes);
  const strength = resolveGltfEmissiveStrengthDescriptors(parsed.json);
  const material = resolveGltfMaterialDescriptors(parsed.json, (parsed.json.textures as unknown[]).length, {
    emissiveStrengthHandling: 'external',
  }).materials[0]!;

  assert.equal(strength.materials[0]!.emissiveStrength, 4);
  assert.equal(material.textures.emissive?.index, 0);
  assert.equal(material.textures.emissive?.colorSpace, 'srgb');
  assert.ok((parsed.json.extensionsUsed as string[]).includes(KHR_MATERIALS_EMISSIVE_STRENGTH));
  assert.equal(parsed.json.animations, undefined);
  assert.equal(parsed.json.skins, undefined);
});

test('viewer shader multiplies linear emissive texture by finite f32 strength before HDR clamp', () => {
  assert.match(terraViewerShader, /material\.emissiveFactor\.a/);
  assert.match(terraViewerShader, /terraGltfEmissiveRadiance\(/);
  assert.ok(
    terraViewerShader.indexOf('terraGltfEmissiveRadiance(') <
      terraViewerShader.indexOf('clamp(linearRadiance + emissiveLinear'),
    'emissive strength is applied before the final HDR output clamp',
  );
  const packedEmissive = packViewerEmissiveFactor([0.8, 0.8, 0.8], 4);
  assert.deepEqual(Array.from(packedEmissive), [Math.fround(0.8), Math.fround(0.8), Math.fround(0.8), 4]);
  assert.throws(() => packViewerEmissiveFactor([0.8, 0.8, 0.8], Number.MAX_VALUE), /Float32 range/);
  const radiance = evaluateGltfEmissiveRadiance([0.8, 0.8, 0.8], [1, 0.5, 0], 4);
  assert.ok(Math.abs(radiance[0]! - 3.2) < 1e-6);
  assert.ok(Math.abs(radiance[1]! - 1.6) < 1e-6);
  assert.equal(radiance[2], 0);
  assert.ok(radiance[0]! > 1, 'the extension keeps emissive output in linear HDR');
});
