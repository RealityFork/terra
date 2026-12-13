import assert from 'node:assert/strict';
import test from 'node:test';
import { terraViewerShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import { packViewerBaseColorUvTransform } from '../src/terra/viewer/materials/viewer-base-color-uv.ts';

function applyPacked(rows: Float32Array, uv: readonly [number, number]): [number, number] {
  return [
    rows[0]! * uv[0] + rows[1]! * uv[1] + rows[2]!,
    rows[4]! * uv[0] + rows[5]! * uv[1] + rows[6]!,
  ];
}

test('base-color UV rows encode scale, counter-clockwise rotation, and offset', () => {
  const packed = packViewerBaseColorUvTransform({
    offset: [0.25, -0.5],
    rotation: Math.PI / 2,
    scale: [2, 3],
    texCoord: 0,
  });
  const result = applyPacked(packed, [0.2, 0.4]);
  assert.ok(Math.abs(result[0] - (-0.95)) < 1e-6);
  assert.ok(Math.abs(result[1] - (-0.1)) < 1e-6);
  assert.deepEqual(Array.from(packViewerBaseColorUvTransform()), [1, 0, 0, 0, 0, 1, 0, 0]);
});

test('base-color UV rows reject other UV sets and non-Float32 values', () => {
  assert.throws(() => packViewerBaseColorUvTransform({
    offset: [0, 0], rotation: 0, scale: [1, 1], texCoord: 1,
  }), /TEXCOORD_0 only/);
  assert.throws(() => packViewerBaseColorUvTransform({
    offset: [0, 0], rotation: 0, scale: [1e100, 1], texCoord: 0,
  }), /Float32/);
});

test('viewer WGSL applies independent baseColor, MR, and emissive TEXCOORD_0 UV rows', () => {
  assert.match(terraViewerShader, /baseColorUvRow0: vec4<f32>/);
  assert.match(terraViewerShader, /baseColorUvRow1: vec4<f32>/);
  assert.match(terraViewerShader, /textureSample\(baseColorTexture, baseColorSampler, baseColorUv\)/);
  assert.match(terraViewerShader, /metallicRoughnessUvRow0: vec4<f32>/);
  assert.match(terraViewerShader, /metallicRoughnessUvRow1: vec4<f32>/);
  assert.match(terraViewerShader, /textureSample\(metallicRoughnessTexture, metallicRoughnessSampler, metallicRoughnessUv\)/);
  assert.match(terraViewerShader, /textureSample\(normalTexture, normalSampler, input\.uv\)/);
  assert.match(terraViewerShader, /textureSample\(occlusionTexture, occlusionSampler, input\.uv\)/);
  assert.match(terraViewerShader, /emissiveUvRow0: vec4<f32>/);
  assert.match(terraViewerShader, /emissiveUvRow1: vec4<f32>/);
  assert.match(terraViewerShader, /textureSample\(emissiveTexture, emissiveSampler, emissiveUv\)/);
});
