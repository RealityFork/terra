import assert from 'node:assert/strict';
import test from 'node:test';
import {
  composeTerraGltfPunctualPbrCsmShader,
  prepareTerraPunctualCsmShadowUniform,
  terraPunctualCsmAdditionalBindingEntries,
} from '../src/terra/gltf/lighting/gltf-punctual-csm.ts';

function csmInput() {
  return {
    view: Array.from({ length: 16 }, (_unused, index) => index + 1),
    splitFarDepths: [101, 102, 103],
    lightViewProjections: Array.from({ length: 3 }, (_unused, cascade) =>
      Array.from({ length: 16 }, (_value, index) => 1000 * (cascade + 1) + index)),
  };
}

test('punctual CSM WGSL key fields align with the packed 336-byte viewer CSM uniform', () => {
  const shader = composeTerraGltfPunctualPbrCsmShader(3);
  const declaration = shader.match(/struct TerraPunctualCsmUniforms \{([\s\S]*?)\n\}/)?.[1];
  assert.ok(declaration, 'composed shader declares TerraPunctualCsmUniforms');
  assert.match(declaration, /view:\s*mat4x4<f32>/);
  assert.match(declaration, /splitFarDepths:\s*vec4<f32>/);
  assert.match(declaration, /lightViewProjections:\s*array<mat4x4<f32>,\s*3>/,
    'three packed matrices occupy bytes 80..271');
  assert.match(declaration, /frameKey:\s*vec4<u32>/,
    'scene/frame keys start at byte 272, immediately after the third matrix');
  assert.match(declaration, /padding:\s*array<vec4<f32>,\s*3>/,
    'the explicit tail padding retains the viewer 336-byte uniform ABI');
  assert.doesNotMatch(declaration, /lightViewProjections:\s*array<mat4x4<f32>,\s*4>/);

  const bytes = prepareTerraPunctualCsmShadowUniform(csmInput(), 0x12345678, 0x87654321);
  assert.equal(bytes.byteLength, 336);
  for (const cascadeCount of [1, 2, 4]) {
    assert.throws(() => composeTerraGltfPunctualPbrCsmShader(cascadeCount), /exactly 3/,
      'punctual CSM shader composition must match the fixed three-matrix uniform ABI');
    assert.throws(() => terraPunctualCsmAdditionalBindingEntries(cascadeCount), /exactly 3/,
      'punctual CSM receiver bindings must match the fixed three-matrix uniform ABI');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let index = 0; index < 16; index += 1) {
    assert.equal(view.getFloat32(index * 4, true), index + 1, 'view matrix byte offset ' + index * 4);
  }
  assert.deepEqual(
    [view.getFloat32(64, true), view.getFloat32(68, true), view.getFloat32(72, true), view.getFloat32(76, true)],
    [101, 102, 103, 0],
  );
  for (let cascade = 0; cascade < 3; cascade += 1) {
    const start = 80 + cascade * 64;
    for (let index = 0; index < 16; index += 1) {
      assert.equal(view.getFloat32(start + index * 4, true), 1000 * (cascade + 1) + index);
    }
  }
  assert.equal(view.getUint32(272, true), 0x12345678);
  assert.equal(view.getUint32(276, true), 0x87654321);
  assert.equal(view.getUint32(280, true), 0);
  assert.equal(view.getUint32(284, true), 0);
  for (let offset = 288; offset < 336; offset += 4) {
    assert.equal(view.getUint32(offset, true), 0, 'padding byte offset ' + offset);
  }
});
