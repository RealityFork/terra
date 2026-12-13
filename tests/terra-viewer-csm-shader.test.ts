import assert from 'node:assert/strict';
import test from 'node:test';
import {
  packViewerCsmUniforms,
  TERRA_VIEWER_CSM_CASCADE_COUNT,
  TERRA_VIEWER_CSM_UNIFORM_BYTES,
  terraViewerCsmShadowShader,
} from '../src/terra/viewer/lighting/viewer-csm-shader.ts';

function matrix(offset: number): Float32Array {
  return new Float32Array([
    offset + 0, offset + 1, offset + 2, offset + 3,
    offset + 4, offset + 5, offset + 6, offset + 7,
    offset + 8, offset + 9, offset + 10, offset + 11,
    offset + 12, offset + 13, offset + 14, offset + 15,
  ]);
}

test('viewer CSM uniform pack follows the WGSL view/splits/three-matrix ABI', () => {
  const view = matrix(10);
  const lights = [matrix(100), matrix(200), matrix(300)];
  const packed = packViewerCsmUniforms({
    view,
    splitFarDepths: [2, 8, 30],
    lightViewProjections: lights,
  });
  assert.equal(TERRA_VIEWER_CSM_CASCADE_COUNT, 3);
  assert.equal(packed.byteLength, TERRA_VIEWER_CSM_UNIFORM_BYTES);
  assert.deepEqual(Array.from(packed.slice(0, 16)), Array.from(view));
  assert.deepEqual(Array.from(packed.slice(16, 20)), [2, 8, 30, 0]);
  assert.deepEqual(Array.from(packed.slice(20, 36)), Array.from(lights[0]!));
  assert.deepEqual(Array.from(packed.slice(36, 52)), Array.from(lights[1]!));
  assert.deepEqual(Array.from(packed.slice(52, 68)), Array.from(lights[2]!));
  assert.equal(packed[68], 0);
  assert.equal(packed[83], 0);
});

test('viewer CSM uniform pack rejects malformed and non-Float32 inputs', () => {
  assert.throws(() => packViewerCsmUniforms({
    view: matrix(0),
    splitFarDepths: [1, 2],
    lightViewProjections: [matrix(1), matrix(2), matrix(3)],
  }), /three split distances/);
  const bad = matrix(0);
  bad[5] = Infinity;
  assert.throws(() => packViewerCsmUniforms({
    view: bad,
    splitFarDepths: [1, 2, 3],
    lightViewProjections: [matrix(1), matrix(2), matrix(3)],
  }), /view matrix/);
  assert.throws(() => packViewerCsmUniforms({
    view: matrix(0),
    splitFarDepths: [1, Number.MAX_VALUE, 3],
    lightViewProjections: [matrix(1), matrix(2), matrix(3)],
  }), /Float32/);
});

test('CSM receiver shader uses view depth and the three controller-owned maps', () => {
  assert.equal(terraViewerCsmShadowShader.match(/struct ShadowLightUniforms/g)?.length, 1);
  assert.match(terraViewerCsmShadowShader, /@group\(0\) @binding\(3\) var<uniform> csmShadow/);
  assert.match(terraViewerCsmShadowShader, /@group\(3\) @binding\(0\) var terraCascadeDepth0/);
  assert.match(terraViewerCsmShadowShader, /@group\(3\) @binding\(2\) var terraCascadeDepth2/);
  assert.match(terraViewerCsmShadowShader, /@group\(3\) @binding\(3\) var terraCascadeCompare/);
  assert.match(terraViewerCsmShadowShader, /let viewDepth = -\(csmShadow\.view \* worldPosition\)\.z/);
  assert.match(terraViewerCsmShadowShader, /linearRadiance = directionalDirect \* visibility/);
});
