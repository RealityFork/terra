import assert from 'node:assert/strict';
import test from 'node:test';
import type { StaticAttribute } from '../src/terra/gltf/gltf-static-mesh.ts';
import { validateGltfColor0, ViewerVertexColorError, writeGltfColor0 } from '../src/terra/viewer/materials/viewer-vertex-color.ts';

function attribute(values: number[], componentsPerElement: number, componentType: number, normalized: boolean): StaticAttribute {
  return {
    values: new Float64Array(values),
    count: values.length / componentsPerElement,
    componentsPerElement,
    componentType,
    normalized,
  };
}

test('accepts FLOAT and normalized unsigned COLOR_0 VEC3/VEC4 accessors', () => {
  validateGltfColor0(attribute([0.2, 0.4, 0.6, 1, 0, 0], 3, 5126, false), 2);
  validateGltfColor0(attribute([0.2, 0.4, 0.6, 0.3], 4, 5126, false), 1);
  validateGltfColor0(attribute([0, 128 / 255, 1], 3, 5121, true), 1);
  validateGltfColor0(attribute([0, 32768 / 65535, 1, 16384 / 65535], 4, 5123, true), 1);
});

test('rejects unsupported integer normalization, shape, count and range', () => {
  assert.throws(() => validateGltfColor0(attribute([0, 1, 2], 3, 5121, false), 1), ViewerVertexColorError);
  assert.throws(() => validateGltfColor0(attribute([0, 1, 2], 3, 5123, false), 1), ViewerVertexColorError);
  assert.throws(() => validateGltfColor0(attribute([0, 1], 2, 5126, false), 1), /VEC3\/VEC4/);
  assert.throws(() => validateGltfColor0(attribute([0, 0, 0, 0, 0, 0], 3, 5126, false), 1), /count/);
  assert.throws(() => validateGltfColor0(attribute([0, 0, 1.01], 3, 5126, false), 1), /\[0, 1\]/);
  assert.throws(() => validateGltfColor0(attribute([0, 0, Number.NaN], 3, 5126, false), 1), /finite/);
});

test('writes decoded VEC3 with default alpha one and missing color as white', () => {
  const target = new Float32Array(8);
  writeGltfColor0(attribute([0.1, 0.3, 0.8], 3, 5126, false), 0, target, 0);
  writeGltfColor0(undefined, 0, target, 4);
  assert.deepEqual([...target].map((value) => Math.round(value * 1000) / 1000), [0.1, 0.3, 0.8, 1, 1, 1, 1, 1]);
});

test('writes VEC4 alpha from the vertex multiplier', () => {
  const target = new Float32Array(4);
  writeGltfColor0(attribute([0.4, 0.5, 0.6, 0.25], 4, 5121, true), 0, target, 0);
  assert.deepEqual([...target].map((value) => Math.round(value * 1000) / 1000), [0.4, 0.5, 0.6, 0.25]);
});
