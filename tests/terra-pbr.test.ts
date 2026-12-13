import test from 'node:test';
import assert from 'node:assert/strict';
import { normalizeGltfMaterialParameters } from '../src/terra/materials/pbr.ts';

test('glTF defaults normalize into a complete CPU-side material record', () => {
  assert.deepEqual(normalizeGltfMaterialParameters(), {
    pbrMetallicRoughness: {
      baseColorFactor: [1, 1, 1, 1],
      metallicFactor: 1,
      roughnessFactor: 1,
    },
    emissiveFactor: [0, 0, 0],
    alphaMode: 'OPAQUE',
    alphaCutoff: 0.5,
    doubleSided: false,
  });
});

test('specified metallic-roughness and material parameters are preserved', () => {
  const normalized = normalizeGltfMaterialParameters({
    pbrMetallicRoughness: {
      baseColorFactor: [0.2, 0.4, 0.6, 0.8],
      metallicFactor: 0.25,
      roughnessFactor: 0.75,
    },
    emissiveFactor: [0.1, 0.2, 0.3],
    alphaMode: 'MASK',
    alphaCutoff: 0.35,
    doubleSided: true,
  });

  assert.deepEqual(normalized, {
    pbrMetallicRoughness: {
      baseColorFactor: [0.2, 0.4, 0.6, 0.8],
      metallicFactor: 0.25,
      roughnessFactor: 0.75,
    },
    emissiveFactor: [0.1, 0.2, 0.3],
    alphaMode: 'MASK',
    alphaCutoff: 0.35,
    doubleSided: true,
  });
});

test('factor bounds are inclusive and alphaCutoff follows the glTF minimum', () => {
  const normalized = normalizeGltfMaterialParameters({
    pbrMetallicRoughness: {
      baseColorFactor: [0, 1, 0, 1],
      metallicFactor: 0,
      roughnessFactor: 1,
    },
    emissiveFactor: [0, 1, 0],
    alphaMode: 'MASK',
    alphaCutoff: 1.5,
  });

  assert.equal(normalized.pbrMetallicRoughness.baseColorFactor[0], 0);
  assert.equal(normalized.pbrMetallicRoughness.baseColorFactor[1], 1);
  assert.equal(normalized.pbrMetallicRoughness.metallicFactor, 0);
  assert.equal(normalized.pbrMetallicRoughness.roughnessFactor, 1);
  assert.deepEqual(normalized.emissiveFactor, [0, 1, 0]);
  assert.equal(normalized.alphaCutoff, 1.5);
});

test('factor arrays require the exact shape and finite normalized components', () => {
  assert.throws(
    () => normalizeGltfMaterialParameters({
      pbrMetallicRoughness: { baseColorFactor: [1, 1, 1] },
    }),
    { name: 'TypeError', message: /exactly 4/ },
  );
  assert.throws(
    () => normalizeGltfMaterialParameters({ emissiveFactor: [0, 0, Infinity] }),
    { name: 'TypeError', message: /finite number/ },
  );
  assert.throws(
    () => normalizeGltfMaterialParameters({
      pbrMetallicRoughness: { baseColorFactor: [0, 0, 1.01, 1] },
    }),
    { name: 'RangeError', message: /between 0 and 1/ },
  );
});

test('scalar factors reject non-numbers and values outside the unit interval', () => {
  assert.throws(
    () => normalizeGltfMaterialParameters({
      pbrMetallicRoughness: { metallicFactor: -0.01 },
    }),
    { name: 'RangeError', message: /metallicFactor.*between 0 and 1/ },
  );
  assert.throws(
    () => normalizeGltfMaterialParameters({
      pbrMetallicRoughness: { roughnessFactor: '0.5' },
    }),
    { name: 'TypeError', message: /roughnessFactor.*finite number/ },
  );
});

test('alpha mode and cutoff reject invalid input but permit ignored cutoff on explicit non-MASK modes', () => {
  assert.throws(
    () => normalizeGltfMaterialParameters({ alphaMode: 'AUTO' }),
    { name: 'TypeError', message: /alphaMode/ },
  );
  assert.throws(
    () => normalizeGltfMaterialParameters({ alphaCutoff: 0.25 }),
    { name: 'TypeError', message: /alphaMode is omitted/ },
  );
  assert.throws(
    () => normalizeGltfMaterialParameters({ alphaMode: 'MASK', alphaCutoff: -1 }),
    { name: 'RangeError', message: /greater than or equal to 0/ },
  );

  assert.equal(
    normalizeGltfMaterialParameters({
      alphaMode: 'BLEND',
      alphaCutoff: 0.4,
    }).alphaCutoff,
    0.4,
  );
});

test('invalid objects and double-sided values fail explicitly', () => {
  assert.throws(() => normalizeGltfMaterialParameters(null), {
    name: 'TypeError',
    message: /must be an object/,
  });
  assert.throws(() => normalizeGltfMaterialParameters({
    pbrMetallicRoughness: null,
  }), {
    name: 'TypeError',
    message: /pbrMetallicRoughness must be an object/,
  });
  assert.throws(() => normalizeGltfMaterialParameters({
    doubleSided: 1,
  }), {
    name: 'TypeError',
    message: /doubleSided must be a boolean/,
  });
});

test('normalization returns fresh tuples instead of retaining caller arrays', () => {
  const baseColorFactor = [0.2, 0.3, 0.4, 0.5];
  const emissiveFactor = [0.6, 0.7, 0.8];
  const normalized = normalizeGltfMaterialParameters({
    pbrMetallicRoughness: { baseColorFactor },
    emissiveFactor,
  });

  baseColorFactor[0] = 1;
  emissiveFactor[0] = 1;

  assert.equal(normalized.pbrMetallicRoughness.baseColorFactor[0], 0.2);
  assert.equal(normalized.emissiveFactor[0], 0.6);
});
