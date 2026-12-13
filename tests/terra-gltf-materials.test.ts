import assert from 'node:assert/strict';
import test from 'node:test';
import {
  GltfMaterialError,
  resolveGltfMaterialDescriptors,
} from '../src/terra/gltf/materials/gltf-materials.ts';

test('extracts all core texture channels with correct color semantics and normalized factors', () => {
  const result = resolveGltfMaterialDescriptors({
    materials: [{
      name: 'Painted',
      pbrMetallicRoughness: {
        baseColorFactor: [0.2, 0.4, 0.6, 0.8],
        metallicFactor: 0.35,
        roughnessFactor: 0.7,
        baseColorTexture: { index: 0 },
        metallicRoughnessTexture: { index: 1, texCoord: 0 },
      },
      normalTexture: { index: 2, scale: 1.5 },
      occlusionTexture: { index: 3, strength: 0.25 },
      emissiveTexture: { index: 4 },
      emissiveFactor: [0.1, 0.2, 0.3],
      alphaMode: 'MASK',
      alphaCutoff: 0.45,
      doubleSided: true,
    }],
  }, 5);

  const material = result.materials[0];
  assert.equal(material.sourceIndex, 0);
  assert.equal(material.name, 'Painted');
  assert.deepEqual(material.parameters, {
    pbrMetallicRoughness: {
      baseColorFactor: [0.2, 0.4, 0.6, 0.8],
      metallicFactor: 0.35,
      roughnessFactor: 0.7,
    },
    emissiveFactor: [0.1, 0.2, 0.3],
    alphaMode: 'MASK',
    alphaCutoff: 0.45,
    doubleSided: true,
  });
  assert.deepEqual(material.textures, {
    baseColor: { index: 0, texCoord: 0, colorSpace: 'srgb' },
    metallicRoughness: { index: 1, texCoord: 0, colorSpace: 'linear' },
    normal: { index: 2, texCoord: 0, colorSpace: 'linear', scale: 1.5 },
    occlusion: { index: 3, texCoord: 0, colorSpace: 'linear', strength: 0.25 },
    emissive: { index: 4, texCoord: 0, colorSpace: 'srgb' },
  });
});

test('fills material and texture defaults, including the implicit material when none are listed', () => {
  const result = resolveGltfMaterialDescriptors({}, 0);
  assert.deepEqual(result.materials, []);
  assert.deepEqual(result.defaultMaterial, {
    sourceIndex: null,
    parameters: {
      pbrMetallicRoughness: {
        baseColorFactor: [1, 1, 1, 1],
        metallicFactor: 1,
        roughnessFactor: 1,
      },
      emissiveFactor: [0, 0, 0],
      alphaMode: 'OPAQUE',
      alphaCutoff: 0.5,
      doubleSided: false,
    },
    textures: {
      baseColor: null,
      metallicRoughness: null,
      normal: null,
      occlusion: null,
      emissive: null,
    },
  });

  const explicit = resolveGltfMaterialDescriptors({ materials: [{}] }, 0).materials[0];
  assert.equal(explicit.sourceIndex, 0);
  assert.deepEqual(explicit.textures, {
    baseColor: null,
    metallicRoughness: null,
    normal: null,
    occlusion: null,
    emissive: null,
  });
  assert.deepEqual(explicit.parameters, result.defaultMaterial.parameters);
});

test('defaults texCoord to zero and preserves the glTF normal scale without unit clamping', () => {
  const material = resolveGltfMaterialDescriptors({
    materials: [{
      normalTexture: { index: 0, scale: 1.75 },
      occlusionTexture: { index: 1 },
    }],
  }, 2).materials[0];

  assert.deepEqual(material.textures.normal, {
    index: 0,
    texCoord: 0,
    colorSpace: 'linear',
    scale: 1.75,
  });
  assert.deepEqual(material.textures.occlusion, {
    index: 1,
    texCoord: 0,
    colorSpace: 'linear',
    strength: 1,
  });
});

test('validates occlusion strength in the inclusive glTF unit interval', () => {
  const lower = resolveGltfMaterialDescriptors({
    materials: [{ occlusionTexture: { index: 0, strength: 0 } }],
  }, 1).materials[0].textures.occlusion;
  const upper = resolveGltfMaterialDescriptors({
    materials: [{ occlusionTexture: { index: 0, strength: 1 } }],
  }, 1).materials[0].textures.occlusion;
  assert.equal(lower?.strength, 0);
  assert.equal(upper?.strength, 1);

  for (const strength of [-0.01, 1.01, Number.NaN, '0.5']) {
    assert.throws(
      () => resolveGltfMaterialDescriptors({
        materials: [{ occlusionTexture: { index: 0, strength } }],
      }, 1),
      GltfMaterialError,
    );
  }
});

test('external coordinate consumer retains valid indices without weakening structural checks', () => {
  const makeDocument = (texCoord: unknown) => ({ materials: [{ pbrMetallicRoughness: { baseColorTexture: { index: 0, texCoord } } }] });
  assert.throws(() => resolveGltfMaterialDescriptors(makeDocument(2), 1), /texCoord/);
  const descriptor = resolveGltfMaterialDescriptors(makeDocument(2), 1, { textureCoordinateHandling: 'external' });
  assert.equal(descriptor.materials[0]!.textures.baseColor!.texCoord, 2);
  for (const invalid of [-1, 1.5, Number.NaN]) {
    assert.throws(() => resolveGltfMaterialDescriptors(makeDocument(invalid), 1, { textureCoordinateHandling: 'external' }), /texCoord/);
  }
  assert.throws(() => resolveGltfMaterialDescriptors(makeDocument(2), 0, { textureCoordinateHandling: 'external' }), /missing texture/);
});

test('checks texture bounds and rejects unsupported texture-coordinate sets', () => {
  for (const index of [-1, 1, 0.5, Number.NaN]) {
    assert.throws(
      () => resolveGltfMaterialDescriptors({
        materials: [{ pbrMetallicRoughness: { baseColorTexture: { index } } }],
      }, 1),
      /index/,
    );
  }

  for (const texCoord of [-1, 1, 0.5, Number.NaN]) {
    assert.throws(
      () => resolveGltfMaterialDescriptors({
        materials: [{ emissiveTexture: { index: 0, texCoord } }],
      }, 1),
      /texCoord/,
    );
  }

  assert.throws(
    () => resolveGltfMaterialDescriptors({}, -1),
    /textureCount/,
  );
});

test('rejects unsupported material and nested texture extensions', () => {
  const cases: Array<{ material: unknown; message: RegExp }> = [
    { material: { extensions: { KHR_materials_unlit: {} } }, message: /materials\[0\]\.extensions are unsupported/ },
    {
      material: { pbrMetallicRoughness: { extensions: { KHR_materials_specular: {} } } },
      message: /pbrMetallicRoughness\.extensions are unsupported/,
    },
    {
      material: { normalTexture: { index: 0, extensions: { KHR_texture_transform: {} } } },
      message: /normalTexture\.extensions are unsupported/,
    },
    {
      material: { pbrMetallicRoughness: { baseColorTexture: { index: 0, extensions: { EXT_texture_webp: {} } } } },
      message: /baseColorTexture\.extensions are unsupported/,
    },
  ];

  for (const item of cases) {
    assert.throws(
      () => resolveGltfMaterialDescriptors({ materials: [item.material] }, 1),
      item.message,
    );
  }
});

test('validates nested material structure and core enum/factor values', () => {
  assert.throws(
    () => resolveGltfMaterialDescriptors({ materials: [{ pbrMetallicRoughness: null }] }, 0),
    /pbrMetallicRoughness must be an object/,
  );
  assert.throws(
    () => resolveGltfMaterialDescriptors({ materials: [{ normalTexture: [] }] }, 1),
    /normalTexture must be an object/,
  );
  assert.throws(
    () => resolveGltfMaterialDescriptors({ materials: [{ alphaMode: 'FADE' }] }, 0),
    /alphaMode must be OPAQUE, MASK, or BLEND/,
  );
  assert.throws(
    () => resolveGltfMaterialDescriptors({
      materials: [{ pbrMetallicRoughness: { metallicFactor: 1.5 } }],
    }, 0),
    /metallicFactor.*between 0 and 1/,
  );
});
