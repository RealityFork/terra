import assert from 'node:assert/strict';
import test from 'node:test';
import {
  GltfClearcoatMaterialError,
  KHR_MATERIALS_CLEARCOAT,
  resolveGltfClearcoatMaterialDescriptors,
} from '../src/terra/gltf/materials/gltf-clearcoat-materials.ts';

function doc(
  materialExtensions: Record<string, unknown> | undefined,
  overrides: Record<string, unknown> = {},
): Record<string, unknown> {
  return {
    extensionsUsed: [KHR_MATERIALS_CLEARCOAT],
    textures: [{}, {}, {}],
    materials: [{ ...(materialExtensions === undefined ? {} : { extensions: materialExtensions }) }],
    ...overrides,
  };
}

test('omitted extension data receives glTF clearcoat defaults', () => {
  const parsed = resolveGltfClearcoatMaterialDescriptors({
    materials: [{}],
    textures: [],
  });
  assert.deepEqual(parsed.materials[0], {
    sourceIndex: 0,
    clearcoatFactor: 0,
    clearcoatRoughnessFactor: 0,
    clearcoatTexture: null,
    clearcoatRoughnessTexture: null,
    clearcoatNormalTexture: null,
  });
  assert.deepEqual(parsed.defaultMaterial, {
    sourceIndex: null,
    clearcoatFactor: 0,
    clearcoatRoughnessFactor: 0,
    clearcoatTexture: null,
    clearcoatRoughnessTexture: null,
    clearcoatNormalTexture: null,
  });
});

test('parses bounded factors and each clearcoat texture reference', () => {
  const parsed = resolveGltfClearcoatMaterialDescriptors(doc({
    [KHR_MATERIALS_CLEARCOAT]: {
      clearcoatFactor: 0.7,
      clearcoatTexture: { index: 0 },
      clearcoatRoughnessFactor: 0.35,
      clearcoatRoughnessTexture: { index: 1, texCoord: 0 },
      clearcoatNormalTexture: { index: 2, scale: 0.4 },
    },
  }));
  assert.deepEqual(parsed.materials[0], {
    sourceIndex: 0,
    clearcoatFactor: 0.7,
    clearcoatRoughnessFactor: 0.35,
    clearcoatTexture: { index: 0, texCoord: 0, colorSpace: 'linear' },
    clearcoatRoughnessTexture: { index: 1, texCoord: 0, colorSpace: 'linear' },
    clearcoatNormalTexture: { index: 2, texCoord: 0, colorSpace: 'linear', scale: 0.4 },
  });
});

test('applies factor and normal scale defaults while accepting explicit texCoord zero', () => {
  const parsed = resolveGltfClearcoatMaterialDescriptors(doc({
    [KHR_MATERIALS_CLEARCOAT]: {
      clearcoatTexture: { index: 0, texCoord: 0 },
      clearcoatNormalTexture: { index: 2 },
    },
  }));
  assert.equal(parsed.materials[0]!.clearcoatFactor, 0);
  assert.equal(parsed.materials[0]!.clearcoatRoughnessFactor, 0);
  assert.equal(parsed.materials[0]!.clearcoatNormalTexture!.scale, 1);
});

test('rejects out-of-range and non-finite clearcoat factors', () => {
  for (const value of [-0.01, 1.01, NaN, Infinity, -Infinity, null, '0.5']) {
    assert.throws(
      () => resolveGltfClearcoatMaterialDescriptors(doc({
        [KHR_MATERIALS_CLEARCOAT]: { clearcoatFactor: value },
      })),
      GltfClearcoatMaterialError,
    );
  }
  assert.throws(
    () => resolveGltfClearcoatMaterialDescriptors(doc({
      [KHR_MATERIALS_CLEARCOAT]: { clearcoatRoughnessFactor: 2 },
    })),
    /clearcoatRoughnessFactor must be a finite number in \[0, 1\]/,
  );
});

test('rejects malformed texture indexes, texCoord sets, and normal scale', () => {
  const malformed: Array<[Record<string, unknown>, RegExp]> = [
    [{ clearcoatTexture: null }, /clearcoatTexture must be an object/],
    [{ clearcoatTexture: { index: -1 } }, /clearcoatTexture\.index must reference/],
    [{ clearcoatTexture: { index: 3 } }, /clearcoatTexture\.index must reference/],
    [{ clearcoatTexture: { index: 0.5 } }, /clearcoatTexture\.index must reference/],
    [{ clearcoatTexture: { index: 0, texCoord: 1 } }, /only TEXCOORD_0 is handled/],
    [{ clearcoatRoughnessTexture: { index: 0, texCoord: -1 } }, /texCoord must be a non-negative/],
    [{ clearcoatNormalTexture: { index: 0, scale: NaN } }, /scale must be finite/],
  ];
  for (const [fields, expected] of malformed) {
    assert.throws(
      () => resolveGltfClearcoatMaterialDescriptors(doc({ [KHR_MATERIALS_CLEARCOAT]: fields })),
      expected,
    );
  }
});

test('requires clearcoat declaration in extensionsUsed and validates extension lists', () => {
  assert.throws(
    () => resolveGltfClearcoatMaterialDescriptors({
      textures: [],
      materials: [{ extensions: { [KHR_MATERIALS_CLEARCOAT]: {} } }],
    }),
    /must declare it in extensionsUsed/,
  );
  assert.throws(
    () => resolveGltfClearcoatMaterialDescriptors({
      extensionsRequired: [KHR_MATERIALS_CLEARCOAT],
      materials: [{}],
      textures: [],
    }),
    /must also be listed in extensionsUsed/,
  );
  assert.throws(
    () => resolveGltfClearcoatMaterialDescriptors(doc({}, {
      extensionsUsed: [KHR_MATERIALS_CLEARCOAT, KHR_MATERIALS_CLEARCOAT],
    })),
    /entries must be unique/,
  );
  assert.throws(
    () => resolveGltfClearcoatMaterialDescriptors(doc({}, {
      extensionsRequired: ['KHR_draco_mesh_compression'],
      extensionsUsed: ['KHR_draco_mesh_compression'],
    })),
    /Unsupported required glTF extension/,
  );
});

test('fails closed on unsupported material or textureInfo extensions and incompatible clearcoat materials', () => {
  for (const extensionName of ['KHR_materials_unlit', 'KHR_materials_pbrSpecularGlossiness', 'VENDOR_unknown']) {
    assert.throws(
      () => resolveGltfClearcoatMaterialDescriptors(doc({
        [KHR_MATERIALS_CLEARCOAT]: {},
        [extensionName]: {},
      })),
      /unsupported material extension|forbids clearcoat/,
    );
  }
  assert.throws(
    () => resolveGltfClearcoatMaterialDescriptors(doc({
      [KHR_MATERIALS_CLEARCOAT]: { clearcoatTexture: { index: 0, extensions: { KHR_texture_transform: {} } } },
    })),
    /clearcoatTexture\.extensions are unsupported/,
  );
  assert.throws(
    () => resolveGltfClearcoatMaterialDescriptors(doc({
      [KHR_MATERIALS_CLEARCOAT]: { unsupportedParameter: 1 },
    })),
    /has unsupported property/,
  );
});
