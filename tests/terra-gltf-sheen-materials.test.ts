import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { evaluateTerraGltfSheenDirect } from '../src/terra/gltf/materials/gltf-sheen.ts';
import {
  GltfSheenMaterialError,
  KHR_MATERIALS_SHEEN,
  resolveGltfSheenMaterialDescriptors,
} from '../src/terra/gltf/materials/gltf-sheen-materials.ts';
import {
  GltfSheenGpuInputError,
  evaluateGltfSheenMaterialDirect,
  prepareGltfSheenGpuMaterialInputs,
  resolveGltfSheenEffectiveParameters,
} from '../src/terra/gltf/materials/gltf-sheen-gpu-input.ts';

function glbJson(document: Record<string, unknown>): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = Math.ceil(json.byteLength / 4) * 4;
  const totalLength = 20 + jsonLength;
  const bytes = new Uint8Array(totalLength);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  bytes.fill(0x20, 20, totalLength);
  bytes.set(json, 20);
  return bytes;
}

function document(
  sheen: Record<string, unknown> | undefined,
  overrides: Record<string, unknown> = {},
): Record<string, unknown> {
  return {
    extensionsUsed: [KHR_MATERIALS_SHEEN],
    textures: [{}, {}],
    materials: [{ ...(sheen === undefined ? {} : { extensions: { [KHR_MATERIALS_SHEEN]: sheen } }) }],
    ...overrides,
  };
}

test('absent sheen extension receives glTF defaults and an immutable default material', () => {
  const result = resolveGltfSheenMaterialDescriptors({ materials: [{}], textures: [] });
  assert.deepEqual(result.materials[0], {
    sourceIndex: 0,
    sheenColorFactor: [0, 0, 0],
    sheenRoughnessFactor: 0,
    sheenColorTexture: null,
    sheenRoughnessTexture: null,
  });
  assert.deepEqual(result.defaultMaterial, {
    sourceIndex: null,
    sheenColorFactor: [0, 0, 0],
    sheenRoughnessFactor: 0,
    sheenColorTexture: null,
    sheenRoughnessTexture: null,
  });
  assert.ok(Object.isFrozen(result));
  assert.ok(Object.isFrozen(result.materials));
  assert.ok(Object.isFrozen(result.materials[0]));
  assert.ok(Object.isFrozen(result.materials[0]!.sheenColorFactor));
});

test('parses linear RGB factor with sRGB RGB map and linear alpha roughness map', () => {
  const parsed = resolveGltfSheenMaterialDescriptors(document({
    sheenColorFactor: [0.7, 0.2, 1],
    sheenColorTexture: { index: 0 },
    sheenRoughnessFactor: 0.45,
    sheenRoughnessTexture: { index: 1, texCoord: 0 },
  }));
  assert.deepEqual(parsed.materials[0], {
    sourceIndex: 0,
    sheenColorFactor: [0.7, 0.2, 1],
    sheenRoughnessFactor: 0.45,
    sheenColorTexture: { index: 0, texCoord: 0, colorSpace: 'srgb' },
    sheenRoughnessTexture: { index: 1, texCoord: 0, colorSpace: 'linear' },
  });
});

test('accepts sheen layered with compatible clearcoat and explicit base texcoord zero', () => {
  const parsed = resolveGltfSheenMaterialDescriptors({
    extensionsUsed: [KHR_MATERIALS_SHEEN, 'KHR_materials_clearcoat'],
    textures: [{}],
    materials: [{
      extensions: {
        [KHR_MATERIALS_SHEEN]: { sheenColorTexture: { index: 0, texCoord: 0 } },
        KHR_materials_clearcoat: {},
      },
    }],
  });
  assert.equal(parsed.materials[0]!.sheenColorTexture!.texCoord, 0);
});

test('rejects invalid factor ranges, malformed references, channels unsupported by parser', () => {
  for (const factor of [-0.1, 1.01, NaN, Infinity, null, '0.2']) {
    assert.throws(() => resolveGltfSheenMaterialDescriptors(document({ sheenRoughnessFactor: factor })), GltfSheenMaterialError);
  }
  for (const color of [[0, 1], [0, 0, 0, 1], [0, -0.01, 1], [0, NaN, 1], 'red']) {
    assert.throws(() => resolveGltfSheenMaterialDescriptors(document({ sheenColorFactor: color })), GltfSheenMaterialError);
  }
  const invalid: Array<[Record<string, unknown>, RegExp]> = [
    [{ sheenColorTexture: null }, /sheenColorTexture must be an object/],
    [{ sheenColorTexture: { index: -1 } }, /index must reference/],
    [{ sheenColorTexture: { index: 2 } }, /index must reference/],
    [{ sheenColorTexture: { index: 0.5 } }, /index must reference/],
    [{ sheenColorTexture: { index: 0, texCoord: 1 } }, /only TEXCOORD_0/],
    [{ sheenRoughnessTexture: { index: 0, texCoord: -1 } }, /non-negative safe integer/],
    [{ sheenRoughnessTexture: { index: 0, extensions: { KHR_texture_transform: {} } } }, /extensions are unsupported/],
    [{ unsupportedParameter: true }, /unsupported property/],
  ];
  for (const [extension, expected] of invalid) {
    assert.throws(() => resolveGltfSheenMaterialDescriptors(document(extension)), expected);
  }
});

test('validates extensionsUsed/Required and incompatible material extensions', () => {
  assert.throws(
    () => resolveGltfSheenMaterialDescriptors(document({ sheenColorFactor: [1, 1, 1] }, { extensionsUsed: ['KHR_texture_basisu'] })),
    /must declare it in extensionsUsed/,
  );
  assert.throws(
    () => resolveGltfSheenMaterialDescriptors({
      extensionsRequired: [KHR_MATERIALS_SHEEN],
      materials: [{}],
      textures: [],
    }),
    /must also be listed in extensionsUsed/,
  );
  assert.throws(
    () => resolveGltfSheenMaterialDescriptors({
      extensionsUsed: [KHR_MATERIALS_SHEEN, 'KHR_materials_clearcoat'],
      extensionsRequired: ['KHR_materials_clearcoat'],
      materials: [{}],
      textures: [],
    }),
    /Unsupported required glTF extension/,
  );
  assert.throws(
    () => resolveGltfSheenMaterialDescriptors(document({}, {
      extensionsUsed: [KHR_MATERIALS_SHEEN, KHR_MATERIALS_SHEEN],
    })),
    /entries must be unique/,
  );
  for (const incompatible of ['KHR_materials_unlit', 'KHR_materials_pbrSpecularGlossiness']) {
    assert.throws(
      () => resolveGltfSheenMaterialDescriptors({
        extensionsUsed: [KHR_MATERIALS_SHEEN],
        textures: [],
        materials: [{ extensions: { [KHR_MATERIALS_SHEEN]: {}, [incompatible]: {} } }],
      }),
      /incompatible material extension/,
    );
  }
  assert.throws(
    () => resolveGltfSheenMaterialDescriptors({
      extensionsUsed: [KHR_MATERIALS_SHEEN],
      textures: [],
      materials: [{ extensions: { [KHR_MATERIALS_SHEEN]: {}, KHR_vendor_unknown: {} } }],
    }),
    /unsupported material extension/,
  );
});

test('real GLB material descriptor converts to channel-aware ABI-neutral inputs', () => {
  const glb = glbJson({
    asset: { version: '2.0' },
    extensionsUsed: [KHR_MATERIALS_SHEEN],
    textures: [{}, {}],
    materials: [{
      extensions: {
        [KHR_MATERIALS_SHEEN]: {
          sheenColorFactor: [0.8, 0.25, 0.5],
          sheenColorTexture: { index: 0 },
          sheenRoughnessFactor: 0.6,
          sheenRoughnessTexture: { index: 1 },
        },
      },
    }],
  });
  const parsed = resolveGltfSheenMaterialDescriptors(parseGLB(glb).json);
  const gpu = prepareGltfSheenGpuMaterialInputs(parsed.materials[0]!, 2);
  assert.deepEqual(gpu.uniforms, {
    sheenColorFactor: [Math.fround(0.8), Math.fround(0.25), Math.fround(0.5)],
    sheenRoughnessFactor: Math.fround(0.6),
  });
  assert.deepEqual(gpu.textures, {
    color: { textureIndex: 0, texCoord: 0, colorSpace: 'srgb', channel: 'rgb' },
    roughness: { textureIndex: 1, texCoord: 0, colorSpace: 'linear', channel: 'a' },
  });
  assert.deepEqual(gpu.missingTextureDefaults, { colorRgb: [1, 1, 1], roughnessAlpha: 1 });
  assert.equal(gpu.sourceIndex, 0);
  assert.equal('bindGroup' in (gpu as unknown as Record<string, unknown>), false);
});

test('resolves texture factors using linearized RGB and roughness alpha with Float32 semantics', () => {
  const descriptor = resolveGltfSheenMaterialDescriptors(document({
    sheenColorFactor: [0.5, 0.25, 1],
    sheenColorTexture: { index: 0 },
    sheenRoughnessFactor: 0.8,
    sheenRoughnessTexture: { index: 1 },
  })).materials[0]!;
  const material = prepareGltfSheenGpuMaterialInputs(descriptor, 2);
  const resolved = resolveGltfSheenEffectiveParameters(material, {
    sheenColorLinearRgb: [0.4, 0.8, 0.3],
    sheenRoughnessAlpha: 0.25,
  });
  assert.deepEqual(resolved, {
    sheenColor: [
      Math.fround(Math.fround(0.5) * Math.fround(0.4)),
      Math.fround(Math.fround(0.25) * Math.fround(0.8)),
      Math.fround(Math.fround(1) * Math.fround(0.3)),
    ],
    sheenRoughness: Math.fround(Math.fround(0.8) * Math.fround(0.25)),
  });
});

test('missing maps use multiplicative neutral defaults; unexpected or malformed samples reject', () => {
  const descriptor = resolveGltfSheenMaterialDescriptors(document({
    sheenColorFactor: [0.3, 0.4, 0.5],
    sheenRoughnessFactor: 0.7,
  })).materials[0]!;
  const material = prepareGltfSheenGpuMaterialInputs(descriptor, 0);
  assert.deepEqual(resolveGltfSheenEffectiveParameters(material), {
    sheenColor: [Math.fround(0.3), Math.fround(0.4), Math.fround(0.5)],
    sheenRoughness: Math.fround(0.7),
  });
  assert.throws(
    () => resolveGltfSheenEffectiveParameters(material, { sheenColorLinearRgb: [1, 1, 1] }),
    /without sheenColorTexture/,
  );

  const mapped = prepareGltfSheenGpuMaterialInputs(resolveGltfSheenMaterialDescriptors(document({
    sheenColorTexture: { index: 0 },
  })).materials[0]!, 2);
  assert.throws(
    () => resolveGltfSheenEffectiveParameters(mapped),
    /required as RGB/,
  );
  assert.throws(
    () => resolveGltfSheenEffectiveParameters(mapped, { sheenColorLinearRgb: [1, NaN, 0] }),
    /finite and in \[0, 1\]/,
  );
  assert.throws(
    () => prepareGltfSheenGpuMaterialInputs(descriptor, -1),
    /textureCount must be a non-negative safe integer/,
  );
});

test('material adapter feeds the same effective sheen values into the independent CPU math reference', () => {
  const descriptor = resolveGltfSheenMaterialDescriptors(document({
    sheenColorFactor: [0.6, 0.25, 0.1],
    sheenColorTexture: { index: 0 },
    sheenRoughnessFactor: 0.5,
    sheenRoughnessTexture: { index: 1 },
  })).materials[0]!;
  const material = prepareGltfSheenGpuMaterialInputs(descriptor, 2);
  const baseInput = {
    baseLayerRadiance: [0.8, 0.5, 0.2] as const,
    incidentRadiance: [1.2, 0.7, 0.3] as const,
    normal: [0, 0, 1] as const,
    viewDirection: [0.3, 0, 0.9539392014169457] as const,
    lightDirection: [0, 0.2, 0.9797958971132712] as const,
  };
  const samples = { sheenColorLinearRgb: [0.5, 0.8, 0.4] as const, sheenRoughnessAlpha: 0.6 };
  const actual = evaluateGltfSheenMaterialDirect(baseInput, material, samples);
  const expected = evaluateTerraGltfSheenDirect({
    ...baseInput,
    sheenColor: [
      Math.fround(Math.fround(0.6) * Math.fround(0.5)),
      Math.fround(Math.fround(0.25) * Math.fround(0.8)),
      Math.fround(Math.fround(0.1) * Math.fround(0.4)),
    ],
    sheenRoughness: Math.fround(Math.fround(0.5) * Math.fround(0.6)),
  });
  assert.deepEqual(actual.radiance, expected.radiance);
  assert.deepEqual(actual.sheenColor, [
    Math.fround(Math.fround(0.6) * Math.fround(0.5)),
    Math.fround(Math.fround(0.25) * Math.fround(0.8)),
    Math.fround(Math.fround(0.1) * Math.fround(0.4)),
  ]);
  assert.equal(actual.sheenRoughness, Math.fround(Math.fround(0.5) * Math.fround(0.6)));
});
