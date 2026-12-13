import assert from 'node:assert/strict';
import test from 'node:test';
import { GltfSkinnedSceneError, parseSkinnedSceneGLB } from '../src/terra/gltf/animation/gltf-skinned-scene.ts';
import { parseStaticGLB } from '../src/terra/gltf/gltf-static-mesh.ts';

const IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] as const;

interface FixtureOptions {
  externalBuffer?: boolean;
  duplicateJoints?: boolean;
  duplicateInfluence?: boolean;
  invalidSkinBinding?: boolean;
  invalidJointReference?: boolean;
  unsupportedAttribute?: boolean;
  colorEncoding?: 'float3' | 'float4' | 'ubyte3' | 'ubyte4' | 'ushort3' | 'ushort4' | 'signedByte3';
  colorCountMismatch?: boolean;
  colorOutOfRange?: boolean;
  colorNonFinite?: boolean;
  withTangents?: boolean;
  tangentBadFormat?: boolean;
  tangentCountMismatch?: boolean;
  tangentNonUnit?: boolean;
  tangentBadHandedness?: boolean;
  tangentNonFinite?: boolean;
  missingJoints?: boolean;
  mismatchedNormalCount?: boolean;
  invalidAnimationTarget?: boolean;
  extension?: boolean;
  extensionsRequired?: string[];
  morph?: boolean;
  withMaterials?: boolean;
  withUv?: boolean;
  withTexture?: boolean;
  mismatchedUvCount?: boolean;
  invalidTextureSource?: boolean;
  secondPrimitive?: boolean;
  invalidMaterialIndex?: boolean;
  misalignedJoints?: boolean;
  sharedAttributeViewWithoutStride?: boolean;
  interleavedAttributes?: boolean;
  sparseJoints?: boolean;
  misalignedSparseJoints?: boolean;
  asset?: Record<string, unknown>;
}

function makeFixture(options: FixtureOptions = {}): Uint8Array {
  const chunks: Uint8Array[] = [];
  const bufferViews: Array<{ buffer: number; byteOffset: number; byteLength: number; byteStride?: number }> = [];
  let byteLength = 0;

  const align = (): void => {
    const padding = (4 - byteLength % 4) % 4;
    if (padding > 0) {
      chunks.push(new Uint8Array(padding));
      byteLength += padding;
    }
  };
  const addBytes = (bytes: Uint8Array, byteStride?: number): number => {
    align();
    const offset = byteLength;
    chunks.push(bytes);
    byteLength += bytes.byteLength;
    bufferViews.push({
      buffer: 0,
      byteOffset: offset,
      byteLength: bytes.byteLength,
      ...(byteStride === undefined ? {} : { byteStride }),
    });
    return bufferViews.length - 1;
  };
  const addFloats = (values: number[]): number => {
    const bytes = new Uint8Array(values.length * 4);
    const view = new DataView(bytes.buffer);
    values.forEach((value, index) => view.setFloat32(index * 4, value, true));
    return addBytes(bytes);
  };
  const positionValues = [0, -1, 0, 0, 1, 0, 0, 0, 1];
  const normalValues = [1, 0, 0, 1, 0, 0, 1, 0, 0];
  const jointValues = options.duplicateInfluence
    ? [0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0]
    : [0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0];
  const weightValues = options.duplicateInfluence
    ? [0.25, 0.25, 0.5, 0, 0.5, 0.5, 0, 0, 1, 0, 0, 0]
    : [1, 0, 0, 0, 0.5, 0.5, 0, 0, 1, 0, 0, 0];
  const interleavedView = options.interleavedAttributes
    ? (() => {
      const bytes = new Uint8Array(3 * 24);
      const view = new DataView(bytes.buffer);
      for (let vertex = 0; vertex < 3; vertex += 1) {
        const base = vertex * 24;
        for (let component = 0; component < 3; component += 1) {
          view.setFloat32(base + component * 4, positionValues[vertex * 3 + component]!, true);
          view.setFloat32(base + 12 + component * 4, normalValues[vertex * 3 + component]!, true);
        }
      }
      return addBytes(bytes, 24);
    })()
    : null;
  const positionsView = interleavedView ?? addFloats(positionValues);
  const normalsView = interleavedView ?? (
    options.sharedAttributeViewWithoutStride ? positionsView : addFloats(normalValues)
  );
  const views = {
    positions: positionsView,
    normals: normalsView,
    joints: addBytes(options.misalignedJoints
      ? new Uint8Array([255, ...jointValues])
      : new Uint8Array(jointValues)),
    weights: addFloats(weightValues),
    indices: addBytes(new Uint8Array([0, 1, 2])),
    inverseBind: addFloats([...IDENTITY, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -1, 0, 0, 1]),
    times: addFloats([0, 1]),
    rotations: addFloats([0, 0, 0, 1, 0, 0, Math.SQRT1_2, Math.SQRT1_2]),
  };
  const sparseJointViews = options.sparseJoints
    ? {
      indices: addBytes(new Uint8Array([1, 2])),
      values: addBytes(options.misalignedSparseJoints
        ? new Uint8Array([255, 0, 1, 0, 0, 1, 0, 0, 0])
        : new Uint8Array([0, 1, 0, 0, 1, 0, 0, 0])),
    }
    : null;
  const uvView = options.withUv
    ? addBytes(new Uint8Array([0, 0, 255, 0, 0, 255]))
    : null;
  const colorComponents = options.colorEncoding?.endsWith('3') ? 3 : 4;
  const colorCount = options.colorCountMismatch ? 2 : 3;
  const colorView = options.colorEncoding === undefined
    ? null
    : (() => {
      const values: number[] = [];
      for (let vertex = 0; vertex < colorCount; vertex += 1) {
        const color = options.colorOutOfRange
          ? [1.1, 0, 0, 1]
          : [1, 0.5, 0.25, 1];
        values.push(...color.slice(0, colorComponents));
      }
      if (options.colorNonFinite) values[0] = Infinity;
      if (options.colorEncoding.startsWith('float')) return addFloats(values);
      if (options.colorEncoding.startsWith('ushort')) {
        const bytes = new Uint8Array(values.length * 2);
        const view = new DataView(bytes.buffer);
        const maximum = 65535;
        values.forEach((value, index) => view.setUint16(index * 2, Math.round(value * maximum), true));
        return addBytes(bytes);
      }
      const maximum = options.colorEncoding === 'signedByte3' ? 127 : 255;
      return addBytes(new Uint8Array(values.map((value) => Math.round(value * maximum))));
    })();
  const tangentView = options.withTangents
    ? addFloats(Array.from({ length: options.tangentCountMismatch ? 2 : 3 }, () => [
      options.tangentNonUnit ? 0.9 : 1,
      0,
      0,
      options.tangentBadHandedness ? 0.5 : 1,
    ]).flat().map((value, index) => options.tangentNonFinite && index === 0 ? Infinity : value))
    : null;
  const imageView = options.withTexture
    ? addBytes(new Uint8Array([
      0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a,
      0, 0, 0, 13, 0x49, 0x48, 0x44, 0x52,
      0, 0, 0, 1, 0, 0, 0, 1,
    ]))
    : null;

  const attributes: Record<string, number> = {
    POSITION: 0,
    NORMAL: 1,
    JOINTS_0: 2,
    WEIGHTS_0: 3,
  };
  if (options.missingJoints) delete attributes.JOINTS_0;
  if (options.unsupportedAttribute) attributes.JOINTS_1 = 2;
  if (uvView !== null) attributes.TEXCOORD_0 = 8;

  const accessors: Array<Record<string, unknown>> = [
    {
      bufferView: views.positions,
      ...(options.interleavedAttributes ? { byteOffset: 0 } : {}),
      componentType: 5126,
      count: 3,
      type: 'VEC3',
      min: [0, -1, 0],
      max: [0, 1, 1],
    },
    {
      bufferView: views.normals,
      ...(options.interleavedAttributes ? { byteOffset: 12 } : {}),
      componentType: 5126,
      count: options.mismatchedNormalCount ? 2 : 3,
      type: 'VEC3',
    },
    sparseJointViews === null
      ? {
        bufferView: views.joints,
        ...(options.misalignedJoints ? { byteOffset: 1 } : {}),
        componentType: 5121,
        count: 3,
        type: 'VEC4',
      }
      : {
        componentType: 5121,
        count: 3,
        type: 'VEC4',
        sparse: {
          count: 2,
          indices: { bufferView: sparseJointViews.indices, componentType: 5121 },
          values: {
            bufferView: sparseJointViews.values,
            ...(options.misalignedSparseJoints ? { byteOffset: 1 } : {}),
          },
        },
      },
    {
      bufferView: views.weights,
      componentType: 5126,
      count: 3,
      type: 'VEC4',
    },
    { bufferView: views.indices, componentType: 5121, count: 3, type: 'SCALAR' },
    { bufferView: views.inverseBind, componentType: 5126, count: 2, type: 'MAT4' },
    { bufferView: views.times, componentType: 5126, count: 2, type: 'SCALAR', min: [0], max: [1] },
    { bufferView: views.rotations, componentType: 5126, count: 2, type: 'VEC4' },
  ];
  if (uvView !== null) {
    accessors.push({
      bufferView: uvView,
      componentType: 5121,
      normalized: true,
      count: options.mismatchedUvCount ? 2 : 3,
      type: 'VEC2',
    });
  }
  if (colorView !== null && options.colorEncoding !== undefined) {
    const encoding = options.colorEncoding;
    accessors.push({
      bufferView: colorView,
      componentType: encoding.startsWith('float') ? 5126
        : encoding.startsWith('ushort') ? 5123
        : encoding === 'signedByte3' ? 5120 : 5121,
      normalized: !encoding.startsWith('float'),
      count: options.colorCountMismatch ? 2 : 3,
      type: colorComponents === 3 ? 'VEC3' : 'VEC4',
    });
    attributes.COLOR_0 = accessors.length - 1;
  }
  if (tangentView !== null) {
    accessors.push({
      bufferView: tangentView,
      componentType: options.tangentBadFormat ? 5121 : 5126,
      ...(options.tangentBadFormat ? { normalized: true } : {}),
      count: options.tangentCountMismatch ? 2 : 3,
      type: 'VEC4',
    });
    attributes.TANGENT = accessors.length - 1;
  }
  const primitive: Record<string, unknown> = {
    attributes,
    indices: 4,
    mode: 4,
    ...(options.withMaterials || options.withTexture
      ? { material: options.invalidMaterialIndex ? 4 : 0 }
      : {}),
    ...(options.morph ? { targets: [{ POSITION: 0 }] } : {}),
  };

  const json: Record<string, unknown> = {
    asset: options.asset ?? { version: '2.0' },
    buffers: [{ byteLength, ...(options.externalBuffer ? { uri: 'missing.bin' } : {}) }],
    bufferViews,
    accessors,
    meshes: [{
      primitives: options.secondPrimitive ? [primitive, { ...primitive }] : [primitive],
    }],
    ...(options.withMaterials || options.withTexture ? {
      materials: [{
        name: 'test material',
        pbrMetallicRoughness: {
          baseColorFactor: [0.2, 0.3, 0.4, 1],
          metallicFactor: 0.7,
          roughnessFactor: 0.3,
          ...(options.withTexture ? { baseColorTexture: { index: 0 } } : {}),
        },
        emissiveFactor: [0.1, 0.2, 0.3],
        ...(options.withTexture ? { normalTexture: { index: 0, scale: 0.6 } } : {}),
      }],
    } : {}),
    ...(options.withTexture ? {
      textures: [{ source: options.invalidTextureSource ? 5 : 0 }],
      images: [{ bufferView: imageView, mimeType: 'image/png' }],
    } : {}),
    nodes: [
      { mesh: 0, skin: options.invalidSkinBinding ? 5 : 0 },
      { children: [2] },
      { translation: [1, 0, 0] },
    ],
    skins: [{
      joints: options.duplicateJoints ? [1, 2, 2] : options.invalidJointReference ? [1, 99] : [1, 2],
      inverseBindMatrices: 5,
    }],
    scenes: [{ nodes: [0, 1] }],
    scene: 0,
    animations: [{
      samplers: [{ input: 6, output: 7, interpolation: 'LINEAR' }],
      channels: [{
        sampler: 0,
        target: { node: options.invalidAnimationTarget ? 99 : 2, path: 'rotation' },
      }],
    }],
    ...(options.extensionsRequired === undefined ? {} : {
      extensionsUsed: options.extensionsRequired,
      extensionsRequired: options.extensionsRequired,
    }),
  };
  if (options.extension) json.extensionsUsed = ['EXT_unsupported_test'];

  const encoder = new TextEncoder();
  const jsonBytes = encoder.encode(JSON.stringify(json));
  const jsonPadded = new Uint8Array((jsonBytes.byteLength + 3) & ~3);
  jsonPadded.fill(0x20);
  jsonPadded.set(jsonBytes);
  const bin = new Uint8Array(byteLength);
  let cursor = 0;
  for (const chunk of chunks) {
    bin.set(chunk, cursor);
    cursor += chunk.byteLength;
  }
  const totalLength = 12 + 8 + jsonPadded.byteLength + (options.externalBuffer ? 0 : 8 + ((bin.byteLength + 3) & ~3));
  const out = new Uint8Array(totalLength);
  const header = new DataView(out.buffer);
  header.setUint32(0, 0x46546c67, true);
  header.setUint32(4, 2, true);
  header.setUint32(8, totalLength, true);
  header.setUint32(12, jsonPadded.byteLength, true);
  header.setUint32(16, 0x4e4f534a, true);
  out.set(jsonPadded, 20);
  if (!options.externalBuffer) {
    const binHeader = 20 + jsonPadded.byteLength;
    header.setUint32(binHeader, (bin.byteLength + 3) & ~3, true);
    header.setUint32(binHeader + 4, 0x004e4942, true);
    out.set(bin, binHeader + 8);
  }
  return out;
}

function near(actual: number, expected: number, epsilon = 1e-5): void {
  assert.ok(Math.abs(actual - expected) <= epsilon, `expected ${actual} ≈ ${expected}`);
}

test('imports two-joint GLB and CPU deforms position and normal before and after TRS animation', () => {
  const bytes = makeFixture();
  const imported = parseSkinnedSceneGLB(bytes);
  assert.equal(imported.meshInstances.length, 1);
  assert.equal(imported.meshInstances[0]!.skin.joints.length, 2);
  assert.equal(imported.primitives.length, 1);
  assert.equal(imported.primitives[0]!.triangleCount, 1);
  assert.deepEqual([...imported.primitives[0]!.jointIndices0.slice(0, 8)], [0, 0, 0, 0, 0, 1, 0, 0]);
  assert.deepEqual([...imported.primitives[0]!.weights0.slice(0, 8)], [1, 0, 0, 0, 0.5, 0.5, 0, 0]);

  const instance = imported.meshInstances[0]!;
  const rest = imported.skinPrimitiveCpu(instance, 0);
  for (const [index, value] of [0, -1, 0, 0, 1, 0, 0, 0, 1].entries()) {
    near(rest.positions[index]!, value);
  }
  for (let vertex = 0; vertex < 3; vertex += 1) {
    near(rest.normals![vertex * 3]!, 1);
    near(rest.normals![vertex * 3 + 1]!, 0);
    near(rest.normals![vertex * 3 + 2]!, 0);
  }

  imported.animations[0]!.update(1);
  const animated = imported.skinPrimitiveCpu(instance, 0);
  near(animated.positions[0]!, 0);
  near(animated.positions[1]!, -1);
  near(animated.positions[3]!, 0);
  near(animated.positions[4]!, 0);
  near(animated.positions[6]!, 1);
  near(animated.positions[7]!, -1);
  near(animated.positions[8]!, 1);
  near(animated.normals![0]!, 1);
  near(animated.normals![1]!, 0);
  near(animated.normals![3]!, Math.SQRT1_2);
  near(animated.normals![4]!, Math.SQRT1_2);
  near(animated.normals![6]!, 0);
  near(animated.normals![7]!, 1);

  imported.animations[0]!.reset();
  const reset = imported.skinPrimitiveCpu(instance, 0);
  near(reset.positions[7]!, 0);
  near(reset.normals![3]!, 1);
});

test('rejects repeated non-zero joint influences while accepting zero-weight duplicates', () => {
  assert.doesNotThrow(() => parseSkinnedSceneGLB(makeFixture()));
  assert.throws(() => parseSkinnedSceneGLB(makeFixture({ duplicateInfluence: true })), /repeats joint 0 with non-zero weights/);
});

test('retained GPU skin attributes count against maxOutputBytes', () => {
  assert.throws(() => parseSkinnedSceneGLB(makeFixture(), { maxOutputBytes: 179 }), /memory limit exceeded/i);
});

test('retains shared core material descriptors and normalized TEXCOORD_0 without claiming rendering', () => {
  const imported = parseSkinnedSceneGLB(makeFixture({ withMaterials: true, withUv: true, secondPrimitive: true }));
  assert.equal(imported.materials.length, 1);
  assert.equal(imported.materials[0]!.sourceIndex, 0);
  assert.deepEqual(imported.materials[0]!.parameters.pbrMetallicRoughness.baseColorFactor, [0.2, 0.3, 0.4, 1]);
  assert.equal(imported.materials[0]!.parameters.pbrMetallicRoughness.metallicFactor, 0.7);
  assert.equal(imported.materials[0]!.parameters.pbrMetallicRoughness.roughnessFactor, 0.3);
  assert.deepEqual(imported.materials[0]!.parameters.emissiveFactor, [0.1, 0.2, 0.3]);
  assert.equal(imported.primitives[0]!.materialIndex, 0);
  assert.equal(imported.primitives[0]!.material, imported.primitives[1]!.material);
  assert.deepEqual([...imported.primitives[0]!.texcoords0!], [0, 0, 1, 0, 0, 1]);
  assert.equal(imported.defaultMaterial.sourceIndex, null);
});

test('retains embedded texture descriptors lazily and rejects texture references without UV', () => {
  const imported = parseSkinnedSceneGLB(makeFixture({ withTexture: true, withUv: true }));
  assert.equal(imported.primitives[0]!.material.textures.baseColor!.index, 0);
  assert.equal(imported.primitives[0]!.material.textures.baseColor!.colorSpace, 'srgb');
  assert.equal(imported.primitives[0]!.material.textures.normal!.scale, 0.6);
  assert.equal(typeof imported.resolveTextureImages, 'function');
  assert.throws(() => parseSkinnedSceneGLB(makeFixture({ withTexture: true })), /textured material but has no TEXCOORD_0/i);
  assert.throws(() => parseSkinnedSceneGLB(makeFixture({ withTexture: true, withUv: true, invalidTextureSource: true })), /textures\[0\]\.source/i);
  assert.throws(() => parseSkinnedSceneGLB(makeFixture({ withMaterials: true, invalidMaterialIndex: true })), /material must be an integer/i);
});

test('retained TEXCOORD_0 counts against maxOutputBytes and validates vertex count', () => {
  assert.throws(() => parseSkinnedSceneGLB(makeFixture({ withUv: true }), { maxOutputBytes: 180 }), /memory limit exceeded/i);
  assert.throws(() => parseSkinnedSceneGLB(makeFixture({ withUv: true, mismatchedUvCount: true })), /POSITION and TEXCOORD_0 counts must match/i);
});

test('rejects malformed and unsupported required extension declarations before skinned decode', () => {
  assert.throws(
    () => parseSkinnedSceneGLB(makeFixture({ extensionsRequired: [] })),
    /extensionsRequired must contain at least one extension when present/,
  );
  assert.throws(
    () => parseSkinnedSceneGLB(makeFixture({ extensionsRequired: ['EXT_skinned_unsupported'] })),
    /extensionsRequired are not supported: EXT_skinned_unsupported/,
  );
});

test('strict static importer continues to reject skinned GLB input', () => {
  assert.throws(
    () => parseStaticGLB(makeFixture(), { sceneHandling: 'external', animationHandling: 'external' }),
    /skins are unsupported/i,
  );
});

test('rejects invalid animation targets, skin bindings, and joint references', () => {
  assert.throws(() => parseSkinnedSceneGLB(makeFixture({ invalidAnimationTarget: true })), /target\.node must be an integer/i);
  assert.throws(() => parseSkinnedSceneGLB(makeFixture({ duplicateJoints: true })), /must be unique/i);
  assert.throws(() => parseSkinnedSceneGLB(makeFixture({ invalidSkinBinding: true })), /nodes\[0\]\.skin must be an integer/i);
  assert.throws(() => parseSkinnedSceneGLB(makeFixture({ invalidJointReference: true })), /joints\[1\] must be an integer/i);
});

test('rejects missing/unsupported skin attributes and accessor count mismatches', () => {
  assert.throws(() => parseSkinnedSceneGLB(makeFixture({ missingJoints: true })), /requires JOINTS_0/i);
  assert.throws(() => parseSkinnedSceneGLB(makeFixture({ unsupportedAttribute: true })), /JOINTS_1.*outside/i);
  assert.throws(() => parseSkinnedSceneGLB(makeFixture({ mismatchedNormalCount: true })), /counts must match/i);
});

test('accepts and retains core COLOR_0 encodings and FLOAT VEC4 tangents', () => {
  for (const colorEncoding of [
    'float3', 'float4', 'ubyte3', 'ubyte4', 'ushort3', 'ushort4',
  ] as const) {
    const imported = parseSkinnedSceneGLB(makeFixture({ colorEncoding, withTangents: true }));
    const primitive = imported.primitives[0]!;
    assert.equal(primitive.colors0!.length, 3 * (colorEncoding.endsWith('3') ? 3 : 4));
    assert.equal(primitive.tangents!.length, 12);
    assert.deepEqual([...primitive.tangents!], [
      1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1,
    ]);
    assert.equal(primitive.attributeAccessors.color0, 8);
    assert.equal(primitive.attributeAccessors.tangent, 9);
  }
  const normalized = parseSkinnedSceneGLB(makeFixture({ colorEncoding: 'ubyte3' }));
  const expectedColors = [1, 128 / 255, 64 / 255, 1, 128 / 255, 64 / 255, 1, 128 / 255, 64 / 255];
  [...normalized.primitives[0]!.colors0!].forEach((value, index) => {
    assert.ok(Math.abs(value - expectedColors[index]!) < 1e-7);
  });
  assert.equal(parseSkinnedSceneGLB(makeFixture()).primitives[0]!.colors0, null);
  assert.equal(parseSkinnedSceneGLB(makeFixture()).primitives[0]!.tangents, null);
});

test('rejects unsupported or malformed COLOR_0 accessors and values', () => {
  assert.throws(() => parseSkinnedSceneGLB(makeFixture({ colorEncoding: 'signedByte3' })),
    /COLOR_0 must be FLOAT or normalized UNSIGNED_BYTE\/SHORT/);
  assert.throws(() => parseSkinnedSceneGLB(makeFixture({ colorEncoding: 'ubyte3', colorCountMismatch: true })),
    /POSITION and COLOR_0 counts must match/);
  const clamped = parseSkinnedSceneGLB(makeFixture({ colorEncoding: 'float4', colorOutOfRange: true }));
  assert.equal(clamped.primitives[0]!.colors0![0], 1);
  assert.throws(() => parseSkinnedSceneGLB(makeFixture({ colorEncoding: 'float4', colorNonFinite: true })),
    /COLOR_0 component .* finite/);
});

test('rejects malformed TANGENT format, count, finite data, unit XYZ and handedness', () => {
  assert.throws(() => parseSkinnedSceneGLB(makeFixture({ withTangents: true, tangentBadFormat: true })),
    /TANGENT must be an unnormalized FLOAT VEC4/);
  assert.throws(() => parseSkinnedSceneGLB(makeFixture({ withTangents: true, tangentCountMismatch: true })),
    /POSITION and TANGENT counts must match/);
  assert.throws(() => parseSkinnedSceneGLB(makeFixture({ withTangents: true, tangentNonFinite: true })),
    /TANGENT component .* finite/);
  assert.throws(() => parseSkinnedSceneGLB(makeFixture({ withTangents: true, tangentNonUnit: true })),
    /TANGENT\[0\]\.xyz must be unit length/);
  assert.throws(() => parseSkinnedSceneGLB(makeFixture({ withTangents: true, tangentBadHandedness: true })),
    /TANGENT\[0\]\.w must be exactly \+1 or -1/);
});

test('retained COLOR_0 and TANGENT arrays count against maxOutputBytes', () => {
  assert.throws(
    () => parseSkinnedSceneGLB(makeFixture({ colorEncoding: 'ubyte3' }), { maxOutputBytes: 215 }),
    /memory limit exceeded/i,
  );
  assert.doesNotThrow(
    () => parseSkinnedSceneGLB(makeFixture({ colorEncoding: 'ubyte3' }), { maxOutputBytes: 216 }),
  );
  assert.throws(
    () => parseSkinnedSceneGLB(makeFixture({ withTangents: true }), { maxOutputBytes: 227 }),
    /memory limit exceeded/i,
  );
});

test('validates skinned vertex accessor alignment and shared bufferView stride', () => {
  assert.throws(
    () => parseSkinnedSceneGLB(makeFixture({ misalignedJoints: true })),
    /JOINTS_0 accessor\.byteOffset must be aligned to four bytes/,
  );
  assert.throws(
    () => parseSkinnedSceneGLB(makeFixture({ sharedAttributeViewWithoutStride: true })),
    /bufferViews\[0\] is shared by multiple vertex attribute accessors and must define byteStride/,
  );
  assert.throws(
    () => parseSkinnedSceneGLB(makeFixture({ sparseJoints: true, misalignedSparseJoints: true })),
    /JOINTS_0 accessor\.sparse\.values\.byteOffset must be aligned to four bytes/,
  );
});

test('accepts valid interleaved and sparse skinned vertex attributes', () => {
  const interleaved = parseSkinnedSceneGLB(makeFixture({ interleavedAttributes: true }));
  assert.deepEqual([...interleaved.primitives[0]!.positions], [0, -1, 0, 0, 1, 0, 0, 0, 1]);
  assert.deepEqual([...interleaved.primitives[0]!.normals], [1, 0, 0, 1, 0, 0, 1, 0, 0]);

  const sparse = parseSkinnedSceneGLB(makeFixture({ sparseJoints: true }));
  assert.deepEqual(
    [...sparse.primitives[0]!.jointIndices0],
    [0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0],
  );
});

test('rejects external buffers, extensions, and morph targets', () => {
  assert.throws(() => parseSkinnedSceneGLB(makeFixture({ externalBuffer: true })), /external and data-uri buffers/i);
  assert.throws(() => parseSkinnedSceneGLB(makeFixture({ extension: true })), /extensionsUsed are not supported/i);
  assert.throws(() => parseSkinnedSceneGLB(makeFixture({ morph: true })), /targets morph features are not supported/i);
});

test('validates asset.version and asset.minVersion using the skinned importer error type', () => {
  for (const asset of [{ version: '2.0' }, { version: '2.0', minVersion: '2.0' }, { version: '2.0', minVersion: '1.0' }]) {
    assert.equal(parseSkinnedSceneGLB(makeFixture({ asset })).meshInstances.length, 1);
  }

  for (const asset of [
    {},
    { version: 2 },
    { version: '2.0.0' },
    { version: '2.0', minVersion: 2 },
    { version: '2.0', minVersion: '2.0.0' },
    { version: '2.0', minVersion: '2.1' },
    { version: '2.1', minVersion: '2.0' },
  ]) {
    assert.throws(() => parseSkinnedSceneGLB(makeFixture({ asset })), GltfSkinnedSceneError);
  }
});
