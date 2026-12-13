import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticGLB, type StaticPrimitive } from '../src/terra/gltf/gltf-static-mesh.ts';
import {
  GltfTextureTransformBindingError,
  prepareGltfTextureTransformBinding,
} from '../src/terra/gltf/materials/gltf-texture-transform-binding.ts';
import { createGltfTextureTransformGpuFixtureGlb } from './terra-gltf-texture-transform-gpu.browser.ts';

function fixture(): { document: Record<string, unknown>; primitive: StaticPrimitive; textureInfo: unknown } {
  const source = createGltfTextureTransformGpuFixtureGlb();
  const parsed = parseGLB(source);
  const document = parsed.json as Record<string, unknown>;
  const imported = parseStaticGLB(source, {
    textureHandling: 'external',
    textureTransformHandling: 'external',
  });
  if (imported.primitives.length !== 1) throw new Error('expected one imported static primitive');
  const textureInfo = imported.materials[0]!.textureInfos?.baseColor;
  if (!textureInfo) throw new Error('static importer must preserve baseColor TextureInfo');
  return { document, primitive: imported.primitives[0]!, textureInfo };
}

test('binds each TextureInfo to its extension-selected TEXCOORD set and f32 transform', () => {
  const { document, primitive, textureInfo } = fixture();
  const sourceUv = primitive.attributes.TEXCOORD_1!.values.slice();
  const binding = prepareGltfTextureTransformBinding(document, textureInfo, primitive);
  assert.ok(binding);
  assert.equal(binding.textureIndex, 0);
  assert.equal(binding.texCoord, 1);
  assert.equal(binding.vertexCount, 96);
  assert.equal(binding.uvValues.length, 192);
  assert.deepEqual(binding.transform.offset, [Math.fround(0.1), Math.fround(0.05)]);
  assert.deepEqual(binding.transform.scale, [2, -1.5]);
  assert.equal(binding.transform.rotation, Math.fround(Math.PI / 2));
  assert.deepEqual(primitive.attributes.TEXCOORD_1!.values, sourceUv);
});

test('uses safe identity defaults and default TEXCOORD_0; absent texture returns null', () => {
  const { document, primitive } = fixture();
  const binding = prepareGltfTextureTransformBinding(document, { index: 0 }, primitive);
  assert.ok(binding);
  assert.equal(binding.textureIndex, 0);
  assert.equal(binding.texCoord, 0);
  assert.deepEqual(binding.transform, {
    offset: [0, 0],
    rotation: 0,
    scale: [1, 1],
    texCoord: 0,
  });
  assert.deepEqual(binding.uvValues, Float32Array.from(primitive.attributes.TEXCOORD_0!.values));
  assert.equal(prepareGltfTextureTransformBinding(document, undefined, primitive), null);
  assert.equal(prepareGltfTextureTransformBinding(document, null, primitive), null);
});

test('rejects a missing selected UV set, mismatched count, and unsupported encodings', () => {
  const { document, primitive, textureInfo } = fixture();
  const noUv = {
    ...primitive,
    attributes: { ...primitive.attributes },
  };
  delete noUv.attributes.TEXCOORD_1;
  assert.throws(
    () => prepareGltfTextureTransformBinding(document, textureInfo, noUv),
    /TEXCOORD_1 must be an object/,
  );

  const mismatch = {
    ...primitive,
    attributes: {
      ...primitive.attributes,
      TEXCOORD_1: { ...primitive.attributes.TEXCOORD_1!, count: 95 },
    },
  };
  assert.throws(
    () => prepareGltfTextureTransformBinding(document, textureInfo, mismatch),
    /values length must equal count \* 2/,
  );

  const signedInteger = {
    ...primitive,
    attributes: {
      ...primitive.attributes,
      TEXCOORD_1: {
        ...primitive.attributes.TEXCOORD_1!,
        componentType: 5122,
        normalized: true,
      },
    },
  };
  assert.throws(
    () => prepareGltfTextureTransformBinding(document, textureInfo, signedInteger),
    /FLOAT VEC2 or normalized UNSIGNED_BYTE\/UNSIGNED_SHORT/,
  );
});

test('accepts normalized unsigned UV accessors and returns a detached Float32 copy', () => {
  const { document, primitive } = fixture();
  const values = new Float64Array(primitive.positions.length / 3 * 2);
  for (let i = 0; i < values.length; i += 2) {
    values[i] = 0.25;
    values[i + 1] = 0.75;
  }
  const withNormalizedUvs = {
    ...primitive,
    attributes: {
      ...primitive.attributes,
      TEXCOORD_0: {
        ...primitive.attributes.TEXCOORD_0!,
        values,
        componentType: 5121,
        normalized: true,
      },
    },
  };
  const binding = prepareGltfTextureTransformBinding(document, { index: 0 }, withNormalizedUvs);
  assert.ok(binding);
  assert.equal(binding.texCoord, 0);
  assert.deepEqual(binding.uvValues, Float32Array.from(values));
  binding.uvValues[0] = 99;
  assert.equal(values[0], 0.25);
});

test('rejects malformed texture indexes and non-finite UV values', () => {
  const { document, primitive } = fixture();
  assert.throws(
    () => prepareGltfTextureTransformBinding(document, { index: 2 }, primitive),
    GltfTextureTransformBindingError,
  );
  const badUvValues = primitive.attributes.TEXCOORD_0!.values.slice();
  badUvValues[0] = NaN;
  const malformed = {
    ...primitive,
    attributes: {
      ...primitive.attributes,
      TEXCOORD_0: { ...primitive.attributes.TEXCOORD_0!, values: badUvValues },
    },
  };
  assert.throws(
    () => prepareGltfTextureTransformBinding(document, { index: 0 }, malformed),
    /values\[0\] must be finite/,
  );
});
