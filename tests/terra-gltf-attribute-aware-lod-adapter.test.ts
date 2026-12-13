import assert from 'node:assert/strict';
import test from 'node:test';
import type { StaticAttribute, StaticPrimitive } from '../src/terra/gltf/gltf-static-mesh.ts';
import {
  adaptStaticPrimitiveForAttributeAwareLod,
  GltfAttributeAwareLodAdapterError,
} from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';

function attribute(
  values: number[],
  componentsPerElement: number,
  componentType = 5126,
  normalized = false,
): StaticAttribute {
  return {
    values: new Float64Array(values),
    count: values.length / componentsPerElement,
    componentsPerElement,
    componentType,
    normalized,
  };
}

function makePrimitive(): StaticPrimitive {
  const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  const normals = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]);
  return {
    meshIndex: 0,
    primitiveIndex: 0,
    mode: 4,
    positions,
    normals,
    indices: new Uint32Array([0, 1, 2]),
    attributes: {
      POSITION: attribute([...positions], 3),
      NORMAL: attribute([...normals], 3),
      TEXCOORD_0: attribute([0, 0, 1, 0, 0, 1], 2, 5123, true),
      COLOR_0: attribute([1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1], 4, 5121, true),
      TANGENT: attribute([1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1], 4),
    },
  };
}

test('converts eligible imported static attributes into simplifier Float32 arrays without changing source data', () => {
  const primitive = makePrimitive();
  const sourcePositionValues = primitive.attributes.POSITION!.values.slice();
  const sourceUvValues = primitive.attributes.TEXCOORD_0!.values.slice();
  const sourceColorValues = primitive.attributes.COLOR_0!.values.slice();

  const input = adaptStaticPrimitiveForAttributeAwareLod(primitive);

  assert.strictEqual(input.positions, primitive.positions);
  assert.strictEqual(input.indices, primitive.indices);
  assert.ok(input.attributes.NORMAL instanceof Float32Array);
  assert.ok(input.attributes.TEXCOORD_0 instanceof Float32Array);
  assert.ok(input.attributes.COLOR_0 instanceof Float32Array);
  assert.ok(input.attributes.TANGENT instanceof Float32Array);
  assert.notStrictEqual(input.attributes.NORMAL, primitive.attributes.NORMAL!.values);
  assert.deepEqual([...input.attributes.NORMAL!], [...primitive.normals!]);
  assert.deepEqual([...input.attributes.TEXCOORD_0!], [0, 0, 1, 0, 0, 1]);
  assert.deepEqual([...input.attributes.COLOR_0!], [1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1]);
  assert.deepEqual([...input.attributes.TANGENT!], [1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1]);
  assert.deepEqual(primitive.attributes.POSITION!.values, sourcePositionValues);
  assert.deepEqual(primitive.attributes.TEXCOORD_0!.values, sourceUvValues);
  assert.deepEqual(primitive.attributes.COLOR_0!.values, sourceColorValues);
});

test('validates normalized tangent XYZ and exact handedness signs', () => {
  const validNegativeHandedness = makePrimitive();
  for (let vertex = 0; vertex < 3; vertex += 1) {
    validNegativeHandedness.attributes.TANGENT!.values[vertex * 4 + 3] = -1;
  }
  assert.deepEqual(
    [...adaptStaticPrimitiveForAttributeAwareLod(validNegativeHandedness).attributes.TANGENT!],
    [1, 0, 0, -1, 1, 0, 0, -1, 1, 0, 0, -1],
  );

  for (const invalidW of [0, 0.5, -0.5]) {
    const invalid = makePrimitive();
    invalid.attributes.TANGENT!.values[3] = invalidW;
    assert.throws(
      () => adaptStaticPrimitiveForAttributeAwareLod(invalid),
      /must be exactly \+1 or -1/,
    );
  }

  const nonUnit = makePrimitive();
  nonUnit.attributes.TANGENT!.values[0] = 0.9;
  assert.throws(
    () => adaptStaticPrimitiveForAttributeAwareLod(nonUnit),
    /must be unit length within Float32 rounding tolerance/,
  );

  const nonOrthogonal = makePrimitive();
  nonOrthogonal.attributes.NORMAL!.values[0] = 0.2;
  nonOrthogonal.attributes.NORMAL!.values[2] = Math.sqrt(1 - 0.2 * 0.2);
  nonOrthogonal.normals![0] = 0.2;
  nonOrthogonal.normals![2] = Math.sqrt(1 - 0.2 * 0.2);
  assert.throws(
    () => adaptStaticPrimitiveForAttributeAwareLod(nonOrthogonal),
    /must be orthogonal to NORMAL within the simplifier tolerance/,
  );
});

test('accepts three-component COLOR_0 and float TEXCOORD_0/COLOR_0 encodings', () => {
  const primitive = makePrimitive();
  primitive.attributes.TEXCOORD_0 = attribute([0, 0, 1, 0, 0, 1], 2);
  primitive.attributes.COLOR_0 = attribute([1, 0, 0, 0, 1, 0, 0, 0, 1], 3);

  const input = adaptStaticPrimitiveForAttributeAwareLod(primitive);
  assert.deepEqual([...input.attributes.TEXCOORD_0!], [0, 0, 1, 0, 0, 1]);
  assert.deepEqual([...input.attributes.COLOR_0!], [1, 0, 0, 0, 1, 0, 0, 0, 1]);
});

test('rejects unsupported semantics, malformed counts, and unsupported component formats', () => {
  const unsupportedSemantic = makePrimitive();
  unsupportedSemantic.attributes.JOINTS_0 = attribute([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 4, 5121, false);
  assert.throws(
    () => adaptStaticPrimitiveForAttributeAwareLod(unsupportedSemantic),
    (error: unknown) => error instanceof GltfAttributeAwareLodAdapterError && /unsupported vertex attribute/.test(error.message),
  );

  const badCount = makePrimitive();
  badCount.attributes.TEXCOORD_0 = { ...badCount.attributes.TEXCOORD_0!, count: 2 };
  assert.throws(() => adaptStaticPrimitiveForAttributeAwareLod(badCount), /malformed decoded values or vertex count/);

  const signedNormalizedUv = makePrimitive();
  signedNormalizedUv.attributes.TEXCOORD_0 = attribute([0, 0, 1, 0, 0, 1], 2, 5122, true);
  assert.throws(() => adaptStaticPrimitiveForAttributeAwareLod(signedNormalizedUv), /unsupported component type/);

  const nonnormalizedIntegerColor = makePrimitive();
  nonnormalizedIntegerColor.attributes.COLOR_0 = attribute([1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1], 4, 5121, false);
  assert.throws(() => adaptStaticPrimitiveForAttributeAwareLod(nonnormalizedIntegerColor), /unsupported component type/);
});

test('requires explicit NORMAL and rejects out-of-range color values and oversized geometry early', () => {
  const missingNormal = makePrimitive();
  delete missingNormal.attributes.NORMAL;
  missingNormal.normals = null;
  assert.throws(() => adaptStaticPrimitiveForAttributeAwareLod(missingNormal), /NORMAL is required/);

  const outOfRangeColor = makePrimitive();
  outOfRangeColor.attributes.COLOR_0 = attribute([1.01, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1], 4);
  assert.throws(() => adaptStaticPrimitiveForAttributeAwareLod(outOfRangeColor), /required \[0, 1\] value range/);

  const tooManyVertices = makePrimitive();
  tooManyVertices.positions = new Float32Array(32_769 * 3);
  tooManyVertices.indices = new Uint32Array([0, 1, 2]);
  assert.throws(() => adaptStaticPrimitiveForAttributeAwareLod(tooManyVertices), /bounded attribute-aware LOD geometry limits/);
});

test('rejects malformed null attribute records with an adapter diagnostic', () => {
  const malformed = makePrimitive();
  malformed.attributes.TEXCOORD_0 = null as never;
  assert.throws(
    () => adaptStaticPrimitiveForAttributeAwareLod(malformed),
    (error: unknown) => error instanceof GltfAttributeAwareLodAdapterError && /malformed decoded values/.test(error.message),
  );
});

test('rejects mismatched POSITION/NORMAL, missing POSITION, nonfinite conversion, and malformed geometry', () => {
  const mismatchedPosition = makePrimitive();
  mismatchedPosition.attributes.POSITION!.values[0] = 0.25;
  assert.throws(() => adaptStaticPrimitiveForAttributeAwareLod(mismatchedPosition), /does not match primitive.positions/);

  const missingPosition = makePrimitive();
  delete missingPosition.attributes.POSITION;
  assert.throws(() => adaptStaticPrimitiveForAttributeAwareLod(missingPosition), /POSITION is required/);

  const badNormal = makePrimitive();
  badNormal.normals![0] = 0.25;
  assert.throws(() => adaptStaticPrimitiveForAttributeAwareLod(badNormal), /does not match primitive.normals/);

  const float32Overflow = makePrimitive();
  float32Overflow.attributes.TEXCOORD_0 = attribute([0, 0, 1e100, 0, 0, 1], 2);
  assert.throws(() => adaptStaticPrimitiveForAttributeAwareLod(float32Overflow), /finite Float32/);

  const badIndex = makePrimitive();
  badIndex.indices[2] = 9;
  assert.throws(() => adaptStaticPrimitiveForAttributeAwareLod(badIndex), /references a missing vertex/);

  const badMode = makePrimitive();
  badMode.mode = 1 as 4;
  assert.throws(() => adaptStaticPrimitiveForAttributeAwareLod(badMode), /TRIANGLES/);
});
