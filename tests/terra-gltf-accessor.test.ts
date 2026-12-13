import test from 'node:test';
import assert from 'node:assert/strict';
import { AccessorError, MAX_ACCESSOR_DECODED_BYTES, readAccessor } from '../src/terra/gltf/gltf-accessor.ts';

function doc(accessors: unknown[], bufferViews: unknown[], byteLength: number) {
  return { buffers: [{ byteLength }], bufferViews, accessors };
}

test('reads tightly packed values and byte offsets', () => {
  const bytes = new Uint8Array([99, 0, 0, 0, 0, 0, 128, 63, 0, 0, 0, 64]);
  const gltf = doc(
    [{ bufferView: 0, byteOffset: 4, componentType: 5126, count: 2, type: 'SCALAR' }],
    [{ buffer: 0, byteLength: bytes.length }],
    bytes.length,
  );
  const result = readAccessor(gltf, [bytes], 0);
  assert.equal(result.componentsPerElement, 1);
  assert.deepEqual(Array.from(result.values), [1, 2]);
});

test('reads interleaved elements with bufferView byteStride and preserves element dimensions', () => {
  const bytes = new Uint8Array([1, 2, 3, 90, 4, 5, 6, 91]);
  const gltf = doc(
    [{ bufferView: 0, componentType: 5121, count: 2, type: 'VEC3' }],
    [{ buffer: 0, byteLength: bytes.length, byteStride: 4 }],
    bytes.length,
  );
  const result = readAccessor(gltf, [bytes], 0);
  assert.equal(result.componentsPerElement, 3);
  assert.deepEqual(Array.from(result.values), [1, 2, 3, 4, 5, 6]);
});

test('normalizes signed and unsigned integer components using glTF ranges', () => {
  const bytes = new Uint8Array([0x80, 0x7f, 0xff, 0xff, 0xff, 0x7f]);
  const gltf = doc(
    [
      { bufferView: 0, componentType: 5120, count: 2, type: 'SCALAR', normalized: true },
      { bufferView: 1, componentType: 5123, count: 2, type: 'SCALAR', normalized: true },
    ],
    [
      { buffer: 0, byteLength: 2 },
      { buffer: 0, byteOffset: 2, byteLength: 4 },
    ],
    bytes.length,
  );
  assert.deepEqual(Array.from(readAccessor(gltf, [bytes], 0).values), [-1, 1]);
  const unsigned = Array.from(readAccessor(gltf, [bytes], 1).values);
  assert.equal(unsigned[0], 1);
  assert.equal(unsigned[1], 32767 / 65535);
});

test('keeps unsigned 32-bit integer accessor values exact', () => {
  const bytes = new Uint8Array([0xff, 0xff, 0xff, 0xff]);
  const gltf = doc(
    [{ bufferView: 0, componentType: 5125, count: 1, type: 'SCALAR' }],
    [{ buffer: 0, byteLength: 4 }],
    4,
  );
  assert.equal(readAccessor(gltf, [bytes], 0).values[0], 4294967295);
});

test('applies sparse values over a zero-initialized accessor', () => {
  const bytes = new Uint8Array([1, 3, 0, 0, 10, 20]);
  const gltf = doc(
    [{
      componentType: 5121,
      count: 4,
      type: 'SCALAR',
      sparse: {
        count: 2,
        indices: { bufferView: 0, componentType: 5121 },
        values: { bufferView: 1 },
      },
    }],
    [
      { buffer: 0, byteOffset: 0, byteLength: 2 },
      { buffer: 0, byteOffset: 4, byteLength: 2 },
    ],
    bytes.length,
  );
  assert.deepEqual(Array.from(readAccessor(gltf, [bytes], 0).values), [0, 10, 0, 20]);
});

test('decodes a large sparse accessor without changing sparse value order', () => {
  const count = 2048;
  const bytes = new Uint8Array(count * 3);
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < count; i += 1) {
    view.setUint16(i * 2, i, true);
    bytes[count * 2 + i] = i & 0xff;
  }
  const gltf = doc(
    [{
      componentType: 5121,
      count,
      type: 'SCALAR',
      sparse: {
        count,
        indices: { bufferView: 0, componentType: 5123 },
        values: { bufferView: 1 },
      },
    }],
    [
      { buffer: 0, byteOffset: 0, byteLength: count * 2 },
      { buffer: 0, byteOffset: count * 2, byteLength: count },
    ],
    bytes.byteLength,
  );
  const result = readAccessor(gltf, [bytes], 0);
  assert.equal(result.values.length, count);
  assert.equal(result.values[0], 0);
  assert.equal(result.values[255], 255);
  assert.equal(result.values[256], 0);
  assert.equal(result.values[count - 1], (count - 1) & 0xff);
});

test('rejects a sparse accessor with zero deviations', () => {
  const gltf = doc(
    [{ componentType: 5121, count: 1, type: 'SCALAR', sparse: { count: 0 } }],
    [],
    0,
  );
  assert.throws(() => readAccessor(gltf, [], 0), /sparse.count must be at least 1/);
});

test('rejects target and byteStride on sparse indices and values views', () => {
  const bytes = new Uint8Array([0, 0, 9]);
  const makeSparseDocument = (indexView: Record<string, unknown>, valueView: Record<string, unknown>) =>
    doc(
      [{
        componentType: 5121,
        count: 1,
        type: 'SCALAR',
        sparse: {
          count: 1,
          indices: { bufferView: 0, componentType: 5121 },
          values: { bufferView: 1 },
        },
      }],
      [
        { buffer: 0, byteOffset: 0, byteLength: 1, ...indexView },
        { buffer: 0, byteOffset: 2, byteLength: 1, ...valueView },
      ],
      bytes.byteLength,
    );

  assert.throws(
    () => readAccessor(makeSparseDocument({ target: 34962 }, {}), [bytes], 0),
    /sparse indices bufferView must not define target or byteStride/,
  );
  assert.throws(
    () => readAccessor(makeSparseDocument({ byteStride: 4 }, {}), [bytes], 0),
    /sparse indices bufferView must not define target or byteStride/,
  );
  assert.throws(
    () => readAccessor(makeSparseDocument({}, { target: 34962 }), [bytes], 0),
    /sparse values bufferView must not define target or byteStride/,
  );
  assert.throws(
    () => readAccessor(makeSparseDocument({}, { byteStride: 4 }), [bytes], 0),
    /sparse values bufferView must not define target or byteStride/,
  );
});

test('returns zeros for a base accessor without a bufferView and accepts sparse overrides', () => {
  const gltf = doc(
    [{ componentType: 5126, count: 3, type: 'VEC2' }],
    [],
    0,
  );
  assert.deepEqual(Array.from(readAccessor(gltf, [], 0).values), [0, 0, 0, 0, 0, 0]);
});

test('rejects a small decoded array when a per-call byte limit is too low', () => {
  const gltf = doc(
    [{ componentType: 5126, count: 2, type: 'VEC3' }],
    [],
    0,
  );
  assert.throws(
    () => readAccessor(gltf, [], 0, { maxDecodedBytes: 47 }),
    /maximum decoded size \(47 bytes\)/,
  );
});

test('allows a small decoded array when the per-call byte limit is raised', () => {
  const gltf = doc(
    [{ componentType: 5126, count: 2, type: 'VEC3' }],
    [],
    0,
  );
  const result = readAccessor(gltf, [], 0, { maxDecodedBytes: 48 });
  assert.deepEqual(Array.from(result.values), [0, 0, 0, 0, 0, 0]);
});

test('rejects oversized accessors before allocating decoded memory', () => {
  const hugeAccessor = doc(
    [{ componentType: 5126, count: 1_000_000_000, type: 'MAT4' }],
    [],
    0,
  );
  const overflowingAccessor = doc(
    [{ componentType: 5126, count: Number.MAX_SAFE_INTEGER, type: 'VEC4' }],
    [],
    0,
  );
  assert.throws(
    () => readAccessor(hugeAccessor, [], 0),
    new RegExp(`maximum decoded size \\(${MAX_ACCESSOR_DECODED_BYTES} bytes\\)`),
  );
  assert.throws(
    () => readAccessor(overflowingAccessor, [], 0),
    /decoded element count exceeds safe integer range/,
  );
});

test('rejects byteOffset without bufferView and accessor count below one', () => {
  const noViewOffset = doc(
    [{ byteOffset: 0, componentType: 5126, count: 1, type: 'SCALAR' }],
    [],
    0,
  );
  const zeroCount = doc(
    [{ componentType: 5126, count: 0, type: 'SCALAR' }],
    [],
    0,
  );
  assert.throws(() => readAccessor(noViewOffset, [], 0), /byteOffset must not be set when bufferView is absent/);
  assert.throws(() => readAccessor(zeroCount, [], 0), /count must be at least 1/);
});

test('decodes matrix column padding for byte and short matrix components', () => {
  const byteMatrix = new Uint8Array([
    1, 2, 0, 0,
    3, 4, 0, 0,
  ]);
  const shortMatrix = new Uint8Array([
    1, 0, 2, 0, 3, 0, 0, 0,
    4, 0, 5, 0, 6, 0, 0, 0,
    7, 0, 8, 0, 9, 0, 0, 0,
  ]);
  const gltf = doc(
    [
      { bufferView: 0, componentType: 5121, count: 1, type: 'MAT2' },
      { bufferView: 1, componentType: 5123, count: 1, type: 'MAT3' },
    ],
    [
      { buffer: 0, byteLength: byteMatrix.length },
      { buffer: 0, byteOffset: byteMatrix.length, byteLength: shortMatrix.length },
    ],
    byteMatrix.length + shortMatrix.length,
  );
  assert.deepEqual(Array.from(readAccessor(gltf, [new Uint8Array([...byteMatrix, ...shortMatrix])], 0).values), [1, 2, 3, 4]);
  assert.deepEqual(Array.from(readAccessor(gltf, [new Uint8Array([...byteMatrix, ...shortMatrix])], 1).values), [1, 2, 3, 4, 5, 6, 7, 8, 9]);
});

test('accepts omitted trailing padding after the final matrix column', () => {
  const bytes = new Uint8Array(22);
  const view = new DataView(bytes.buffer);
  [1, 2, 3, 4, 5, 6, 7, 8, 9].forEach((value, index) => {
    const column = Math.floor(index / 3);
    const row = index % 3;
    const offset = column * 8 + row * 2;
    view.setUint16(offset, value, true);
  });
  const gltf = doc(
    [{ bufferView: 0, componentType: 5123, count: 1, type: 'MAT3' }],
    [{ buffer: 0, byteLength: bytes.byteLength }],
    bytes.byteLength,
  );
  assert.deepEqual(Array.from(readAccessor(gltf, [bytes], 0).values), [1, 2, 3, 4, 5, 6, 7, 8, 9]);
});

test('rejects misaligned base, matrix, and sparse accessor data', () => {
  const bytes = new Uint8Array(32);
  const makeDoc = (accessor: unknown, views: unknown[]) => doc([accessor], views, bytes.byteLength);

  assert.throws(
    () => readAccessor(
      makeDoc({ bufferView: 0, byteOffset: 1, componentType: 5123, count: 1, type: 'SCALAR' }, [
        { buffer: 0, byteLength: 8 },
      ]),
      [bytes],
      0,
    ),
    /byte offsets are not aligned to component size/,
  );
  assert.throws(
    () => readAccessor(
      makeDoc({ bufferView: 0, componentType: 5121, count: 1, type: 'MAT2' }, [
        { buffer: 0, byteOffset: 2, byteLength: 8 },
      ]),
      [bytes],
      0,
    ),
    /matrix data is not aligned to four-byte column boundaries/,
  );

  const sparseAccessor = {
    componentType: 5123,
    count: 1,
    type: 'SCALAR',
    sparse: {
      count: 1,
      indices: { bufferView: 0, byteOffset: 1, componentType: 5123 },
      values: { bufferView: 1 },
    },
  };
  assert.throws(
    () => readAccessor(makeDoc(sparseAccessor, [
      { buffer: 0, byteLength: 8 },
      { buffer: 0, byteOffset: 8, byteLength: 8 },
    ]), [bytes], 0),
    /sparse indices are not aligned to component size/,
  );
  const misalignedSparseValues = {
    ...sparseAccessor,
    sparse: {
      ...sparseAccessor.sparse,
      indices: { bufferView: 0, componentType: 5121 },
      values: { bufferView: 1, byteOffset: 1 },
    },
  };
  assert.throws(
    () => readAccessor(makeDoc(misalignedSparseValues, [
      { buffer: 0, byteLength: 1 },
      { buffer: 0, byteOffset: 4, byteLength: 8 },
    ]), [bytes], 0),
    /sparse values are not aligned to component size/,
  );
});

test('rejects accessor reads that exceed bufferView or declared binary bounds', () => {
  const bytes = new Uint8Array([1, 2, 3]);
  const tooMany = doc(
    [{ bufferView: 0, componentType: 5121, count: 4, type: 'SCALAR' }],
    [{ buffer: 0, byteLength: 3 }],
    3,
  );
  assert.throws(() => readAccessor(tooMany, [bytes], 0), AccessorError);

  const bufferShort = doc(
    [{ bufferView: 0, componentType: 5121, count: 1, type: 'SCALAR' }],
    [{ buffer: 0, byteLength: 3 }],
    4,
  );
  assert.throws(() => readAccessor(bufferShort, [bytes], 0), /shorter than declared byteLength/);
});

test('rejects invalid formats, alignment, and malformed sparse indices', () => {
  const basic = (accessor: unknown, view: unknown, bytes = new Uint8Array(16)) =>
    doc([accessor], [view], bytes.length);
  assert.throws(
    () => readAccessor(basic({ bufferView: 0, componentType: 5122, count: 1, type: 'VEC3' }, { buffer: 0, byteLength: 16, byteStride: 4 }), [new Uint8Array(16)], 0),
    /smaller than its element size/,
  );
  assert.throws(
    () => readAccessor(basic({ bufferView: 0, componentType: 5126, count: 1, type: 'VEC3' }, { buffer: 0, byteLength: 16, byteStride: 6 }), [new Uint8Array(16)], 0),
    /multiple of 4/,
  );
  const sparseBytes = new Uint8Array([2, 0, 7, 8]);
  const sparseDoc = doc(
    [{
      componentType: 5121, count: 2, type: 'SCALAR',
      sparse: { count: 1, indices: { bufferView: 0, componentType: 5121 }, values: { bufferView: 1 } },
    }],
    [{ buffer: 0, byteLength: 1 }, { buffer: 0, byteOffset: 2, byteLength: 2 }],
    sparseBytes.length,
  );
  assert.throws(() => readAccessor(sparseDoc, [sparseBytes], 0), /out of range/);
});
