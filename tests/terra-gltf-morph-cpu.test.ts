import assert from 'node:assert/strict';
import test from 'node:test';
import { GltfMorphCpuError, morphVertexAttributesCpu } from '../src/terra/gltf/animation/gltf-morph-cpu.ts';

interface AccessorInput {
  readonly values: number[];
  readonly type?: string;
  readonly componentType?: number;
  readonly normalized?: boolean;
}

function makeFixture(inputs: readonly AccessorInput[]) {
  const chunks: Uint8Array[] = [];
  const bufferViews: Record<string, unknown>[] = [];
  const accessors: Record<string, unknown>[] = [];
  let byteOffset = 0;
  for (const input of inputs) {
    const componentType = input.componentType ?? 5126;
    const bytesPerComponent = componentType === 5121 ? 1 : componentType === 5123 ? 2 : 4;
    const chunk = new Uint8Array(input.values.length * bytesPerComponent);
    const view = new DataView(chunk.buffer);
    input.values.forEach((value, index) => {
      const offset = index * bytesPerComponent;
      if (componentType === 5126) view.setFloat32(offset, value, true);
      else if (componentType === 5123) view.setUint16(offset, value, true);
      else view.setUint8(offset, value);
    });
    const type = input.type ?? 'VEC3';
    const components = type === 'SCALAR' ? 1 : type === 'VEC2' ? 2 : type === 'VEC3' ? 3 : type === 'VEC4' ? 4 : 1;
    bufferViews.push({ buffer: 0, byteOffset, byteLength: chunk.length });
    accessors.push({
      bufferView: bufferViews.length - 1,
      componentType,
      count: input.values.length / components,
      type,
      ...(input.normalized ? { normalized: true } : {}),
    });
    chunks.push(chunk);
    byteOffset += chunk.length;
  }
  const binary = new Uint8Array(byteOffset);
  let offset = 0;
  for (const chunk of chunks) {
    binary.set(chunk, offset);
    offset += chunk.length;
  }
  return {
    document: { buffers: [{ byteLength: binary.length }], bufferViews, accessors },
    binary,
  };
}

function baseAndTargets(includeNormal = true) {
  return makeFixture([
    { values: [1, 2, 3] }, // base POSITION
    ...(includeNormal ? [{ values: [0, 0, 1] }] : []), // base NORMAL
    { values: [2, 0, 0] }, // target 0 POSITION
    ...(includeNormal ? [{ values: [0, 1, 0] }] : []), // target 0 NORMAL
    { values: [0, -4, 1] }, // target 1 POSITION
    ...(includeNormal ? [{ values: [0, 0, -1] }] : []), // target 1 NORMAL
  ]);
}

function accessors(includeNormal = true) {
  return {
    position: 0,
    ...(includeNormal ? { normal: 1 } : {}),
    targets: includeNormal
      ? [{ position: 2, normal: 3 }, { position: 4, normal: 5 }]
      : [{ position: 1 }, { position: 2 }],
  };
}

function close(actual: ArrayLike<number>, expected: ArrayLike<number>, tolerance = 1e-6): void {
  assert.equal(actual.length, expected.length);
  for (let i = 0; i < actual.length; i += 1) {
    assert.ok(Math.abs(actual[i]! - expected[i]!) <= tolerance, `component ${i}: expected ${expected[i]}, got ${actual[i]}`);
  }
}

test('applies multiple POSITION and NORMAL target deltas by target weight', () => {
  const fixture = baseAndTargets();
  const out = morphVertexAttributesCpu(fixture.document, [fixture.binary], accessors(), [1, 0.25]);
  close(out.positions, [3, 1, 3.25]);
  close(out.normals!, [0, 0.8, 0.6]);
});

test('zero weights preserve values in fresh arrays and do not mutate the source', () => {
  const fixture = baseAndTargets();
  const originalBytes = fixture.binary.slice();
  const out = morphVertexAttributesCpu(fixture.document, [fixture.binary], accessors(), [0, 0]);
  close(out.positions, [1, 2, 3]);
  close(out.normals!, [0, 0, 1]);
  assert.notStrictEqual(out.positions.buffer, fixture.binary.buffer);
  assert.deepEqual(fixture.binary, originalBytes);
});

test('supports negative weights', () => {
  const fixture = baseAndTargets();
  const out = morphVertexAttributesCpu(fixture.document, [fixture.binary], accessors(), [-2, 0.5]);
  close(out.positions, [-3, 0, 3.5]);
  close(out.normals!, [0, -2 / Math.sqrt(4.25), 0.5 / Math.sqrt(4.25)]);
});

test('works with POSITION-only source geometry', () => {
  const fixture = baseAndTargets(false);
  const out = morphVertexAttributesCpu(fixture.document, [fixture.binary], accessors(false), [0.5, 0]);
  close(out.positions, [2, 2, 3]);
  assert.equal(out.normals, undefined);
});

test('supports a NORMAL-only target and adds all normal deltas before normalization', () => {
  const fixture = makeFixture([
    { values: [2, 3, 4] },
    { values: [0, 0, 1] },
    { values: [1, 0, 0] },
  ]);
  const out = morphVertexAttributesCpu(fixture.document, [fixture.binary], {
    position: 0,
    normal: 1,
    targets: [{ normal: 2 }],
  }, [1]);
  close(out.positions, [2, 3, 4]);
  close(out.normals!, [Math.SQRT1_2, 0, Math.SQRT1_2]);
});

test('supports POSITION targets without base NORMAL and an empty target', () => {
  const positionOnly = makeFixture([
    { values: [1, 2, 3] },
    { values: [4, 0, -1] },
  ]);
  const positioned = morphVertexAttributesCpu(positionOnly.document, [positionOnly.binary], {
    position: 0,
    targets: [{ position: 1 }],
  }, [0.5]);
  close(positioned.positions, [3, 2, 2.5]);
  assert.equal(positioned.normals, undefined);

  const empty = makeFixture([
    { values: [1, 2, 3] },
    { values: [0, 0, 2] },
  ]);
  const unchanged = morphVertexAttributesCpu(empty.document, [empty.binary], {
    position: 0,
    normal: 1,
    targets: [{}],
  }, [1]);
  close(unchanged.positions, [1, 2, 3]);
  close(unchanged.normals!, [0, 0, 1]);
});

test('rejects invalid weight count, non-finite weights, and invalid accessor indices', () => {
  const fixture = baseAndTargets();
  assert.throws(() => morphVertexAttributesCpu(fixture.document, [fixture.binary], accessors(), [1]), /weights length/);
  assert.throws(() => morphVertexAttributesCpu(fixture.document, [fixture.binary], accessors(), [Number.NaN, 0]), /finite Float32/);
  assert.throws(() => morphVertexAttributesCpu(
    fixture.document, [fixture.binary],
    { ...accessors(), position: -1 },
    [0, 0],
  ), GltfMorphCpuError);
});

test('rejects mismatched counts, wrong accessor format, and target normals without a base NORMAL', () => {
  const mismatched = makeFixture([
    { values: [0, 0, 0] },
    { values: [1, 2, 3, 4, 5, 6] },
  ]);
  assert.throws(() => morphVertexAttributesCpu(mismatched.document, [mismatched.binary], {
    position: 0, targets: [{ position: 1 }],
  }, [1]), /count must match/);

  const wrongType = makeFixture([
    { values: [0, 0, 0] },
    { values: [1, 2], type: 'VEC2' },
  ]);
  assert.throws(() => morphVertexAttributesCpu(wrongType.document, [wrongType.binary], {
    position: 0, targets: [{ position: 1 }],
  }, [1]), /FLOAT VEC3/);

  const normalTarget = makeFixture([
    { values: [0, 0, 0] },
    { values: [0, 1, 0] },
    { values: [1, 0, 0] },
  ]);
  assert.throws(() => morphVertexAttributesCpu(normalTarget.document, [normalTarget.binary], {
    position: 0, targets: [{ position: 1, normal: 2 }],
  }, [1]), /base NORMAL is absent/);
});

test('rejects non-finite accessor data and Float32 overflow in the morphed result', () => {
  const nonFinite = makeFixture([
    { values: [0, 0, 0] },
    { values: [Number.POSITIVE_INFINITY, 0, 0] },
  ]);
  assert.throws(() => morphVertexAttributesCpu(nonFinite.document, [nonFinite.binary], {
    position: 0, targets: [{ position: 1 }],
  }, [1]), /finite Float32/);

  const overflow = makeFixture([
    { values: [0, 0, 0] },
    { values: [2, 0, 0] },
  ]);
  assert.throws(() => morphVertexAttributesCpu(overflow.document, [overflow.binary], {
    position: 0, targets: [{ position: 1 }],
  }, [3e38]), /exceeds finite Float32 range/);
});

test('rejects a zero result normal after weighted normal deltas', () => {
  const fixture = makeFixture([
    { values: [0, 0, 0] },
    { values: [0, 0, 1] },
    { values: [0, 0, -1] },
  ]);
  assert.throws(() => morphVertexAttributesCpu(fixture.document, [fixture.binary], {
    position: 0, normal: 1, targets: [{ position: 0, normal: 2 }],
  }, [1]), /NORMAL vertex 0 is zero/);
});
