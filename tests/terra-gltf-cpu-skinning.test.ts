import assert from 'node:assert/strict';
import test from 'node:test';
import { GltfCpuSkinningError, skinVertexAttributesCpu } from '../src/terra/gltf/animation/gltf-cpu-skinning.ts';

interface AccessorFixture {
  readonly positions: number[];
  readonly normals?: number[];
  readonly joints: number[];
  readonly weights: number[];
  readonly jointsType?: number;
  readonly jointsNormalized?: boolean;
  readonly weightsType?: number;
  readonly weightsNormalized?: boolean;
  readonly normalType?: string;
  readonly positionType?: string;
  readonly jointType?: string;
  readonly weightType?: string;
}

function fixture(options: AccessorFixture) {
  const chunks: Uint8Array[] = [];
  const bufferViews: Record<string, unknown>[] = [];
  const accessors: Record<string, unknown>[] = [];
  let byteOffset = 0;

  const add = (values: number[], type: string, componentType: number, normalized = false): number => {
    const componentBytes = componentType === 5121 ? 1 : componentType === 5123 ? 2 : 4;
    const bytes = new Uint8Array(values.length * componentBytes);
    const view = new DataView(bytes.buffer);
    values.forEach((value, i) => {
      if (componentType === 5126) view.setFloat32(i * componentBytes, value, true);
      else if (componentType === 5123) view.setUint16(i * componentBytes, value, true);
      else view.setUint8(i * componentBytes, value);
    });
    const bufferView = bufferViews.length;
    const accessorIndex = accessors.length;
    bufferViews.push({ buffer: 0, byteOffset, byteLength: bytes.length });
    const componentCount = type === 'SCALAR' ? 1 : type === 'VEC3' ? 3 : type === 'VEC4' ? 4 : 1;
    accessors.push({ bufferView, componentType, count: values.length / componentCount, type, ...(normalized ? { normalized: true } : {}) });
    chunks.push(bytes);
    byteOffset += bytes.length;
    return accessorIndex;
  };

  const position = add(options.positions, options.positionType ?? 'VEC3', 5126);
  const normal = options.normals === undefined ? undefined : add(options.normals, options.normalType ?? 'VEC3', 5126);
  const joints0 = add(options.joints, options.jointType ?? 'VEC4', options.jointsType ?? 5121, options.jointsNormalized);
  const weights0 = add(options.weights, options.weightType ?? 'VEC4', options.weightsType ?? 5126, options.weightsNormalized);

  const binary = new Uint8Array(byteOffset);
  let offset = 0;
  for (const chunk of chunks) {
    binary.set(chunk, offset);
    offset += chunk.length;
  }
  return {
    document: {
      buffers: [{ byteLength: binary.length }],
      bufferViews,
      accessors,
    },
    binary,
    accessors: { position, normal, joints0, weights0 },
  };
}

function identity(): Float32Array {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}

function rotationZ90(tx = 0): Float32Array {
  return new Float32Array([0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, tx, 0, 0, 1]);
}

function run(options: AccessorFixture, jointMatrices: ArrayLike<number>) {
  const data = fixture(options);
  return skinVertexAttributesCpu(data.document, [data.binary], data.accessors, jointMatrices);
}

function close(actual: ArrayLike<number>, expected: ArrayLike<number>, tolerance = 1e-5) {
  assert.equal(actual.length, expected.length);
  for (let i = 0; i < actual.length; i += 1) {
    assert.ok(Math.abs(actual[i]! - expected[i]!) <= tolerance, `component ${i}: expected ${expected[i]}, got ${actual[i]}`);
  }
}

test('identity joint preserves bind-pose position and normalized normal', () => {
  const out = run({
    positions: [1, 2, 3], normals: [0, 0, 2],
    joints: [0, 1, 0, 0], weights: [1, 0, 0, 0],
  }, new Float32Array([...identity(), ...identity()]));
  close(out.positions, [1, 2, 3]);
  close(out.normals!, [0, 0, 1]);
});

test('one translated and rotated joint transforms position and normal', () => {
  const out = run({
    positions: [1, 0, 0], normals: [1, 0, 0],
    joints: [0, 0, 0, 0], weights: [1, 0, 0, 0],
  }, rotationZ90(2));
  close(out.positions, [2, 1, 0]);
  close(out.normals!, [0, 1, 0]);
});

test('two-joint blend uses a weighted matrix and its inverse-transpose for normals', () => {
  const out = run({
    positions: [1, 0, 0], normals: [0, 1, 0],
    joints: [0, 1, 0, 0], weights: [0.5, 0.5, 0, 0],
  }, new Float32Array([...identity(), ...rotationZ90()]));
  close(out.positions, [0.5, 0.5, 0]);
  close(out.normals!, [-Math.SQRT1_2, Math.SQRT1_2, 0]);
});

test('negative nonuniform scale correctly transforms position and normal direction', () => {
  const mirrorScale = new Float32Array([-2, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 1]);
  const out = run({
    positions: [1, 2, 4], normals: [1, 1, 0],
    joints: [0, 0, 0, 0], weights: [1, 0, 0, 0],
  }, mirrorScale);
  close(out.positions, [-2, 2, 2]);
  close(out.normals!, [-1 / Math.sqrt(5), 2 / Math.sqrt(5), 0]);
});

test('normalized integer weights are decoded and individual zero slots have no effect', () => {
  const out = run({
    positions: [2, 0, 0],
    joints: [0, 1, 1, 1], weights: [255, 0, 0, 0],
    weightsType: 5121, weightsNormalized: true,
  }, new Float32Array([...translationMatrix(3), ...translationMatrix(100)]));
  close(out.positions, [5, 0, 0]);
});

test('weight-sum validation accepts Float32 rounding and exact normalized integer totals only', () => {
  const matrices = new Float32Array([...identity(), ...identity(), ...identity(), ...identity()]);
  const acceptedFloatUlp = run({
    positions: [2, 0, 0],
    joints: [0, 1, 0, 0],
    weights: [0.5, 0.5000001192092896, 0, 0],
  }, matrices);
  close(acceptedFloatUlp.positions, [2, 0, 0]);

  assert.throws(() => run({
    positions: [0, 0, 0], joints: [0, 0, 0, 0],
    weights: [1.000000238418579, 0, 0, 0],
  }, identity()), /must sum to 1/);
  assert.throws(() => run({
    positions: [0, 0, 0], joints: [0, 1, 0, 0],
    weights: [0.5000029802322388, 0.5, 0, 0],
  }, new Float32Array([...identity(), ...identity()])), /must sum to 1/);

  for (const [weights, weightsType] of [
    [[64, 64, 64, 63], 5121],
    [[16384, 16384, 16384, 16383], 5123],
  ] as const) {
    const valid = run({
      positions: [2, 0, 0], joints: [0, 1, 2, 3], weights,
      weightsType, weightsNormalized: true,
    }, matrices);
    close(valid.positions, [2, 0, 0]);
  }
  for (const [weights, weightsType] of [
    [[64, 64, 64, 62], 5121],
    [[16384, 16384, 16384, 16382], 5123],
  ] as const) {
    assert.throws(() => run({
      positions: [2, 0, 0], joints: [0, 1, 2, 3], weights,
      weightsType, weightsNormalized: true,
    }, matrices), /must sum to 1/);
  }
});

function translationMatrix(x: number): Float32Array {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, 0, 0, 1]);
}

test('rejects repeated non-zero joint influences but allows zero-weight duplicate slots', () => {
  const matrices = new Float32Array([...identity(), ...identity()]);
  const valid = run({
    positions: [0, 0, 0], joints: [0, 0, 1, 1], weights: [0.5, 0, 0.5, 0],
  }, matrices);
  close(valid.positions, [0, 0, 0]);
  assert.throws(() => run({
    positions: [0, 0, 0], joints: [0, 0, 1, 1], weights: [0.25, 0.25, 0.5, 0],
  }, matrices), /repeats joint 0/);
});

test('rejects zero total weights, negative weights, and invalid joint indices', () => {
  assert.throws(() => run({
    positions: [0, 0, 0], joints: [0, 0, 0, 0], weights: [0, 0, 0, 0],
  }, identity()), /zero or invalid total weight/);
  assert.throws(() => run({
    positions: [0, 0, 0], joints: [0, 0, 0, 0], weights: [1.1, -0.1, 0, 0],
  }, identity()), /non-negative/);
  assert.throws(() => run({
    positions: [0, 0, 0], joints: [0, 1, 0, 0], weights: [1, 0, 0, 0],
  }, identity()), /outside/);
});

test('rejects attribute type, normalization, count, and weight-sum mismatches', () => {
  assert.throws(() => run({
    positions: [0, 0, 0], joints: [0, 0, 0, 0], weights: [1, 0, 0, 0],
    jointsNormalized: true,
  }, identity()), /JOINTS_0/);
  assert.throws(() => run({
    positions: [0, 0, 0], joints: [0, 0, 0, 0], weights: [255, 0, 0, 0],
    weightsType: 5121,
  }, identity()), /WEIGHTS_0 must be FLOAT/);
  assert.throws(() => run({
    positions: [0, 0, 0], joints: [0, 1, 0, 0], weights: [0.7, 0.1, 0, 0],
  }, new Float32Array([...identity(), ...identity()])), /must sum to 1/);
  assert.throws(() => run({
    positions: [0, 0, 0], normals: [0, 0, 1, 0, 1, 0],
    joints: [0, 0, 0, 0], weights: [1, 0, 0, 0],
  }, identity()), /counts must match/);
  assert.throws(() => run({
    positions: [0, 0, 0], joints: [0, 0, 0, 0], weights: [1, 0, 0, 0],
    jointType: 'VEC3',
  }, identity()), GltfCpuSkinningError);
});

test('singular blended transform fails explicitly when normals are requested', () => {
  const singular = new Float32Array([0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  assert.throws(() => run({
    positions: [1, 0, 0], normals: [0, 1, 0],
    joints: [0, 0, 0, 0], weights: [1, 0, 0, 0],
  }, singular), /singular/);
});
