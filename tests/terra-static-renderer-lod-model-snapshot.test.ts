import test from 'node:test';
import assert from 'node:assert/strict';
import { assertTerraLodSelectedDepthFormat, createTerraLodModelSnapshot } from '../src/terra/renderer/static/static-renderer-lod-model-snapshot.ts';

test('selected-depth format contract requires matching depth32float targets', () => {
  assert.doesNotThrow(() => assertTerraLodSelectedDepthFormat('depth32float', 'depth32float'));
  assert.throws(() => assertTerraLodSelectedDepthFormat('depth32float', 'depth24plus'), /depth32float/);
  assert.throws(() => assertTerraLodSelectedDepthFormat('depth24plus', 'depth32float'), /depth32float/);
  assert.throws(() => assertTerraLodSelectedDepthFormat('depth24plus', 'depth24plus'), /depth32float/);
});

function matrix(x = 0, mirrored = false) {
  return new Float32Array([mirrored ? -1 : 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, 0, 0, 1]);
}
function draw(world: Float32Array, override?: Float32Array): any {
  return { node: { worldMatrix: world }, ...(override ? { effectiveWorldMatrix: override } : {}) };
}
function pack(value: any): Float32Array {
  const world = value.effectiveWorldMatrix ?? value.node.worldMatrix;
  const out = new Float32Array(36);
  out.set(world); out[16] = out[21] = out[26] = out[31] = 1;
  out[32] = world[0] < 0 ? -1 : 1; out[35] = 1;
  return out;
}

test('snapshot keeps exact grouped model bytes and matrices immutable after source/copy mutation', () => {
  const first = matrix(1), second = matrix(2, true), override = matrix(7, true);
  const groups = [[draw(first), draw(second)], [draw(matrix(0), override)]];
  const snapshot = createTerraLodModelSnapshot(groups, pack, 1392);
  assert.equal(snapshot.byteLength, 432); assert.equal(snapshot.workspaceBytes, 1392); assert.equal(snapshot.groupCount, 2);
  const firstBytes = new Float32Array(snapshot.copyGroupBytes(0));
  assert.equal(firstBytes[12], 1); assert.equal(firstBytes[36 + 12], 2); assert.equal(firstBytes[36 + 32], -1);
  assert.equal(new Float32Array(snapshot.copyGroupBytes(1))[12], 7);
  first[12] = 99; override[12] = 99; firstBytes.fill(0);
  const matrices = snapshot.copyWorldMatrices();
  assert.deepEqual(matrices.map(m => m[12]), [1, 2, 7]);
  matrices[0]![12] = -20;
  assert.equal(snapshot.copyWorldMatrices()[0]![12], 1);
  assert.equal(new Float32Array(snapshot.copyGroupBytes(0))[12], 1);
});

test('snapshot rejects unsafe budget and mismatched, non-finite, singular and non-affine records', () => {
  const group = [[draw(matrix())]];
  let calls = 0;
  assert.throws(() => createTerraLodModelSnapshot(group, value => { calls++; return pack(value); }, 559), /budget/);
  assert.equal(calls, 0);
  assert.throws(() => createTerraLodModelSnapshot(group, value => { const result = pack(value); result[12] = 42; return result; }, 560), /differs/);
  assert.throws(() => createTerraLodModelSnapshot(group, value => { const result = pack(value); result[32] = -1; return result; }, 560), /winding/);
  assert.throws(() => createTerraLodModelSnapshot(group, value => { const result = pack(value); result[20] = NaN; return result; }, 560), /finite/);
  const singular = matrix(); singular[0] = 0;
  assert.throws(() => createTerraLodModelSnapshot([[draw(singular)]], pack, 560), /invertible/);
  const projective = matrix(); projective[3] = 1;
  assert.throws(() => createTerraLodModelSnapshot([[draw(projective)]], pack, 560), /affine/);
  assert.throws(() => createTerraLodModelSnapshot(group, () => new Float32Array(35), 560), /36/);
});
