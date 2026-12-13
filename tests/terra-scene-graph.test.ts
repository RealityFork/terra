import assert from 'node:assert/strict';
import test from 'node:test';
import { mat4, type mat4 as Mat4 } from '../src/math.ts';
import { Node } from '../src/terra/scene/scene-graph.ts';

function translation(x: number, y: number, z: number): Mat4 {
  const result = mat4.create();
  result[12] = x;
  result[13] = y;
  result[14] = z;
  return result;
}

function scale(x: number, y: number, z: number): Mat4 {
  const result = mat4.create();
  result[0] = x;
  result[5] = y;
  result[10] = z;
  return result;
}

function rotationZ90(): Mat4 {
  return new Float32Array([
    0, 1, 0, 0,
    -1, 0, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
  ]);
}

function closeMatrix(actual: ArrayLike<number>, expected: ArrayLike<number>): void {
  assert.equal(actual.length, 16);
  for (let i = 0; i < 16; i += 1) {
    assert.ok(Math.abs(actual[i]! - expected[i]!) < 1e-6, `matrix value ${i}: ${actual[i]} !== ${expected[i]}`);
  }
}

test('matrix multiplication preserves Float32 accumulation and overlapping input and output views', () => {
  for (const [leftStart, rightStart, outStart] of [[0, 20, 40], [0, 20, 0], [0, 20, 20],
    [2, 4, 5], [2, 4, 1], [1, 1, 1]] as const) {
    const storage = Float32Array.from({ length: 60 }, (_, i) => Math.sin(i + 1) * (i % 3 === 0 ? 1e5 : 0.1));
    const left = storage.subarray(leftStart, leftStart + 16);
    const right = storage.subarray(rightStart, rightStart + 16);
    const out = storage.subarray(outStart, outStart + 16);
    const expected = new Float32Array(16);
    for (let col = 0; col < 4; col++) for (let row = 0; row < 4; row++) {
      for (let k = 0; k < 4; k++) expected[col * 4 + row]! += left[k * 4 + row]! * right[col * 4 + k]!;
    }
    assert.equal(mat4.multiply(out, left, right), out);
    assert.deepEqual(out, expected);
  }
  const storage = new SharedArrayBuffer(17 * Float32Array.BYTES_PER_ELEMENT);
  const right = new Float32Array(storage, 0, 16);
  right.set(translation(7, 8, 9));
  const expected = right.slice();
  const out = new Float32Array(structuredClone(storage), 4, 16);
  mat4.multiply(out, mat4.create(), right);
  assert.deepEqual(out, expected);

  const short = new Float32Array(15).fill(7);
  assert.throws(() => mat4.multiply(short, mat4.create(), mat4.create()), RangeError);
  assert.ok(short.every(v => v === 7));
});

test('world matrices multiply parent before child and identity is the default', () => {
  const root = new Node('root', translation(10, 0, 0));
  const child = new Node('child', translation(0, 3, 0));
  const grandchild = new Node('grandchild', translation(0, 0, 4));

  root.add(child);
  child.add(grandchild);
  root.updateWorldMatrix();

  closeMatrix(root.worldMatrix, translation(10, 0, 0));
  closeMatrix(child.worldMatrix, translation(10, 3, 0));
  closeMatrix(grandchild.worldMatrix, translation(10, 3, 4));
  closeMatrix(new Node().worldMatrix, mat4.create());
  assert.equal(child.parent, root);
  assert.deepEqual(root.children, [child]);

  const exposedChildren = root.children as Node[];
  exposedChildren.pop();
  assert.deepEqual(root.children, [child]);
  assert.equal(child.parent, root);
});

test('column-major multiplication preserves rotation, scale, and translated child origin', () => {
  const root = new Node('rotated', rotationZ90());
  const childLocal = scale(2, 3, 1);
  childLocal[12] = 2;
  const child = new Node('scaled child', childLocal);
  root.add(child);

  const expected = new Float32Array([
    0, 2, 0, 0,
    -3, 0, 0, 0,
    0, 0, 1, 0,
    0, 2, 0, 1,
  ]);
  closeMatrix(child.worldMatrix, expected);
});

test('local changes dirty descendants and recursive update restores a clean subtree', () => {
  const root = new Node('root', translation(1, 0, 0));
  const child = new Node('child', translation(0, 2, 0));
  const leaf = new Node('leaf', translation(0, 0, 3));
  root.add(child);
  child.add(leaf);
  root.updateWorldMatrix();

  assert.equal(root.worldMatrixDirty, false);
  assert.equal(child.worldMatrixDirty, false);
  assert.equal(leaf.worldMatrixDirty, false);

  child.setLocalMatrix(translation(0, 5, 0));
  assert.equal(root.worldMatrixDirty, false);
  assert.equal(child.worldMatrixDirty, true);
  assert.equal(leaf.worldMatrixDirty, true);

  child.updateWorldMatrix();
  closeMatrix(child.worldMatrix, translation(1, 5, 0));
  closeMatrix(leaf.worldMatrix, translation(1, 5, 3));
  assert.equal(child.worldMatrixDirty, false);
  assert.equal(leaf.worldMatrixDirty, false);
});

test('reparenting safely detaches first and removing a node makes it a root', () => {
  const first = new Node('first', translation(1, 0, 0));
  const second = new Node('second', translation(5, 0, 0));
  const child = new Node('child', translation(2, 0, 0));

  first.add(child);
  assert.equal(child.worldMatrix[12], 3);
  assert.equal(first.add(child), first);
  assert.equal(first.children.length, 1);

  second.add(child);
  assert.equal(child.parent, second);
  assert.deepEqual(first.children, []);
  assert.deepEqual(second.children, [child]);
  assert.equal(child.worldMatrix[12], 7);

  assert.equal(first.remove(child), false);
  child.removeFromParent();
  assert.equal(child.parent, null);
  assert.deepEqual(second.children, []);
  assert.equal(child.worldMatrix[12], 2);
  assert.equal(second.remove(child), false);
});

test('self-parenting and ancestor cycles throw without changing the hierarchy', () => {
  const root = new Node('root');
  const child = new Node('child');
  const leaf = new Node('leaf');

  root.add(child);
  child.add(leaf);

  assert.throws(() => root.add(root), /cycle/);
  assert.throws(() => leaf.add(root), /cycle/);
  assert.throws(() => child.add(child), /cycle/);

  assert.equal(root.parent, null);
  assert.equal(child.parent, root);
  assert.equal(leaf.parent, child);
  assert.deepEqual(root.children, [child]);
  assert.deepEqual(child.children, [leaf]);
  assert.deepEqual(leaf.children, []);
});

test('component-authored nodes preserve composition, invalidation and transitions to affine matrices', () => {
  const parent = new Node().setLocalTRS(3, 0, 0, 0, 0, 1, 0);
  const child = new Node().setLocalTRS(1, 2, 0, 0, 0, 0, 1, 2);
  parent.add(child);
  let world = child.worldMatrix;
  assert.deepEqual([world[0], world[5], world[10], world[12], world[13]], [-2, -2, 2, 2, -2]);
  child.setLocalTRS(1, 2, 0, 0, 0, 0, 1, 2);
  assert.equal(child.worldMatrixDirty, false);
  assert.throws(() => child.setLocalTRS(2, 3, 4, 0, 0, 0, 0), /quaternion/);
  assert.throws(() => child.setLocalTRS(2, Infinity, 4, 0, 0, 0, 1), /finite/);
  assert.deepEqual(child.worldMatrix, world);
  parent.setLocalMatrix(translation(7, 0, 0));
  world = child.worldMatrix;
  assert.deepEqual([world[0], world[12], world[13]], [2, 8, 2]);
  child.setLocalMatrix(translation(9, 0, 0));
  child.setLocalTRS(0, 0, 0, 0, 0, 0, 1);
  assert.equal(child.worldMatrix[12], 7);
});

test('local matrices are copied and malformed matrices are rejected', () => {
  const source = translation(4, 0, 0);
  const node = new Node('copied', source);
  source[12] = 99;
  assert.equal(node.localMatrix[12], 4);

  const localCopy = node.localMatrix;
  localCopy[12] = -1;
  assert.equal(node.localMatrix[12], 4);
  void node.worldMatrix;
  assert.equal(node.worldMatrixDirty, false);

  assert.throws(() => node.setLocalMatrix([1, 2, 3]), /exactly 16/);
  const nonFinite = translation(8, 0, 0);
  nonFinite[0] = 9;
  nonFinite[15] = Number.NaN;
  assert.throws(() => node.setLocalMatrix(nonFinite), /finite/);
  assert.throws(() => node.setLocalMatrix(Array.from(nonFinite)), /finite/);
  assert.equal(node.localMatrix[0], 1);
  for (let i = 0; i < 16; i++) {
    const invalid = translation(7, 0, 0);
    invalid[i] = i % 2 ? Infinity : -Infinity;
    assert.throws(() => node.setLocalMatrix(invalid), /finite/);
  }
  assert.equal(node.localMatrix[12], 4);
  assert.equal(node.worldMatrixDirty, false);
});
