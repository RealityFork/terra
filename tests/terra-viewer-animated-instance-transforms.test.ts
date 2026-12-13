import { test } from 'node:test';
import assert from 'node:assert/strict';
import { refreshViewerInstanceTransforms } from '../src/terra/viewer/animation/viewer-animated-instance-transforms.ts';

test('animated transform updates mirrored model data and hides singular instances', () => {
  const writes: Float32Array[] = [];
  const device = { queue: { writeBuffer: (_buffer: unknown, _offset: number, values: Float32Array) => {
    writes.push(new Float32Array(values));
  } } };
  const instance = (matrix: number[], nodeIndex: number) => ({
    nodeIndex, node: { worldMatrix: new Float32Array(matrix) }, modelBuffer: {}, visible: true, mirrored: false,
  });
  const mirrored = instance([-2,0,0,0, 0,3,0,0, 0,0,4,0, 2,1,0,1], 1);
  const singular = instance([0,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1], 2);
  assert.equal(refreshViewerInstanceTransforms(device as any, [mirrored, singular] as any), 1);
  assert.equal(mirrored.mirrored, true);
  assert.equal(mirrored.visible, true);
  assert.equal(writes[0]![32], -1);
  assert.equal(singular.visible, false);
  assert.ok(writes[1]!.every(value => value === 0));
});

test('non-finite transforms fail before writing model uniforms', () => {
  let writes = 0;
  const device = { queue: { writeBuffer: () => { writes++; } } };
  const instance = { nodeIndex: 7, node: { worldMatrix: new Float32Array([NaN,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]) },
    modelBuffer: {}, visible: true, mirrored: false };
  assert.throws(() => refreshViewerInstanceTransforms(device as any, [instance] as any), /non-finite/);
  assert.equal(writes, 0);
});
