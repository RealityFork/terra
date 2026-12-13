import assert from 'node:assert/strict';
import test from 'node:test';
import { Matrix4, Object3D, OrthographicCamera, PerspectiveCamera, WebGPUCoordinateSystem } from 'three';
import { copyForwardClip, copyPixi3dLocal, copyThreeLocal } from '../docs/agent/code/migrate-transforms.ts';
import { Node } from '../src/terra/scene/scene-graph.ts';

function closeMatrix(actual: ArrayLike<number>, expected: ArrayLike<number>) {
  assert.equal(actual.length, 16);
  for (let i = 0; i < 16; i++) {
    assert.ok(Math.abs(actual[i] - expected[i]) < 0.00001, 'Matrix element ' + i);
  }
}

test('migrating a Three hierarchy keeps nonuniform scales and manual matrices', () => {
  const parent = new Object3D(), child = new Object3D();
  parent.add(child);
  parent.position.set(13, 4, 2);
  parent.rotation.y = Math.PI / 3;
  parent.scale.set(2, 1, 0.5);
  child.matrixAutoUpdate = false;
  child.matrix.makeTranslation(1, 2, 3);
  child.matrix.elements[4] = 0.25;
  const root = new Node(), leaf = new Node();
  root.add(leaf);
  copyThreeLocal(parent, root);
  copyThreeLocal(child, leaf);
  parent.updateMatrixWorld(true);
  closeMatrix(leaf.worldMatrix, child.matrixWorld.elements);
  child.matrix.identity();
  closeMatrix(leaf.worldMatrix, child.matrixWorld.elements);
});

test('the Pixi 3D bridge refreshes the local transform before reading column-major data', () => {
  const target = new Node();
  const local = new Float32Array(16);
  const elements = new Matrix4().makeTranslation(3, 5, 7).elements;
  copyPixi3dLocal({
    updateLocalTransform() { local.set(elements); },
    localTransform: { toArray(transpose) { assert.equal(transpose, false); return local; } },
  }, target);
  local.fill(0);
  closeMatrix(target.worldMatrix, elements);
});

test('forward clip conversion matches Three WebGPU projection for both camera types', () => {
  for (const camera of [new PerspectiveCamera(65, 1.7, 0.2, 250), new OrthographicCamera(-1, 3, 4, -2, 0.5, 80)]) {
    camera.position.set(1, 3, 4);
    camera.lookAt(1, 2, -3);
    camera.updateMatrixWorld();
    const clip = () => new Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).elements;
    const webgl = clip();
    camera.coordinateSystem = WebGPUCoordinateSystem;
    camera.updateProjectionMatrix();
    const webgpu = clip();
    const output = copyForwardClip(webgl, 'minus-one-to-one');
    closeMatrix(output, webgpu);
    closeMatrix(copyForwardClip(output, 'zero-to-one', output), webgpu);
    assert.throws(() => copyForwardClip([1, 2, 3], 'zero-to-one'), RangeError);
  }
});
