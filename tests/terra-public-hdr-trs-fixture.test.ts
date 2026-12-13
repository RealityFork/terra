import test from 'node:test';
import assert from 'node:assert/strict';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { hdrTrsCamera, hdrTrsFixture } from './terra-public-hdr-trs-fixture.ts';

test('camera agrees with FOV, square viewport, near plane and direct view-projection', () => {
  const { view, projection, viewProjectionMatrix } = hdrTrsCamera();
  const expected = 1 / Math.tan(.5);
  assert.ok(Math.abs(projection[0]! - expected) < 1e-6);
  assert.ok(Math.abs(projection[5]! - expected) < 1e-6);
  assert.ok(Math.abs(projection[14]! / projection[10]! - .1) < 1e-6);
  for (let col = 0; col < 4; col++) for (let row = 0; row < 4; row++) {
    let sum = 0;
    for (let k = 0; k < 4; k++) sum += projection[k * 4 + row]! * view[col * 4 + k]!;
    assert.ok(Math.abs(viewProjectionMatrix[col * 4 + row]! - sum) < 1e-6);
  }
});

test('HDR TRS fixture imports one selected animated instance and a one-second clip', () => {
  const scene = parseAnimatedSceneGLB(hdrTrsFixture());
  assert.equal(scene.scene.meshInstances.length, 1);
  assert.equal(scene.animations.length, 1);
  assert.equal(scene.animations[0]!.startTime, 0);
  assert.equal(scene.animations[0]!.duration, 1);
});
