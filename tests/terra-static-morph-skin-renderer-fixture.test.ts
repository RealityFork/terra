import assert from 'node:assert/strict';
import test from 'node:test';
import { buildMorphSkinPntAnimatedGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-animation-fixture.ts';
import { prepareGltfGpuMorphSkinPntGlb } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-gltf-adapter.ts';
import { createGltfMorphSkinPntSceneController } from '../src/terra/gltf/animation/gltf-morph-skin-pnt-animation.ts';
import { skinMorphPntAttributesCpu } from '../src/terra/gltf/animation/gltf-morph-skin-pnt.ts';

function coverage(positions: ArrayLike<number>): Uint8Array {
  const points = Array.from({ length: 3 }, (_, i) => [positions[3 * i]! * 0.9, positions[3 * i + 1]! * 0.9]);
  const edge = (a: number[], b: number[], x: number, y: number) =>
    (x - a[0]!) * (b[1]! - a[1]!) - (y - a[1]!) * (b[0]! - a[0]!);
  const out = new Uint8Array(256 * 256);
  for (let y = 0; y < 256; y++) for (let x = 0; x < 256; x++) {
    const px = (x + 0.5) / 128 - 1, py = (y + 0.5) / 128 - 1;
    const a = edge(points[0]!, points[1]!, px, py);
    const b = edge(points[1]!, points[2]!, px, py);
    const c = edge(points[2]!, points[0]!, px, py);
    if ((a >= 0 && b >= 0 && c >= 0) || (a <= 0 && b <= 0 && c <= 0)) out[y * 256 + x] = 1;
  }
  return out;
}

test('public morph GPU fixture chooses geometrically distinct visible poses and an invalid endpoint', () => {
  const bytes = buildMorphSkinPntAnimatedGlb({ normalMap: true, singularEndpointOnly: true });
  const prepared = prepareGltfGpuMorphSkinPntGlb(bytes, { meshIndex: 0, primitiveIndex: 0, nodeIndex: 0 });
  const controller = createGltfMorphSkinPntSceneController(bytes, prepared);
  const sample = (clip: number, time: number) => {
    controller.selectClip(clip);
    const pose = controller.sample(time);
    return coverage(skinMorphPntAttributesCpu(prepared, pose.weights, pose.jointMatrices).positions);
  };
  const start = sample(0, 0), posed = sample(0, 0.8), alternate = sample(1, 0.8);
  const area = (mask: Uint8Array) => mask.reduce((sum, value) => sum + value, 0);
  const delta = (left: Uint8Array, right: Uint8Array) => left.reduce((sum, value, index) => sum + Number(value !== right[index]), 0);
  assert.ok([start, posed, alternate].every(mask => area(mask) > 100));
  assert.ok(delta(start, posed) > 40);
  assert.ok(delta(posed, alternate) > 40);
  controller.selectClip(2);
  assert.throws(() => controller.sample(1), /singular|joint|scale/i);
  controller.dispose();
});
