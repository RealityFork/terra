import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import { morphVertexAttributesCpu } from '../src/terra/gltf/animation/gltf-morph-cpu.ts';
import { prepareMorphDemoFixture } from './support/terra/fixtures/gltf-morph-demo.ts';

const sampleUrl = new URL('./fixtures/public/terra-test-morph-animation.glb', import.meta.url);
const close = (actual: number, expected: number, tolerance = 1e-6): void => {
  assert.ok(Math.abs(actual - expected) <= tolerance, 'expected ' + actual + ' ~= ' + expected);
};

test('public multi-target sample GLB imports, samples LINEAR weights, and matches explicit poses', async () => {
  const bytes = await readFile(sampleUrl);
  const fixture = prepareMorphDemoFixture(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength));
  assert.equal(fixture.preparedPrimitive.vertexCount, 9);
  assert.equal(fixture.indexCount, 24);
  assert.equal(fixture.preparedPrimitive.targetCount, 2);
  assert.equal(fixture.weightAnimation.targetCount, 2);
  assert.equal(fixture.weightAnimation.duration, 2);

  const halfWeights = fixture.weightAnimation.sample(0.5);
  assert.deepEqual([...halfWeights], [0.25, 0.625]);
  assert.deepEqual([...fixture.weightAnimation.sample(1)], [1, 1]);
  assert.deepEqual([...fixture.weightAnimation.sample(1.5)], [0.375, Math.fround(0.85)]);

  const attributes = {
    position: 0,
    normal: 1,
    targets: [{ position: 3, normal: 4 }, { position: 5, normal: 6 }],
  };
  const half = morphVertexAttributesCpu(fixture.document, [fixture.binary], attributes, halfWeights);
  const full = morphVertexAttributesCpu(
    fixture.document, [fixture.binary], attributes, fixture.weightAnimation.sample(1),
  );
  assert.ok(half.normals !== undefined && full.normals !== undefined);

  // Center vertex receives target 0; left column receives target 1.
  close(half.positions[4 * 3]!, 0);
  close(half.positions[4 * 3 + 1]!, 0.155);
  close(half.positions[4 * 3 + 2]!, 0.0625);
  close(full.positions[4 * 3]!, 0);
  close(full.positions[4 * 3 + 1]!, 0.62);
  close(full.positions[4 * 3 + 2]!, 0.25);
  close(half.positions[0]!, -0.8);
  close(half.positions[2]!, -0.05);
  close(full.positions[0]!, -0.89);
  close(full.positions[2]!, -0.08);

  const halfCenterLength = Math.hypot(0.0375, 0, 1);
  close(half.normals[4 * 3]!, 0.0375 / halfCenterLength);
  close(half.normals[4 * 3 + 2]!, 1 / halfCenterLength);
  const halfLeftLength = Math.hypot(0, 0.0625, 1);
  close(half.normals[0 * 3 + 1]!, 0.0625 / halfLeftLength);
  close(half.normals[0 * 3 + 2]!, 1 / halfLeftLength);

  const initial = morphVertexAttributesCpu(
    fixture.document, [fixture.binary], attributes, fixture.preparedPrimitive.initialWeights,
  );
  let positionChange = 0;
  for (let i = 0; i < initial.positions.length; i += 1) {
    positionChange = Math.max(positionChange, Math.abs(initial.positions[i]! - full.positions[i]!));
  }
  assert.ok(positionChange > 0.1, 'animation must deform the imported sample beyond a tiny numeric change');
});
