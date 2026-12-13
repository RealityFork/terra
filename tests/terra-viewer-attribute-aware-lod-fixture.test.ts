import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { createViewerAttributeAwareLodFixtureGlb } from './support/terra/fixtures/viewer-attribute-aware-lod-fixture.ts';
import { createAttributeAwareLodFixture } from './terra-attribute-aware-lod-gpu.browser.ts';
import { buildSharedAttributeAwareLodGlb } from './terra-attribute-aware-lod-import-fixture.ts';

test('viewer LOD sample is a self-authored GLB with two instances of one supported mesh', () => {
  const bytes = createViewerAttributeAwareLodFixtureGlb();
  assert.deepEqual(buildSharedAttributeAwareLodGlb(), bytes);
  const container = parseGLB(bytes);
  assert.ok(container.bin);
  assert.equal(container.json.asset && (container.json.asset as Record<string, unknown>).version, '2.0');

  const loaded = parseAnimatedSceneGLB(bytes);
  assert.equal(loaded.animations.length, 0);
  assert.equal(loaded.primitives.length, 1);
  assert.equal(loaded.scene.meshInstances.length, 2);
  const primitive = loaded.primitives[0]!;
  assert.equal(primitive.mode, 4);
  assert.equal(primitive.indices.length / 3, 242);
  assert.equal(primitive.positions.length / 3, 156);
  assert.deepEqual(loaded.scene.meshInstances.map((instance) => instance.meshIndex), [0, 0]);
  assert.deepEqual(loaded.scene.meshInstances.map((instance) => instance.node.worldMatrix[14]), [-18, -60]);

  const source = createAttributeAwareLodFixture(12).input;
  assert.deepEqual(primitive.positions, source.positions);
  assert.deepEqual(primitive.indices, source.indices);
  assert.deepEqual(Array.from(primitive.attributes.NORMAL!.values), Array.from(source.attributes.NORMAL!));
  assert.deepEqual(Array.from(primitive.attributes.TEXCOORD_0!.values), Array.from(source.attributes.TEXCOORD_0!));
  assert.deepEqual(Array.from(primitive.attributes.COLOR_0!.values), Array.from(source.attributes.COLOR_0!));

  const doc = container.json;
  const accessors = doc.accessors as Array<Record<string, unknown>>;
  assert.deepEqual(accessors[0]!.min, [-5.5, -5.5, Math.min(...source.positions.filter((_, i) => i % 3 === 2))]);
  assert.deepEqual(accessors[0]!.max, [5.5, 5.5, Math.max(...source.positions.filter((_, i) => i % 3 === 2))]);
});
