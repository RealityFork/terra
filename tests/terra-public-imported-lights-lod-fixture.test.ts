import test from 'node:test';
import assert from 'node:assert/strict';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { importedLightsLodFixture } from './terra-public-imported-lights-lod-fixture.ts';

test('imported-light controls preserve geometry and change only the point source', () => {
  const original = importedLightsLodFixture(0, 150);
  const off = importedLightsLodFixture(0, 0);
  const moved = importedLightsLodFixture(20, 150);
  const a = parseGLB(original), b = parseGLB(off), c = parseGLB(moved);
  assert.deepEqual(a.bin, b.bin); assert.deepEqual(a.bin, c.bin);
  const aj = a.json as Record<string, any>, bj = b.json as Record<string, any>, cj = c.json as Record<string, any>;
  assert.equal(aj.extensions.KHR_lights_punctual.lights[0].intensity, 150);
  assert.equal(bj.extensions.KHR_lights_punctual.lights[0].intensity, 0);
  assert.deepEqual(aj.nodes.at(-1).translation, [0,1,-12]);
  assert.deepEqual(cj.nodes.at(-1).translation, [20,1,-12]);
  for (const bytes of [original, off, moved]) {
    const parsed = parseStaticSceneGLB(bytes, undefined, { punctualLightsHandling: 'external' });
    assert.equal(parsed.scene.meshInstances.length, 2);
    const positions = parsed.primitives[0]!.positions;
    let min = Infinity, max = -Infinity;
    for (let i = 0; i < positions.length; i += 3) { min = Math.min(min, positions[i]!); max = Math.max(max, positions[i]!); }
    const left = parsed.scene.meshInstances[0]!.node.worldMatrix;
    const right = parsed.scene.meshInstances[1]!.node.worldMatrix;
    assert.ok(left[12]! + max * left[0]! < right[12]! + min * right[0]!, 'instances have disjoint world-space x bounds');
  }
});
