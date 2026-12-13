import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { parseGltfPunctualLights } from '../src/terra/gltf/lighting/gltf-punctual-lights.ts';
import { buildTerraPunctualLightAnimatedDemoGlb } from './support/terra/fixtures/gltf-punctual-light-demo-fixture.ts';
import { prepareTerraStaticGltfLights, prepareTerraStaticGltfLightsFromParsed } from '../src/terra/renderer/static/static-renderer-gltf-lights.ts';

test('reuses parsed light descriptors to snapshot animated nodes without changing prior packets', () => {
  const bytes = buildTerraPunctualLightAnimatedDemoGlb();
  const document = parseGLB(bytes).json;
  const scene = parseAnimatedSceneGLB(bytes, undefined, { punctualLightsHandling: 'external' });
  const parsed = parseGltfPunctualLights(document);
  scene.animations[0]!.update(0);
  const start = prepareTerraStaticGltfLightsFromParsed(parsed, scene.scene);
  const saved = Array.from(start.packet.data);
  assert.deepEqual(Array.from(prepareTerraStaticGltfLights(document, scene.scene).packet.data), saved);
  scene.animations[0]!.update(0.5);
  const middle = prepareTerraStaticGltfLightsFromParsed(parsed, scene.scene);
  const middleSaved = Array.from(middle.packet.data);
  assert.notDeepEqual(Array.from(middle.packet.data), saved);
  assert.deepEqual(Array.from(start.packet.data), saved, 'previous frame snapshot remains unchanged');
  const startPoint = start.lights.find(light => light.kind === 'point');
  const middlePoint = middle.lights.find(light => light.kind === 'point');
  assert.equal(startPoint?.kind, 'point');
  assert.equal(middlePoint?.kind, 'point');
  if (startPoint?.kind === 'point' && middlePoint?.kind === 'point') {
    assert.ok(Math.abs(startPoint.light.position[0] - 2.25) < 1e-6);
    assert.ok(Math.abs(middlePoint.light.position[0] - 1.25) < 1e-6);
  }
  const spotBinding = parsed.nodeBindings.find(binding => binding.light.type === 'spot')!;
  const spot = scene.scene.getNode(spotBinding.nodeIndex)!;
  spot.setLocalMatrix(new Float32Array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]));
  assert.throws(() => prepareTerraStaticGltfLightsFromParsed(parsed, scene.scene), /scale|degenerate|zero|collapses/i);
  assert.deepEqual(Array.from(middle.packet.data), middleSaved);
});
