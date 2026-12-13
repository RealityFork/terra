import assert from 'node:assert/strict';
import test from 'node:test';
import { adaptGltfPunctualLights } from '../src/terra/gltf/lighting/gltf-punctual-light-adapter.ts';
import { prepareSceneAnimations } from '../src/terra/gltf/animation/gltf-animated-scene.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import {
  buildTerraPunctualLightAnimatedDemoGlb,
  buildTerraPunctualLightDemoGlb,
} from './support/terra/fixtures/gltf-punctual-light-demo-fixture.ts';
import { importGltfScene } from '../src/terra/gltf/gltf-scene.ts';

function importViewerScene(glbBytes: Uint8Array) {
  const container = parseGLB(glbBytes);
  const scene = importGltfScene(container.json);
  const binary = container.bin;
  const animations = prepareSceneAnimations(
    container.json,
    binary ? [binary] : [],
    scene,
  );
  const nodeCount = Array.isArray(container.json.nodes) ? container.json.nodes.length : 0;
  const worldMatrices = () => Array.from(
    { length: nodeCount },
    (_, index) => scene.getNode(index)?.worldMatrix,
  );
  return { container, scene, animations, worldMatrices };
}

test('static generated GLB uses viewer scene roots and resolves three punctual light nodes', () => {
  const imported = importViewerScene(buildTerraPunctualLightDemoGlb());
  assert.equal(imported.scene.sceneIndex, 0);
  assert.equal(imported.animations.length, 0);
  assert.equal(imported.scene.meshInstances.length, 1);

  const lights = adaptGltfPunctualLights(imported.container.json, imported.worldMatrices());
  assert.deepEqual(lights.map((light) => light.type), ['directional', 'point', 'spot']);
  const point = (lights[1] as { position: readonly number[] }).position;
  const spot = (lights[2] as { position: readonly number[] }).position;
  assert.ok(Math.abs(point[0]! - 2.25) < 1e-6);
  assert.ok(Math.abs(point[1]! - 2.1) < 1e-6);
  assert.ok(Math.abs(point[2]! - 2) < 1e-6);
  assert.ok(Math.abs(spot[0]! + 1.75) < 1e-6);
  assert.ok(Math.abs(spot[1]! - 3.1) < 1e-6);
  assert.ok(Math.abs(spot[2]! - 2) < 1e-6);
});

test('viewer-owned animated scene matrices move the imported point and spot bindings', () => {
  const imported = importViewerScene(buildTerraPunctualLightAnimatedDemoGlb());
  assert.equal(imported.scene.sceneIndex, 0);
  assert.equal(imported.animations.length, 1);
  const clip = imported.animations[0]!;
  clip.update(0);
  const start = adaptGltfPunctualLights(imported.container.json, imported.worldMatrices());
  clip.update(0.5);
  const middle = adaptGltfPunctualLights(imported.container.json, imported.worldMatrices());

  const startPoint = (start[1] as { position: readonly number[] }).position;
  const middlePoint = (middle[1] as { position: readonly number[] }).position;
  const startSpot = (start[2] as { position: readonly number[] }).position;
  const middleSpot = (middle[2] as { position: readonly number[] }).position;
  assert.ok(Math.abs(startPoint[0]! - 2.25) < 1e-6);
  assert.ok(Math.abs(middlePoint[0]! - 1.25) < 1e-6);
  assert.ok(Math.abs(startSpot[0]! + 1.75) < 1e-6);
  assert.ok(Math.abs(middleSpot[0]! + 0.25) < 1e-6);
  assert.ok(Math.abs(startPoint[0]! - middlePoint[0]!) > 0.5);
  assert.ok(Math.abs(startSpot[0]! - middleSpot[0]!) > 0.5);
});
