import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { adaptGltfPunctualLights } from '../src/terra/gltf/lighting/gltf-punctual-light-adapter.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { evaluatePunctualLighting, type LightingVec3, type PunctualLighting } from '../src/terra/lighting/punctual-lighting.ts';
import { buildTerraPunctualLightDemoGlb, TERRA_PUNCTUAL_LIGHT_DEMO_PARAMETERS } from './support/terra/fixtures/gltf-punctual-light-demo-fixture.ts';

const close = (actual: number, expected: number, tolerance = 1e-6): void => {
  assert.ok(Math.abs(actual - expected) <= tolerance, `expected ${actual} to be within ${tolerance} of ${expected}`);
};
function closeVec(actual: readonly number[], expected: readonly number[], tolerance = 1e-6): void {
  assert.equal(actual.length, expected.length);
  for (let index = 0; index < actual.length; index += 1) close(actual[index]!, expected[index]!, tolerance);
}
function normalize(value: LightingVec3): LightingVec3 {
  const length = Math.hypot(...value);
  return [value[0] / length, value[1] / length, value[2] / length];
}
function scaledAdd(origin: LightingVec3, direction: LightingVec3, distance: number): LightingVec3 {
  return [
    origin[0] + direction[0] * distance,
    origin[1] + direction[1] * distance,
    origin[2] + direction[2] * distance,
  ];
}
function spotRayAtAngle(direction: LightingVec3, angle: number): LightingVec3 {
  const basis = Math.abs(direction[0]) < 0.8 ? [1, 0, 0] as const : [0, 1, 0] as const;
  const cross: LightingVec3 = [
    direction[1] * basis[2] - direction[2] * basis[1],
    direction[2] * basis[0] - direction[0] * basis[2],
    direction[0] * basis[1] - direction[1] * basis[0],
  ];
  const perpendicular = normalize(cross);
  return normalize([
    direction[0] * Math.cos(angle) + perpendicular[0] * Math.sin(angle),
    direction[1] * Math.cos(angle) + perpendicular[1] * Math.sin(angle),
    direction[2] * Math.cos(angle) + perpendicular[2] * Math.sin(angle),
  ]);
}

function loadFixture() {
  const bytes = buildTerraPunctualLightDemoGlb();
  const parsed = parseGLB(bytes);
  const scene = parseStaticSceneGLB(bytes);
  const worldMatrices = Array.from({ length: parsed.json.nodes?.length ?? 0 }, (_, index) =>
    scene.scene.getNode(index)?.worldMatrix,
  );
  const lights = adaptGltfPunctualLights(parsed.json, worldMatrices);
  return { bytes, parsed, scene, lights };
}

test('self-contained GLB imports static test geometry and all three transformed light bindings', () => {
  const { bytes, parsed, scene, lights } = loadFixture();
  assert.ok(bytes.byteLength > 1000);
  assert.equal(parsed.json.asset.version, '2.0');
  assert.equal(scene.primitives.length, 1);
  assert.ok(scene.primitives[0]!.positions.length >= 72);
  assert.ok(scene.primitives[0]!.indices.length >= 36);
  assert.equal(scene.materials.length, 1);
  assert.equal(scene.scene.meshInstances.length, 1);
  assert.equal(lights.length, 3);
  assert.deepEqual(lights.map((light) => light.type), ['directional', 'point', 'spot']);
  assert.deepEqual(TERRA_PUNCTUAL_LIGHT_DEMO_PARAMETERS.suggestedChecks.length, 4);

  const [directional, point, spot] = lights as [PunctualLighting, PunctualLighting, PunctualLighting];
  assert.equal(directional.type, 'directional');
  assert.equal(point.type, 'point');
  assert.equal(spot.type, 'spot');
  if (directional.type !== 'directional' || point.type !== 'point' || spot.type !== 'spot') {
    throw new Error('Fixture light types were not preserved');
  }
  closeVec(directional.emissionDirection, TERRA_PUNCTUAL_LIGHT_DEMO_PARAMETERS.lights[0].expectedWorldDirection);
  closeVec(point.position, TERRA_PUNCTUAL_LIGHT_DEMO_PARAMETERS.lights[1].expectedWorldPosition);
  closeVec(spot.position, TERRA_PUNCTUAL_LIGHT_DEMO_PARAMETERS.lights[2].expectedWorldPosition);
  closeVec(spot.emissionDirection, TERRA_PUNCTUAL_LIGHT_DEMO_PARAMETERS.lights[2].expectedWorldDirection);
  close(point.intensity, 85);
  close(spot.intensity, 120);
  assert.equal(point.range, 6);
  assert.equal(spot.range, 7);
  close(spot.innerConeAngle, 0.18);
  close(spot.outerConeAngle, 0.55);
});

test('transformed point light obeys inverse-square attenuation and reaches zero at its range', () => {
  const { lights } = loadFixture();
  const point = lights[1]!;
  assert.equal(point.type, 'point');
  if (point.type !== 'point') return;

  const near = evaluatePunctualLighting(point, [point.position[0] - 2, point.position[1], point.position[2]]);
  const farther = evaluatePunctualLighting(point, [point.position[0] - 3, point.position[1], point.position[2]]);
  const expectedNear = (1 - (2 / 6) ** 4) / 2 ** 2;
  const expectedFar = (1 - (3 / 6) ** 4) / 3 ** 2;
  close(near.attenuation, expectedNear);
  close(farther.attenuation, expectedFar);
  assert.ok(near.attenuation > farther.attenuation);
  const atRange = evaluatePunctualLighting(point, [point.position[0] - 6, point.position[1], point.position[2]]);
  assert.equal(atRange.attenuation, 0);
  assert.deepEqual(atRange.incidentRgb, [0, 0, 0]);
});

test('transformed spot light has full inner-cone response, smooth penumbra, and an outer cutoff', () => {
  const { lights } = loadFixture();
  const spot = lights[2]!;
  assert.equal(spot.type, 'spot');
  if (spot.type !== 'spot') return;

  const distance = 2;
  const axisPoint = scaledAdd(spot.position, spot.emissionDirection, distance);
  const axis = evaluatePunctualLighting(spot, axisPoint);
  const distanceAttenuation = (1 - (distance / spot.range!) ** 4) / distance ** 2;
  close(axis.attenuation, distanceAttenuation);

  const theta = (spot.innerConeAngle + spot.outerConeAngle) / 2;
  const ray = spotRayAtAngle(spot.emissionDirection, theta);
  const penumbra = evaluatePunctualLighting(spot, scaledAdd(spot.position, ray, distance));
  const cosInner = Math.cos(spot.innerConeAngle);
  const cosOuter = Math.cos(spot.outerConeAngle);
  const cone = ((Math.cos(theta) - cosOuter) / (cosInner - cosOuter)) ** 2;
  close(penumbra.attenuation, distanceAttenuation * cone, 1e-6);
  assert.ok(penumbra.attenuation > 0 && penumbra.attenuation < axis.attenuation);

  const outsideTheta = spot.outerConeAngle + 0.1;
  const outsideRay = spotRayAtAngle(spot.emissionDirection, outsideTheta);
  const outside = evaluatePunctualLighting(spot, scaledAdd(spot.position, outsideRay, distance));
  assert.equal(outside.attenuation, 0);
  assert.deepEqual(outside.incidentRgb, [0, 0, 0]);
});

test('directional contribution is unaffected by sample distance', () => {
  const { lights } = loadFixture();
  const directional = lights[0]!;
  assert.equal(directional.type, 'directional');
  if (directional.type !== 'directional') return;
  const near = evaluatePunctualLighting(directional, [0, 0, 0]);
  const distant = evaluatePunctualLighting(directional, [100, -200, 50]);
  assert.equal(near.attenuation, 1);
  assert.equal(distant.attenuation, 1);
  closeVec(near.incidentRgb, distant.incidentRgb);
});
