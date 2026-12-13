import assert from 'node:assert/strict';
import test from 'node:test';
import {
  GltfPunctualLightsError, KHR_LIGHTS_PUNCTUAL,
  inspectGltfExtensionSupport, parseGltfPunctualLights,
} from '../src/terra/gltf/lighting/gltf-punctual-lights.ts';

function doc(lights: unknown[], nodes: unknown[] = [{ extensions: { KHR_lights_punctual: { light: 0 } } }], required = false) {
  return {
    extensionsUsed: [KHR_LIGHTS_PUNCTUAL],
    ...(required ? { extensionsRequired: [KHR_LIGHTS_PUNCTUAL] } : {}),
    extensions: { KHR_lights_punctual: { lights } },
    nodes,
  };
}

test('parses all punctual kinds, applies spec defaults and resolves node light references', () => {
  const result = parseGltfPunctualLights(doc([
    { type: 'directional' },
    { type: 'point', name: 'Lamp', color: [0.2, 0.4, 1], intensity: 3, range: 12 },
    { type: 'spot', spot: {} },
  ], [
    { extensions: { KHR_lights_punctual: { light: 0 } } },
    { extensions: { KHR_lights_punctual: { light: 1 } } },
    { extensions: { KHR_lights_punctual: { light: 2 } } },
  ], true));
  assert.equal(result.status, 'parsed');
  assert.equal(result.required, true);
  assert.deepEqual(result.lights[0], {
    index: 0, name: '', type: 'directional', color: [1, 1, 1], intensity: 1,
  });
  assert.equal(result.lights[1]!.range, 12);
  assert.equal(result.lights[2]!.spot!.innerConeAngle, 0);
  assert.equal(result.lights[2]!.spot!.outerConeAngle, Math.PI / 4);
  assert.equal(result.nodeBindings[2]!.light, result.lights[2]);
});

test('reports absent optional extension and classifies optional vs required unsupported extensions', () => {
  const absent = parseGltfPunctualLights({ asset: { version: '2.0' }, nodes: [] });
  assert.equal(absent.status, 'absent');
  assert.equal(absent.extensionSupport.canLoad, true);
  assert.deepEqual(absent.lights, []);
  assert.deepEqual(absent.nodeBindings, []);
  const support = inspectGltfExtensionSupport({
    extensionsUsed: ['VENDOR_optional', 'VENDOR_required'],
    extensionsRequired: ['VENDOR_required'],
  });
  assert.deepEqual(support.unsupportedOptional, ['VENDOR_optional']);
  assert.deepEqual(support.unsupportedRequired, ['VENDOR_required']);
  assert.equal(support.canLoad, false);
  assert.throws(() => inspectGltfExtensionSupport({
    extensionsUsed: [], extensionsRequired: ['VENDOR_required'],
  }), /missing from extensionsUsed/);
});

test('validates kind, descriptor values, ranges and spot cones', () => {
  const invalid: unknown[] = [
    { type: 'area' },
    { type: 'point', intensity: -1 },
    { type: 'point', intensity: Infinity },
    { type: 'point', color: [1, 0] },
    { type: 'point', color: [1, -0.1, 0] },
    { type: 'point', range: 0 },
    { type: 'directional', range: 1 },
    { type: 'spot' },
    { type: 'spot', spot: { innerConeAngle: 0.5, outerConeAngle: 0.5 } },
    { type: 'spot', spot: { outerConeAngle: Math.PI } },
    { type: 'spot', spot: { innerConeAngle: -0.1 } },
    { type: 'point', spot: {} },
    { type: 'directional', name: 5 },
  ];
  for (const light of invalid) {
    assert.throws(() => parseGltfPunctualLights(doc([light])), GltfPunctualLightsError);
  }
});

test('validates extension declarations, node link shape and descriptor indices', () => {
  assert.throws(() => parseGltfPunctualLights({
    extensions: { KHR_lights_punctual: { lights: [] } },
  }), /must be declared in extensionsUsed/);
  assert.throws(() => parseGltfPunctualLights({
    extensionsUsed: [KHR_LIGHTS_PUNCTUAL], extensionsRequired: [KHR_LIGHTS_PUNCTUAL], nodes: [],
  }), /required KHR_lights_punctual data is missing/);
  assert.throws(() => parseGltfPunctualLights(doc([], [
    { extensions: { KHR_lights_punctual: { light: 0 } } },
  ])), /existing light index/);
  assert.throws(() => parseGltfPunctualLights(doc([{ type: 'point' }], [
    { extensions: { KHR_lights_punctual: { light: 0.5 } } },
  ])), /existing light index/);
  assert.throws(() => parseGltfPunctualLights(doc([{ type: 'point' }], [
    { extensions: { KHR_lights_punctual: null } },
  ])), GltfPunctualLightsError);
  assert.throws(() => parseGltfPunctualLights({
    extensionsUsed: [], extensionsRequired: [KHR_LIGHTS_PUNCTUAL],
    extensions: { KHR_lights_punctual: { lights: [] } },
  }), /missing from extensionsUsed/);
});

test('keeps the absent optional extension case when no nodes reference a light', () => {
  const result = parseGltfPunctualLights({
    extensionsUsed: [KHR_LIGHTS_PUNCTUAL],
    nodes: [{ name: 'No light binding' }],
  });
  assert.equal(result.status, 'absent');
  assert.equal(result.required, false);
  assert.deepEqual(result.lights, []);
  assert.deepEqual(result.nodeBindings, []);
});

test('rejects a node light reference when optional punctual light definitions are missing', () => {
  assert.throws(() => parseGltfPunctualLights({
    extensionsUsed: [KHR_LIGHTS_PUNCTUAL],
    nodes: [{ extensions: { KHR_lights_punctual: { light: 0 } } }],
  }), /root light definitions are missing/);
});

test('retains unknown optional and required extension classification without punctual data', () => {
  const result = parseGltfPunctualLights({
    extensionsUsed: [KHR_LIGHTS_PUNCTUAL, 'VENDOR_optional', 'VENDOR_required'],
    extensionsRequired: ['VENDOR_required'],
    nodes: [],
  });
  assert.equal(result.status, 'absent');
  assert.deepEqual(result.extensionSupport.unsupportedOptional, ['VENDOR_optional']);
  assert.deepEqual(result.extensionSupport.unsupportedRequired, ['VENDOR_required']);
  assert.equal(result.extensionSupport.canLoad, false);
});
