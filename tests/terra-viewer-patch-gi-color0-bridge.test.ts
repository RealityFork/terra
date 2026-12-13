import assert from 'node:assert/strict';
import test from 'node:test';
import { parseStaticSceneGLB, type StaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { createViewerCsmOffCameraCasterSampleGlb } from './support/terra/viewer/viewer-csm-off-camera-sample.ts';
import {
  prepareViewerPatchGiColor0Bridge,
  ViewerPatchGiColor0BridgeError,
} from '../src/terra/viewer/viewer-patch-gi-color0-bridge.ts';

function colorScene(): StaticSceneGLB {
  const parsed = parseStaticSceneGLB(createViewerCsmOffCameraCasterSampleGlb());
  const receiver = parsed.primitives.find(primitive => primitive.meshIndex === 0)!;
  const count = receiver.positions.length / 3;
  const values = new Float64Array(count * 3);
  for (let vertex = 0; vertex < count; vertex += 1) {
    values.set([0.25 + vertex * 0.1, 0.5, 0.75], vertex * 3);
  }
  const color0 = {
    values,
    count,
    componentsPerElement: 3 as const,
    componentType: 5126 as const,
    normalized: false,
  };
  return {
    ...parsed,
    primitives: parsed.primitives.map(primitive => primitive === receiver
      ? { ...primitive, attributes: { ...primitive.attributes, COLOR_0: color0 } }
      : primitive),
  };
}

test('bridge keeps source COLOR_0 for direct PBR and bakes only linear triangle means into GI', () => {
  const source = colorScene();
  const originalReceiver = source.primitives.find(primitive => primitive.meshIndex === 0)!;
  const bridge = prepareViewerPatchGiColor0Bridge(source);
  assert.equal(bridge.directScene, source);
  assert.equal(
    bridge.directScene.primitives.find(primitive => primitive.meshIndex === 0)!.attributes.COLOR_0,
    originalReceiver.attributes.COLOR_0,
    'direct PBR receives the original vertex attribute unchanged',
  );
  assert.equal(
    bridge.rasterSourceScene.primitives.find(primitive => primitive.meshIndex === 0)!.attributes.COLOR_0,
    undefined,
    'the topology-only raster input strips COLOR_0 before the existing raster validator',
  );
  assert.equal(
    bridge.giScene.primitives.some(primitive => Object.hasOwn(primitive.attributes, 'COLOR_0')),
    false,
    'GI scene contains the triangle-averaged material representation rather than raw COLOR_0',
  );
  const directColorDraw = bridge.raster.draws.find(draw => draw.meshIndex === 0)!;
  const rawColor = originalReceiver.attributes.COLOR_0!;
  for (let corner = 0; corner < 3; corner += 1) {
    const sourceVertex = originalReceiver.indices[corner]!;
    for (let channel = 0; channel < 4; channel += 1) {
      const expected = channel < 3 ? Math.fround(rawColor.values[sourceVertex * 3 + channel]!) : 1;
      assert.equal(
        directColorDraw.vertices[corner * 16 + 12 + channel],
        expected,
        'expanded direct PBR raster retains the original per-vertex COLOR_0 exactly once',
      );
    }
  }
  assert.equal(bridge.raster.patchCount, bridge.gi.patches.length);
  assert.equal(bridge.triangleMap.length, bridge.gi.patches.length);
  assert.deepEqual(bridge.triangleMap.map(entry => entry.surfaceSampleIndex), bridge.gi.patches.map((_, index) => index));
  assert.deepEqual(bridge.triangleMap.map(entry => entry.giPatchIndex), bridge.gi.patches.map((_, index) => index));
  assert.ok(bridge.triangleMap.slice(0, 2).every(entry => entry.meshIndex === 0));
  assert.equal(bridge.color0TriangleCount, 2);
  assert.equal(bridge.selectedOpaqueTriangleCount, 14);

  const inputMaterial = source.materials[originalReceiver.materialIndex!]!;
  const firstGiMaterial = bridge.giScene.materials[bridge.giScene.primitives[0]!.materialIndex!]!;
  const triangleIndices = originalReceiver.indices.slice(0, 3);
  const attribute = originalReceiver.attributes.COLOR_0!;
  for (let channel = 0; channel < 3; channel += 1) {
    const mean = [...triangleIndices].reduce(
      (sum, vertex) => sum + attribute.values[vertex * 3 + channel]!,
      0,
    ) / 3;
    assert.ok(Math.abs(
      firstGiMaterial.baseColorFactor[channel]! - inputMaterial.baseColorFactor[channel]! * mean,
    ) < 2e-6, 'GI receiver factor includes the source color mean exactly once');
  }
});

test('unselected COLOR_0 meshes do not affect selected-scene raster or GI', () => {
  const source = colorScene();
  const selected: StaticSceneGLB = {
    ...source,
    scene: { ...source.scene, meshInstances: source.scene.meshInstances.filter(instance => instance.meshIndex === 0) },
  };
  const expected = prepareViewerPatchGiColor0Bridge(selected);
  const receiver = source.primitives.find(primitive => primitive.meshIndex === 0)!;
  const withUnselected: StaticSceneGLB = {
    ...selected,
    primitives: [...selected.primitives, { ...receiver, meshIndex: 999 }],
  };
  const bridge = prepareViewerPatchGiColor0Bridge(withUnselected);
  assert.equal(bridge.directScene, withUnselected);
  assert.ok(bridge.directScene.primitives.some(primitive => primitive.meshIndex === 999));
  assert.ok(bridge.rasterSourceScene.primitives.every(primitive => primitive.meshIndex === 0));
  assert.deepEqual(bridge.triangleMap, expected.triangleMap);
  assert.deepEqual(bridge.gi.patches, expected.gi.patches);
  assert.deepEqual(bridge.raster.draws.map(draw => [...draw.vertices]), expected.raster.draws.map(draw => [...draw.vertices]));
});

test('triangle-to-sample map stays exact across repeated selected mesh instances', () => {
  const source = colorScene();
  const first = source.scene.meshInstances.find(instance => instance.meshIndex === 0)!;
  const repeated: StaticSceneGLB = {
    ...source,
    scene: {
      ...source.scene,
      meshInstances: [...source.scene.meshInstances, first],
    },
  };
  const bridge = prepareViewerPatchGiColor0Bridge(repeated);
  assert.equal(bridge.selectedOpaqueTriangleCount, 16);
  assert.equal(bridge.color0TriangleCount, 4);
  assert.equal(bridge.raster.patchCount, 16);
  assert.deepEqual(bridge.triangleMap.map(entry => entry.surfaceSampleIndex), Array.from({ length: 16 }, (_, index) => index));
  assert.ok(bridge.triangleMap.slice(-2).every(entry => entry.meshInstanceIndex === 2 && entry.meshIndex === 0));
  assert.equal(bridge.directScene, repeated);
});

test('bridge fails closed for missing COLOR_0, non-OPAQUE selected geometry, and count cap overflow', () => {
  const source = colorScene();
  const withoutColor: StaticSceneGLB = {
    ...source,
    primitives: source.primitives.map(({ attributes, ...primitive }) => {
      const { COLOR_0: _color0, ...rest } = attributes;
      return { ...primitive, attributes: rest };
    }),
  };
  assert.throws(
    () => prepareViewerPatchGiColor0Bridge(withoutColor),
    (error: unknown) => error instanceof ViewerPatchGiColor0BridgeError && /no supported OPAQUE COLOR_0/.test(error.message),
  );
  const nonOpaque: StaticSceneGLB = {
    ...source,
    materials: source.materials.map((material, index) => index === 1
      ? { ...material, alphaMode: 'BLEND' }
      : material),
  };
  assert.throws(
    () => prepareViewerPatchGiColor0Bridge(nonOpaque),
    (error: unknown) => error instanceof ViewerPatchGiColor0BridgeError && /MASK\/BLEND/.test(error.message),
  );
  const tooMany: StaticSceneGLB = {
    ...source,
    scene: {
      ...source.scene,
      meshInstances: Array.from({ length: 65 }, () => source.scene.meshInstances[0]!),
    },
  };
  assert.throws(
    () => prepareViewerPatchGiColor0Bridge(tooMany),
    (error: unknown) => error instanceof ViewerPatchGiColor0BridgeError && /cap/.test(error.message),
  );
});
