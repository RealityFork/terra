import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import {
  prepareViewerMultiUvTangentLodSetup,
  type PrepareViewerMultiUvTangentLodSetupInput,
  type ViewerMultiUvTangentLodGate,
} from '../src/terra/viewer/viewer-multi-uv-tangent-lod-setup.ts';
import { createViewerAttributeAwareMultiUvTangentLodGlb } from './support/terra/fixtures/viewer-attribute-aware-multi-uv-tangent-lod-fixture.ts';

function gate(overrides: Partial<ViewerMultiUvTangentLodGate> = {}): ViewerMultiUvTangentLodGate {
  return {
    enabled: true,
    isStatic: true,
    hasAnimation: false,
    hasSkin: false,
    hasMorphTargets: false,
    ssaoEnabled: false,
    shadowsEnabled: false,
    clusterEnabled: false,
    compactEnabled: false,
    hizEnabled: false,
    specularIblEnabled: false,
    punctualLightingEnabled: false,
    hasUnlitMaterials: false,
    ...overrides,
  };
}

function imported() {
  const bytes = createViewerAttributeAwareMultiUvTangentLodGlb();
  const document = parseGLB(bytes).json as Record<string, any>;
  const loaded = parseAnimatedSceneGLB(bytes, undefined, {
    textureHandling: 'external',
    textureTransformHandling: 'external',
  });
  const descriptors = resolveGltfMaterialDescriptors(document, document.textures.length, {
    textureTransformHandling: 'external',
  });
  return { bytes, document, loaded, descriptors };
}

function input(
  source: ReturnType<typeof imported>,
  sceneGeneration: number,
  gateValue: ViewerMultiUvTangentLodGate = gate(),
): PrepareViewerMultiUvTangentLodSetupInput {
  return {
    sceneGeneration,
    gate: gateValue,
    primitives: source.loaded.primitives,
    usedPrimitiveArrayIndices: [0],
    materials: source.descriptors.materials,
    defaultMaterial: source.descriptors.defaultMaterial,
    targetTriangleCountsByPrimitive: new Map([[0, [70, 42]]]),
  };
}

test('real imported GLB creates an opt-in direct setup with matched tangent/UV0/UV1 levels and material ABI', () => {
  const source = imported();
  const primitive = source.loaded.primitives[0]!;
  const positionSnapshot = primitive.positions.slice();
  const indexSnapshot = primitive.indices.slice();
  const uv0Snapshot = primitive.attributes.TEXCOORD_0!.values.slice();
  const uv1Snapshot = primitive.attributes.TEXCOORD_1!.values.slice();
  const tangentSnapshot = primitive.attributes.TANGENT!.values.slice();

  assert.equal(source.loaded.scene.meshInstances.length, 2);
  assert.deepEqual(source.loaded.scene.meshInstances.map((instance) => instance.meshIndex), [0, 0]);
  const setup = prepareViewerMultiUvTangentLodSetup(input(source, 11));
  assert.equal(setup.status, 'prepared');
  assert.equal(setup.sceneGeneration, 11);
  assert.equal(setup.blockReason, undefined);
  const payload = setup.payload!;
  assert.match(payload.shaderSource, /@location\(5\) uv1: vec2<f32>/);
  assert.equal(payload.uv1VertexBufferLayout.attributes?.[0]?.shaderLocation, 5);
  assert.equal(payload.primitiveEntries.length, 1);

  const entry = payload.primitiveEntries[0]!;
  assert.strictEqual(entry.sourcePrimitive, primitive);
  assert.equal(entry.sourcePrimitiveArrayIndex, 0);
  assert.equal(entry.levels.length, entry.prepared.levels.length);
  assert.equal(entry.levels[0]!.geometry.triangleCount, primitive.indices.length / 3);
  assert.ok(entry.levels[1]!.geometry.triangleCount < entry.levels[0]!.geometry.triangleCount);
  assert.equal(entry.levels[0]!.geometry.indexCount, primitive.indices.length);
  assert.equal(payload.materialBindings.get(0)?.metallicRoughness?.texCoord, 1);
  assert.equal(payload.materialBindings.get(0)?.metallicRoughness?.transform.texCoord, 1);
  assert.equal(payload.packedMaterials.get(0)?.[3], 1, 'MR material row selects UV1 independently');

  for (const level of entry.levels) {
    const preparedLevel = entry.prepared.levels[level.levelIndex]!;
    assert.strictEqual(level.geometry.indices.length, preparedLevel.indices.length);
    assert.deepEqual(level.geometry.indices, preparedLevel.indices);
    assert.strictEqual(level.texcoord1Stream.length, preparedLevel.positions.length / 3 * 2);
    assert.deepEqual(level.texcoord1Stream, preparedLevel.attributes.TEXCOORD_1);
    assert.ok(preparedLevel.attributes.TANGENT);
    for (let vertex = 0; vertex < preparedLevel.positions.length / 3; vertex += 1) {
      const n = vertex * 3, t = vertex * 4;
      const normals = preparedLevel.attributes.NORMAL!;
      const tangents = preparedLevel.attributes.TANGENT!;
      const dot = normals[n]! * tangents[t]! + normals[n + 1]! * tangents[t + 1]! +
        normals[n + 2]! * tangents[t + 2]!;
      assert.ok(Math.abs(dot) < 1e-5, 'selected-level tangent stays orthogonal to its normal');
      assert.ok(tangents[t + 3] === 1 || tangents[t + 3] === -1);
    }
  }

  assert.deepEqual(primitive.positions, positionSnapshot);
  assert.deepEqual(primitive.indices, indexSnapshot);
  assert.deepEqual(primitive.attributes.TEXCOORD_0!.values, uv0Snapshot);
  assert.deepEqual(primitive.attributes.TEXCOORD_1!.values, uv1Snapshot);
  assert.deepEqual(primitive.attributes.TANGENT!.values, tangentSnapshot);
});

test('all non-direct or animated pipeline modes fail closed to source geometry before preparation', () => {
  const source = imported();
  const cases: readonly [keyof ViewerMultiUvTangentLodGate, ViewerMultiUvTangentLodSetupInput['gate'], string][] = [
    ['enabled', gate({ enabled: false }), 'opt-in-disabled'],
    ['isStatic', gate({ isStatic: false }), 'not-static'],
    ['hasAnimation', gate({ hasAnimation: true }), 'animated'],
    ['hasSkin', gate({ hasSkin: true }), 'skinned'],
    ['hasMorphTargets', gate({ hasMorphTargets: true }), 'morph-targets'],
    ['ssaoEnabled', gate({ ssaoEnabled: true }), 'ssao-active'],
    ['shadowsEnabled', gate({ shadowsEnabled: true }), 'shadows-active'],
    ['clusterEnabled', gate({ clusterEnabled: true }), 'cluster-mode'],
    ['compactEnabled', gate({ compactEnabled: true }), 'compact-mode'],
    ['hizEnabled', gate({ hizEnabled: true }), 'hiz-active'],
    ['specularIblEnabled', gate({ specularIblEnabled: true }), 'specular-ibl-active'],
    ['punctualLightingEnabled', gate({ punctualLightingEnabled: true }), 'punctual-lighting-active'],
    ['hasUnlitMaterials', gate({ hasUnlitMaterials: true }), 'unlit-materials-present'],
  ];
  for (const [_flag, gateValue, reason] of cases) {
    const setup = prepareViewerMultiUvTangentLodSetup(input(source, 12, gateValue));
    assert.equal(setup.status, 'source-only', reason);
    assert.equal(setup.blockReason, reason);
    assert.equal(setup.payload, undefined);
    assert.strictEqual(setup.sourcePrimitives, source.loaded.primitives);
  }
});

test('scene setup falls back as one transaction on incompatible material, bad selection, or byte caps', () => {
  const source = imported();
  const blended = {
    ...source.descriptors.materials[0]!,
    parameters: { ...source.descriptors.materials[0]!.parameters, alphaMode: 'BLEND' as const },
  };
  const badMaterialInput = { ...input(source, 13), materials: [blended] };
  const badMaterialSetup = prepareViewerMultiUvTangentLodSetup(badMaterialInput);
  assert.equal(badMaterialSetup.status, 'source-only');
  assert.equal(badMaterialSetup.blockReason, 'ineligible-primitive');
  assert.match(badMaterialSetup.detail!, /non-opaque-material/);

  const badSelection = prepareViewerMultiUvTangentLodSetup({
    ...input(source, 14),
    usedPrimitiveArrayIndices: [0, 99],
  });
  assert.equal(badSelection.status, 'source-only');
  assert.equal(badSelection.blockReason, 'invalid-scene-selection');

  const perPrimitiveCap = prepareViewerMultiUvTangentLodSetup(input(source, 15), {
    maxBytesPerPrimitive: 1,
  });
  assert.equal(perPrimitiveCap.status, 'source-only');
  assert.equal(perPrimitiveCap.blockReason, 'primitive-byte-cap');

  const sceneCap = prepareViewerMultiUvTangentLodSetup(input(source, 16), {
    maxBytesPerScene: 1,
  });
  assert.equal(sceneCap.status, 'source-only');
  assert.equal(sceneCap.blockReason, 'scene-byte-cap');
});

test('scene replacement releases only the old setup lease and leaves current generation intact', () => {
  const firstSource = imported();
  const secondSource = imported();
  const oldSetup = prepareViewerMultiUvTangentLodSetup(input(firstSource, 20));
  const currentSetup = prepareViewerMultiUvTangentLodSetup(input(secondSource, 21));
  assert.equal(oldSetup.status, 'prepared');
  assert.equal(currentSetup.status, 'prepared');
  const currentPayload = currentSetup.payload;
  assert.notStrictEqual(oldSetup.payload, currentPayload);
  oldSetup.release();
  oldSetup.release();
  assert.equal(oldSetup.released, true);
  assert.equal(oldSetup.payload, undefined);
  assert.strictEqual(currentSetup.payload, currentPayload);
  assert.equal(currentSetup.sceneGeneration, 21);
});
